"""Run E17 (paired cluster bootstrap) on Kaggle instead of the local CPU.

  bundle  : write the E17 inputs (no text) to $SCOPE_PRIVATE_DATA/kaggle_e17/bundle/ and the kernel folder
            to experiments/kaggle/build/e17/. Inputs: prediction index in E17 order, per-set predictions
            (row_id, p), and per-row y_r6, y_al and the publisher inference cluster.
  install : copy the downloaded kernel output into results/scope_v1/E17/.

The kernel runs the loop of scope.run.E17 unchanged (same cell order, one RNG seeded with
bootstrap_seed, 1000 draws, Holm within metric) with scope/compare.py and scope/metrics.py copied in,
so the result equals a local `python -m scope.run E17` up to library versions.
"""
import json, shutil, sys
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
BUILD = REPO / "experiments/kaggle/build/e17"
DATASET_SLUG = "scope-e17-inputs-v2"
KERNEL_SLUG = "scope-e17-cluster-bootstrap"

KERNEL = r'''
import glob, json, os, platform, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working/src")
import compare
t0 = time.time()
root = os.path.dirname(glob.glob("/kaggle/input/**/e17_index.parquet", recursive=True)[0])
files = pd.read_parquet(f"{root}/e17_index.parquet").sort_values("order")
P = pd.read_parquet(f"{root}/e17_predictions.parquet")
pool = pd.read_parquet(f"{root}/e17_pool.parquet").set_index("row_id")
cfg = json.load(open(f"{root}/e17_meta.json"))
sets = {k: g.drop(columns="set_id").set_index("row_id").p for k, g in P.groupby("set_id")}
rng = np.random.default_rng(cfg["bootstrap_seed"]); out = []
for (model, lab, tgt), g in files[files.protocol != "majority"].groupby(["model", "label", "target"]):
    ref = "source_only" if "source_only" in set(g.protocol) else "pooled_erm"
    if ref not in set(g.protocol) or g.protocol.nunique() < 2:
        continue
    ref_ids = sets[g.iloc[0].set_id].index.to_numpy()
    preds = {}
    for _, r in g.iterrows():
        preds.setdefault(r.protocol, []).append(sets[r.set_id].loc[ref_ids].to_numpy())
    ycol = "y_r6" if lab == "r6" else "y_al"
    y = pool.loc[ref_ids, ycol].to_numpy(); cl = pool.loc[ref_ids, "cluster_id"].to_numpy()
    res = compare.cell(preds, y, cl, ref, 1000, rng)
    res.insert(0, "target", tgt); res.insert(0, "label", lab); res.insert(0, "model", model); out.append(res)
    if {"latent_cuts", "pooled_erm"} <= set(preds):
        r2 = compare.cell({k: preds[k] for k in ("pooled_erm", "latent_cuts")}, y, cl, "pooled_erm", 1000, rng)
        r2.insert(0, "target", tgt); r2.insert(0, "label", lab); r2.insert(0, "model", model); out.append(r2)
    print(model, lab, tgt, sorted(preds), round(time.time() - t0), "s", flush=True)
res = pd.concat(out, ignore_index=True)
res["p_holm"] = np.nan
fam = ~res.protocol.isin(["in_domain", "source_oracle"]) & res.p_wald.notna()
for m, g in res[fam].groupby("metric"):
    res.loc[g.index, "p_holm"] = compare.holm(g.p_wald.to_numpy())
res.to_csv("/kaggle/working/protocol_contrasts_cluster_bootstrap.csv", index=False)
import scipy, sklearn
json.dump({"wall_seconds": round(time.time() - t0, 1), "python": platform.python_version(), "platform": platform.platform(),
           "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
           "prediction_sets": int(len(files)), "rows": int(len(res))}, open("/kaggle/working/kernel_run.json", "w"), indent=1)
print("done", len(res), "rows", round(time.time() - t0), "s")
'''


def bundle(owner):
    import os
    from scope import run, paths
    priv = paths.private_root(); out = priv / "kaggle_e17" / "bundle"; out.mkdir(parents=True, exist_ok=True)
    files = run._gather_predictions().reset_index(drop=True)
    files["order"] = range(len(files)); files["set_id"] = [f"s{i:04d}" for i in range(len(files))]
    parts = []
    for _, r in files.iterrows():
        d = pd.read_parquet(r.file, columns=["row_id", r.col]).rename(columns={r.col: "p"})
        d["set_id"] = r.set_id; parts.append(d)
    pool = run.inference_pool()[["row_id", "y_r6", "y_al", "cluster_id"]]
    files.drop(columns=["file"]).to_parquet(out / "e17_index.parquet", index=False)
    pd.concat(parts, ignore_index=True).to_parquet(out / "e17_predictions.parquet", index=False)
    pool.to_parquet(out / "e17_pool.parquet", index=False)
    (out / "e17_meta.json").write_text(json.dumps({"bootstrap_seed": run.C["bootstrap_seed"]}), encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": DATASET_SLUG, "id": f"{owner}/{DATASET_SLUG}",
                                                           "licenses": [{"name": "unknown"}]}), encoding="utf-8")
    k = BUILD; shutil.rmtree(k, ignore_errors=True); (k / "src").mkdir(parents=True)
    for m in ("compare.py", "metrics.py"):
        src = (REPO / "src/scope" / m).read_text(encoding="utf-8").replace("from . import metrics as M", "import metrics as M")
        (k / "src" / m).write_text(src, encoding="utf-8")
    # Kaggle scripts are one file: inline the two modules into /kaggle/working/src before the main code runs.
    boot = "import os\nos.makedirs('/kaggle/working/src', exist_ok=True)\n"
    for m in ("compare.py", "metrics.py"):
        boot += f"open('/kaggle/working/src/{m}', 'w', encoding='utf-8').write({(k / 'src' / m).read_text(encoding='utf-8')!r})\n"
    (k / "run.py").write_text(boot + KERNEL, encoding="utf-8")
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "machine_shape": "NvidiaTeslaP100", "enable_internet": False,
        "dataset_sources": [f"{owner}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    print(f"sets={len(files)} rows={sum(len(p) for p in parts)} -> {out}; kernel -> {k}")


def install(src_dir):
    from scope import run
    src = Path(src_dir); dst = REPO / "results/scope_v1/E17"
    # same writer format as scope.run._write
    pd.read_csv(src / "protocol_contrasts_cluster_bootstrap.csv").to_csv(
        dst / "protocol_contrasts_cluster_bootstrap.csv", index=False, float_format="%.6g", lineterminator="\n")
    k = json.loads((src / "kernel_run.json").read_text(encoding="utf-8"))
    old = json.loads((dst / "MANIFEST.json").read_text(encoding="utf-8"))
    man = {"experiment": "E17", "scope_version": old.get("scope_version", ""), "wall_seconds": k["wall_seconds"],
           "config_sha256": __import__("hashlib").sha256((REPO / "configs/scope/scope_config.json").read_bytes()).hexdigest(), "python": k["python"], "platform": k["platform"],
           "versions": k["versions"], "outputs": ["protocol_contrasts_cluster_bootstrap.csv"],
           "draws": 1000, "reference": old.get("reference"), "multiplicity": old.get("multiplicity"),
           "prediction_sets": k["prediction_sets"], "compute": f"Kaggle kernel {KERNEL_SLUG} (GPU session; bootstrap runs on its CPU cores)",
           "inputs": "scripts/scope_e17_kaggle.py bundle: _gather_predictions() order, inference_pool() labels and clusters"}
    (dst / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("installed", k)


if __name__ == "__main__":
    {"bundle": lambda: bundle(sys.argv[2]), "install": lambda: install(sys.argv[2])}[sys.argv[1]]()
