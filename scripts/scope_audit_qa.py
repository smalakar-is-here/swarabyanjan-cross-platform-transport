"""E27 intake QA: annotator-level reliability diagnostics on the returned main workbooks.

  python scripts/scope_audit_qa.py

Reads returned/02_main_sheet_A{k}.xlsx directly (so it also works before every gap is filled), and writes
  results/scope_v1/E27/annotator_qa.json        (text-free aggregates; safe for the repo)
  private_data/scope/annotation/returned/QA_items_PRIVATE.csv   (item-level flags; private)
Checks: structural integrity against the issued sheets, missing labels (by block), label/category consistency,
per-annotator prevalence by block, pairwise Cohen kappa, Fleiss kappa, Krippendorff alpha (nominal, missing-aware),
per-annotator and majority agreement with the BanglaBait label on the 50 hidden gold items, and a
cluster-free percentile bootstrap (items resampled within block) for the kappas.
"""
from __future__ import annotations
import json, sys, warnings
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scope import paths  # noqa: E402
from scope.e27 import fleiss_kappa, cohen_kappa, majority  # noqa: E402

warnings.filterwarnings("ignore", message="Data Validation extension")
B, SEED = 2000, 20261201


def read_main(p: Path) -> pd.DataFrame:
    rows = list(load_workbook(p, data_only=True)["labels"].iter_rows(values_only=True))
    d = pd.DataFrame(rows[1:], columns=rows[0]).rename(columns={"ID": "audit_id"})
    d["label_0_1"] = pd.to_numeric(d.label_0_1, errors="coerce")
    d["confidence_1_3"] = pd.to_numeric(d.confidence_1_3, errors="coerce")
    return d


def kalpha(R: np.ndarray) -> float:
    """Krippendorff alpha, nominal, binary; R items x raters with NaN for missing."""
    R = R[np.sum(~np.isnan(R), 1) >= 2]
    m = np.sum(~np.isnan(R), 1); n1 = np.nansum(R, 1); n0 = m - n1
    Do_num = np.sum(2 * n1 * n0 / (m - 1)); N = m.sum()
    t1, t0 = n1.sum(), n0.sum()
    De = 2 * t1 * t0 / (N * (N - 1))
    return float(1 - (Do_num / N) / De)


def main():
    ann = paths.private_root() / "annotation"; ret = ann / "returned"
    # one title is sampled twice (two rows, levels L0 and L1, one audit_id): item-level statistics use 449 items
    key = pd.read_csv(ann / "AUDIT_KEY_PRIVATE.csv").drop_duplicates("audit_id")
    out, sheets, flags = {"structure": {}}, [], []
    for k in (1, 2, 3):
        aid = f"A{k}"; d = read_main(ret / f"02_main_sheet_{aid}.xlsx")
        orig = pd.read_csv(ann / f"sheet_annotator_{k}.csv", encoding="utf-8-sig")
        same_ids = list(d.audit_id) == list(orig.audit_id)
        same_txt = bool(same_ids and (d.text.astype(str) == orig.text.astype(str)).all())
        d = d.merge(key[["audit_id", "block", "level", "bb_label"]], on="audit_id")
        miss = d[d.label_0_1.isna()]
        incon = d[((d.label_0_1 == 1) & (d.category.isin(["none"]) | d.category.isna())) |
                  ((d.label_0_1 == 0) & d.category.notna() & (d.category != "none"))]
        out["structure"][aid] = {"rows": len(d), "order_and_ids_unchanged": same_ids, "text_unchanged": same_txt,
                                 "missing_labels": int(len(miss)), "missing_by_block": miss.block.value_counts().to_dict(),
                                 "missing_confidence": int(d.confidence_1_3.isna().sum()),
                                 "label_category_inconsistent": int(len(incon)),
                                 "prevalence_overall": float(d.label_0_1.mean()),
                                 "prevalence_by_block": d.groupby("block").label_0_1.mean().round(3).to_dict(),
                                 "mean_confidence": float(d.confidence_1_3.mean()),
                                 "category_counts": d.category.value_counts().to_dict()}
        g = d[(d.block == "gold") & d.label_0_1.notna()]
        out["structure"][aid]["gold_n"] = int(len(g))
        out["structure"][aid]["gold_agreement"] = float((g.label_0_1 == g.bb_label).mean())
        out["structure"][aid]["gold_cohen_kappa"] = cohen_kappa(g.label_0_1, g.bb_label)
        out["structure"][aid]["gold_sensitivity"] = float(g[g.bb_label == 1].label_0_1.mean())
        out["structure"][aid]["gold_specificity"] = float(1 - g[g.bb_label == 0].label_0_1.mean())
        for _, r in miss.iterrows():
            flags.append({"annotator": aid, "audit_id": r.audit_id, "order": r.order, "block": r.block, "issue": "missing_label"})
        for _, r in incon.iterrows():
            flags.append({"annotator": aid, "audit_id": r.audit_id, "order": r.order, "block": r.block,
                          "issue": f"label={r.label_0_1} category={r.category}"})
        sheets.append(d[["audit_id", "label_0_1"]])
    m = majority(sheets).merge(key[["audit_id", "block", "bb_label"]], on="audit_id")
    R = m[["r1", "r2", "r3"]].to_numpy(float)
    pair = {}
    for i, j in combinations(range(3), 2):
        ok = ~np.isnan(R[:, i]) & ~np.isnan(R[:, j])
        pair[f"A{i+1}-A{j+1}"] = {"n": int(ok.sum()), "agreement": float(np.mean(R[ok, i] == R[ok, j])),
                                  "cohen_kappa": cohen_kappa(R[ok, i], R[ok, j])}
    gold = m[(m.block == "gold") & m.y_major.notna()]
    rng = np.random.default_rng(SEED); bl = m.block.to_numpy(); idx_by = {b: np.flatnonzero(bl == b) for b in np.unique(bl)}
    boot = {"fleiss": [], "alpha": [], "gold_kappa": []}
    gidx = np.flatnonzero((m.block == "gold").to_numpy())
    for _ in range(B):
        ix = np.concatenate([rng.choice(v, len(v)) for v in idx_by.values()])
        boot["fleiss"].append(fleiss_kappa(R[ix])); boot["alpha"].append(kalpha(R[ix]))
        g = m.iloc[rng.choice(gidx, len(gidx))].dropna(subset=["y_major"])
        boot["gold_kappa"].append(cohen_kappa(g.y_major, g.bb_label))
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()}
    out["agreement"] = {
        "items": int(len(m)), "fully_rated": int((m.n_rated == 3).sum()), "majority_undefined": int(m.y_major.isna().sum()),
        "fleiss_kappa": fleiss_kappa(R), "fleiss_kappa_ci95": ci["fleiss"],
        "krippendorff_alpha": kalpha(R), "krippendorff_alpha_ci95": ci["alpha"],
        "fleiss_kappa_by_block": {b: fleiss_kappa(R[(m.block == b).to_numpy()]) for b in sorted(m.block.unique())},
        "pairwise": pair,
        "unanimous_share": float(np.mean((np.nansum(R, 1) == 0) | (np.nansum(R, 1) == m.n_rated))),
        "majority_prevalence_by_block": m.groupby("block").y_major.mean().round(3).to_dict(),
        "gold_n": int(len(gold)), "gold_majority_agreement": float((gold.y_major == gold.bb_label).mean()),
        "gold_majority_cohen_kappa": cohen_kappa(gold.y_major, gold.bb_label), "gold_majority_cohen_kappa_ci95": ci["gold_kappa"],
        "gold_confusion": {f"bb{int(a)}_major{int(b)}": int(((gold.bb_label == a) & (gold.y_major == b)).sum()) for a in (0, 1) for b in (0, 1)},
        "reference_banglabait_fleiss_kappa": 0.62,
        "bootstrap": f"{B} draws, items resampled within block, seed {SEED}; gold kappa resamples the 50 gold items"}
    # leave-one-annotator-out majority impossible with 3 raters; report pairwise-consensus with gold instead
    for i, j in combinations(range(3), 2):
        g = m[m.block == "gold"]; ok = (g[f"r{i+1}"] == g[f"r{j+1}"])
        out["agreement"][f"gold_kappa_where_A{i+1}_A{j+1}_agree"] = cohen_kappa(g[ok][f"r{i+1}"], g[ok].bb_label) if ok.sum() > 5 else None
    res = ROOT / "results" / "scope_v1" / "E27"; res.mkdir(parents=True, exist_ok=True)
    def conv(o):
        if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)): return o.item()
        return o
    (res / "annotator_qa.json").write_text(json.dumps(conv(out), indent=1), encoding="utf-8")
    pd.DataFrame(flags).to_csv(ret / "QA_items_PRIVATE.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(conv(out), indent=1))


if __name__ == "__main__":
    main()
