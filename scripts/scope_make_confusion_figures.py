"""Confusion-matrix figures for the SCOPE manuscript (label agreement and frozen-detector decisions).

Usage (from the repository root):
    SCOPE_PRIVATE_DATA=<private data dir> SCOPE_PAPER_DIR=<paper dir> python scripts/scope_make_confusion_figures.py

Inputs
  results/scope_v1/E1/anchor_crosstab.csv        BanglaBait label x BanglaClick rubric level on the anchors (aggregate)
  results/scope_v1/E27/audit_quality.json         human-majority x BanglaBait label on the hidden gold anchors (aggregate)
  private predictions (data.load_predictions)     frozen source-model probabilities (restricted; never written out)

Outputs (aggregate counts only, no text)
  results/scope_v1/FIG_CM/anchor_confusion.csv, detector_confusion.csv, MANIFEST.json
  $SCOPE_PAPER_DIR/figures/fig_cm_labels.pdf|png, fig_cm_detector.pdf|png
  $SCOPE_PAPER_DIR/numbers_cm.tex                 macros for every count quoted in the text
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scope import data  # noqa: E402

R = ROOT / "results/scope_v1"
OUT = R / "FIG_CM"; OUT.mkdir(parents=True, exist_ok=True)
PAPER = Path(os.environ["SCOPE_PAPER_DIR"])
FIG = PAPER / "figures"
THRESH = 0.5
MODEL = "banglabert"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6})
CMAP = "Blues"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw(ax, m, rows, cols, title, xlabel, ylabel):
    """Heat map coloured by row share; each cell shows the count and the row percentage."""
    m = np.asarray(m, dtype=float)
    share = m / m.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{int(m[i, j]):,}\n{100 * share[i, j]:.0f}%", ha="center", va="center", fontsize=6.5,
                    color="white" if share[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


macros = {}
def nm(k, v):
    macros[k] = v

# ------------------------------------------------------------------ Figure: label agreement as confusion matrices
ct = pd.read_csv(R / "E1/anchor_crosstab.csv").set_index("bb_label")
ct.columns = [int(c) for c in ct.columns]
lv = ct.loc[[0, 1], [0, 1, 2, 3]].to_numpy()
pub = np.c_[lv[:, 0], lv[:, 1:].sum(axis=1)]                     # published binarisation: level >= 1
q = json.loads((R / "E27/audit_quality.json").read_text())["gold_confusion"]   # outer: human majority, inner: gold
gold = np.array([[q["0.0"]["0.0"], q["1.0"]["0.0"]], [q["0.0"]["1.0"], q["1.0"]["1.0"]]])  # rows: gold, cols: human
rows_anchor = pd.DataFrame([dict(table="anchor_published", row=r, col=c, n=int(pub[r, c])) for r in range(2) for c in range(2)]
                           + [dict(table="anchor_level", row=r, col=c, n=int(lv[r, c])) for r in range(2) for c in range(4)]
                           + [dict(table="audit_gold", row=r, col=c, n=int(gold[r, c])) for r in range(2) for c in range(2)])
rows_anchor.to_csv(OUT / "anchor_confusion.csv", index=False)
assert pub.sum() == 1083, pub.sum()

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [2, 4, 2]})
draw(axs[0], pub, ["Not CB", "CB"], ["Not CB", "CB"], "(a) Published labels, anchors",
     "BanglaClick (level $\\geq1$)", "BanglaBait label")
draw(axs[1], lv, ["Not CB", "CB"], ["0", "1", "2", "3"], "(b) BanglaClick rubric level, anchors",
     "BanglaClick rubric level", "")
draw(axs[2], gold, ["Not CB", "CB"], ["Not CB", "CB"], "(c) Audit, hidden gold anchors",
     "Audit human majority", "BanglaBait label")
fig.tight_layout(w_pad=1.2); save(fig, "fig_cm_labels")

nm("CmPubNN", pub[0, 0]); nm("CmPubNP", pub[0, 1]); nm("CmPubPN", pub[1, 0]); nm("CmPubPP", pub[1, 1])
nm("CmPubNegShare", f"{100 * pub[0, 1] / pub[0].sum():.0f}")          # % of source negatives called clickbait by B
nm("CmLvOneNeg", lv[0, 1]); nm("CmLvOneShare", f"{100 * lv[1, 1] / lv[:, 1].sum():.0f}")
nm("CmLvThreeShare", f"{100 * lv[1, 3] / lv[:, 3].sum():.0f}"); nm("CmLvZeroShare", f"{100 * lv[1, 0] / lv[:, 0].sum():.0f}")

# ------------------------------------------------------------------ Figure: frozen BanglaBERT decisions per environment
df = data.load_predictions()
df = df[df.model == MODEL]
p = df.groupby(["env", "row_id"]).agg(p=("p_calibrated", "mean"), label=("label", "first"), level=("level", "first")).reset_index()
ENVS = [("banglabait:news", "Source test (A)"), ("banglaclick:news", "News (B)"), ("banglaclick:facebook", "Facebook (B)"),
        ("banglaclick:youtube", "YouTube (B)"), ("banglaclick:twitter", "Twitter (B)")]
rec = []
for env, _ in ENVS:
    g = p[p.env == env]
    yhat = (g.p >= THRESH).astype(int).to_numpy()
    labs = {"published": g.label.astype(int).to_numpy()}
    if env.startswith("banglaclick"):
        labs["aligned"] = (g.level >= 2).astype(int).to_numpy()
    for lab, y in labs.items():
        for r in (0, 1):
            for c in (0, 1):
                rec.append(dict(env=env, label=lab, true=r, pred=c, n=int(((y == r) & (yhat == c)).sum())))
cm = pd.DataFrame(rec); cm.to_csv(OUT / "detector_confusion.csv", index=False)

fig, axs = plt.subplots(2, 5, figsize=(7.0, 3.3))
for j, (env, name) in enumerate(ENVS):
    for i, lab in enumerate(["published", "aligned"]):
        ax = axs[i, j]
        g = cm[(cm.env == env) & (cm.label == lab)]
        if g.empty:
            ax.axis("off")
            ax.text(0.5, 0.5, "no aligned label:\nthe source label\nis the construct", ha="center", va="center", fontsize=6.5, color="0.4",
                    transform=ax.transAxes)
            continue
        m = g.pivot(index="true", columns="pred", values="n").loc[[0, 1], [0, 1]].to_numpy()
        first = (j == 0) or (i == 1 and j == 1)          # leftmost populated panel of each row
        draw(ax, m, ["Not CB", "CB"], ["Not CB", "CB"], name if i == 0 else "", "Predicted" if i == 1 else "", "")
        if not first:
            ax.set_yticklabels([])
fig.subplots_adjust(left=0.12, right=0.99, top=0.92, bottom=0.12, wspace=0.18, hspace=0.22)
fig.text(0.03, 0.73, "Published label", rotation=90, va="center", ha="center", fontsize=8)
fig.text(0.03, 0.30, "Aligned label ($L\\geq2$)", rotation=90, va="center", ha="center", fontsize=8)
save(fig, "fig_cm_detector")

def fnr(env, lab):
    g = cm[(cm.env == env) & (cm.label == lab) & (cm.true == 1)].set_index("pred").n
    return 100 * g.loc[0] / g.sum()
def ppos(env, lab):
    g = cm[(cm.env == env) & (cm.label == lab)]
    return 100 * g[g.pred == 1].n.sum() / g.n.sum()
key = {"banglabait:news": "Src", "banglaclick:news": "News", "banglaclick:facebook": "Fb", "banglaclick:youtube": "Yt", "banglaclick:twitter": "Tw"}
for env, k in key.items():
    nm(f"CmFnr{k}Pub", f"{fnr(env, 'published'):.0f}"); nm(f"CmPredPos{k}", f"{ppos(env, 'published'):.0f}")
    if env != "banglabait:news":
        nm(f"CmFnr{k}Al", f"{fnr(env, 'aligned'):.0f}")

# ------------------------------------------------------------------ macros + manifest
lines = ["% generated by scripts/scope_make_confusion_figures.py; do not edit"]
for k, v in macros.items():
    v = f"{int(v):,}" if isinstance(v, (int, np.integer)) else str(v)
    lines.append(f"\\newcommand{{\\{k}}}{{{v.replace(',', '{,}')}}}")
(PAPER / "numbers_cm.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
man = {"script": "scripts/scope_make_confusion_figures.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": MODEL,
       "threshold": THRESH, "probability": "seed-mean temperature-calibrated probability (5 seeds)",
       "outputs": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob("*.csv"))}}
(OUT / "MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
print(json.dumps(macros, default=str, indent=1))
