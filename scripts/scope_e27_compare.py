"""E27 vs identification: does the human-audit source-construct AUROC fall inside the E20 AL+M identified set,
and how does it compare with the scorer's held-out source AUROC? Text-free; reads results/ only.

  python scripts/scope_e27_compare.py  ->  results/scope_v1/E27/audit_vs_identification.csv
Caveat recorded in the output: the E20 set for news covers all BanglaClick news; the audit block is non-anchor news.
"""
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "scope_v1"
a = pd.read_csv(R / "E27" / "audit_estimates_summary.csv")
s = pd.read_csv(R / "E20" / "identified_sets_summary.csv")
a["env"] = a.block.map({"facebook": "banglaclick:facebook", "twitter": "banglaclick:twitter",
                        "youtube": "banglaclick:youtube", "news_nonanchor": "banglaclick:news"})
d = a.merge(s[["scorer", "env", "auroc_ALM_lo", "auroc_ALM_hi", "auroc_ALM_cs_lo", "auroc_ALM_cs_hi", "src_auroc"]],
            on=["scorer", "env"], how="left")
d["auroc_hi_clip"] = d.auroc_hi.clip(upper=1.0)
d["point_in_ALM_set"] = (d.auroc >= d.auroc_ALM_lo) & (d.auroc <= d.auroc_ALM_hi)
d["ci_overlaps_ALM_cs"] = (d.auroc_hi_clip >= d.auroc_ALM_cs_lo) & (d.auroc_lo <= d.auroc_ALM_cs_hi)
d["ci_above_chance"] = d.auroc_lo > 0.5
d["minus_src_auroc"] = d.auroc - d.src_auroc
d["src_auroc_inside_ci"] = (d.src_auroc >= d.auroc_lo) & (d.src_auroc <= d.auroc_hi_clip)
d["note"] = d.block.map(lambda b: "E20 set is all news; audit is non-anchor news" if b == "news_nonanchor" else "")
cols = ["labels", "scorer", "block", "n", "N", "auroc", "auroc_lo", "auroc_hi_clip", "prev_hat", "auroc_ALM_lo", "auroc_ALM_hi",
        "point_in_ALM_set", "ci_overlaps_ALM_cs", "ci_above_chance", "src_auroc", "minus_src_auroc", "src_auroc_inside_ci", "note"]
d[cols].sort_values(["labels", "block", "scorer"]).to_csv(R / "E27" / "audit_vs_identification.csv", index=False)
print(d[cols[:-1]].round(3).to_string())
print(d.groupby("labels")[["point_in_ALM_set", "ci_above_chance", "src_auroc_inside_ci"]].mean().round(2))
