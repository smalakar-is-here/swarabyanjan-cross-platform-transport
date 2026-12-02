# E27 human source-guideline audit: results (2026-12-01, final sheets)

Status: **complete**. All 1,347 ratings are present, so every item has a defined majority label. Every
number below is read from `results/scope_v1/E27/`, which the commands in §7 produced. This file contains
no item text.

## 1. What was done

Three annotators (A1–A3) labelled the 449-item E27 sample, using only the BanglaBait guideline
(`ANNOTATION_PROTOCOL.md`). The sample has 100 items each from Facebook, Twitter, YouTube and non-anchor
news, plus 50 hidden gold anchors whose BanglaBait label is known. One title was drawn twice, at two
levels, so the design has 450 rows but 449 items.

**Return history.** Both versions of each workbook, with SHA-256 checksums, are in the private folder
`annotation/returned/as_received/{v1_2026-12-01_am, v2_2026-12-01_pm}/`.

- v1 had 5 blank ratings: 1 from A1 and 4 from A3.
- v1 also had 39 rows from A1 where the label contradicted the chosen category. Examples are label 1 with
  category `none`, or label 0 with a clickbait category.
- In v2, A1 resolved all 39 contradictions and filled its blank. A1 also changed one category that had not
  been flagged. A3 filled its 4 blanks. A2's file is byte-identical across the two versions.

Net effect of the v2 changes:
- A1 changed 13 labels: 12 from 1 to 0 and 1 from 0 to 1.
- 7 of A1's changed rows are gold items. On those 7 rows the changes do not move toward the BanglaBait key,
  and A1's gold κ is the same before and after (0.11). So the revision shows no sign that the gold key
  leaked to the annotator.
- A3 changed no existing labels. Four internal contradictions remain in A3's sheet. They were left as
  entered.

All three final workbooks kept the issued row order, IDs and text, and all passed intake without overrides.

## 2. Reliability (pre-specified quality control, protocol §3.5)

| Quantity | Value | Reference |
|---|---|---|
| Fleiss κ, 3 annotators, 449 items | **0.21** (95% CI 0.15–0.27) | BanglaBait team: 0.62 |
| Krippendorff α (nominal) | 0.21 | |
| Fleiss κ by block: Facebook / gold / YouTube / news / Twitter | 0.38 / 0.30 / 0.11 / 0.01 / −0.02 | |
| Pairwise Cohen κ: A1–A2 / A1–A3 / A2–A3 | 0.21 / 0.21 / 0.37 | |
| **Gold check:** majority vs BanglaBait label, Cohen κ (n = 50) | **0.29** (0.11–0.49); agreement 0.60 | |
| Gold confusion (BanglaBait label → majority label) | 0→0: 14, 0→1: 19, 1→0: 1, 1→1: 16 | |
| Per-annotator gold κ: A1 / A2 / A3 | 0.11 / 0.53 / 0.27 | |

The CIs come from 2,000 bootstrap draws, resampling items within block (`scripts/scope_audit_qa.py`).

**A1 applies a very liberal criterion.**
- A1 labelled 82% of items as clickbait, against 40% for A2 and 47% for A3.
- A1's gold specificity is 0.21: A1 calls most gold non-clickbait items clickbait.
- A1's clickbait rate rises over the sheet, from 0.62 in the first 50 items to 0.86–0.90 later on. Each
  sheet was in its own random order, so the rise reflects the annotator, not the items. A
  column-misalignment check rules out a data-entry shift.

**Interpretation (protocol §3.5).** The majority label's gold κ (0.29) is far below the BanglaBait team's
own agreement (0.62). As the protocol requires, we report the majority label as **a third reading of the
construct**, not a reproduction of it. Its errors are almost all in one direction: 19 of 33 gold negatives
are labelled clickbait, while only 1 of 17 gold positives is missed.

## 3. Measurement-error model (post-hoc sensitivity analysis)

We fitted a binary Dawid–Skene latent-class model (`src/scope/e27.py::dawid_skene`). It gives each
annotator a sensitivity and a specificity, and each block its own prevalence. It is anchored on the 50 gold
items. Tests on synthetic data (`tests/test_e27_ds.py`) check three things: that it recovers the true
rates, that it beats majority voting when one rater is liberal, and that its cross-fitted gold scores never
use their own gold label.

- **Estimated rates (sensitivity / specificity):** A1 0.98 / 0.27; A2 0.92 / 0.89; A3 0.74 / 0.69.
- **Gold check without the gold labels.** We ran 5-fold cross-fitting over the gold items: each fold is
  scored by a model anchored only on the other folds. This gives κ = 0.49, agreement 0.74 and AUROC 0.77.
  A model fitted with no gold anchoring at all also gives κ = 0.49. So the improvement over the majority
  label does not come from anchoring.
- **Implied prevalence by block:** Facebook 0.37, YouTube 0.82, non-anchor news 0.19, Twitter 0.09.
- **Sanity check on gold:** the model's prevalence on the gold block is 0.35. The true value is 17/50 = 0.34.

**Label variants passed to the estimator.**

| Variant | Definition | Status |
|---|---|---|
| `majority` | Majority vote of the three annotators | Pre-specified primary |
| `ds_soft` | Dawid–Skene posterior probability of clickbait | Post hoc. The difference estimator is linear in y, so soft labels are admissible |
| `ds_hard` | `ds_soft` thresholded at 0.5 | Post hoc |
| `a2a3` | Mean label of A2 and A3, the annotators with gold κ above 0.2 | Post hoc |

## 3b. Disclosed LLM rater (sensitivity analysis approved by the researcher on 2026-12-01)

The researcher approved adding an LLM rater. Its protocol is in `E27_LLM_RATER_PROTOCOL.md` and was fixed
before any item was seen.

- **What the LLM rater is.** Claude (`claude-opus-5-5`) labelled all 449 items once, from the text alone,
  under the BanglaBait guideline.
- **What it is not.** It is **not** a human annotator. It does not replace or edit any human label.
- **What it was blind to.** It did not see the block, platform, level, gold status, BanglaBait labels or
  human labels.
- **Labels frozen before scoring.** The label file was frozen and hashed before it was compared with gold:
  `returned/llm_rater_claude-opus-5-5.csv`, SHA-256 `8a2fb3fb…625f`.

| Quantity | Value |
|---|---|
| LLM vs BanglaBait on the 50 gold items, Cohen κ | **0.59** (95% CI 0.36–0.79); agreement 0.80 |
| LLM gold sensitivity / specificity | 0.88 / 0.76 |
| LLM vs A1 / A2 / A3, Cohen κ | 0.18 / 0.81 / 0.38 |
| Fleiss κ for A2, A3 and LLM together | 0.51 |
| Majority of A2, A3 and LLM vs gold, Cohen κ | **0.60** (0.38–0.80) |
| LLM clickbait share: Facebook / YouTube / news / Twitter | 0.36 / 0.79 / 0.15 / 0.04 |

On gold, the LLM rater agrees with BanglaBait at about the level the BanglaBait team reported among
themselves (0.62). It agrees most closely with A2.

The LLM rater's block prevalences are close to the Dawid–Skene estimates, which were fitted on human labels
only. So two independent constructions arrive at the same picture of the target platforms.

Twitter has only about 4 positives under the LLM labels. The `llm` estimate for Twitter is therefore
degenerate, and its intervals fall outside [0, 1]. Treat it as not estimable.

**Caveats to report:**
- One model labelled every item in a single pass.
- An LLM may share textual heuristics with the scorers it is used to evaluate.
- The rating session had previously seen aggregate statistics and a few gold item IDs, but no gold labels
  (see the protocol).
- The 50-item gold check has a wide interval.

## 4. Source-construct performance on the target platforms (difference estimator, Eq. 8)

The full results are in `results/scope_v1/E27/audit_estimates_summary.csv` and
`audit_vs_identification.csv`.

**Table A. Primary analysis: majority label, AUROC with design-based 95% CI (stratified SRS by level).**

| Block | TF-IDF | BanglaBERT | XLM-R |
|---|---|---|---|
| Facebook | 0.67 (0.55–0.78) | 0.74 (0.64–0.83) | 0.82 (0.73–0.92) |
| YouTube | 0.78 (0.58–0.98) | 0.85 (0.69–1.00) | 0.85 (0.67–1.00) |
| Non-anchor news | 0.70 (0.60–0.80) | 0.76 (0.67–0.86) | 0.77 (0.69–0.85) |
| Twitter | 0.56 (0.44–0.68) | 0.50 (0.36–0.63) | 0.62 (0.51–0.72) |

Source AUROC on held-out source data is 0.80 for TF-IDF, 0.86 for BanglaBERT and 0.86 for XLM-R.

**Table B. Range of the point estimates across all four label variants.**

| Block | TF-IDF | BanglaBERT | XLM-R |
|---|---|---|---|
| Facebook | 0.67–0.73 | 0.74–0.80 | 0.82–0.88 |
| YouTube | 0.71–0.78 | 0.76–0.85 | 0.77–0.85 |
| Non-anchor news | 0.67–0.83 | 0.75–0.91 | 0.73–0.87 |
| Twitter | 0.54–0.57 | 0.40–0.50 | 0.52–0.62 |

**Findings that hold under every label variant:**

1. **Facebook, YouTube and non-anchor news.**
   - Under every label variant, every scorer's 95% interval lies above 0.5.
   - Every point estimate falls inside the E20 AL+M identified set, which is wide (about 0.57–0.99).
   - The audit narrows that set to intervals roughly 0.15–0.4 wide.
2. **Facebook, compared with the source.**
   - TF-IDF and BanglaBERT lose 0.06–0.13 AUROC relative to source, under every label variant.
   - XLM-R's difference ranges from −0.04 to +0.02, so it shows no detectable loss.
3. **Twitter is unresolved.**
   - Under every label variant, 10 of the 12 point estimates lie below the AL+M lower bound.
   - However, every interval overlaps the bound's confidence set, so the bound is not rejected.
   - The annotators do not agree on Twitter at all (Fleiss κ −0.02).
   - The model's prevalence of about 9% leaves only around 9 positives in 100 items.
   - Report Twitter as **inconclusive**, not as evidence against assumption M.

**With the LLM variants (`llm`, `maj_a2a3_llm`; see `audit_vs_identification.csv`):**

- Facebook, YouTube and non-anchor news stay above chance for every scorer, and every point estimate stays
  inside the AL+M set.
- On Facebook, TF-IDF and BanglaBERT are 0.05–0.09 below source, and XLM-R is within 0.02 of it.
- On non-anchor news, the gold-best label (majority of A2, A3 and LLM) gives AUROC 0.85–0.92, which is
  0.03–0.06 **above** source.

**Findings that depend on the label variant:**

- **Non-anchor news versus source.** Three label constructions put news at or above source: Dawid–Skene,
  the LLM rater, and the majority of A2, A3 and LLM. Two of them come closest to the BanglaBait key on the
  gold check (cross-fitted κ 0.49; κ 0.60). Only the human majority label (κ 0.29), which A1 inflates,
  puts news below source. Under the majority label, news AUROC is 0.09–0.10 below source for all
  three scorers. Under the Dawid–Skene labels it is near or above source (`ds_hard`: +0.02 to +0.05).
  - The reason is A1's liberal criterion. It raises the majority label's news prevalence to 0.47, against
    0.19 under the Dawid–Skene model.
- **Prevalence and log loss.** These follow the label variant closely. The paper should not base
  calibration claims on the majority label.

## 5. Protocol deviations and limitations (to state in the paper)

1. **Practice sheets not returned.** The protocol's gate (at least 70% agreement on 20 practice items)
   cannot be verified. If the practice workbooks exist, add them to `returned/` and rerun intake, which
   scores them. If they do not exist, state the deviation in the paper.
2. **Post-hoc consistency revision of v1.** Annotators were asked to resolve rows where their own label and
   category contradicted each other.
   - Only self-contradictions were raised. The changes on gold rows show no movement toward the BanglaBait
     key.
   - The v1 results are kept privately under `returned/superseded_v1/` and the as-received folders.
   - Every conclusion in §4 is the same in v1 and v2. The only changes are small numerical shifts on news
     and Twitter, plus the Twitter count of point estimates below the bound (11 of 12 in v1, 10 of 12 in v2).
   - **Please confirm** that annotators were sent only the contradiction list, with no gold labels and no
     other annotators' labels.
3. **Post-hoc label variants.** The Dawid–Skene, a2a3 and LLM variants were added after the data came in. The
   majority label stays the primary analysis and is reported first.
4. **News comparison mismatch.** The E20 identified set for news covers all BanglaClick news. The audit
   block contains only non-anchor news.
5. **Wald intervals.** The intervals are Wald intervals on the AUROC scale, so on YouTube they reach 1.0.
   `audit_vs_identification.csv` clips them at 1.

## 6. Suggested manuscript wording (results paragraph)

> Three annotators relabelled a level-stratified probability sample of 449 BanglaClick items under the
> BanglaBait guideline. Inter-annotator agreement was low (Fleiss κ = 0.21, 95% CI 0.15–0.27; BanglaBait
> reported 0.62). On 50 hidden gold anchors, the majority label agreed with the BanglaBait label at κ = 0.29
> (0.11–0.49), and it labelled 19 of 33 gold negatives as clickbait. Following our pre-specified rule, we
> therefore treat the audit as a third reading of the construct rather than a reproduction. A gold-anchored
> Dawid–Skene model attributes most of the gap to one annotator with a liberal criterion (specificity 0.27).
> Under that model, cross-fitted gold agreement rises to κ = 0.49.
>
> Under all four label definitions, source-construct AUROC on Facebook, YouTube and non-anchor news is above
> chance for every scorer and lies within the identified sets of Section X. On Facebook, TF-IDF and
> BanglaBERT lose 0.06–0.13 AUROC relative to the source, while XLM-R shows no measurable loss. On Twitter
> the audit is inconclusive: annotators did not agree (κ ≈ 0) and clickbait prevalence was about 9%.
> Whether non-anchor news falls below the source depends on the label definition. As a disclosed
> sensitivity analysis, we added a blind LLM rater. Its labels were frozen before evaluation. It agreed
> with BanglaBait on the gold items at κ = 0.59 (0.36–0.79), and its majority with the two
> better-calibrated human annotators reached κ = 0.60. Under these labels, non-anchor news AUROC is at or
> above the source AUROC, while the Facebook and YouTube conclusions are unchanged.

## 7. Reproduce

```
export SCOPE_PRIVATE_DATA=<workspace>/private_data/scope PYTHONPATH=src
python scripts/scope_audit_packs.py intake      # returned/02_main_sheet_A{1,2,3}.xlsx -> sheet_annotator_{k}.csv
python scripts/scope_audit_qa.py                 # -> E27/annotator_qa.json
python -m scope.run E27                          # -> E27/audit_quality.json, audit_estimates_*.csv
python scripts/scope_e27_compare.py              # -> E27/audit_vs_identification.csv
```

Intake never overwrites an existing `sheet_annotator_k.csv`. To rerun it, delete that file first.
