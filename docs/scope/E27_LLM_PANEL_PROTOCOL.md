# E27 external LLM panel: protocol, fixed before labelling (2026-12-03)

This protocol is an addendum to `E27_LLM_RATER_PROTOCOL.md`. It was written and committed before any
external LLM label existed.

## Purpose and status

The researcher decided on 2026-12-03 to have three external chat LLMs label the E27 audit sample.

- **What it is.** A disclosed sensitivity analysis of the human audit.
- **What it is not.** The LLM raters are not annotators. They never replace or edit a human label.
- **Primary label.** The majority of the three human annotators stays the primary label.

## External transfer

The packs contain the item text of the 449 audit items. Some of these are restricted research-licensed
headlines (BanglaBait, BanglaClick).

- **Approval.** The researcher directed the upload to the three chat services. The researcher is responsible
  for confirming that this is compatible with the dataset terms.
- **Settings.** The packs instruct the researcher to turn off training on user data, memory and web search
  before pasting.

## Raters

| alias | interface (as named by the researcher) | item order seed |
|---|---|---|
| gpt | ChatGPT (6.2, High reasoning) | 6201 |
| gemini | Gemini (Neon, Task Mode) | 6202 |
| glm | Z.ai chat (GLM 5.4 Max) | 6203 |

The exact model string and the date are recorded from the interface at labelling time.

## Input and procedure

- **Builder.** `scripts/scope_llm_rater_packs.py build`. Packs are written to
  `private_data/scope/annotation/llm_distribution/`, with a SHA-256 manifest.
- **What each rater sees:**
  - the BanglaBait definition and the eight categories, worded as in the human annotators' guideline;
  - the 449 items as `{id, text}` only.
- **What each rater does not see:** block, platform, rubric level, gold status, BanglaBait labels, human
  labels and the Claude rater's labels.
- **Delivery.** Each rater gets one zip and one fixed prompt in a fresh chat. The zip holds the guideline
  and a CSV of the items in the rater's own random order. The rater returns the completed CSV as a zip.
- **Labels must be the rater's own judgement.** The prompt forbids labelling with keyword lists, regular
  expressions, scripted heuristics, classifiers or other models. Code may be used only to read and write
  the file. If a rater is seen labelling by script, the coordinator asks it to judge each item itself.
- **One pass, no relabelling.**
  - If a rater stops part-way, the coordinator writes only "continue". No label is ever questioned.
  - Intake (`... intake <alias> <returned zip> --model ... --date ...`) refuses missing, unknown,
    duplicated or invalid rows, and rows whose text was altered. It writes each
    rater's labels once, with a hash.
  - A re-run must use a new alias and is reported as a separate run.
- **Failure handling.** A rater that cannot complete the pack is reported as missing. It is not replaced.

## Pre-specified analyses

These analyses run only after all returned raters have passed intake.

1. **Agreement with the gold labels and with each other.**
   - For each external rater: Cohen κ with BanglaBait on the 50 gold items, with a bootstrap 95% CI.
   - For each external rater: κ with each human annotator and with the Claude rater.
   - Fleiss κ among the three external raters, overall and by block.
2. **Label variant `llm_panel`:** the majority of the three external raters.
   - The Claude rater is excluded because of its disclosed prior exposure (see `E27_LLM_RATER_PROTOCOL.md`).
   - With three raters there are no ties.
3. **Label variant `maj_a2a3_panel`:** the majority of A2, A3 and `llm_panel`.
   - A2 and A3 are the human annotators with gold κ > 0.2, as in the earlier `maj_a2a3_llm` variant.
4. **Label variants for each rater on its own** (`llm_gpt`, `llm_gemini`, `llm_glm`): reported in the
   supplement only.
5. **Estimation.** Every variant goes through the same difference estimator, scorer seeds and cluster
   bootstrap as the E27 primary analysis, and is compared with the AL+M identified sets.
6. **Reporting.**
   - The human-majority result is reported first.
   - A conclusion is called robust only if it holds under the human majority and under `llm_panel`.

## Limitations to report

- **Memorisation.** The models may have seen BanglaBait or the other source corpora during pretraining.
  Agreement with the gold labels may therefore partly reflect memorisation.
- **Reproducibility.** Chat interfaces do not expose sampling settings, and the models can change without
  notice. The labels are a single, dated run.
- **Shared heuristics.** LLM raters may share textual heuristics with the transformer scorers they help
  evaluate.
