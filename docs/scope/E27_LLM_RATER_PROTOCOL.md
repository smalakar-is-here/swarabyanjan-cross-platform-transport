# E27 LLM rater: protocol, fixed before labelling (2026-12-01)

The researcher approved this rater on 2026-12-01. It is a **disclosed LLM rater used in a sensitivity
analysis**. It is not a human annotator. It never replaces or edits a human label, and it is never counted
as one of the three human annotators.

- **Rater:** Claude (model id `claude-opus-5-5`), working inside the Claude Code session that analysed E27.
  The researcher agreed that the item text could be processed by the Claude API for this research labelling.
  The researcher is responsible for confirming that this is compatible with the dataset terms.
- **Input:** item text only, from the issued sheet, in audit-ID order. Audit IDs do not reveal the block.
  The rater does not see block, platform, level, gold status, BanglaBait labels or human labels.
- **Disclosure of what the rater knew beforehand.** Before labelling, the same session had seen:
  - aggregate agreement statistics;
  - the IDs, but not the labels, of a few gold items that appeared in a QA flag list.

  The rater did not look up any item's gold label. This prior exposure is a limitation and must be
  reported.
- **Guideline:** ANNOTATION_PROTOCOL.md §1, the BanglaBait definition and its eight categories, applied
  exactly as the human annotators received it. A text that is merely low in quality, without a curiosity
  lure, is labelled 0.
- **Procedure:**
  - one pass, in batches;
  - each item gets `label_0_1`, `category` and `confidence_1_3`;
  - no relabelling after any evaluation.

  The file is written once and hashed. If it is ever regenerated, the new file is reported as a separate
  run.
- **Pre-specified analyses:**
  1. LLM rater vs BanglaBait on the 50 gold items (Cohen κ), and LLM vs each human annotator.
  2. Label variant `llm`: the LLM rater's labels on their own.
  3. Label variant `maj_a2a3_llm`: the majority of A2, A3 and the LLM rater. A2 and A3 are the human
     annotators with gold κ > 0.2, and the LLM breaks their ties.
  4. Both variants are run through the same difference estimator and compared with the identified sets.
     They are reported next to the primary human majority label, which stays primary.
