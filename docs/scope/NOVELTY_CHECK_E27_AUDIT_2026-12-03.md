# Novelty check: framings drawn from the E27 audit (2026-12-03)

**Scope.** A targeted check, not a systematic review: four web searches plus the bibliography already in the
manuscript. Bibliography entries were taken from the publishers' official BibTeX (PMLR, NeurIPS
proceedings). DBLP returned HTTP 202 (throttled) and was not used.

## Candidate 1: the audit checks the identified sets prospectively

**Claim.** All 72 audit point estimates (Facebook, YouTube and non-anchor news; 8 label variants; 3 scorers)
lie inside the AL+M identified sets.

**Timing evidence.** The sets come from E20, last committed in `69f333d` on 2026-11-28. The audit sheets
were returned on 2026-12-01. The sets were therefore computed before any audit label existed.

**Closest prior work.**

- Maia Polo et al., NeurIPS 2024, Weak Supervision Performance Evaluation via Partial Identification:
  Fréchet bounds on accuracy, precision, recall and F1 without ground-truth labels; a small labelled set
  tightens the bounds.
- Jalaldoust, Bellot & Bareinboim, NeurIPS 2024, Partial Transportability for Domain Generalization:
  worst-case bounds on error in unseen domains under causal assumptions.
- Already cited in the manuscript: Manski 2003; Fogliato et al. 2020 (rank-extreme bounds under label
  bias); Claesen et al. 2015.

**Assessment.**

- Checking bounds against labels is not new in itself. Bounds papers routinely compare them with available
  labels.
- What is specific here:
  - the outcome definition itself differs across environments, which neither NeurIPS paper addresses;
  - the check uses labels collected after the sets were computed, under the source construct, with eight
    label constructions.
- **Framing used:** a prospective check, stated as a property of this study. It is not claimed as a
  methodological novelty.

## Candidate 2: re-applying a guideline reproduces its labels only moderately

**Claim.** Gold κ against BanglaBait on 50 hidden items:

- 0.29 for the human majority, 95% CI 0.11–0.49;
- 0.52 for the LLM panel, 0.24–0.75;
- 0.53 for the best annotator, A2.

Cross-corpus agreement on the anchors is 0.13 for the published binarisation and 0.46 for the closest.
The news-versus-source comparison changes sign between the human majority and the LLM panel.

**Closest prior work.**

- Recht et al., ICML 2019: re-collecting the ImageNet test set under the original protocol lowered accuracy
  by 11–14%.
- Engstrom et al., ICML 2020: much of that drop comes from statistical bias in the replication's
  measurement step.
- The re-annotation literature, e.g. Re-TACRED and the perspectivist NLP workshops: agreement with the
  original labels is high on clear items and low on hard ones.
- Already cited in the manuscript:
  - Plank 2022 and Davani et al. 2022 (label variation as information);
  - Fortuna et al. 2020 and 2021 (the same category name encodes different phenomena across datasets).

**Assessment.**

- That annotators re-applying a guideline disagree with the original labels is known in general.
- What is specific here:
  - **Magnitude comparison.** Within-guideline re-application drift is of the same order as the
    cross-corpus definition shift that the paper is about.
  - **Effect on a conclusion.** The drift reverses a cross-platform evaluation conclusion (news against
    the source).
- **Framing used:** "label-definition shift also arises within one written guideline", presented as an
  empirical finding of this study. It is not presented as a pre-specified hypothesis, because the audit
  was designed for source-construct performance.

## Caveats to keep in the paper

- Only 50 gold items, so the κ intervals are wide.
- The practice round was not completed, so part of the human gap may reflect training.
- One corpus pair.
- The LLMs may have seen BanglaBait in pretraining.

## Not adopted

- **LLM-as-annotator as a headline.** The field is crowded (e.g. Gilardi et al., PNAS 2023, and many
  follow-ups) and the framing would weaken the paper.
- **Hidden gold items as an audit design rule.** Useful, but modest; it is mentioned only as part of the
  design.

## Sources

- https://proceedings.neurips.cc/paper_files/paper/2024/file/f4c6bec746b0aeca8c2cd15096f1ad1f-Paper-Conference.pdf
- https://proceedings.neurips.cc/paper_files/paper/2024/file/f90d2001ec7595d4b8fdfa4db966d154-Paper-Conference.pdf
- https://proceedings.mlr.press/v97/recht19a.html
- https://proceedings.mlr.press/v119/engstrom20a.html
- https://katezhou.github.io/assets/publications/2021_disagreement_deconvolution/paper.pdf (Gordon et al.,
  CHI 2021; related, not cited)
- https://arxiv.org/html/2205.05368 (pre-trained LMs as re-annotators; related, not cited)
