# v17 evidence and preservation note

## Historical interpolation evidence

Source: user-provided `grpo-ce-introduction.zip` (historical experiments 2026-11-27; archive report 2026-12-02). The package is an introduction of selected positive cases, not the complete experiment archive. The original archive and model weights are not included in the Overleaf ZIP; retain the supplied archive separately.

| Claim | Exact internal source |
|---|---|
| Formula, lambda, checkpoint identities, shared SFT initialization, parameter interpolation rather than prediction interpolation | `evidence/seed0-composition.json`, `evidence/seed1-composition.json`, `evidence/weight_interpolate.py` |
| Parent training budgets and distinct learning rates | `evidence/seed{0,1}-GRPO-B-training-config.json`, `evidence/seed{0,1}-direct-CE-training-config.json` |
| Selected seed-0 case and fixed coefficient seed-1 confirmation | `topics/results.md`, `evidence/seed0-composition.json`, `evidence/seed1-composition.json` |
| Typed ACC, ECE, Brier | `evidence/seed0-evaluation-typed.json`, `evidence/seed1-evaluation-typed.json` |
| jev three-source mean ECE, Brier | `evidence/seed0-evaluation-jev.json`, `evidence/seed1-evaluation-jev.json` (`equal_weight`) |
| Frozen RL-v1 reference, historical metrics, five-percentage-point capability budget | `report.md`, `evidence/baselines.json`, `evidence/successful-cases.json`, `topics/results.md` |
| Historical capability evaluations | `evidence/seed0-evaluation-btzsc-results.json`, `evidence/seed1-evaluation-btzsc-results.json` |

The 15 Table 10 values were checked against raw score records and baseline values recovered from recorded deltas. The relative reductions are computed from the displayed baseline and fused Brier values (2.63% jev seed 0, 3.35% Typed seed 1). Typed values retain the source's precision, formatted to six decimals for consistency with earlier tables. The parents' standalone endpoint scores and a complete coefficient sweep are not present in the package. GRPO-B and CE differ in update counts and learning rates; the frozen historical RL-v1 is not the GRPO-B endpoint. The seed-0 choice is test-guided, and the seed-1 confirmation uses the same evaluation benchmarks. These observations do not establish the best coefficient or dominance over either endpoint. The reported weight interpolation is not a probability ensemble; the Brier identities in Section 9 are a separate mathematical motivation, not a verified explanation of the historical gains. No new experiments were performed.

## Contributions

`rlcd_proposal.tex`, section `Required Resources and Division of Responsibilities`: both members jointly participate in project discussions, research planning, and RLCD methodological design; Yanyun LIU focuses on data collection, cleaning pipeline, and quality control; Taihua Chen focuses on two-stage training implementation and model/algorithm optimization. The text follows the planned allocation, which the authors should confirm against actual contributions before submission.

## New literature

- r35: Wortsman et al., ICML 2022, PMLR 162:23965–23998. https://proceedings.mlr.press/v162/wortsman22a.html . Supports the potential of weight averaging among compatible fine-tuned models and single-model inference; does not guarantee improvement for our particular parents.
- r36: Ramé et al., NeurIPS 2023, volume 36, pp. 71095–71134. https://proceedings.neurips.cc/paper_files/paper/2023/hash/e12a3b98b67e8395f639fde4c2b03168-Abstract-Conference.html . Supports studying linear interpolation among differently reward-optimized models from shared initialization; does not prove Pareto optimality for our CE/GRPO merge. Metadata and page range checked against the official conference/proceedings records.

## Build and regression check

`abstract.tex`, `body.tex`, `source_report.md`, all figure files, and the original 34 bibliography entries are unchanged from v16. The new inputs are `future_work.tex` and `team_contributions.tex`; the new bibliography entries are appended, not substituted. PDF compiled with the same local ICLR-compatible fallback. No overfull or unresolved reference/citation warnings in the final pdflatex run. Pages 1–23 match the previous extracted text; reviewed pages 24–26 visually. The original conclusion text is retained on pages 23–24, with Section 9 following it.
