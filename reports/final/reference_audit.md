# DecisionRL v8 — Citation and terminology audit

**Audit date:** 2026-12-02. **Basis:** latest v7 Overleaf project and the supplied `report(1).md` (identical to `source_report.md`).

All 34 bibliography entries were checked against their primary publisher, author-controlled repository/model/dataset card, or version-specific arXiv record. The 34 entries include two explicitly distinguished versions of the same arXiv work (r28/r29). No unverified bibliography entry was introduced. Journal and conference claims were checked against official publication metadata where stated. Some paper-level claims are verified at abstract/metadata level, while the more implementation-specific claims are checked against the relevant sections or repository documentation. This is a reference-to-claim audit, not an independent replication of the cited experiments or a full proof audit of every paper. Two DOI landing pages were inaccessible directly; their identities were cross-checked using authoritative search excerpts/alternative primary records as specified below.

## Changes

- Corrected the RLCD expansion in Section 3.3 to **Reinforcement Learning for Calibrated Decisions (RLCD)**. “Reward-based probability learning” remains a descriptive phrase only.
- Nature DeepSeek-R1 citation uses the publication's Guo et al. byline, not the team name of a different release. Sev uses the repository's supplied citation (Le Duc Minh and exact title).
- Changed verified publication entries to standard BibTeX journal/conference fields; preserved preprints, model cards, software repositories, and datasets as such. Where author lists are abbreviated, the first author and source link are retained.
- Clarified OpenJev-RLCD v1 versus PRDO v2, and the direct readout optimization in PRDO. The versions are not independent publications.
- Distinguished the Laya scoring form from the coefficients specified in our own experiment. No alteration of the experimental recipe.
- Added direct reference support to the discussion of teacher targets, annotator distributions, and shared benchmark sources. Clarified that S1-Arena itself includes closed-loop environments; our selected evaluation subset does not measure long-horizon probability trajectories.
- Preserved all experiment tables and displayed mathematical equations from v7. The archived source documents are preserved as historical snapshots; `main.tex`, `abstract.tex`, `body.tex`, and `references.bib` are the authoritative manuscript sources.

## Entry-by-entry audit

### r1: DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning

- **Bibliographic status:** Nature journal article; 2025; volume 645, pp. 633–638.
- **Primary source:** https://doi.org/10.1038/s41586-025-09422-z
- **Additional verification:** https://www.nature.com/articles/s41586-025-09422-z; https://pubmed.ncbi.nlm.nih.gov/40962978/
- **Evidence checked:** Nature official article search result and PubMed PMID 40962978; author byline and methods.
- **Supported use in report:** DeepSeek-R1 multistage SFT/RL and R1-Zero RL-first training; use Guo et al. for the published article, not the author of the earlier arXiv release.
- **Status:** source identity and cited claim checked.

### r2: Qwen3 Technical Report

- **Bibliographic status:** arXiv v1, 2025.
- **Primary source:** https://arxiv.org/abs/2505.09388v1
- **Additional verification:** https://qwenlm.github.io/blog/qwen3/
- **Evidence checked:** arXiv abstract and official Qwen blog, Post-training.
- **Supported use in report:** Four-stage training: long-CoT cold start, reasoning RL, thinking-mode fusion, general RL.
- **Status:** source identity and cited claim checked.

### r3: SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training

- **Bibliographic status:** ICML 2025, PMLR 267:10818–10838.
- **Primary source:** https://proceedings.mlr.press/v267/chu25c.html
- **Evidence checked:** PMLR official abstract and BibTeX.
- **Supported use in report:** Outcome-based RL generalization on GeneralPoints and V-IRL; SFT stabilizes output formats. Scope restricted to those settings.
- **Status:** source identity and cited claim checked.

### r4: RL Fine-Tuning Heals OOD Forgetting in SFT

- **Bibliographic status:** arXiv v3, originally 2025, revised May 8, 2026.
- **Primary source:** https://arxiv.org/abs/2509.12235v3
- **Evidence checked:** Version-specific arXiv metadata and abstract.
- **Supported use in report:** Early SFT OOD peak and partial recovery by later RL. Does not establish the cause of our transfer results.
- **Status:** source identity and cited claim checked.

### r5: Rethinking "RL Generalizes, SFT Memorizes": The Role of SFT Data

- **Bibliographic status:** arXiv v2, 2026.
- **Primary source:** https://arxiv.org/abs/2611.14912v2
- **Evidence checked:** Version-specific arXiv abstract and author list.
- **Supported use in report:** SFT data source, scale and rollout-budget controls. Cite as versioned arXiv; no additional proceedings-status claim.
- **Status:** source identity and cited claim checked.

### r6: Introducing System One Models & Jev

- **Bibliographic status:** TypeSafe official announcement, September 15, 2026.
- **Primary source:** https://typesafe.ai/blog/introducing-system-one-models-and-jev
- **Evidence checked:** Official blog, byline and explicit definition.
- **Supported use in report:** Jev structured probability interface; exact RLCD expansion is Reinforcement Learning for Calibrated Decisions. Not a peer-reviewed report or source of undisclosed training details.
- **Status:** source identity and cited claim checked.

### r7: Laya

- **Bibliographic status:** Hugging Face model card.
- **Primary source:** https://huggingface.co/convaiinnovations/laya
- **Evidence checked:** Official Laya model card, model description and citation block.
- **Supported use in report:** Open non-autoregressive decision-model description. Dynamic model card, not a paper.
- **Status:** source identity and cited claim checked.

### r8: From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities

- **Bibliographic status:** Preprints.org v1, posted November 9, 2026; not peer reviewed.
- **Primary source:** https://www.preprints.org/manuscript/202611.0781/v1
- **Evidence checked:** Author byline and Sections 5.2, 5.3, 5.8; typed-decisions fine-tuning description.
- **Supported use in report:** Scoring components, projected Gaussian logit noise, group normalization, REINFORCE, single-step supervised comparison. Our experimental coefficients are attributed to source_report.md rather than universally to all Laya configurations.
- **Status:** source identity and cited claim checked.

### r9: Evaluating Model Calibration in Classification

- **Bibliographic status:** AISTATS 2019, PMLR 89:3459–3467.
- **Primary source:** https://proceedings.mlr.press/v89/vaicenavicius19a.html
- **Evidence checked:** PMLR official abstract and BibTeX.
- **Supported use in report:** Calibration definitions and evaluation subtleties; calibration is not equivalent to full conditional distribution recovery.
- **Status:** source identity and cited claim checked.

### r10: Strictly Proper Scoring Rules, Prediction, and Estimation

- **Bibliographic status:** JASA 2007, 102(477):359–378.
- **Primary source:** https://doi.org/10.1198/016214506000001437
- **Additional verification:** https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
- **Evidence checked:** Publisher metadata search result; matching author-hosted published article search excerpt.
- **Supported use in report:** Proper scoring rules, uniqueness of optimum, log/quadratic/spherical scores. DOI landing page was not directly accessible, but matching primary metadata and author-hosted article text were retrieved.
- **Status:** source identity and cited claim checked.

### r11: On Calibration of Modern Neural Networks

- **Bibliographic status:** ICML 2017, PMLR 70:1321–1330.
- **Primary source:** https://proceedings.mlr.press/v70/guo17a.html
- **Evidence checked:** PMLR official abstract and BibTeX.
- **Supported use in report:** Neural network miscalibration and empirical effectiveness of temperature scaling. We did not add temperature-scaling experiments.
- **Status:** source identity and cited claim checked.

### r12: Trainable Calibration Measures for Neural Networks from Kernel Mean Embeddings

- **Bibliographic status:** ICML 2018, PMLR 80:2805–2814.
- **Primary source:** https://proceedings.mlr.press/v80/kumar18a.html
- **Evidence checked:** PMLR official abstract and BibTeX.
- **Supported use in report:** MMCE can be optimized alongside likelihood loss.
- **Status:** source identity and cited claim checked.

### r13: When Does Label Smoothing Help?

- **Bibliographic status:** NeurIPS 2019, volume 32.
- **Primary source:** https://papers.nips.cc/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html
- **Evidence checked:** Official proceedings abstract and author list.
- **Supported use in report:** Label smoothing can influence confidence and calibration, not ground-truth probability provenance.
- **Status:** source identity and cited claim checked.

### r14: Calibrating Deep Neural Networks using Focal Loss

- **Bibliographic status:** NeurIPS 2020, volume 33.
- **Primary source:** https://proceedings.neurips.cc/paper/2020/hash/aeb7b30ef1d024a76f21a1d40e30c302-Abstract.html
- **Evidence checked:** Official proceedings abstract and author list.
- **Supported use in report:** Focal-loss-based supervised calibration in the studied architectures and datasets.
- **Status:** source identity and cited claim checked.

### r15: Balancing Classification and Calibration Performance in Decision-Making LLMs via Calibration Aware Reinforcement Learning

- **Bibliographic status:** Findings of ACL 2026, pp. 12537–12553.
- **Primary source:** https://aclanthology.org/2026.findings-acl.610/
- **Evidence checked:** ACL Anthology metadata, DOI, abstract and official citation.
- **Supported use in report:** RLVR accuracy–calibration trade-off and calibration-aware adjustment of decision-token probabilities.
- **Status:** source identity and cited claim checked.

### r16: Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty

- **Bibliographic status:** ICLR 2026.
- **Primary source:** https://proceedings.iclr.cc/paper_files/paper/2026/hash/615675cc6e94ddb1a783904fb178b5f6-Abstract-Conference.html
- **Additional verification:** https://arxiv.org/abs/2507.16806v2
- **Evidence checked:** Official conference proceedings abstract and arXiv v2 author list.
- **Supported use in report:** RLCR augments correctness reward with proper Brier-based confidence scoring in generated reasoning.
- **Status:** source identity and cited claim checked.

### r17: LoVeC: Reinforcement Learning for Better Verbalized Confidence in Long-Form Generation

- **Bibliographic status:** ACL 2026 main, pp. 33336–33363.
- **Primary source:** https://aclanthology.org/2026.acl-long.1539/
- **Additional verification:** https://arxiv.org/abs/2505.23912v2
- **Evidence checked:** ACL Anthology metadata, DOI and abstract; arXiv v2.
- **Supported use in report:** LoVeC trains statement-level verbalized confidence in long-form generation. Published title uses “Generation”; arXiv v2 uses “Generations”.
- **Status:** source identity and cited claim checked.

### r18: On the Pitfalls of Verbalized Confidence Priors for Calibrating Large Reasoning Models

- **Bibliographic status:** arXiv v1, 2026.
- **Primary source:** https://arxiv.org/abs/2609.32470v1
- **Evidence checked:** Version-specific arXiv abstract and author list.
- **Supported use in report:** CalibSFT improves pre-RL confidence-prior coverage; not a static decision-head experiment.
- **Status:** source identity and cited claim checked.

### r19: Beyond Verbalized Confidence: Calibrating Reasoners with Differentiable Readouts

- **Bibliographic status:** arXiv v1, 2026.
- **Primary source:** https://arxiv.org/abs/2609.34857v1
- **Evidence checked:** Version-specific arXiv abstract and author list.
- **Supported use in report:** CREDO uses deterministic differentiable readout alongside correctness RL, rather than sampling confidence text.
- **Status:** source identity and cited claim checked.

### r20: ConfTuner: Training Large Language Models to Express Their Confidence Verbally

- **Bibliographic status:** NeurIPS 2025, main conference, volume 38.
- **Primary source:** https://proceedings.neurips.cc/paper_files/paper/2025/hash/4d4f7cf206bb00f9a38a5b6ae92cf79a-Abstract-Conference.html
- **Additional verification:** https://arxiv.org/abs/2508.18847v2
- **Evidence checked:** Official proceedings abstract, DOI listing and arXiv v2.
- **Supported use in report:** ConfTuner uses a tokenized Brier fine-tuning loss for verbalized confidence; not equivalent to a decision-distribution head.
- **Status:** source identity and cited claim checked.

### r21: eve-rlcd

- **Bibliographic status:** Open-source software repository.
- **Primary source:** https://github.com/anthony-maio/eve-rlcd
- **Evidence checked:** README feedback definition and author-reported results.
- **Supported use in report:** eve-rlcd uses bandit feedback: only selected action correctness is observable. Not evidence that RL is needed with full labels.
- **Status:** source identity and cited claim checked.

### r22: Learning a Calibrated Decision Head from Logged Bandit Feedback

- **Bibliographic status:** arXiv v1, 2026.
- **Primary source:** https://arxiv.org/abs/2611.15572v1
- **Evidence checked:** Version-specific arXiv abstract.
- **Supported use in report:** CAPS trains from logged bandit feedback with a direct proper loss on chosen-action probabilities.
- **Status:** source identity and cited claim checked.

### r23: Kev

- **Bibliographic status:** Open-source software repository.
- **Primary source:** https://github.com/jaredpalmer/kev
- **Evidence checked:** README Training and Calibration sections.
- **Supported use in report:** Kev trains using supervised CE and fits temperature on held-out labels.
- **Status:** source identity and cited claim checked.

### r24: Releasing the Inner Jev: A Simple Recipe for Open Decision Models

- **Bibliographic status:** arXiv v2, 2026.
- **Primary source:** https://arxiv.org/abs/2610.17205v2
- **Additional verification:** https://arxiv.org/html/2610.17205v2#A7
- **Evidence checked:** Version-specific abstract and Appendix G, Expected utility.
- **Supported use in report:** Jeff uses candidate-letter logits and supervised LoRA; computes expected utility directly for known labels.
- **Status:** source identity and cited claim checked.

### r25: Dissecting RLCD: What Reinforcement Learning Does (and Doesn't) Do for Calibrated Typed Decisions

- **Bibliographic status:** Repository technical report, 2026; not treated as peer-reviewed.
- **Primary source:** https://github.com/LakoreAI/sev
- **Evidence checked:** Sev README, Citation and ablation summary.
- **Supported use in report:** Use the repository-provided author and exact report title. CE-only competitive on the reported RLCD reproduction.
- **Status:** source identity and cited claim checked.

### r26: UniJev: Separating Accuracy from Calibration in Trimodal System One Decision Models

- **Bibliographic status:** arXiv v1, 2026.
- **Primary source:** https://arxiv.org/abs/2610.25784v1
- **Evidence checked:** Version-specific arXiv abstract.
- **Supported use in report:** UniJev/Cora supervised confidence alignment; image and video ECE improvements without RL stage in authors’ settings.
- **Status:** source identity and cited claim checked.

### r27: RLCD-lite: Simplified RL for Calibrated Decisions

- **Bibliographic status:** Open-source software repository.
- **Primary source:** https://github.com/arnabgho/rlcd-lite
- **Evidence checked:** README repository description and GRPO example.
- **Supported use in report:** RLCD-lite uses constrained generation and proper-score GRPO experiments; not represented as peer-reviewed paper.
- **Status:** source identity and cited claim checked.

### r28: OpenJev-RLCD: A Working RLCD Implementation

- **Bibliographic status:** arXiv v1, 2026.
- **Primary source:** https://arxiv.org/abs/2609.38850v1
- **Additional verification:** https://github.com/ZimmyGao/openjev-rlcd/blob/5859d2b893314fb3581f06e4e36c303e372b3f48/README.md#openjev-rlcd-arxiv-v1
- **Evidence checked:** Version-specific arXiv abstract and pinned implementation README.
- **Supported use in report:** Original OpenJev-RLCD calibrate-then-reinforce recipe. Second stage reinforces rationales. Same work as r29, earlier version.
- **Status:** source identity and cited claim checked.

### r29: Beyond Outcome Rewards: Post-Rationale Distribution Optimization for Selective Prediction in Reasoning Models

- **Bibliographic status:** arXiv v2, 2026.
- **Primary source:** https://arxiv.org/abs/2609.38850v2
- **Additional verification:** https://github.com/ZimmyGao/openjev-rlcd/blob/5859d2b893314fb3581f06e4e36c303e372b3f48/README.md
- **Evidence checked:** Version-specific arXiv metadata, abstract and pinned implementation README.
- **Supported use in report:** PRDO revised title and author list; direct differentiable post-rationale scoring with no score-function reward on rationales in PRDO objective. Not a second independent work.
- **Status:** source identity and cited claim checked.

### r30: Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning

- **Bibliographic status:** Machine Learning 1992, 8:229–256.
- **Primary source:** https://doi.org/10.1007/BF00992696
- **Additional verification:** https://link.springer.com/article/10.1007/BF00992696
- **Evidence checked:** Springer official article metadata and abstract.
- **Supported use in report:** REINFORCE score-function gradient foundation.
- **Status:** source identity and cited claim checked.

### r31: Monte Carlo Gradient Estimation in Machine Learning

- **Bibliographic status:** JMLR 2020, 21(132):1–62.
- **Primary source:** https://jmlr.org/papers/v21/19-346.html
- **Evidence checked:** JMLR official abstract and metadata.
- **Supported use in report:** Pathwise and score-function estimators and conditions for gradient estimation. Our Q4 derivation remains from source_report.md.
- **Status:** source identity and cited claim checked.

### r32: typed-decisions

- **Bibliographic status:** Hugging Face dataset card, pinned revision.
- **Primary source:** https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/561333a8576d22875380b14d25a13065b046538c/README.md
- **Evidence checked:** Dataset README, Reading a score.
- **Supported use in report:** Gold is the average of three samples from a roughly 4B-class teacher. No claim of independent true probabilities or official Jev training data.
- **Status:** source identity and cited claim checked.

### r33: jev-bench

- **Bibliographic status:** Hugging Face dataset card.
- **Primary source:** https://huggingface.co/datasets/Praveenrajus/jev-bench
- **Evidence checked:** Dataset README, The data and human distribution tables.
- **Supported use in report:** The three evaluated configs carry annotator distributions. Distinct from the similarly named JevBench used by Benchmark Heaven.
- **Status:** source identity and cited claim checked.

### r34: System1-Arena: Which Decisions Can Be Left to System 1?

- **Bibliographic status:** arXiv v1, 2026 and associated dataset card.
- **Primary source:** https://arxiv.org/abs/2610.21244v1
- **Additional verification:** https://huggingface.co/datasets/C-Tianyu/S1-Arena
- **Evidence checked:** Version-specific abstract and dataset landing page.
- **Supported use in report:** System1-Arena covers diverse decision tasks and includes closed-loop environments. Our experiment uses only the specified soft-label subset; it does not establish strict OOD or long-horizon calibration.
- **Status:** source identity and cited claim checked.

## v17 additions (two entries)

- **r35** Wortsman et al. (2022), *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*, ICML, PMLR 162:23965–23998. Official record: https://proceedings.mlr.press/v162/wortsman22a.html . Scope: compatible fine-tuned model weight averaging and inference cost.
- **r36** Ramé et al. (2023), *Rewarded soups: towards Pareto-optimal alignment by interpolating weights fine-tuned on diverse rewards*, NeurIPS 36, 71095–71134. Official record: https://proceedings.neurips.cc/paper_files/paper/2023/hash/e12a3b98b67e8395f639fde4c2b03168-Abstract-Conference.html . Page range: https://www.proceedings.com/075280-3114.html . Scope: motivation for investigating interpolation of branches with diverse reward objectives. No claim that our interpolation is Pareto-optimal.

The original 34 entries were not changed or re-audited in this revision.
