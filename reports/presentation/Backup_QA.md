# ME2502 — Backup Q&A reference (separate from speaker notes)

## Backup Notes for Q&A (not part of the timed script)

- **Central claim:** In the static, full-reference setting, both methods can pursue the same probability-learning goal. Q1 and Q2 show comparable or source-dependent outcomes, not formal statistical equivalence across all metrics. Q4 concerns matched idealized objectives and expected gradients.

- **Dataset survey and selection (slide 5):** 19 individually profiled dataset collections in the main inventory and benchmark descriptions of `RL Project.pdf` (pp. 1–10; count distinct named collections, not splits or nested tasks; exclude historical-only BTZSC/DMB listings): Eikos-Decisions, Open-Jev, procedural-typed-decisions, tasksource-jev-typed-decisions, typed-decisions-synth, AG News, DAIR Emotion, Banking77, SMS Spam, CLINC150/CLINC OOS, DecisionPivot, S1-Arena, jev-bench, minojev, Sys1Cal-v1, OpenDecisions, jevalt-data, jevalt-bench, and typed-decisions. The final report (§4.1) evaluates six benchmark groups: four probability benchmarks (Typed, jev-bench, JevAlt, S1-Arena) and two additional task-accuracy benchmarks (Banking77 and DAIR Emotion). The three evaluated jev-bench sources count as one benchmark group. Selection emphasizes the availability and completeness of probability references and label quality for the probability comparisons; no formal quality ranking or contamination-free claim is implied. The two hard-label benchmarks are additional accuracy checks.

- **Experimental scope:** Comparisons are within each shared-parent checkpoint family; Brier continuation is included in Q1–Q2 only. Main training uses one seed. Paired intervals quantify fixed-model test-sample uncertainty. S1-Arena is a cross-benchmark evaluation with potential overlap.
- **Calibration:** Soft Brier measures reference-distribution fitting. A signed mean confidence gap diagnoses aggregate bias against the selected-class reference probability; opposite errors may cancel, so it is not a complete measure of calibration. The aggregate hard-label confidence gap is a diagnostic, not a reconstruction of binned ECE.
- **Theory:** The deterministic identity applies to the pure untruncated log score. Expected-gradient equivalence compares ideal estimators of the same differentiable noisy objective, not ordinary CE and the production RLCD recipe at finite noise. The composite score, log-score truncation, sampling, and group normalization can change optimization. The practical components were not independently isolated.
- **Model merging:** The historical RL parent used GRPO-B; the merged checkpoints are compared with historical RL-v1. The 75:25 coefficient is exploratory; complementary parent errors remain a hypothesis for further study.
- **Team contributions:** Taihua Chen led training and algorithm optimization; Yanyun LIU led data collection, cleaning, quality control, and manuscript preparation; both contributed to research design.
- **Repository:** https://github.com/yanyundoris/ME2502_RL_Project


## Detailed evidence retained for Q&A (not timed)

- Experimental protocol: five continuation epochs, 60,000 exposures, 940 updates, seed 0, temperature 1; matching exposure and update counts does not imply equal compute. S1-Arena: 6,089 soft-label decisions across nine domains. These details are intentionally omitted from the main setup slide.

- Q1: soft-reference confidence gaps (CE, RLCD): Typed +3.40, +4.25 pp; JevAlt +2.57, +3.45 pp. Soft Brier CE − RLCD: Typed −0.00347 (95% CI [−0.00488, −0.00203]); JevAlt −0.00596 ([−0.00808, −0.00400]). Direct Brier is not uniformly best on test Brier. Original Tables 4 and Figure 3 are retained in figures/.
- Q2: domain-balanced Brier: Stop 0.227742; CE 0.256955; RLCD 0.257668; direct Brier 0.259831. RLCD − CE: +0.000713, 95% CI [−0.001039, +0.002617] (domain-balanced); +0.004267, [0.002305, 0.006281] (sample-weighted). Full Table 5 and Figure 4 are retained in figures/.
- Q3: lowest validation CE 0.68015 at epoch 3 (360,000 exposures), compared with epoch 1 CE 0.73905; later epochs 4–6: 0.69647, 0.69401, 0.68706. Banking77 accuracy (Stop/CE/RLCD): 83/85/86%; DAIR Emotion: 84/85/85%. Table 6 and Figure 5 are retained in figures/.

## Optional Q&A details (not part of the timed presentation)

- Q4: for deterministic, untruncated log scores, the negative CE identity is exact. With fixed parameter-independent Gaussian noise, an action-independent baseline and the requisite differentiability, integrability and interchange conditions, the ideal pathwise and score-function estimators target the same expected gradient. This does not establish equality of finite-sample updates or practical training trajectories. For fixed logits and small zero-mean Gaussian noise, the difference between the expected noisy report and the deterministic report is of order O(sigma^2); the expected gradient recovers ordinary CE as sigma tends to zero.
- Q4 derivation (removed from the main slides for readability): fix input $x$ and reference $q$; let $A=\mathrm{softmax}(z_\theta+\varepsilon)$ and $J_\sigma=\mathbb E_\varepsilon[R_{\rm CE}(A,q)]$. By the chain rule, $\nabla_\theta J_\sigma=\mathbb E_\varepsilon[\nabla_\theta R_{\rm CE}(A,q)]=(D_\theta z_\theta)^\top(q-\mathbb E[A])$. By the log-derivative trick, $\nabla_\theta J_\sigma=\mathbb E_A[(R_{\rm CE}(A,q)-b)\nabla_\theta\log\pi_\theta(A\mid x)]$ under the stated assumptions. The ordinary deterministic reward gradient is $(D_\theta z_\theta)^\top(q-p_\theta)$. For small zero-mean Gaussian noise, $\mathbb E[A]-p_\theta=O(\sigma^2)$. These are identities for ideal estimators, not for the group-normalized production recipe.
- Production RLCD: truncated log score + 0.75 spherical score - 1.0 RPS (score questions only); group reward centering and division by sample standard deviation. The group processing need not preserve the ideal estimator's unbiasedness.
- Planned extensions (not run): RL2Score (direct composite-score loss), RL2Path (matched-score and matched-noise pathwise gradient), independent temperature scaling, and further seeds.
- Model merging: separate historical GRPO-B and CE recipe, not the matched Q1–Q3 branches. Both parents are trained, then merged without new optimizer updates. The 75:25 ratio was selected by test-guided seed-0 exploration; parent update counts and learning rates differed. Table 10 supports improvement over historical RL-v1, not superiority over both parents or optimality of the chosen coefficient. Error complementarity is a hypothesis: the exact squared-error identity concerns probability averaging, not weight interpolation. Evaluate both endpoints and intermediate ratios with validation selection.
- Scope: benchmark overlap has not been quantified; constructed probability labels, including hard-label-derived targets, rules and teacher outputs, may be imperfect proxies. Procedural probabilities can be valid under a known generative mechanism; human vote distributions may measure annotator disagreement. The application scenarios on the final slide are illustrative, not exclusive or claims of measured superiority. Proxy labels do not establish true outcome calibration. The soft-label S1-Arena subset is static and does not evaluate closed-loop decision trajectories. Single-seed paired bootstrap intervals quantify evaluation-sample uncertainty conditional on the checkpoints.

## Display precision

Slides 7, 8 and 12 use four decimal places for unscaled Brier/ECE and reported Brier differences/intervals. Domain differences on the scaled axis (×10⁻³) use one decimal place. Accuracy retains two percentage decimal places. Original full-precision values remain in the report and vector assets. Table 10 full precision (ACC, Typed ECE, Typed Brier, jev-bench ECE, jev-bench Brier): RL-v1 76.95%, 0.129300, 0.056700, 0.193701, 0.169482; merge seed 0 77.45%, 0.125400, 0.056200, 0.189427, 0.165017; merge seed 1 77.40%, 0.126300, 0.054800, 0.192023, 0.166752.

## Source consistency notes

- Q1–Q4: checked against Final Report and report(3).md. Banking77 and DAIR Emotion are explicitly listed in both, including Q3 task accuracies.
- The soft-reference gap, hard ECE and soft Brier are distinct. S1-Arena is cross-benchmark transfer, not strict OOD.
- The Q3 parent is epoch 3 of six completed epochs, not the epoch-6 model. Confidence intervals reflect fixed-model test uncertainty.
- Weight interpolation is a separate historical experiment reported in the Final Report, not part of the matched Q1–Q3 comparisons. No individual-parent or optimal-coefficient claim.
- The original raw logs and checkpoints were not independently inspected.
