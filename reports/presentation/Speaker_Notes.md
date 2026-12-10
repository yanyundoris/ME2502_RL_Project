# ME2502 — Presentation script

**Group 41 · Presentation Rank 14**

Slides 1–4 use the user-provided text verbatim, with time redistributed to retain the 1:34 introduction budget. Slides 5–13 preserve the existing speaker notes.

## Slide 1

Target time: 10 s
Hi everyone. Our project is From System 2 to System 1: Rethinking What RL Adds Beyond SFT in Calibrated Decisions.

## Slide 2

Target time: 32 s
Recently, System 2 reasoning models like DeepSeek-R1 have popularized the SFT-then-RL pipeline, with RL widely credited for boosting reasoning beyond demonstrations.

By contrast, System 1 decision models like Jev make direct decisions and predict calibrated probabilities. RLCD, or Reinforcement Learning for Calibrated Decisions, learns these probabilities through rewards. **But in this setting, the full target probability distribution is already available during training.**

## Slide 3

Target time: 24 s
To see how RLCD works, let's take this example. RLCD frames probability prediction as a **one-step MDP**: the state is the input, the action is the *entire* sampled probability vector, and the episode ends after receiving a single reward.

This allows us to directly optimize the policy through a **REINFORCE-style policy gradient**, without temporal credit assignment.

## Slide 4

Target time: 28 s
Together, these features make this RLCD setting special.

As we learned in this course, in System 2 reasoning, SFT is essentially **imitation learning** from fixed demonstrations, whereas RL **goes further** through **exploration and credit assignment**.

**So how should we understand the relationship between SFT and RL in this System 1 setting?** We explore this question through both experiments and theoretical analysis.

## Slide 5

Target time: 36 s
We organize our study around four questions: whether RLCD better addresses overconfidence, which method generalizes better, how much RL can further improve after a strong SFT baseline, and finally, we also conduct theoretical analysis to reveal how SFT and RLCD are mathematically connected. 
To build a reliable testbed, we reviewed 19 datasets and selected 6 benchmarks, focusing on complete probability targets and high label quality. Using EuroBERT-610M, we compare SFT and RLCD from the exact same starting checkpoints for a fair test. 

## Slide 6

Target time: 28 s
For Q1, **when given the full target probability distribution, direct SFT can handle overconfidence just as effectively as RLCD.** On the overconfident benchmarks, SFT is actually *less* overconfident. On the underconfident ones, both methods perform quite similarly. Overall, SFT can learn confidence directly from probability targets.

## Slide 7

Target time: 30 s
For Q2, SFT and RLCD generalize at a very similar level, while the initial SFT model remains strongest. RLCD leads in six of nine domains, yet their overall domain averages are nearly identical. More importantly, simply stopping at the initial SFT checkpoint gives the best overall transfer. 

## Slide 8

Target time: 30 s
For Q3, after a stronger SFT baseline, RLCD adds no consistent gains. On in-domain tests, continued SFT leads on two of the three benchmark groups. And on transfer, keeping the stopped SFT model remains best. 

## Slide 9

Target time: 32 s
Why do both methods perform so similarly? Our theoretical analysis proves that under matched conditions, SFT and RLCD share the exact same objective and expected gradient. Here we only outline the key steps—the full proof is in our report: first, the deterministic log-score reward is simply negative CE loss; second, on the same noisy objective, both direct gradients and policy gradients yield the exact same expected direction. 

## Slide 10

Target time: 25 s
As noise approaches zero, this shared gradient directly recovers ordinary CE. In practice, extra components like truncated rewards, logit noise, and group normalization shape RLCD’s updates. So SFT and RLCD pursue the same learning goal through different optimization dynamics. 

## Slide 11

Target time: 19 s
Beyond the algorithms, our survey also uncovered serious quality issues in existing decision benchmarks. First, shared sources often cause train–test overlap. Second, many soft probability labels are simply inaccurate. That is why we carefully filtered and quality-checked our benchmarks—and why future evaluation needs independent test sets and reliable probability targets. 

## Slide 12

Target time: 22 s
For future work, we see two directions. First, model merging: we happened to find that merging SFT and RL weights beat every individual baseline—suggesting that weight merging could be a promising way to combine their strengths. Second, sequential decisions: we want to explore multi-step settings where actions affect future outcomes.

## Slide 13

Target time: 18 s
To wrap up: SFT is a natural fit for static targets, while RL excels through exploration and interaction. And we believe SFT and RL can work together even better. In the future, moving from one-step JEV to complex decision chains can truly make RL great again. Thank you. 
