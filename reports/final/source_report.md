# Do We Need RLCD for Probability Calibration?

*2026-11-30 · Research Draft · Theory, Evidence, and Q1–Q3 Results*

## Introduction

Jev 的发布引出了关于 **System One 与文本决策模型** 的讨论：模型如何理解文本描述的状态，并快速输出软件可以直接使用的结构化决策？TypeSafe 将 Jev 定位为这类模型的实例，其输出同时包含决策与概率，让应用能够据此进行分类、路由、评分和流程分支。概率由此成为连接模型判断与软件行为的重要接口。 [[1]](#ref-1)

围绕这一接口，TypeSafe 提出了 **Reinforcement Learning for Calibrated Decisions（RLCD）**，将其作为训练 Jev 的关键技术之一，目标是让决策附带能够反映不确定性的概率。Jev 以闭源服务提供，完整训练实现与配方尚未公开，开源社区因而从不同方向探索 RLCD 的具体实现。 [[1]](#ref-1)

这些开源探索可以按优化对象分为两类。一类直接学习决策概率：Laya [[2]](#ref-2) 对候选 logits 加入噪声，以概率评分构造奖励，再通过策略梯度更新模型；RLCD-lite [[4]](#ref-4) 与 eve-rlcd [[5]](#ref-5) 也将 Brier 等评分与强化学习结合。另一类同时涉及推理生成：OpenJev-RLCD [[3]](#ref-3) 先校准推理后的答案分布读出，再用该分布的评分强化推理过程。本文聚焦第一类中的可微概率输出，研究概率评分与优化方式各自承担的作用。

然而，当强化学习采用 **proper scoring rule** 构造奖励，且奖励依据已有标签计算时，其训练信号仍来源于原有的监督信息。在模型直接输出概率、评分函数可微的设置下，同一评分目标也可以转化为监督损失，并通过反向传播直接优化。这引出了一个自然的研究问题：能否直接通过监督微调（SFT）实现所需的概率校准，以及引入强化学习能在此基础上带来何种额外收益？

本文以 **EuroBERT-610M 为基座**，在相同初始化和数据曝光下比较直接 CE、直接 Brier 与 RLCD 续训，依次考察概率质量、跨基准迁移、强 SFT 后的追加收益及其优化机制。

## Probability Prediction and Training Objectives

考虑固定候选空间上的静态概率预测：给定输入 \(x\)，模型输出 \(K\) 个候选结果的概率 \(p_\theta(x)\in\Delta_K\)，拟合目标为真实条件分布

\[
q^*(x)=P(Y=\cdot\mid X=x).
\]

不同候选数或问题类型对应各自的标签空间；给定输入后，真实结果分布不随模型报告的概率改变。恢复真实条件分布能够保证概率校准，但校准本身不足以保证完整分布拟合，例如始终输出总体类别比例也可能满足校准。 [[6]](#ref-6) 实际训练中的软标签 \(q(x)\) 通常来自标注者频率、教师模型或人工构造，是 \(q^*(x)\) 的代理；拟合该代理分布不直接等同于面向真实结果的校准。

令 \(S(p,y)\) 为得分越高越优的概率评分函数，并定义

\[
R(p,q)=\mathbb E_{Y\sim q}S(p,Y).
\]

严格 **proper scoring rule** 满足 \(R(q,q)>R(p,q)\) 对所有 \(p\ne q\) 成立，即目标分布是期望得分的唯一最大值点。Log、Brier 与 spherical score 均具有经典的严格 proper 形式。 [[7]](#ref-7) 因此，可将分布拟合统一表述为最大化概率预测的期望得分，再分别构造直接监督与强化学习的优化路径。以下期望均对训练输入及其目标分布 \((X,q)\) 取平均。

**直接监督训练（SFT）。** 以模型输出 \(p_\theta(X)\) 作为概率报告，将负期望得分作为损失：

\[
L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{X,q}R(p_\theta(X),q),
\qquad
\nabla_\theta L_{\mathrm{SFT}}
=-\mathbb E_{X,q}\!\left[
(D_\theta p_\theta(X))^\top
\left.\nabla_p R(p,q)\right|_{p=p_\theta(X)}
\right].
\]

在评分与模型映射可微且满足交换求导条件时，链式法则给出直接反向传播的更新。选择 log score 即得到交叉熵；选择 Brier score 则得到与 \(\lVert p_\theta(X)-q\rVert^2\) 相差预测无关项的损失。这里的 SFT 泛指基于标签评分进行直接监督微调，并不限于交叉熵。

**概率奖励强化学习（RLCD）。** 将概率报告本身视为动作 \(a\in\Delta_K\)，由策略 \(\pi_\theta(a\mid x)\) 生成，以 \(R(a,q)\) 为奖励，优化

\[
J_{\mathrm{RL}}(\theta)
=\mathbb E_{X,q}\mathbb E_{A\sim\pi_\theta(\cdot\mid X)}R(A,q).
\]

这里必须区分“报告一个概率向量”与“按该向量采样一个类别”。前者允许 proper score 评价完整分布；后者若仅以类别正确性作为奖励，优化的就不再是同一分布拟合目标。概率报告既可通过连续随机变量构造，也可由离散生成过程产生，只要奖励对最终报告的概率进行评分。

在奖励没有额外显式参数依赖、策略满足通常的可微性与交换求导条件时，score-function 恒等式给出

\[
\nabla_\theta J_{\mathrm{RL}}
=\mathbb E_{X,q,A}\!\left[
\bigl(R(A,q)-b(X,q)\bigr)
\nabla_\theta\log\pi_\theta(A\mid X)
\right],
\]

其中 \(b(X,q)\) 为不依赖所采样动作的基线。该更新以奖励相对基线的大小调整相应概率报告的生成概率，无须对评分函数关于动作的导数进行反向传播。

**RLCD 实现分布拟合的核心，是以严格 proper 的概率评分构造奖励，使如实报告目标分布成为最优行为，再通过策略梯度优化报告策略。** 对固定输入及目标 \(q\)，有

\[
\mathbb E_{A\sim\pi_\theta(\cdot\mid x)}R(A,q)
\le R(q,q),
\]

且在严格 proper 条件下，等号仅当 \(A=q\) 几乎处处成立。因此，在允许任意报告策略的理想情形中，最优策略集中于目标分布 \(q\)；受限模型或保留非零扰动的策略未必能达到这一最优值。分布拟合的激励来自评分规则，策略梯度则提供实现该激励的优化手段。

两条路径共享目标分布与评分准则：直接监督评价确定性概率报告，RLCD 评价随机报告的期望得分。它们的联系可以从共同评分目标理解，差异则来自随机报告、梯度估计及具体训练配方。下文先比较最终概率质量与迁移表现，再在 Q4 中展开这一优化关系。

## Key Q&A

本节借鉴消融研究通过简化训练方案识别收益来源的思路 [[23]](#ref-23)，以直接监督续训作为 RLCD 的比较基线。

**当前 Q1 比较族。** 三个训练分支均从冻结的 `E610-SFT-v1` 出发，共享数据采样清单、候选顺序、数据曝光、学习率调度、head dropout、优化器重置规则与检查点报告规则；评分与训练方式按下表区分。

| Variant | Second Stage | Role |
|---|---|---|
| `RL2CE` | soft CE loss，直接反向传播 | CE 的直接监督路线 |
| `RLCD` | 现有 CE 类复合评分作 reward，策略梯度更新 | CE 类评分的奖励训练路线，保留生产定义 |
| `RL2Brier` | soft Brier loss，直接反向传播 | 检验直接对齐 soft Brier 指标的效果 |
| `w/o RL` | 不续训，复用冻结 SFT | 零新增训练成本参照 |

冻结 `E610-RL-v1`（三轮）另作历史参照。本次五轮 RLCD 保留生产复合奖励，纯 CE reward 用于 Q4 的理论推导。后续讨论中的 `RL2Score` 指生产复合评分直接作损失，`RL2Path` 指同评分同噪声的直接路径梯度，`+TS` 指在独立校准集上拟合温度缩放；这些是待研究的扩展方案。

**主表与判定。** 行为“来源 × 注册指标”，列为各变体，主结果预先固定使用第 5 轮、温度 1。每格报告 seed 0 的实测值；核心比较报告 `RL2CE − RLCD` 的配对差值与 95% bootstrap 区间，另列 `RL2Brier` 相对这两臂的差值。按来源内相同测试单位配对重采样，Typed 以完整案例为单位保留其多决策相关性，jev 三源均值在各源内重采样后等权汇总。区间仅描述固定模型的测试样本不确定性，不代表训练种子波动，也不作为多格同时成立的置信保证。

已确认计划采用预先固定的非劣效界值：ECE 0.01、soft Brier 0.005、ACC/F1 1 个百分点，均为绝对差值。将差值统一为“正数表示监督路线更差”后，95% 区间上界不超过界值才支持该格非劣；下界超过界值则支持有实际意义的劣势，其余记为证据不足，不以“不显著”代替持平。Brier 与 ECE 分别解读，不把异质来源或不同指标的格子胜率作为唯一结论。

本轮以相同数据曝光为比较条件，使用单个训练种子和固定学习率配方。结果反映这一受控设置下的表现；实际 GPU 时间与显存记录保留在实验明细中。

### Q1: Is RLCD Less Prone to Overconfidence Than Direct Supervised Training?

**研究问题。** RLCD 是否比直接监督训练更能减少过度自信？神经网络可能出现置信度高于实际正确率的现象 [[9]](#ref-9)，但采用概率奖励是否比直接优化评分更有效，仍需对照检验。Laya 的 RLCD 使用截断 log score + 0.75 spherical score − 1.0 RPS（仅 `score` 类型）的复合奖励 [[24]](#ref-24)；三臂定义与共同控制条件见上表。

**评测与实验设置。** 我们在 Typed、jev-bench 的三个测试来源、JevAlt，以及 Banking77 和 DAIR Emotion 上评估模型。为判断过度自信，我们在具有软标签的五个来源上比较模型对所选类别的预测概率与该类别的软标签概率，并绘制可靠性图：曲线位于对角线下方表示过度自信，上方表示置信不足。同时报告基于硬正确性的 ECE、衡量完整分布拟合质量的 soft Brier，以及 ACC 和 macro-F1。jev-bench 的汇总结果采用三个来源的等权平均。

三个训练分支均从同一冻结 SFT 检查点出发，使用相同的数据采样顺序和优化器设置，以 seed 0 训练五轮，每轮采样 12,000 个决策，累计 60,000 次曝光和 940 次更新。三个续训分支均使用预先固定的第五轮检查点，在温度为 1 时进行完整输入评测；冻结的 SFT 与历史三轮 RL 模型作为参照。训练配方与超参数见[实验明细](q1-details.md#训练配置与采样配方)。

**概率质量。** 表 1 汇总了主要概率指标。CE 续训在 Typed 和 JevAlt 上取得最低的 soft Brier；在 jev-bench 上，CE 与 RLCD 的平均 Brier 接近，而 CE 的平均 ECE 更低。RLCD 在 Typed 上的 ECE 最低，说明不同概率指标下的相对表现并不一致。

表 1：主要概率指标，数值越低越好。三个新训练分支均取第五轮检查点；完整来源结果与能力指标见[全量结果](q1-run/results.md)。

| 模型 | Typed ECE↓ | Typed Brier↓ | jev 三源 ECE↓ | jev 三源 Brier↓ | JevAlt Brier↓ |
|---|---:|---:|---:|---:|---:|
| SFT 基线 | 0.127600 | 0.062600 | 0.237796 | 0.187008 | 0.120326 |
| 历史 RL-v1（三轮） | 0.129300 | 0.056700 | 0.193701 | 0.169482 | 0.124394 |
| RL2CE（五轮） | 0.135000 | 0.052100 | 0.181900 | 0.163760 | 0.114170 |
| RLCD（五轮） | 0.119600 | 0.055500 | 0.187410 | 0.163871 | 0.120127 |
| RL2Brier（五轮） | 0.139000 | 0.052900 | 0.189958 | 0.164988 | 0.117725 |

**过度自信。** [软标签可靠性图](q1-run/assets/reliability-soft.png)显示，Typed 与 JevAlt 上的预测整体略偏自信，但 RLCD 的偏差并不小于 CE。在 Typed 上，CE 的平均预测概率比对应软标签概率高 3.40 个百分点，RLCD 高 4.25 个百分点；在 JevAlt 上，两者分别高 2.57 和 3.45 个百分点。因此，在这两个来源上，直接 CE 续训的预测置信度更接近软目标。

jev-bench 的三个来源则整体呈现置信不足。CE 在 GoEmotions 上更接近软目标，RLCD 在 Civil Comments 和 Measuring Hate Speech 上更接近软目标。这表明，RLCD 的优势随来源变化，并不统一表现为减少过度自信。硬正确性与软目标的比较也给出不同视角：Typed 上 CE 和 RLCD 的平均置信度分别为 64.40% 和 64.77%，低于其 77.90% 和 76.70% 的硬标签准确率。因此，RLCD 在 Typed 上更低的官方 ECE，主要对应较小的置信不足差距，而不能解释为其比 CE 更有效地抑制了相对软目标的过度自信。

**分布拟合与任务能力。** 与 RLCD 相比，CE 在五个软标签来源中的三个上取得更低的 Brier。Typed 和 JevAlt 上的配对差值分别为 −0.00347 和 −0.00596，95% bootstrap 区间分别为 [−0.00488, −0.00203] 和 [−0.00808, −0.00400]。在 jev-bench 内，CE 的优势来自 GoEmotions，RLCD 则在 Civil Comments 和 Measuring Hate Speech 上更好，三源平均 Brier 分别为 0.16376 和 0.16387。能力指标同样存在来源差异：CE 的 Typed 准确率比 RLCD 高 1.2 个百分点，jev-bench 平均准确率低约 0.37 个百分点，Banking77 准确率低 2 个百分点。[配对比较](q1-details.md#配对差值与区间)给出了各项差值及区间。

直接优化 Brier loss 并未普遍优于 CE。CE 在五个软标签来源中的四个上取得更低的 Brier，仅在 Civil Comments 上略逊于 Brier 续训。Brier 续训在部分能力指标上表现较好，例如 Typed 准确率为 78.2%，DAIR Emotion 为 89.0%。因此，直接对齐 Brier 训练目标并不保证获得最佳的测试集 Brier。

**Q1 的回答。** 本次实验未显示 RLCD 具有一致的抑制过度自信优势。Typed 和 JevAlt 上，CE 相对软目标的置信度偏差更小，Brier 也更低；其余来源的优势随任务变化。

### Q2: Does RLCD Generalize Better Than Direct Supervised Training?

**研究问题。** 将 Q1 的三个续训模型直接用于 S1-Arena，检验其跨基准概率迁移表现。

**评测设置。** 三个分支沿用同初始化、同数据曝光训练所得的第五轮检查点，以温度 1 直接推理。测试集包含九个领域的 6,089 道软标签决策；按既定协议排除三条超过 8,192 token 的输入，其余题目均使用完整输入。主要指标是相对于软标签的 Brier，数值越低越好。主汇总先计算各领域均值，再对九个领域等权平均，刻画模型在不同领域上的平均表现；全体题目等权的结果则刻画这一交付集上的总体表现。本次保留同源任务及可能重叠的数据，评测定位为跨基准迁移。

**整体结果。** 九领域等权 Brier 分别为 CE **0.256955**、RLCD **0.257668**、Brier 监督 **0.259831**。RLCD 与 CE 的差值仅为 **+0.000713**，95% 配对 bootstrap 区间为 **[−0.001039, +0.002617]**，包含零。两者在领域等权汇总上的点估计接近，当前测试样本的不确定性覆盖了这一差值。

表 2：S1-Arena 各领域及汇总 Brier，数值越低越好。

| 领域 | 决策数 | CE | RLCD | Brier 监督 |
|---|---:|---:|---:|---:|
| 基础分类 | 1159 | 0.166435 | 0.182833 | 0.178127 |
| 代码相关性 | 59 | 0.351164 | 0.346450 | 0.346347 |
| 对话 | 346 | 0.383331 | 0.380846 | 0.386261 |
| 游戏 | 101 | 0.077849 | 0.069498 | 0.090293 |
| 质量评判 | 1168 | 0.354499 | 0.349890 | 0.352193 |
| 专业任务 | 306 | 0.379450 | 0.368373 | 0.374826 |
| 路由 | 259 | 0.037409 | 0.057874 | 0.037443 |
| 安全 | 279 | 0.167581 | 0.162651 | 0.181687 |
| 社会判断 | 2412 | 0.394877 | 0.400602 | 0.391304 |
| **领域等权平均** | — | **0.256955** | **0.257668** | **0.259831** |
| 全体样本平均 | 6,089 | 0.310916 | 0.315183 | 0.312025 |

**领域差异。** RLCD 在九个领域中的六个取得更低的 Brier，但在基础分类、路由和社会判断上落后于 CE，抵消了其他领域的收益。按全体题目等权汇总时，题量较大的基础分类与社会判断获得更高权重，结果进一步偏向 CE：RLCD 的 Brier 高出 **0.004267**，95% 区间为 **[0.002305, 0.006281]**。这一变化体现了领域规模与各领域收益幅度对汇总结果的共同影响。上述区间均按相同状态文本聚类，进行 2,000 次配对 bootstrap，描述固定模型的测试样本不确定性。

![S1-Arena 各领域 RLCD 相对 CE 的 Brier 差值；负值表示 RLCD 更好。](q2-run/brier-difference.png)

**续训本身的影响。** 初始 SFT 的领域等权 Brier 为 **0.227742**，优于全部三个续训分支。三个分支的续训均伴随着这一集合上的概率质量下降，呈现出训练分布适应与跨基准迁移之间的权衡。初始 SFT 因而为理解续训收益提供了一个重要参照。

**Q2 的回答。** RLCD 与 CE 的领域等权 Brier 接近，逐题汇总更有利于 CE；初始 SFT 优于全部续训分支。完整五模型结果、辅助指标、输入审计与复现命令见 [Q2 实验明细](q2-details.md)。

### Q3: Can RLCD Improve upon a Strong SFT Baseline?

**研究问题。** 前两问比较了从同一冻结 SFT 检查点继续训练的效果。这一问进一步提高一阶段训练预算，考察 RLCD 能否在充分训练的 SFT 基础上带来额外增益。

**高预算一阶段。** 从原始 EuroBERT-610m 与随机决策头重新开始 CE SFT，采用 V5 数据配额，每轮采样 120,000 个决策，共六轮、720,000 次曝光和 11,250 次更新，为原单轮基线的六倍预算。按全局状态哈希从训练池固定留出约 2% 的验证数据，同一状态的所有问题及跨来源重复状态归入同一侧；两个训练阶段均排除这些验证状态。各来源的训练配额保持不变，池大小与曝光变化记录在实验明细中。

**检查点选择。** 每轮结束在独立验证集上记录 CE、Brier 与准确率，以来源等权 CE 最低的轮次选择强 SFT 检查点，相同时取较早轮次。验证曲线用于观察增加训练预算后的收益；最后两轮的最佳 CE 改善不超过 0.001 时，记录为本次预算内的平台期诊断。

**追加训练对照。** 从选中的同一个检查点保留停止训练分支，并新建优化器分别继续 CE 或切换 RLCD。两个续训分支使用相同的 RL V3 数据配额、样本顺序和学习率调度，各训练五轮、60,000 次曝光和 940 次更新，固定报告第五轮。核心比较是 RLCD 相对继续 CE 的增益；停止训练分支用于衡量追加训练本身的效果。

**验证曲线。** 六轮 SFT 均已完成，来源等权验证 CE 在第 3 轮达到最低值 **0.68015**，相比第 1 轮的 **0.73905** 明显改善。此后训练 CE 继续下降，但第 4–6 轮的验证 CE 分别为 0.69647、0.69401 和 0.68706。因此，后续对照从预定规则选中的第 3 轮检查点出发；该检查点实际经历了 360,000 次曝光和 5,625 次更新，为原单轮 SFT 的三倍。完整六轮运行提供了选模与后期验证曲线，后续对照考察验证收益趋于平台后追加训练的作用。

**概率质量：两种续训都能改善 SFT，优势随任务变化。** 表 3 比较停止训练、继续 CE 与切换 RLCD 的测试集 Brier。Typed、jev-bench 与 JevAlt 上，两条续训路线都优于停止训练；CE 在 Typed 和 JevAlt 上最好，RLCD 在 jev-bench 上最好。

表 3：高预算 SFT 与后续训练的 soft Brier，数值越低越好。SFT 为验证选中的第 3 轮，CE/RLCD 为同一父检查点续训的第 5 轮。

| 测试集 | SFT（停止训练） | 继续 CE | 切换 RLCD |
|---|---:|---:|---:|
| Typed | 0.061000 | 0.049300 | 0.050900 |
| jev-bench 三源等权 | 0.184985 | 0.175989 | 0.169882 |
| JevAlt | 0.112135 | 0.105526 | 0.108747 |
| S1-Arena 九领域等权 | 0.259131 | 0.301562 | 0.293000 |

RLCD 相对 CE 的 jev-bench 平均 Brier 低 **0.00611**，95% 配对 bootstrap 区间为 **[−0.00805, −0.00418]**，且三个来源均更低。CE 在 Typed 和 JevAlt 上分别低 **0.00158** 和 **0.00322**，对应 RLCD − CE 的区间为 **[0.00026, 0.00283]** 和 **[0.00159, 0.00485]**。两种方法的优势随来源变化，RLCD 没有表现出普遍优势。

**迁移表现：RLCD 的退化较小，停止训练仍然最好。** S1-Arena 上，RLCD 相对 CE 的领域等权 Brier 低 **0.00856**，95% 区间为 **[−0.01041, −0.00665]**。相对停止训练的 SFT，RLCD 和 CE 的 Brier 则分别升高 **0.03387** 和 **0.04243**。这表明续训阶段的来源适应伴随着迁移损失，RLCD 在此次对照中减轻了这一损失。逐题平均 Brier 同样呈现 SFT、RLCD、CE 的排序，分别为 0.31512、0.34056 和 0.34890。

**任务能力与校准。** 三个分支的 Typed 准确率分别为 77.80%、78.45% 和 78.25%；jev-bench 平均准确率分别为 76.18%、76.45% 和 76.67%。Banking77 上 RLCD 为 86%，CE 为 85%，停止训练为 83%；DAIR Emotion 上两条续训路线均为 85%，停止训练为 84%。ECE 与 Brier 展示不同侧面：Typed 的 ECE 以停止训练最低（0.1083），而 CE 与 RLCD 分别为 0.1378 和 0.1306；jev-bench 的 ECE 则以 CE 最低（0.14630），RLCD 为 0.14997。

**Q3 的回答。** 强 SFT 后，RLCD 的追加收益仍取决于任务：jev-bench 上优于 CE，Typed 和 JevAlt 上落后；S1-Arena 上迁移退化较小，但两种续训均弱于停止训练。

**结果与复现。** 全部对照使用 seed 0、温度 1 与完整输入，配对区间来自 2,000 次固定模型的测试样本重采样。完整分数、配对区间和输入审计见 [Q3 全量结果](q3-run-16k/results.md)，训练配置、验证曲线与运行记录见 [Q3 实验明细](q3-details.md)。训练、选模、续训与推理由[同一脚本](scripts/q3_run.py)编排，结果整理使用 [CPU 分析脚本](scripts/q3_analyze.py)。

### Q4: Why Do RLCD and Direct Supervised Training Produce Similar Results?

**从结果到机制。** 两条路线都利用已有标签评分学习概率。以下以纯 CE reward 为例，区分共同目标、随机报告与梯度估计器；实验中的复合奖励另行讨论。

**1. CE loss 与 CE reward 共享同一个优化目标。** 固定输入 \(x\) 与软标签 \(q\)，令 \(p_\theta=\operatorname{softmax}(z_\theta)\)。这里“纯 CE reward”指完整概率向量的 log score，即负交叉熵：

\[
L_{\mathrm{CE}}(\theta)=-\sum_{k=1}^{K}q_k\log p_{\theta,k},
\qquad
R_{\mathrm{CE}}(\theta)=\sum_{k=1}^{K}q_k\log p_{\theta,k}=-L_{\mathrm{CE}}(\theta).
\]

因此，最大化奖励与最小化损失完全等价。直接求导可得

\[
\nabla_\theta L_{\mathrm{CE}}
=(D_\theta z_\theta)^\top(p_\theta-q),
\qquad
\nabla_\theta R_{\mathrm{CE}}
=(D_\theta z_\theta)^\top(q-p_\theta).
\]

奖励梯度上升与损失梯度下降产生同一个参数更新。若初始化、批次、优化器状态及其他随机因素也相同，直接反向传播两种写法会得到相同的训练轨迹。

**2. 加入随机报告后，策略梯度等于同一加噪 CE 目标的直接梯度。** 考虑 Laya 所用的连续报告形式：在 logits 上加入与参数独立的固定尺度高斯噪声 \(\varepsilon\)，令 \(A=\operatorname{softmax}(z_\theta+\varepsilon)\)。仅使用未截断的纯 CE reward 时，期望奖励为

\[
J_\sigma(\theta)
=\mathbb E_\varepsilon\!\left[\sum_k q_k\log A_k\right],
\qquad
\nabla_\theta J_\sigma
=(D_\theta z_\theta)^\top
\left(q-\mathbb E_\varepsilon[A]\right).
\]

在满足可微性、可积性与交换求导条件时，这个梯度既能通过噪声样本直接反向传播（pathwise），也能用 score-function 策略梯度估计。令 \(\pi_\theta\) 为随机报告的分布，\(b(x,q)\) 为不依赖动作的基线，则

\[
\mathbb E_{A\sim\pi_\theta}
\left[(R_{\mathrm{CE}}(A,q)-b(x,q))
\nabla_\theta\log\pi_\theta(A\mid x)\right]
=\nabla_\theta J_\sigma
=-\nabla_\theta\mathbb E_\varepsilon L_{\mathrm{CE}}(z_\theta+\varepsilon,q).
\]

两种估计器在期望上对应同一个梯度，有限采样误差则不同。 [[14]](#ref-14) 在 Laya 的投影高斯实现中，密度与 score 定义在有效候选的零和子空间上。

**3. 与普通 CE SFT 的区别来自噪声和实际配方。** 普通 SFT 使用 \(p_\theta=\operatorname{softmax}(z_\theta)\)，而上式使用 \(\mathbb E_\varepsilon\operatorname{softmax}(z_\theta+\varepsilon)\)；由于 softmax 非线性，两者一般不相等。固定参数、零均值小高斯噪声下，它们的差异从 \(O(\sigma^2)\) 开始；在 \(\sigma\to0\) 的极限，期望梯度恢复为无噪声 CE 的梯度。噪声尺度由此连接了加噪目标与普通 CE；有限样本估计的方差则进一步影响实际更新过程。

实验中的 RLCD 使用多种概率评分构造奖励，并为 log score 中的概率设置下限。对同一道题采样得到的奖励，先减去组内均值，再除以样本标准差，形成参数更新的权重。评分函数决定模型追求怎样的概率预测，奖励处理决定如何把评分转化为更新；这些因素与噪声、采样误差共同影响实际训练。

因此，同一加噪目标下的梯度恒等式不能直接证明生产 RLCD 与普通 CE SFT 等价；具体差异仍需同目标消融检验。

**Q4 的核心判断。** CE 满足 \(L_{\mathrm{CE}}(q,p)=H(q)+\mathrm{KL}(q\Vert p)\)，其分布空间最优解是 \(p=q\)；Brier 同样为直接拟合目标分布提供严格适当的损失。 [[7]](#ref-7) 严格适当性确立了目标分布作为最优概率报告的地位，可微性则提供了直接反向传播的优化路径。实际拟合质量进一步取决于标签质量、模型容量、数据覆盖与优化过程。由此，在本文讨论的静态预测设置中：

> **概率校准通常是一个静态概率估计问题，已有直接、可微且严格适当的优化目标。如果不存在行动依赖的部分反馈或其他优化障碍，就没有必要将它转化为强化学习问题。**

**理论核验。** [CPU 理论检查](scripts/check_course_theory.py)验证 CE 的解析梯度、同噪声目标的两类梯度恒等式，以及非零噪声对梯度的影响。

### Discussion: A Direct Route to Probability Learning

在本文的静态预测设置中，直接监督是有效的概率学习基线，现有实验未显示 RLCD 具有普遍优势。后续可从两个方向检验其额外价值：

- **简化校准配方。** 在独立校准集上为冻结 SFT、CE 或 Brier 续训模型拟合温度缩放，再比较测试集概率质量与任务能力。 [[9]](#ref-9)
- **分解目标与估计器。** 比较生产复合评分的直接优化（`RL2Score`）、同评分同噪声的路径梯度（`RL2Path`）、受控策略梯度及生产 RLCD。前两者的差异用于考察噪声，后续对照用于考察梯度估计、组内中心化与随机标准差归一化。固定批次下的梯度信噪比可辅助诊断，但不能单凭单步方差判断最终效果。设计细节见[技术分析](evidence.md#9-课程项目方案)；生成式置信度研究 [[13]](#ref-13) 与 CREDO [[15]](#ref-15) 提供相关参照。

这些扩展尚未运行。多训练种子复验也有待完成；本文的配对区间仅反映固定模型的测试样本不确定性。

### Scope

本文研究标签可得、候选空间固定、动作不影响后续状态的静态概率预测。其他任务中的学习方式还取决于反馈如何获得、输出如何生成，以及行动如何影响后续结果。相关研究提供了以下参照：

- **离散推理生成。** OpenJev-RLCD 将读出校准与推理强化分阶段处理 [[3]](#ref-3)；奖励通过可微读出显式依赖参数时，完整梯度同时包含策略梯度项与直接梯度项。
- **部分反馈。** eve-rlcd 以 bandit 反馈作为使用 RL 的理由，并承认完整标签下可直接优化 Brier [[5]](#ref-5)；CAPS 展示了从已选动作结果构造直接损失的实例 [[21]](#ref-21)。
- **负反馈与联合生成。** LoVeC 以负反馈和联合优化内容–置信度解释 RL 动机，其特定监督回归对照也报告了不足 [[20]](#ref-20)，但针对生成式接口。
- **可枚举动作的效用目标。** Jeff 附录 G 直接计算期望效用并求导 [[22]](#ref-22)；若只奖励采样类别正确，在给定输入后答案与标签条件独立时，期望奖励为 \(p_\theta(x)^\top q^*(x)\)，其最优解集中于最可能类别，并不拟合完整分布。

**研究进度。** Q1–Q3 实验与评测已完成，Q4 完成理论推导与 CPU 核验；上述扩展仍为研究设计。

## Supporting Material

- **实验与复现：** [Q1 明细](q1-details.md)与[全量结果](q1-run/results.md)；[Q2 明细](q2-details.md)；[Q3 明细](q3-details.md)与[全量结果](q3-run-16k/results.md)。配置、输入审计、配对区间和运行记录见各实验明细。
- **理论与文献：** [文献综述](literature.md)、[技术证据](evidence.md)、[初始假设与扩展设计](rl-hypotheses.md)。后两者包含早期方案，以本文当前实验设置为准。
- **核验：** [理论检查](scripts/check_course_theory.py)、[正文检查](scripts/check_manuscript.py)。
- **修订与交付：** [历史记录](revision-history.md)、[本次精简与打包说明](delivery.md)。

## References

1. <a id="ref-1"></a>[TypeSafe. Official introduction to System One models and Jev.](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
2. <a id="ref-2"></a>[Laya. Non-autoregressive System 1 decision engine.](https://huggingface.co/convaiinnovations/laya)
3. <a id="ref-3"></a>[OpenJev-RLCD (arXiv v1). Two-stage RLCD recipe, commit 5859d2b893314fb3581f06e4e36c303e372b3f48.](https://github.com/ZimmyGao/openjev-rlcd/blob/5859d2b893314fb3581f06e4e36c303e372b3f48/README.md#openjev-rlcd-arxiv-v1)
4. <a id="ref-4"></a>[RLCD-lite. Open-source RLCD reconstruction with GRPO and proper scoring rules.](https://github.com/arnabgho/rlcd-lite)
5. <a id="ref-5"></a>[eve-rlcd. Decision-only RLCD implementation and reward ablations.](https://github.com/anthony-maio/eve-rlcd)
6. <a id="ref-6"></a>[Vaicenavicius et al. (2019). Evaluating Model Calibration in Classification.](https://proceedings.mlr.press/v89/vaicenavicius19a.html)
7. <a id="ref-7"></a>[Gneiting and Raftery (2007). Strictly Proper Scoring Rules, Prediction, and Estimation.](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf)
8. <a id="ref-8"></a>[Yaldiz et al. (2026). Balancing Classification and Calibration Performance in Decision-Making LLMs via Calibration Aware Reinforcement Learning.](https://aclanthology.org/2026.findings-acl.610/)
9. <a id="ref-9"></a>[Guo et al. (2017). On Calibration of Modern Neural Networks.](https://proceedings.mlr.press/v70/guo17a.html)
10. <a id="ref-10"></a>[Kumar et al. (2018). Trainable Calibration Measures for Neural Networks from Kernel Mean Embeddings.](https://proceedings.mlr.press/v80/kumar18a/kumar18a.pdf)
11. <a id="ref-11"></a>[Damani et al. Beyond Binary Rewards: Training LMs to Reason about Their Uncertainty (RLCR), v2.](https://arxiv.org/html/2507.16806v2)
12. <a id="ref-12"></a>[ConfTuner, v1. Training Large Language Models to Express Their Confidence Verbally.](https://arxiv.org/html/2508.18847v1)
13. <a id="ref-13"></a>[CalibSFT, v1. On the Pitfalls of Verbalized Confidence Priors for Calibrating Large Reasoning Models.](https://arxiv.org/html/2609.32470v1)
14. <a id="ref-14"></a>[Mohamed et al. (2020). Monte Carlo Gradient Estimation in Machine Learning.](https://jmlr.org/papers/v21/19-346.html)
15. <a id="ref-15"></a>[CREDO, v1. Section 4.3.](https://arxiv.org/html/2609.34857v1#S4.SS3)
16. <a id="ref-16"></a>[PRDO, v2. Appendix E, X2.](https://arxiv.org/html/2609.38850v2#A5)
17. <a id="ref-17"></a>[Jin et al., v3. RL Fine-Tuning Heals OOD Forgetting in SFT.](https://arxiv.org/html/2509.12235v3)
18. <a id="ref-18"></a>[Chu et al. (2025). SFT Memorizes, RL Generalizes.](https://proceedings.mlr.press/v267/chu25c.html)
19. <a id="ref-19"></a>[Hou et al., v1. Rethinking RL Generalizes, SFT Memorizes: The Role of SFT Data.](https://arxiv.org/html/2611.14912v1)
20. <a id="ref-20"></a>[LoVeC, v2. Section 4.2 and Appendix G.](https://arxiv.org/html/2505.23912v2)
21. <a id="ref-21"></a>[CAPS, v1. Learning a calibrated decision head from logged bandit feedback.](https://arxiv.org/html/2611.15572v1)
22. <a id="ref-22"></a>[Releasing the Inner Jev, v2. Appendix G.](https://arxiv.org/html/2610.17205v2#A7)
23. <a id="ref-23"></a>[Tan et al. (2024). Are Language Models Actually Useful for Time Series Forecasting?](https://arxiv.org/abs/2406.16964)

24. <a id="ref-24"></a>[M, N.; M, A. From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities, v1, §5.1.](https://www.preprints.org/manuscript/202611.0781/v1)

25. <a id="ref-25"></a>[Müller, R.; Kornblith, S.; Hinton, G. E. (2019). When Does Label Smoothing Help? NeurIPS 32.](https://papers.nips.cc/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html)
26. <a id="ref-26"></a>[Mukhoti et al. (2020). Calibrating Deep Neural Networks using Focal Loss. NeurIPS 33.](https://proceedings.neurips.cc/paper/2020/hash/aeb7b30ef1d024a76f21a1d40e30c302-Abstract.html)
