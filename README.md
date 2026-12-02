# ME2502_RL_Project

ME2502 Reinforcement Learning Course Project — **DecisionRL**

团队成员：Taihua Chen、Yanyun LIU。
项目研究 RLCD 相对于 SFT 在决策准确性、概率校准和跨基准迁移中的作用。

## 报告

- [Final report 源码](reports/final/main.tex)
- [Final report PDF](artifacts/reports/ME2502_Final_Report_DecisionRL.pdf)
- [Proposal 源码](reports/proposal/rlcd_proposal.tex)
- [Proposal PDF](artifacts/reports/ME2502_Project_Proposal_DecisionRL.pdf)
- [编译、Overleaf 与图表重绘说明](reports/README.md)
- [数据下载、预处理、校验与汇总代码说明](docs/data_preparation/README.md)

## 项目结构

```text
reports/
  final/         Final report 的完整 Overleaf 项目、图表及其来源
  proposal/      Proposal 源码及学院 logo
src/             数据准备工具；模型、训练和评估代码预留
configs/         实验配置（预留）
data/
  raw/           原始数据（内容不提交）
  processed/     清洗和转换后的数据（内容不提交）
  external/      外部基准数据（内容不提交）
results/         可提交的实验汇总指标、分析与结果图（预留）
artifacts/
  reports/       可直接提交/发送的报告 PDF
build/           编译日志、中间文件及旧的本地产物（不提交）
```

当前仓库包含报告、报告配套绘图脚本和数据准备代码；
`configs/`、`data/`、`results/` 已留好位置，尚未导入训练实现或实验数据。

## 本地编译

需要 `pdflatex`、`bibtex`、`latexmk`，以及标准 LaTeX 宏包。
可使用 TeX Live / MacTeX；本机已配置这些工具。

```sh
make report       # 编译 final report
make proposal     # 编译 proposal
make pdf          # 编译两份文档
```

报告支持文件（`.sty`、`.bib`、图表源文件和脚本）与代码/配置均纳入 Git。
原始 ZIP、本地缓存、LaTeX 中间文件、数据目录内容和模型权重默认忽略。
`reports/final/main.bbl` 是原 Overleaf 包附带的参考文献快照，作为明确例外保留。
