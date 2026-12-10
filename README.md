# DecisionRL · ME2502 Reinforcement Learning

团队成员：Taihua Chen、Yanyun LIU。

DecisionRL 研究 RLCD 相对于 SFT 在决策准确性、概率校准和跨基准迁移中的作用。
仓库包含课程报告、图表源文件、数据准备工具，以及 Taihua Chen 的 SFT/RLCD 训练代码。

## 文档

- [Presentation PDF](artifacts/presentations/ME2502_Group_41_Presentation.pdf) · [Beamer 源码与讲稿](reports/presentation/README.md)
- [Final report PDF](artifacts/reports/ME2502_Final_Report_DecisionRL.pdf) · [LaTeX 源码](reports/final/main.tex)
- [Proposal PDF](artifacts/reports/ME2502_Project_Proposal_DecisionRL.pdf) · [LaTeX 源码](reports/proposal/rlcd_proposal.tex)
- [报告编译与图表重绘](reports/README.md)
- [数据下载、预处理与汇总](docs/data_preparation/README.md)
- [Taihua Chen 的 SFT/RLCD 训练代码](docs/training/README.md)

## 目录

```text
reports/          Final report、Proposal、Presentation 及配套图表
src/decisionrl/   Python 项目代码
third_party/      Taihua Chen 的 Laya 训练源码及依赖
configs/          模型、数据、训练和评估配置
data/            原始数据、处理结果和外部基准
results/          实验指标、分析和结果图
artifacts/reports/ 课程报告 PDF
artifacts/presentations/ 课堂演示 PDF
build/            LaTeX 日志与中间文件
```

## 数据工具

Python 3.9+，在项目根目录安装：

```sh
python3 -m pip install -e '.[data]'
python3 -m decisionrl.data --help
```

数据默认位于 `data/`，通过 `--data-root /path/to/data` 指定其他位置。
完整阶段命令见[数据流程说明](docs/data_preparation/README.md)。

## 编译报告

安装 TeX Live / MacTeX，确保 `pdflatex`、`bibtex`、`latexmk` 可用，然后运行：

```sh
make report       # Final report
make proposal     # Proposal
make pdf          # 两份文档
```

交付 PDF 输出到 `artifacts/reports/`，编译日志和中间文件输出到 `build/`。
