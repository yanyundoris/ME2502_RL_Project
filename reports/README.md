# 报告编译与图表

## 报告文件

| 文档 | 主文件 | PDF |
|---|---|---|
| Final report | [final/main.tex](final/main.tex) | [ME2502_Final_Report_DecisionRL.pdf](../artifacts/reports/ME2502_Final_Report_DecisionRL.pdf) |
| Proposal | [proposal/rlcd_proposal.tex](proposal/rlcd_proposal.tex) | [ME2502_Project_Proposal_DecisionRL.pdf](../artifacts/reports/ME2502_Project_Proposal_DecisionRL.pdf) |
| Presentation | [presentation/main.tex](presentation/main.tex) | [ME2502_Group_41_Presentation.pdf](../artifacts/presentations/ME2502_Group_41_Presentation.pdf) |

## 本地编译

依赖 `pdflatex`、`bibtex` 和 `latexmk`，可使用 TeX Live / MacTeX 安装。
在项目根目录运行：

```sh
make report
make proposal
make pdf
```

latexmk 自动处理多轮编译和参考文献。最终 PDF 输出到 `artifacts/reports/`，
日志及中间文件分别位于 `build/final/`、`build/proposal/`。

## Overleaf

将 `final/` 内的文件上传到 Overleaf 项目根目录，选择 `main.tex` 和 pdfLaTeX。
报告使用 `course_report_style.sty`，参考文献源文件为 `references.bib`，
配套 `main.bbl` 提供预生成的参考文献。

Proposal 对应 `proposal/`，主文件为 `rlcd_proposal.tex`。

Presentation 对应 `presentation/`，主文件为 `main.tex`；演示源码、讲稿和编译说明见
[Presentation 说明](presentation/README.md)。

## 重绘图表

在项目根目录运行：

```sh
python3 -m pip install -r reports/final/requirements-figures.txt
python3 reports/final/draw_figure1.py
python3 reports/final/create_figures.py
```

图表使用 Arimo 字体，输出 PDF、SVG 和 PNG 到 `reports/final/figures/`。
图表内容和数据文件见 [Final report 说明](final/README.md)。

## 编辑器

VS Code / Cursor 安装 LaTeX Workshop 后，打开相应主文件进行编译和预览。
正式报告 PDF 使用项目根目录的 Makefile 更新。
