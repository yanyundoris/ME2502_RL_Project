# 报告与本地编译

## Final report

`final/` 是从 `DecisionRL_Overleaf_Final_v16.zip` 原样解压的独立 Overleaf 项目。
当前主文件为 `final/main.tex`，正文为 `body.tex`，摘要为 `abstract.tex`，
参考文献源为 `references.bib`。原包的 README、文稿快照、参考文献审计、
图表源脚本和结果 CSV 均保留。

项目根目录执行 `make report`。本地使用 pdfLaTeX + BibTeX，由 latexmk 自动完成必要的多轮编译。
编译日志在 `build/final/main.log`，交付 PDF 在
`artifacts/reports/ME2502_Final_Report_DecisionRL.pdf`。

原包带有 `main.bbl`，作为 Overleaf/pdfLaTeX 的预生成参考文献保留在 Git 中；
本地构建会从 `references.bib` 在 `build/final/` 重新生成参考文献，不修改该快照。
默认使用原包中的 `course_report_style.sty`，它是课程报告样式，并非官方 ICLR 模板。

在 Overleaf 使用时，将 `final/` 内的文件上传到项目根目录，选择 `main.tex` 和 pdfLaTeX。

图表 PDF 已包含在工作包中，正常编译不需要运行 Python。
如需重绘图表，可先安装 `final/requirements-figures.txt` 中的依赖，然后执行：

```sh
python3 reports/final/draw_figure1.py
python3 reports/final/create_figures.py
```

脚本使用 Arimo 字体；未安装时 Matplotlib 会使用本机替代字体。
这些脚本依据原包中的结果重绘图表，不运行模型训练。

## Proposal

`proposal/rlcd_proposal.tex` 及其 `figures/` 目录构成独立的提案源码项目。
在项目根目录执行 `make proposal`，输出到
`artifacts/reports/ME2502_Project_Proposal_DecisionRL.pdf`。

## 工具

依赖 `pdflatex`、`bibtex` 和 `latexmk`，可由 TeX Live / MacTeX 提供。
本机已确认这些工具可用。`make pdf` 会依次编译 final report 和 proposal。

VS Code / Cursor 安装 LaTeX Workshop 后，打开相应主 `.tex` 文件并保存即可编译。
编辑器输出放在各报告源码目录的 `build/` 中，并被 Git 忽略；
正式交付 PDF 请通过项目根目录的 Makefile 更新。
