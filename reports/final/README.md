# DecisionRL Final Report

**ME2502 Reinforcement Learning Course Project**

Taihua Chen · Yanyun LIU

*From System 2 to System 1: Rethinking What RL Adds Beyond SFT in Calibrated Decisions*

## Files

| File | Purpose |
|---|---|
| [main.tex](main.tex) | Main document, packages, title, and bibliography |
| [abstract.tex](abstract.tex) | Abstract and repository link |
| [body.tex](body.tex) | Report body, tables, and equations |
| [future_work.tex](future_work.tex) | Future work and weight interpolation results |
| [team_contributions.tex](team_contributions.tex) | Team contributions |
| [course_report_style.sty](course_report_style.sty) | Course report layout and ME2502 running header |
| [references.bib](references.bib) | Bibliography sources |
| [main.bbl](main.bbl) | Precompiled bibliography |
| `figures/` | Figures 1–6 in PDF, SVG, and PNG formats |
| [draw_figure1.py](draw_figure1.py) | Motivation diagram |
| [create_figures.py](create_figures.py) | Figures 2–6 |
| [source_report.md](source_report.md) | Results source for figure generation |
| [figure_data.csv](figure_data.csv) | Numerical figure data |
| [q1_source_comparison.csv](q1_source_comparison.csv) | Source-level calibration comparisons |
| [reference_audit.md](reference_audit.md) | Bibliography notes |
| [source_v5.md](source_v5.md), [expanded_body.md](expanded_body.md) | Writing drafts |

## Compile

From the repository root:

```sh
make report
```

The PDF is written to
`artifacts/reports/ME2502_Final_Report_DecisionRL.pdf`, with build files in `build/final/`.
The build uses pdfLaTeX and BibTeX through latexmk.

For a standalone build from this directory:

```sh
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error main.tex
```

For Overleaf, upload the contents of this directory, select `main.tex`, and use pdfLaTeX.
The document selects `course_report_style.sty` by default and supports the ICLR 2026
style when its style files are placed alongside `main.tex`.

## Figures

From the repository root:

```sh
python3 -m pip install -r reports/final/requirements-figures.txt
python3 reports/final/draw_figure1.py
python3 reports/final/create_figures.py
```

The scripts use Matplotlib, NumPy, and the Arimo font. They export PDF, SVG, and PNG
files to `figures/`. `create_figures.py` reads `source_report.md` and writes the associated
numerical values to `figure_data.csv`.

## Repository

[github.com/yanyundoris/ME2502_RL_Project](https://github.com/yanyundoris/ME2502_RL_Project)
