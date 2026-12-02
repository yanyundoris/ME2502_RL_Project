# DecisionRL — English course report LaTeX project

Open `main.tex` in Overleaf (pdfLaTeX + BibTeX), or run `latexmk -pdf main.tex` with a standard TeX Live installation. The report intentionally has no ICLR submission page limit and retains the existing v5 narrative, Q1–Q3 results, and Q4 theory. No new training experiments were run. 

## Template

The official ICLR 2026 author kit is at https://github.com/ICLR/Master-Template/raw/master/iclr2026.zip . Direct download of the official style files was unavailable in the execution environment. The included `course_report_style.sty` is an explicitly nonofficial fallback inspired by the ICLR text width, margins, typography, and heading conventions. This fallback is used in the compiled PDF. To use the exact official template, place `iclr2026_conference.sty` and `iclr2026_conference.bst` alongside `main.tex`; the main file automatically selects the official style if present. The course project header is used in either case. No conference-submission compliance is claimed.

## Contents

- `main.tex`, `abstract.tex`, `body.tex`: full report.
- `references.bib`: 34 references, with version links where supplied in v5.
- `main.bbl`: precompiled bibliography (for pdfLaTeX-only builds).
- `figures/`: vector PDF/SVG figures 1–6. Figure 1 is drawn as a native editable SVG; chart PDFs and SVGs are based on the values in the supplied report. All figures retain the specified Okabe–Ito method colors; Figure 1 uses a muted deep violet for System 2 instead of pink. Probabilities in conceptual figures are illustrative. The revised result figures show point estimates only; the original test-sample paired bootstrap intervals are retained in the manuscript text.
- `source_v5.md`, `expanded_body.md`: original v5 source and the expanded intermediate body.
- `draw_figure1.py`, `create_figures.py`: figure source scripts. The latter requires matplotlib and numpy; both use Matplotlib and NumPy, with native vector PDF and editable SVG export. 

The original project-relative experimental logs, analysis code, and supporting files were not all supplied. Their references in the manuscript refer to the team's existing materials; this package does not independently validate those files. 

## Layout revision
Figures now use the actual text width (5.5 in in the fallback style). All six PDF/SVG figures remain vector. Figure 1 follows the revised bifurcated layout; the reference distribution is independent of the predicted logits and feeds both learning objectives. Tables retain the original values and use consistent spacing, grouped headers and bold minimum point estimates (not significance markers). Build using `pdflatex main`, `bibtex main`, `pdflatex main` twice, or `latexmk -pdf main`. The bundled style remains a local fallback, not the official ICLR style.

## Publication-style revision (point estimates only)

Figures 2–6 have been redesigned for the 5.5-inch report text width, with compact panel headings, direct labels, and restrained Okabe–Ito accents. Figure 1 retains the agreed bifurcated conceptual design. Figure 3 separates mean confidence gaps from ECE/Brier differences; Figure 4 shows sorted domain-level effects, absolute domain-balanced Brier, and the effect of weighting; Figure 5 compares both continuation branches against stopped SFT and lists their paired point differences. All data figures display only point estimates (no confidence intervals or seed error bars). Original paired bootstrap intervals and statistical protocol remain in the manuscript text, unchanged. Differences in figures are computed from the displayed report table values, so they can differ slightly from the original separately reported paired differences based on unrounded data.

`source_report.md` is an unchanged copy of the supplied experimental report. `create_figures.py` parses its three numerical result tables, checks narrative-only values against the source, and writes `figure_data.csv` for auditability. The three main LaTeX result tables retain all original six-decimal point estimates. Shading/bold marks only the lowest point estimate (not significance). To regenerate figures 2–6, run `python create_figures.py` from the project. All vector PDFs/SVGs are already included.

## Argument-focused figure revision

Only Figures 1, 3, and 6 and their manuscript captions are changed in this revision. Figure 1 is a motivation diagram: a typical outcome-supervised System 2 trajectory is contrasted with a static System 1 probability report and independent reference labels. No backbone-specific details are included. Figure 3 now includes the qualitative source-level comparison explicitly supported by the Q1 narrative, with separate ECE and soft Brier axes. The new `q1_source_comparison.csv` records the qualitative directions (not fabricated source-level scores). Figure 6 separates the deterministic CE identity, the matched stochastic gradient identity, and possible practical recipe differences. No new experiments, confidence-interval plots, or numerical values are introduced.

Regenerate all figures using `python draw_figure1.py` and `python create_figures.py` (Matplotlib and NumPy). Original results and all other figure content are retained.

## Figure 1 color refinement (final vector revision)

Figure 1 is regenerated from `draw_figure1.py` with the System 2 accent changed from pink to muted deep violet (`#624875`) and its secondary branches to neutral lavender-gray (`#B0A8BB`). The independently supplied reference labels, diagram layout, SFT blue, and RLCD amber are preserved. The included PDF, SVG, and PNG previews are generated from the same drawing script, not raster-to-PDF conversions. Figures 2–6, manuscript text, results, references, and source data are unchanged from the preceding report.

Upload the ZIP directly to Overleaf and select `main.tex` as the main document. Compile with pdfLaTeX. The precompiled bibliography is included; the default bibliography style is plainnat.

## Final typography and clarity revision (December 2, 2026)

The compiled report uses a local, nonofficial ICLR-inspired fallback with a left-aligned Times-compatible small-caps title at \LARGE (17.28 pt for the 10 pt article class). The active title macro in the official ICLR 2026 style leaves both title-bar calls and the centering instruction commented out; accordingly, the local 4 pt title rule has been removed. The ordinary course running-header rule remains 0.4 pt. The official source was checked at https://raw.githubusercontent.com/ICLR/Master-Template/master/iclr2026/iclr2026_conference.sty . The automatic official-template branch loads `times` as in the official example. The supplied build still uses `course_report_style.sty`, not the official conference style file. The course header and no page limit are intentional.

Visible section/subsection headings no longer carry Q1–Q4 prefixes or suffixes. Figure 2 reduces duplicated training-budget details and aligns the stopping and continuation arms across both parents; the exact budgets remain in the text/caption. Figure 3(b) groups the five reported soft-label sources by the better of CE and RLCD on both specified criteria, without inventing effect sizes. The Supporting Material section is removed. Limitations now prioritizes benchmark overlap and potential leakage, the proxy nature of synthetic and teacher-derived probabilities, and the limited coverage of complex sequential/long-horizon probability evaluation. The original source data and other four figures are unchanged. No new experimental claims or results are introduced.


## Final v7 title and limitations revision

The extra first-page title rule has been removed. Limitations retains only the three paragraphs on benchmark leakage/independence, probability supervision reliability, and complex/long-horizon probability benchmarks. The separate experimental-and-theoretical-scope paragraph has been deleted as requested. All other manuscript text, figures, experimental data and references are unchanged. The `source_v5.md` and `expanded_body.md` files are archived intermediate writing snapshots; `body.tex` is the current manuscript.

## v8 terminology and reference audit

The current manuscript uses Reinforcement Learning for Calibrated Decisions (RLCD) consistently. See `reference_audit.md` for the primary-source check of all 34 bibliography entries and their claim-level scope. The bibliography was regenerated after the corrections; `source_report.md`, all result tables, all equations and the six figures are unchanged. The archived Markdown sources remain historical records.


## v10 table-layout revision
Tables 3, 7, 8 and 9 are reformatted as structured comparison/evidence/mechanism matrices. Table 4 uses a continuous two-tier header; Tables 4–6 use bold best and underlined second-best displayed point estimates. Ranking is descriptive. All 70 primary numerical results match the supplied report(1).md; the original source, references and figures are unchanged. `main.tex` and `body.tex` are the authoritative LaTeX sources. PDF compiled with the included ICLR-compatible fallback style and retained v9 `.bbl`. Bibliography spacing was adjusted to avoid an orphaned reference page.


## v11 table layout update

Tables 1–2 use concise grouped comparison matrices. Tables 3–4 use group rules drawn within the shaded header cells to preserve continuous background. Table 1 is kept before the next subsection with a float barrier. All result values, figures, theoretical derivations, and bibliographic entries are unchanged. The PDF was compiled using the existing ICLR-compatible fallback style and the previously generated main.bbl.

## v12 citation and experimental-protocol revision

Inline citations precede sentence punctuation. The Laya model card and the technical report's Section 5.8 are cited separately, with the section locator inside the latter citation. Redundant editorial disclaimers were removed; scientific conditions and evaluation boundaries are retained. Figure 2 now aligns the two comparison families in one grid and explicitly distinguishes the effect of continuing training from the choice between CE and RLCD. The native vector PDF and SVG are generated by `create_figures.py`; Figures 1 and 3–6 are unchanged. The original `report(2).md` is byte-identical to `source_report.md`. The three primary numerical tables, all display equations, bibliography entries, and five unchanged figure PDFs were checked against v11. Local compilation uses the existing ICLR-compatible style and the existing, unchanged bibliography file.


## v13 abstract and presentation alignment

The short abstract now opens with the shift from System 2 reasoning to System 1 probabilistic decision-making. It contains no backbone-specific details. The LaTeX body, all six figures, all nine tables, equations, bibliography, and source report remain byte-identical to v12. The three primary numerical result tables (70 scores) and figure CSV values were verified against the original report(2).md. The companion presentation guide v13 contains the timed script plus one illustrated, detailed speaker-note page for each Figure 1–6 and Table 1–9, with source locators and an alignment audit. Local pdfLaTeX compilation uses the unchanged compatible style and existing main.bbl. The underlying training experiments and CPU check were not rerun.

## v14 calibration figure revision

Figure 3 now has two panels: the two numerical soft-reference confidence-gap pairs from the original Q1 narrative, and the five-source pairwise CE/RLCD direction matrix grouped by overall confidence tendency. The hard-reference aggregate gap and metric-specific differences are retained in the manuscript and Table 4 rather than plotted. `create_figures.py` regenerates the new vector chart; `q1_source_comparison.csv` adds the reported overall tendency. All original numeric tables, display equations, references, other figures, and source_report.md are unchanged. No experiments were added. The report was compiled locally with the existing ICLR-compatible style.

## v15 abstract and opening-page layout

Expanded the single-paragraph abstract to 201 words, retaining the System 2-to-System 1 opening and avoiding backbone-specific or training-configuration details. The motivation figure is moved to the top of page 2, following the first two Introduction paragraphs; a forward reference connects the opening discussion to the figure. The original figure artwork and caption, all other figures and tables, mathematical derivations, bibliography, and original source report are unchanged. Compiled with the included ICLR-compatible fallback style and the retained main.bbl; verified the 26-page PDF and first two rendered pages.
