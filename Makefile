.DEFAULT_GOAL := pdf

LATEXMK ?= latexmk
LATEXMK_FLAGS ?= -pdf -synctex=1 -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: pdf report proposal help

pdf: report proposal

report:
	@mkdir -p build/final artifacts/reports
	cd reports/final && $(LATEXMK) $(LATEXMK_FLAGS) -outdir=../../build/final main.tex
	cp build/final/main.pdf artifacts/reports/ME2502_Final_Report_DecisionRL.pdf

proposal:
	@mkdir -p build/proposal artifacts/reports
	cd reports/proposal && $(LATEXMK) $(LATEXMK_FLAGS) -outdir=../../build/proposal rlcd_proposal.tex
	cp build/proposal/rlcd_proposal.pdf artifacts/reports/ME2502_Project_Proposal_DecisionRL.pdf

help:
	@echo "make report    Build the final report with pdfLaTeX + BibTeX via latexmk"
	@echo "make proposal  Build the project proposal"
	@echo "make pdf       Build both documents (default)"
	@echo "PDFs: artifacts/reports/; intermediate files and logs: build/"
