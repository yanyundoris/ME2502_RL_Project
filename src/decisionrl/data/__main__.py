"""Run one data preparation stage; importing the package performs no work."""
import argparse
import os
import runpy
import sys

STAGES = {
    "download-classification": "download_datasets",
    "download-sources": "download_sources",
    "convert-classification": "convert_to_jsonl",
    "convert-decisions": "convert_decisions",
    "validate": "validate_jsonl",
    "sample": "sample_decisions",
    "merge": "merge_sample",
    "extract-s1-jev": "extract_s1_jev_softlabels",
    "extract-minojev-sys1cal": "extract_minojev_sys1cal_softlabels",
    "extract-opendecisions-jevalt": "extract_opendecisions_jevalt_softlabels",
    "assemble-softlabels": "assemble_softlabels",
    "convert-softlabels": "convert_softlabels_to_jsonl",
    "validate-softlabels": "validate_softlabel_delivery",
    "verify-softlabels": "verify_genuine_soft",
    "count": "count_decisions",
    "analyze-labels": "analyze_labels",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--data-root", help="Override DECISIONRL_DATA_ROOT (default: repo/data)")
    args, extra = parser.parse_known_args()
    if extra and args.stage not in ("extract-s1-jev", "download-sources", "sample"):
        parser.error("unrecognized arguments: " + " ".join(extra))
    if args.data_root:
        os.environ["DECISIONRL_DATA_ROOT"] = args.data_root
    module = "decisionrl.data." + STAGES[args.stage]
    sys.argv = [module] + extra
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
