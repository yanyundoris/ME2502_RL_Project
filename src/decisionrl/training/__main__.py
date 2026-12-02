"""Run Taihua Chen's Laya training entry points from this project checkout."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

SCRIPTS = {"sft": "train_ce2.py", "rlcd": "train_rlonly.py", "export": "export_ce2.py"}


def snapshot_root():
    default = Path(__file__).resolve().parents[3] / "third_party/taihua_laya"
    root = Path(os.environ.get("DECISIONRL_TAIHUA_LAYA", default)).expanduser().resolve()
    if not (root / "UPSTREAM.json").is_file():
        raise SystemExit(f"Training source snapshot not found: {root}")
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["info", *SCRIPTS])
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments passed to the original script")
    args = parser.parse_args(argv)
    root = snapshot_root()
    if args.stage == "info":
        if args.arguments:
            parser.error("info does not accept training arguments")
        origin = json.loads((root / "UPSTREAM.json").read_text())
        print(json.dumps({key: origin[key] for key in ("contributor", "repository", "commit", "license")}, indent=2))
        return
    if sys.version_info < (3, 10):
        raise SystemExit("Training commands require Python 3.10 or newer.")
    script = root / "research/training/eurobert/scripts" / SCRIPTS[args.stage]
    if not script.is_file():
        raise SystemExit(f"Training script not found: {script}")
    forwarded = args.arguments
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    sys.path.insert(0, str(root))
    sys.argv = [str(script), *forwarded]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
