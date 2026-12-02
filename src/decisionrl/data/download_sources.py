"""Recover missing raw-source download steps; never download on import."""
import argparse
import json

from .paths import data_path

# Preserve the repository-relative paths consumed by the recovered converters.
SOURCES = {
    "decisions": [
        ("caiovicentino1/eikos-decisions", "eikos-decisions", ["data/core/*.jsonl"]),
        ("startlux-models/DecisionPivot", "DecisionPivot", ["tasks/*/items.jsonl"]),
        ("tasksource/tasksource-jev-typed-decisions", "tasksource-jev-typed-decisions", ["data/*.parquet"]),
        ("ZefanCai/Open-Jev", "Open-Jev", ["data/*/*.parquet"]),
        ("tasksource/procedural-typed-decisions", "procedural-typed-decisions", ["all/*.parquet"]),
        ("n4ze3m/typed-decisions-synth", "typed-decisions-synth", ["data/*.jsonl"]),
    ],
    "benchmarks": [
        ("zeredy879/minojev-data", "zeredy879", ["general/*.jsonl", "maze/*.jsonl", "synth/*.jsonl"]),
        ("RPorcedda/Sys1Cal-v1", "RPorcedda", ["data/v0.1.0_tiny_cleanvars_*.jsonl"]),
        ("jgeuter/OpenDecisions", "jgeuter", ["opendecisions.jsonl"]),
        ("mertkayacs/jevalt-data", "mertkayacs/jevalt-data", ["data/*/*.jsonl"]),
        ("mertkayacs/jevalt-bench", "mertkayacs/jevalt-bench", ["data/*/*.jsonl"]),
    ],
}


def download(group):
    from huggingface_hub import HfApi, snapshot_download

    root = data_path("decisions_raw" if group == "decisions" else "benchmark_raw")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "download_manifest.json"
    # Existing snapshots are immutable inputs; reuse the recorded revision on reruns.
    records = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    previous = {item["repo_id"]: item for item in records}
    api = HfApi()
    for repo, subdir, patterns in SOURCES[group]:
        revision = previous[repo]["revision"] if repo in previous else api.dataset_info(repo).sha
        snapshot_download(repo_id=repo, repo_type="dataset", revision=revision,
                          allow_patterns=patterns, local_dir=root / subdir)
        previous[repo] = {"repo_id": repo, "revision": revision,
                          "directory": subdir, "allow_patterns": patterns}
        manifest_path.write_text(json.dumps(list(previous.values()), indent=2) + "\n")
        print(f"{repo} @ {revision} -> {root / subdir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=SOURCES)
    parser.add_argument("--list", action="store_true", help="Print sources without accessing the network")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(SOURCES[args.group], indent=2))
    else:
        download(args.group)


if __name__ == "__main__":
    main()
