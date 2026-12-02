"""All generated datasets stay under the configurable, Git-ignored data root."""
import os
import json
from pathlib import Path


def data_root():
    default = Path(__file__).resolve().parents[3] / "data"
    return Path(os.environ.get("DECISIONRL_DATA_ROOT", default)).expanduser().resolve()


LOCATIONS = {
    "classification_raw": "raw/classification",
    "decisions_raw": "raw/decisions",
    "benchmark_raw": "raw/benchmarks",
    "classification": "processed/classification",
    "decisions": "processed/decisions",
    "sampled": "processed/decisions_sample",
    "merged": "processed/decisions_merged",
    "s1_jev": "processed/extractions/s1_jev",
    "minojev_sys1cal": "processed/extractions/minojev_sys1cal",
    "other_soft": "processed/extractions/other_soft",
    "soft_sources": "processed/soft_sources",
    "soft_delivery": "processed/softlabel_delivery",
}


def data_path(name):
    return data_root() / LOCATIONS[name]


def require_empty_output(path):
    """Refuse to silently replace a previous run; never delete source data."""
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(
        p.name != ".gitkeep" for p in path.iterdir()
    )):
        raise FileExistsError(f"Output is not empty: {path}. Use a fresh data root.")
    path.mkdir(parents=True, exist_ok=True)


def downloaded_revisions():
    manifest = data_path("benchmark_raw") / "download_manifest.json"
    if not manifest.exists():
        return {}
    return {item["repo_id"]: item["revision"]
            for item in json.loads(manifest.read_text(encoding="utf-8"))}
