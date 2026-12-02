"""Join the recovered extractors' outputs without duplicating TRAIN_ONLY aggregates."""
import shutil

from .paths import data_path, require_empty_output

EXTRACTED = (
    ("s1_jev", "s1_nononehot__", "s1_arena"),
    ("s1_jev", "jev_nononehot__", "jev_bench"),
    ("minojev_sys1cal", "minojev_nononehot__", "minojev"),
    ("minojev_sys1cal", "sys1cal_nononehot__", "sys1cal"),
)


def main():
    output = data_path("soft_sources")
    jobs = []
    for source, prefix, dataset in EXTRACTED:
        files = sorted((data_path(source) / "data").glob(prefix + "*.jsonl"))
        files = [p for p in files if p.name != prefix + "TRAIN_ONLY.jsonl"]
        if not files:
            raise FileNotFoundError(f"Missing extracted files: {source}/{prefix}*")
        for path in files:
            jobs.append((path, output / dataset / path.name[len(prefix):]))
    for dataset in ("opendecisions", "jevalt_data", "jevalt_bench"):
        files = sorted((data_path("other_soft") / dataset).glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"Missing extracted files: {dataset}")
        jobs.extend((p, output / dataset / p.name) for p in files)
    require_empty_output(output)
    for source, dest in jobs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    print(f"Assembled {len(jobs)} extracted files into {output}")


if __name__ == "__main__":
    main()
