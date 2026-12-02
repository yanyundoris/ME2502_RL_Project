"""Merge sampled task folders into a separate output, preserving all input files."""
import json
import re
import shutil
from pathlib import Path

from .paths import data_path, require_empty_output

SRC = data_path("sampled")
DST = data_path("merged")
GROUP_PREFIXES = ("decisionpivot-", "open_jev-", "procedural_typed_decisions-")
SPLIT_ORDER = ["train", "validation", "test", "heldout", "calibration", "calib", "ood"]


def renumber(record, group, seq):
    questions, gold = {}, {}
    if set(record["questions"]) != set(record["gold"]):
        raise ValueError("questions/gold keys differ")
    for qid, question in record["questions"].items():
        match = re.fullmatch(r".+?-\d{6,}-(.+)", qid)
        if not match:
            raise ValueError(f"Cannot preserve ID suffix: {qid}")
        new_id = f"{group}-{seq:06d}-{match.group(1)}"
        questions[new_id] = question
        gold[new_id] = record["gold"][qid]
        seq += 1
    return {**record, "questions": questions, "gold": gold}, seq


def file_order(name):
    split = name.rsplit("_", 1)[0]
    return (SPLIT_ORDER.index(split) if split in SPLIT_ORDER else len(SPLIT_ORDER), name)


def main():
    source, output = Path(SRC).resolve(), Path(DST).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Merge input and output must be disjoint directories")
    if not source.is_dir():
        raise FileNotFoundError(source)
    folders = sorted(p for p in source.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not folders:
        raise ValueError(f"No dataset folders in {source}")
    groups, singles = {}, []
    for folder in folders:
        prefix = next((p for p in GROUP_PREFIXES if folder.name.startswith(p)), None)
        if prefix:
            groups.setdefault(prefix[:-1], []).append(folder)
        else:
            singles.append(folder)
    if set(groups) & {p.name for p in singles}:
        raise ValueError("Input contains both task folders and an already-merged dataset")
    require_empty_output(output)
    for folder in singles:
        shutil.copytree(folder, output / folder.name)
    for group, members in groups.items():
        target = output / group
        target.mkdir()
        files = sorted({p.name for member in members for p in member.glob("*.jsonl")}, key=file_order)
        seq = scenes = 0
        for name in files:
            with (target / name).open("w", encoding="utf-8") as out:
                for member in members:
                    path = member / name
                    if not path.exists():
                        continue
                    with path.open(encoding="utf-8") as stream:
                        for line in stream:
                            record, seq = renumber(json.loads(line), group, seq)
                            out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            scenes += 1
        print(f"{group}: {scenes} scenes, {seq} globally unique question IDs")


if __name__ == "__main__":
    main()
