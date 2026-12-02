"""把 datasets_decisions_sample 下同数据集的任务文件夹合并为单文件夹。

- decisionpivot-<task>/ -> decisionpivot/
- open_jev-<task>/        -> open_jev/
- procedural_typed_decisions-<task>/ -> procedural_typed_decisions/
- 按 <split>_<hard|soft>.jsonl 合并；合并时按数据集重新全局连续编号（问题 ID 格式不变），
  因为 decisionpivot 各任务第三段均为 general 且序号各自从 0 开始，直接合并会重复。
- 单文件夹数据集（eikos_decisions/tasksource_jev/typed_decisions_synth）不动。
"""
import json
import os
import shutil

SRC = os.path.expanduser("~/project/datasets_decisions_sample")
GROUP_PREFIXES = ("decisionpivot-", "open_jev-", "procedural_typed_decisions-")
SPLIT_ORDER = ["train", "validation", "test", "heldout", "calibration", "ood"]


def renumber(line, group, seq):
    r = json.loads(line)
    new_q = {}
    new_g = {}
    for qid, qdef in r["questions"].items():
        rest = qid.split("-", 2)[2]  # 原序号后的部分（类型标签[-问题键]）保留
        new_id = f"{group}-{seq:06d}-{rest}"
        new_q[new_id] = qdef
        new_g[new_id] = r["gold"][qid]
    r["questions"] = new_q
    r["gold"] = new_g
    return json.dumps(r, ensure_ascii=False)


def main():
    folders = [d for d in sorted(os.listdir(SRC))
               if os.path.isdir(os.path.join(SRC, d)) and not d.startswith(".")]
    groups = {}
    for d in folders:
        hit = next((p for p in GROUP_PREFIXES if d.startswith(p)), None)
        if hit:
            groups.setdefault(hit.rstrip("-"), []).append(d)
        else:
            print(f"skip(单数据集): {d}")

    for group, members in groups.items():
        gdir = os.path.join(SRC, group)
        os.makedirs(gdir, exist_ok=True)
        seq = 0
        splits = ["validation"] if group == "decisionpivot" else SPLIT_ORDER
        for split in splits:
            for hs in ("hard", "soft"):
                fname = f"{split}_{hs}.jsonl"
                parts = [m for m in members if os.path.exists(os.path.join(SRC, m, fname))]
                if not parts:
                    continue
                out = os.path.join(gdir, fname)
                n = 0
                with open(out, "w") as fout:
                    for m in parts:
                        with open(os.path.join(SRC, m, fname)) as fin:
                            for line in fin:
                                fout.write(renumber(line, group, seq) + "\n")
                                seq += 1
                                n += 1
                print(f"{group}/{fname}: {n} 条 (from {len(parts)} tasks)")
        for m in members:
            shutil.rmtree(os.path.join(SRC, m))
        print(f"-> {group} 合并完成，共 {seq} 条，原 {len(members)} 个任务文件夹已删除\n")


if __name__ == "__main__":
    main()
