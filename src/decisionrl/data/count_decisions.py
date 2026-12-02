"""统计决策类数据集各文件夹 hard/soft 行数，生成 README 用 markdown 表。"""
from .paths import data_path

import json
import os
from collections import OrderedDict

DST = str(data_path("decisions"))


def count(path):
    scenes = items = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            scenes += 1
            items += len(r["questions"])
    return scenes, items


def scan_folder(name):
    """返回 {split_mode: (scenes, items)} 与 (总scenes, 总items)。"""
    base = os.path.join(DST, name)
    out = OrderedDict()
    tot_s = tot_i = 0
    for fn in sorted(os.listdir(base)):
        if not fn.endswith(".jsonl"):
            continue
        s, i = count(os.path.join(base, fn))
        out[fn[:-6]] = (s, i)
        tot_s += s
        tot_i += i
    return out, (tot_s, tot_i)


def fmt(entry):
    s, i = entry
    return f"{s} 场景/{i} 项"


def main():
    groups = OrderedDict([
        ("eikos_decisions", ["eikos_decisions"]),
        ("tasksource_jev", ["tasksource_jev"]),
        ("decisionpivot", sorted(d for d in os.listdir(DST) if d.startswith("decisionpivot-"))),
        ("open_jev", sorted(d for d in os.listdir(DST) if d.startswith("open_jev-"))),
        ("procedural_typed_decisions", sorted(d for d in os.listdir(DST) if d.startswith("procedural_typed_decisions-"))),
        ("typed_decisions_synth", ["typed_decisions_synth"]),
    ])

    summary = []
    for g, folders in groups.items():
        print(f"\n### {g}（{len(folders)} 个文件夹）")
        print("| 文件夹 | 文件（split_类别） | 场景数 | 决策项数 |")
        print("|---|---|---|---|")
        g_s = g_i = 0
        for name in folders:
            files, (ts, ti) = scan_folder(name)
            g_s += ts
            g_i += ti
            cells = "; ".join(f"{k}: {v[0]}/{v[1]}" for k, v in files.items()) or "（空）"
            print(f"| {name} | {cells} | {ts} | {ti} |")
        print(f"| **小计** | | **{g_s}** | **{g_i}** |")
        summary.append((g, len(folders), g_s, g_i))

    print("\n### 总览")
    print("| 数据集 | 文件夹数 | 场景数 | 决策项数 |")
    print("|---|---|---|---|")
    for g, n, s, i in summary:
        print(f"| {g} | {n} | {s} | {i} |")


if __name__ == "__main__":
    main()
