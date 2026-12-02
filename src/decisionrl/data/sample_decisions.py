"""把 datasets_decisions 下每个数据集抽样到 100,000 条（不足则原样复制）。

抽样方式：按数据集文件夹为单位，若总记录数 > 100,000，则按各文件的记录数
比例分层抽样（seed=42，不放回），保证 hard/soft 与 split 比例不变；
抽样结果写入 datasets_decisions_sample/<同名文件夹>/。
"""
from .paths import data_path, require_empty_output

import os
import argparse
import random
import hashlib
import shutil

SRC = str(data_path("decisions"))
DST = str(data_path("sampled"))
LIMIT = 100_000
SEED = 42


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def sample_file(src, dst, k, seed):
    """不放回抽样 k 行（reservoir 风格：先读全部行号再 random.sample）。"""
    total = count_lines(src)
    rng = random.Random(seed)
    keep = set(rng.sample(range(total), k))
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i in keep:
                fout.write(line)


def main():
    global LIMIT, SEED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    LIMIT, SEED = args.limit, args.seed
    if not os.path.isdir(SRC):
        raise FileNotFoundError(SRC)
    require_empty_output(DST)
    report = []
    for folder in sorted(os.listdir(SRC)):
        fdir = os.path.join(SRC, folder)
        if not os.path.isdir(fdir) or folder.startswith("."):
            continue
        files = sorted(f for f in os.listdir(fdir) if f.endswith(".jsonl"))
        counts = {f: count_lines(os.path.join(fdir, f)) for f in files}
        total = sum(counts.values())
        out_dir = os.path.join(DST, folder)
        os.makedirs(out_dir, exist_ok=True)

        if total <= LIMIT:
            for f in files:
                shutil.copy2(os.path.join(fdir, f), os.path.join(out_dir, f))
            report.append((folder, total, total, 0))
            continue

        # 按比例分配 100k（最大余数法保证恰好 100k）
        quotas = {f: LIMIT * c / total for f, c in counts.items()}
        alloc = {f: int(q) for f, q in quotas.items()}
        rem = LIMIT - sum(alloc.values())
        by_frac = sorted(files, key=lambda f: quotas[f] - alloc[f], reverse=True)
        for f in by_frac[:rem]:
            alloc[f] += 1

        for f in files:
            if alloc[f] > 0:
                sample_file(os.path.join(fdir, f), os.path.join(out_dir, f),
                            alloc[f], int.from_bytes(hashlib.sha256(f"{folder}/{f}/{SEED}".encode()).digest()[:8], "big"))
        report.append((folder, total, LIMIT, total - LIMIT))

    print(f"{'folder':<55} {'原记录数':>10} {'抽样后':>10} {'丢弃':>8}")
    t_in = t_out = 0
    for folder, n_in, n_out, dropped in report:
        t_in += n_in; t_out += n_out
        print(f"{folder:<55} {n_in:>10} {n_out:>10} {dropped:>8}")
    print(f"{'TOTAL':<55} {t_in:>10} {t_out:>10} {t_in-t_out:>8}")


if __name__ == "__main__":
    main()
