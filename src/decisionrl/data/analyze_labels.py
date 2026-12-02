"""分析 5 个候选数据集的字段结构与标签类型（硬标签 one-hot vs 软标签概率分布）。"""
import io
import json
import gzip
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files


def onehot_stats(arrs):
    """返回 (rows, onehot行数, 非onehot行数, 平均max_prob, 平均熵, 和不为1的行数)"""
    n = oh = bad = 0
    maxp_sum = ent_sum = 0.0
    for a in arrs:
        a = np.asarray(a, dtype=float)
        n += 1
        if not np.isclose(a.sum(), 1.0, atol=1e-6):
            bad += 1
            continue
        p = a[a > 0]
        ent_sum += float(-(p * np.log(p)).sum())
        mp = a.max()
        maxp_sum += float(mp)
        if np.isclose(mp, 1.0):
            oh += 1
    return n, oh, n - oh - bad, maxp_sum / max(n, 1), ent_sum / max(n, 1), bad


def eikos():
    print("=" * 70)
    print("1. caiovicentino1/eikos-decisions")
    for split in ("train", "validation", "heldout"):
        p = hf_hub_download("caiovicentino1/eikos-decisions", f"data/core/{split}.jsonl", repo_type="dataset")
        types, topics, fams = Counter(), set(), set()
        tgt_oh = tgt_soft = tt_same = n = opt_mismatch = 0
        maxps, ents = [], []
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                n += 1
                types[r["question_type"]] += 1
                topics.add(r["topic"]); fams.add(r["family"])
                t = np.array(r["target_probs"], dtype=float)
                h = np.array(r["teacher_probs"], dtype=float)
                if len(r["options"]) != len(t):
                    opt_mismatch += 1
                if np.allclose(t, h):
                    tt_same += 1
                if np.isclose(t.sum(), 1, atol=1e-6):
                    maxps.append(t.max()); ents.append(float(-(t[t > 0] * np.log(t[t > 0])).sum()))
                    if np.isclose(t.max(), 1.0):
                        tgt_oh += 1
                    else:
                        tgt_soft += 1
        print(f"  core/{split}: rows={n}, types={dict(types)}, topic数={len(topics)}, family数={len(fams)}")
        print(f"    target_probs: one-hot={tgt_oh}, 软分布={tgt_soft}, 均值max={np.mean(maxps):.3f}, 均值熵={np.mean(ents):.3f}")
        print(f"    target==teacher: {tt_same}/{n}, 选项数≠概率长度: {opt_mismatch}")


def decisionpivot():
    print("=" * 70)
    print("2. startlux-models/DecisionPivot")
    files = [f for f in list_repo_files("startlux-models/DecisionPivot", repo_type="dataset")
             if f.startswith("tasks/") and f.endswith("items.jsonl")]
    total = soft_nn = gold_bad = 0
    types = Counter()
    per_task = []
    for f in sorted(files):
        p = hf_hub_download("startlux-models/DecisionPivot", f, repo_type="dataset")
        n = 0
        with open(p) as f2:
            for line in f2:
                r = json.loads(line)
                n += 1; total += 1
                if r.get("soft") is not None:
                    soft_nn += 1
                q = r["questions"]["q"]
                types[q["type"]] += 1
                if str(r.get("gold")) not in q["criteria"]:
                    gold_bad += 1
        per_task.append((f.split("/")[1], n))
    print(f"  tasks={len(files)}, total_rows={total}, types={dict(types)}")
    print(f"  soft 非空: {soft_nn}, gold不在criteria键中: {gold_bad}")
    print(f"  每task行数: min={min(x[1] for x in per_task)}, max={max(x[1] for x in per_task)}")


def tasksource():
    print("=" * 70)
    print("3. tasksource/tasksource-jev-typed-decisions")
    files = [f for f in list_repo_files("tasksource/tasksource-jev-typed-decisions", repo_type="dataset")
             if f.startswith("data/") and f.endswith(".parquet")]
    for f in sorted(files):
        p = hf_hub_download("tasksource/tasksource-jev-typed-decisions", f, repo_type="dataset")
        df = pd.read_parquet(p, columns=["kind", "target", "source", "split"])
        targets = [np.asarray(t, dtype=float) for t in df["target"]]
        n, oh, soft, mean_mp, mean_ent, bad = onehot_stats(targets)
        kinds = dict(Counter(df["kind"]))
        print(f"  {f.split('/')[-1]}: rows={n}, kinds={kinds}, one-hot={oh}, 软分布={soft}, 和≠1={bad}")
        if f == "data/test-00000-of-00001.parquet" or "train-00000" in f:
            print(f"    均值max={mean_mp:.3f}, 均值熵={mean_ent:.3f}, sources数={df['source'].nunique()}, "
                  f"split字段={dict(Counter(df['split']))}")


def openjev():
    print("=" * 70)
    print("4. ZefanCai/Open-Jev")
    files = sorted(f for f in list_repo_files("ZefanCai/Open-Jev", repo_type="dataset")
                   if f.startswith("data/") and f.endswith(".parquet"))
    for f in files:
        p = hf_hub_download("ZefanCai/Open-Jev", f, repo_type="dataset")
        df = pd.read_parquet(p, columns=["source", "kind", "target", "metadata_json"])
        targets = [np.asarray(t, dtype=float) for t in df["target"]]
        n, oh, soft, mean_mp, mean_ent, bad = onehot_stats(targets)
        cases = set()
        for m in df["metadata_json"].head(200):
            cases.add(json.loads(m).get("case_name"))
        kinds = dict(Counter(df["kind"]))
        short = "/".join(f.split("/")[1:])
        print(f"  {short} ({f.split('/')[-1].split('-')[0]}): rows={n}, kinds={kinds}, one-hot={oh}, 软分布={soft}, "
              f"均值max={mean_mp:.3f}, case_name(前200抽样)={sorted(cases)[:3]}")


def synth():
    print("=" * 70)
    print("5. n4ze3m/typed-decisions-synth")
    for split in ("train", "validation"):
        p = hf_hub_download("n4ze3m/typed-decisions-synth", f"data/{split}.jsonl", repo_type="dataset")
        n = nq = 0
        qtypes = Counter(); gtypes = Counter(); domains = set()
        bad = 0
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                n += 1
                domains.add(r["domain"])
                try:
                    qs = json.loads(r["questions"]); g = json.loads(r["gold"])
                except Exception:
                    bad += 1; continue
                nq += len(qs)
                for qid, q in qs.items():
                    qtypes[q["type"]] += 1
                    v = g.get(qid)
                    gtypes[f"{q['type']}:{type(v).__name__}"] += 1
        print(f"  {split}: rows={n}, 问题总数={nq}, 解析失败={bad}, domain数={len(domains)}")
        print(f"    问题类型={dict(qtypes)}, gold值类型={dict(gtypes)}")


if __name__ == "__main__":
    eikos()
    decisionpivot()
    tasksource()
    openjev()
    synth()
