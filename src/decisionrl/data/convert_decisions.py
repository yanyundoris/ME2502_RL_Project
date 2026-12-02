"""将 6 个"决策类"数据集转换为《数据构造指南》JSONL 训练数据格式。

数据源: data/raw/decisions/
输出:   data/processed/decisions/

与 6 个分类数据集（convert_to_jsonl.py）格式约定一致：
state / questions / gold 三必填字段，UTF-8 单行压缩 JSON，probabilities 显式给出。

目录结构（扁平，不嵌套）：
- eikos_decisions/、tasksource_jev/：单文件夹，<split>_<hard|soft>.jsonl
- decisionpivot-<task>/（48 个）：train_<hard|soft>.jsonl
- open_jev-<task>/（11 个）：5 split × <hard|soft>
- procedural_typed_decisions-<task>/（18 个）：3 split × <hard|soft>
- typed_decisions_synth/：重新从源 JSONL 转换

软硬标签规则：按决策项拆分——probabilities 恰好一个 1.0 其余 0.0 → hard，
其余真实分布（含 noul 分数值、score 非 one-hot）→ soft。多问题记录的硬/软问题
分别进入对应文件，state 允许重复。某 split 某类为空则不生成该文件。

问题 ID: <数据集名>-<全局序号(不足6位零填充)>-<类型标签>[-<原问题键slug>]。
序号为所在文件夹内跨 split 从 0 连续（文件夹即数据集）。
类型标签来源: eikos_decisions=topic, decisionpivot=常量 general, tasksource_jev=source,
open_jev=metadata_json.case_name/family/source 兜底, procedural_typed_decisions=task,
typed_decisions_synth=domain。

行级转换函数（*_convert_row）为纯函数：传入 (row, seq)，转换与校验共用同一逻辑。
"""
from .paths import data_path, require_empty_output

import glob
import json
import math
import os
import re
import shutil

import pandas as pd

SRC = str(data_path("decisions_raw"))
DST = str(data_path("decisions"))

SLUG_RE = re.compile(r"[^a-z0-9]+")
OPEN_JEV_TASKS = []


def discover_open_jev_tasks():
    root = os.path.join(SRC, "Open-Jev/data")
    return [t for t in sorted(os.listdir(root))
            if t != "browser-drone-expansion-v1-redistributable"
            and os.path.isdir(os.path.join(root, t))]


OPEN_JEV_SPLITS = ["train", "validation", "test", "calibration", "ood"]
SOURCE_SPLITS = ["train", "validation", "test", "heldout", "calibration", "ood"]

# 旧的单文件夹/嵌套输出，重建前整体删除
LEGACY_DIRS = [
    "eikos_decisions", "decisionpivot", "tasksource_jev", "open_jev", "procedural_typed_decisions",
]


def slug(s):
    return SLUG_RE.sub("_", str(s).lower()).strip("_")


def dump(record, out):
    out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def probs_ok(p):
    return bool(p) and all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in p) and abs(sum(p) - 1.0) <= 1e-6


def argmax(p):
    return max(range(len(p)), key=lambda i: p[i])


def is_onehot(probs):
    vals = list(probs.values())
    return sum(1 for v in vals if v == 1.0) == 1 and all(v in (0.0, 1.0) for v in vals)


def split_hard_soft(record):
    """按决策项 one-hot 规则拆分记录为 (hard_record|None, soft_record|None)。"""
    hard_q, hard_g, soft_q, soft_g = {}, {}, {}, {}
    for qid, q in record["questions"].items():
        probs = record["gold"][qid]["probabilities"]
        if is_onehot(probs):
            hard_q[qid] = q
            hard_g[qid] = {"probabilities": probs}
        else:
            soft_q[qid] = q
            soft_g[qid] = {"probabilities": probs}
    hard = {"state": record["state"], "questions": hard_q, "gold": hard_g} if hard_q else None
    soft = {"state": record["state"], "questions": soft_q, "gold": soft_g} if soft_q else None
    return hard, soft


class SplitWriter:
    """按 split 写 <split>_<hard|soft>.jsonl；只创建非空文件，并统计场景数/决策项数。"""

    def __init__(self, out_dir, split):
        self.out_dir = out_dir
        self.split = split
        self.handles = {}
        self.counts = {"hard": [0, 0], "soft": [0, 0]}  # [场景数, 决策项数]

    def write(self, cls, record):
        if record is None:
            return
        if cls not in self.handles:
            path = os.path.join(self.out_dir, f"{self.split}_{cls}.jsonl")
            self.handles[cls] = open(path, "w", encoding="utf-8")
        dump(record, self.handles[cls])
        self.counts[cls][0] += 1
        self.counts[cls][1] += len(record["questions"])

    def close(self):
        for h in self.handles.values():
            h.close()
        self.handles = {}


def fresh_dir(name):
    out_dir = os.path.join(DST, name)
    require_empty_output(out_dir)
    return out_dir


# ---------------------------------------------------------------- eikos_decisions

def eikos_convert_row(r, seq):
    """返回 record 或 None（不合规行：概率非有限/越界/和≠1，或 argmax 与 expected 不符）。"""
    qt = r["question_type"]
    opts = r["options"]
    tp = [float(x) for x in r["target_probs"]]
    if len(tp) != len(opts) or not probs_ok(tp):
        return None
    am = argmax(tp)
    if qt == "choice":
        keys = [str(o["label"]) for o in opts]
        if keys[am] != str(r["expected"]):
            return None
        criteria = {str(o["label"]): o["description"] for o in opts}
    elif qt == "noul":
        lab = [str(o["label"]).lower() for o in opts]
        if any(l not in ("yes", "no") for l in lab):
            return None
        keys = [{"yes": "true", "no": "false"}[l] for l in lab]
        if keys[am] != {"yes": "true", "no": "false"}[str(r["expected"]).lower()]:
            return None
        criteria = {"false": opts[lab.index("no")]["description"], "true": opts[lab.index("yes")]["description"]}
    else:  # score
        keys = [str(i) for i in range(len(opts))]
        if am != int(r["expected"]):
            return None
        criteria = [o["description"] for o in opts]
    qid = f"eikos_decisions-{seq:06d}-{slug(r['topic'])}"
    return {
        "state": r["state"],
        "questions": {qid: {"type": qt, "instructions": r["instructions"], "criteria": criteria}},
        "gold": {qid: {"probabilities": {k: tp[i] for i, k in enumerate(keys)}}},
    }


def iter_eikos(split):
    with open(os.path.join(SRC, f"eikos-decisions/data/core/{split}.jsonl"), encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def convert_eikos():
    out_dir = fresh_dir("eikos_decisions")
    stats = {}
    seq = 0
    for split in ["train", "validation", "heldout"]:
        w = SplitWriter(out_dir, split)
        dropped = 0
        for r in iter_eikos(split):
            rec = eikos_convert_row(r, seq)
            if rec is None:
                dropped += 1
                continue
            seq += 1
            hard, soft = split_hard_soft(rec)
            w.write("hard", hard)
            w.write("soft", soft)
        w.close()
        stats[split] = {"dropped": dropped, **w.counts}
    return stats


# ---------------------------------------------------------------- decisionpivot

def decisionpivot_convert_row(r, seq):
    """gold 非空 → 硬标签 one-hot；gold 为空 → 用 soft 字段（软分布）。不合规返回 None。"""
    qkey, q = next(iter(r["questions"].items()))
    qt = q["type"]
    crit = q["criteria"]
    if qt == "score":
        keys = [str(i) for i in range(len(crit))]
    else:
        keys = [str(k) for k in crit]
    if r["gold"] is None:
        soft = {str(k): float(v) for k, v in r["soft"].items()}
        if set(soft) != set(keys) or not probs_ok(list(soft.values())):
            return None
        probs = soft
    else:
        g = str(int(r["gold"])) if qt == "score" else str(r["gold"])
        if g not in keys:
            return None
        probs = {k: (1.0 if k == g else 0.0) for k in keys}
    qid = f"decisionpivot-{seq:06d}-general"
    return {
        "state": r["state"],
        "questions": {qid: {"type": qt, "instructions": q["instructions"], "criteria": crit}},
        "gold": {qid: {"probabilities": probs}},
    }


def iter_decisionpivot(task):
    with open(os.path.join(SRC, f"DecisionPivot/tasks/{task}/items.jsonl"), encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def convert_decisionpivot():
    stats = {}
    for fp in sorted(glob.glob(os.path.join(SRC, "DecisionPivot/tasks/*/items.jsonl"))):
        task = fp.split("/")[-2]
        out_dir = fresh_dir(f"decisionpivot-{task}")
        w = SplitWriter(out_dir, "train")
        seq = dropped = 0
        for r in iter_decisionpivot(task):
            rec = decisionpivot_convert_row(r, seq)
            if rec is None:
                dropped += 1
                continue
            seq += 1
            hard, soft = split_hard_soft(rec)
            w.write("hard", hard)
            w.write("soft", soft)
        w.close()
        stats[task] = {"dropped": dropped, **w.counts}
    return stats


# ---------------------------------------------------------------- tasksource_jev

def tasksource_convert_row(r, seq):
    """choice/score: target 和≠1/全零/非有限/越界/长度不符 → None（丢弃）。

    noul 例外：options 为空、target 为 1 维 P(true)（0/1 为硬标签，(0,1) 为软标签），
    本身不求和为 1，转换为 {false: 1-p, true: p} 后自然归一。
    """
    kind = r["kind"]
    st = r["state"]
    if st is None or not str(st).strip():
        return None  # state 为空，无决策上下文，丢弃
    opts = [str(o) for o in r["options"]]
    tgt = [float(x) for x in r["target"]]
    tag = slug(r["source"])
    if kind == "noul":
        criteria = {"false": "否", "true": "是"}
        if len(tgt) != 1 or not math.isfinite(tgt[0]) or not 0.0 <= tgt[0] <= 1.0:
            return None
        probs = {"false": 1.0 - tgt[0], "true": tgt[0]}
    else:
        if len(tgt) != len(opts) or not probs_ok(tgt):
            return None
        keys = [str(i) for i in range(len(opts))]
        criteria = opts if kind == "score" else {str(i): t for i, t in enumerate(opts)}
        probs = {k: tgt[i] for i, k in enumerate(keys)}
    qid = f"tasksource_jev-{seq:06d}-{tag}"
    return {
        "state": str(st),
        "questions": {qid: {"type": kind, "instructions": str(r["question"]), "criteria": criteria}},
        "gold": {qid: {"probabilities": probs}},
    }


def iter_tasksource(split):
    for fp in sorted(glob.glob(os.path.join(SRC, f"tasksource-jev-typed-decisions/data/{split}-*.parquet"))):
        for r in pd.read_parquet(fp).to_dict("records"):
            yield r


def convert_tasksource():
    out_dir = fresh_dir("tasksource_jev")
    stats = {}
    seq = 0
    for split in ["train", "validation", "test"]:
        w = SplitWriter(out_dir, split)
        dropped = 0
        for r in iter_tasksource(split):
            rec = tasksource_convert_row(r, seq)
            if rec is None:
                dropped += 1
                continue
            seq += 1
            hard, soft = split_hard_soft(rec)
            w.write("hard", hard)
            w.write("soft", soft)
        w.close()
        stats[split] = {"dropped": dropped, **w.counts}
    return stats


# ---------------------------------------------------------------- open_jev

def openjev_convert_row(r, seq):
    kind = r["kind"]
    opts = [str(o) for o in r["options"]]
    tgt = [float(x) for x in r["target"]]
    md = json.loads(r["metadata_json"])
    raw = md.get("case_name") or md.get("family") or r["source"]
    tag = slug(raw)
    if kind == "noul":
        idx = {o.lower(): i for i, o in enumerate(opts)}
        if "yes" not in idx or "no" not in idx or len(tgt) != len(opts) or not probs_ok(tgt):
            return None
        keys = ["false", "true"]
        criteria = {"false": opts[idx["no"]], "true": opts[idx["yes"]]}
        probs = {"false": tgt[idx["no"]], "true": tgt[idx["yes"]]}
    else:
        if len(tgt) != len(opts) or not probs_ok(tgt):
            return None
        keys = [str(i) for i in range(len(opts))]
        criteria = opts if kind == "score" else {str(i): t for i, t in enumerate(opts)}
        probs = {k: tgt[i] for i, k in enumerate(keys)}
    qid = f"open_jev-{seq:06d}-{tag}"
    return {
        "state": r["state_json"],  # 字符串原样保留，不二次 parse
        "questions": {qid: {"type": kind, "instructions": str(r["question"]), "criteria": criteria}},
        "gold": {qid: {"probabilities": probs}},
    }


def iter_open_jev(task, split):
    for fp in sorted(glob.glob(os.path.join(SRC, f"Open-Jev/data/{task}/{split}-*.parquet"))):
        for r in pd.read_parquet(fp).to_dict("records"):
            yield r


def convert_open_jev():
    stats = {}
    for task in OPEN_JEV_TASKS:
        out_dir = fresh_dir(f"open_jev-{task}")
        seq = 0
        for split in OPEN_JEV_SPLITS:
            w = SplitWriter(out_dir, split)
            dropped = 0
            for r in iter_open_jev(task, split):
                rec = openjev_convert_row(r, seq)
                if rec is None:
                    dropped += 1
                    continue
                seq += 1
                hard, soft = split_hard_soft(rec)
                w.write("hard", hard)
                w.write("soft", soft)
            w.close()
            stats[f"{task}/{split}"] = {"dropped": dropped, **w.counts}
    return stats


# ---------------------------------------------------------------- procedural_typed_decisions

def procedural_convert_row(r, seq):
    """tasksource/procedural-typed-decisions（all/ config）。

    state 原样保留（字符串；5 个任务为纯文本、13 个为 JSON 文本，均合法）。
    choice/score 用源 probabilities 软分布；noul 用 1 维 P(true) 编码 → {false: 1-p, true: p}。
    返回 record 或 None（不合规行丢弃）。
    """
    st = r["state"]
    if st is None or not str(st).strip():
        return None, None
    try:
        qs = json.loads(r["questions"])
        anss = json.loads(r["answers"])
    except (json.JSONDecodeError, TypeError):
        return None, None
    tag = slug(r["task"])
    multi = len(qs) > 1
    questions, gold = {}, {}
    for qk, q in qs.items():
        a = anss.get(qk)
        if not isinstance(a, dict) or a.get("type") != q.get("type"):
            return None, None
        qid = f"procedural_typed_decisions-{seq:06d}-{tag}"
        if multi:
            qid += f"-{slug(qk)}"
        qt = q["type"]
        if qt == "noul":
            p = a.get("noul")
            try:
                p = float(p)
            except (TypeError, ValueError):
                return None, None
            if not math.isfinite(p) or not 0.0 <= p <= 1.0:
                return None, None
            criteria = {"false": "否", "true": "是"}
            probs = {"false": 1.0 - p, "true": p}
        else:
            pr = a.get("probabilities")
            if not isinstance(pr, dict) or not pr:
                return None, None
            keys = [str(k) for k in pr]  # 候选顺序以 probabilities 键顺序为准
            vals = [float(v) for v in pr.values()]
            if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in vals) or abs(sum(vals) - 1.0) > 1e-6:
                return None, None
            probs = {k: vals[i] for i, k in enumerate(keys)}
            if qt == "choice":
                crit_src = q.get("criteria") or {}
                criteria = {k: (str(d) if (d := crit_src.get(k)) is not None else k) for k in keys}
            else:  # score，criteria 从 answers.legend 按索引重建
                legend = a.get("legend") or {}
                criteria = [str(d) if (d := legend.get(str(i))) is not None else str(i) for i in range(len(keys))]
        questions[qid] = {"type": qt, "instructions": str(q["instructions"]), "criteria": criteria}
        gold[qid] = {"probabilities": probs}
    return {"state": str(st), "questions": questions, "gold": gold}, None


def iter_procedural(split):
    for fp in sorted(glob.glob(os.path.join(SRC, f"procedural-typed-decisions/all/{split}-*.parquet"))):
        for r in pd.read_parquet(fp).to_dict("records"):
            yield r


def convert_procedural():
    """单遍扫描，按 (task, split) 路由到 18 个任务文件夹；每文件夹序号独立从 0 连续。"""
    stats = {}
    writers = {}
    seqs = {}

    def get_writer(task, split):
        key = (task, split)
        if key not in writers:
            out_dir = os.path.join(DST, f"procedural_typed_decisions-{task}")
            if not os.path.exists(out_dir):
                os.makedirs(out_dir)
            writers[key] = SplitWriter(out_dir, split)
        return writers[key]

    dropped = 0
    for split in ["train", "validation", "test"]:
        for r in iter_procedural(split):
            task = str(r["task"])
            seq = seqs.get(task, 0)
            rec, _ = procedural_convert_row(r, seq)
            if rec is None:
                dropped += 1
                continue
            seqs[task] = seq + 1
            hard, soft = split_hard_soft(rec)
            w = get_writer(task, split)
            w.write("hard", hard)
            w.write("soft", soft)
    for (task, split), w in writers.items():
        w.close()
        stats.setdefault(task, {})[split] = w.counts
    for task in stats:
        stats[task]["dropped"] = 0
    stats["_total_dropped"] = dropped
    return stats


# ---------------------------------------------------------------- typed_decisions_synth

def synth_convert_row(r, seq):
    """gold 标量 → one-hot（纯硬标签）。一条记录可含多个问题，ID 追加原问题键 slug。"""
    state = json.loads(r["state"]) if r["state_is_json"] else r["state"]
    qs = json.loads(r["questions"])
    gs = json.loads(r["gold"])
    tag = slug(r["domain"])
    multi = len(qs) > 1
    questions, gold = {}, {}
    for qk, q in qs.items():
        qid = f"typed_decisions_synth-{seq:06d}-{tag}"
        if multi:
            qid += f"-{slug(qk)}"
        qt = q["type"]
        crit = q["criteria"]
        if qt == "score":
            keys = [str(i) for i in range(len(crit))]
            g = str(int(gs[qk]))
        elif qt == "noul":
            keys = [str(k) for k in crit]
            g = "true" if gs[qk] else "false"
        else:
            keys = [str(k) for k in crit]
            g = str(gs[qk])
        if g not in keys:
            return None
        questions[qid] = {"type": qt, "instructions": q["instructions"], "criteria": crit}
        gold[qid] = {"probabilities": {k: (1.0 if k == g else 0.0) for k in keys}}
    return {"state": state, "questions": questions, "gold": gold}


def iter_synth(split):
    with open(os.path.join(SRC, f"typed-decisions-synth/data/{split}.jsonl"), encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


# ---------------------------------------------------------------- main


def convert_synth():
    out_dir = fresh_dir("typed_decisions_synth")
    seq = 0
    stats = {}
    for split in ("train", "validation"):
        count = 0
        with open(os.path.join(out_dir, split + ".jsonl"), "w", encoding="utf-8") as out:
            for row in iter_synth(split):
                record = synth_convert_row(row, seq)
                if record is not None:
                    dump(record, out)
                    seq += 1
                    count += 1
        stats[split] = count
    return stats


def main():
    os.makedirs(DST, exist_ok=True)
    require_empty_output(DST)
    OPEN_JEV_TASKS[:] = discover_open_jev_tasks()
    report = {
        "eikos_decisions": convert_eikos(),
        "decisionpivot": convert_decisionpivot(),
        "tasksource_jev": convert_tasksource(),
        "open_jev": convert_open_jev(),
        "procedural_typed_decisions": convert_procedural(),
        "typed_decisions_synth": convert_synth(),
    }
    with open(os.path.join(DST, "decisions_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    tasks = sorted({t for t in report["procedural_typed_decisions"] if not t.startswith("_")})
    with open(os.path.join(DST, "procedural_tasks.json"), "w", encoding="utf-8") as f:
        json.dump({"tasks": tasks}, f, ensure_ascii=False, indent=1)
    for name, stats in report.items():
        print(f"{name}: {len(stats)} 组")
    print("done")


if __name__ == "__main__":
    main()
