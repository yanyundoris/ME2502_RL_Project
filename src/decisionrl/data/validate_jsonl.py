"""交付前校验：对 datasets_jsonl 全部输出执行《数据构造指南》的强制检查，
并与源数据逐行/逐记录交叉核对。

分类数据集（6 个）：convert_to_jsonl.py 生成的 choice/noul 硬标签数据，含与源 CSV 交叉核对。
决策数据集（5 个）：convert_decisions.py 生成，含软标签保留与丢弃规则，
    校验时直接复用 convert_decisions 的行级转换函数从源数据重放期望记录，逐记录全等比较。

问题 ID 格式：<数据集名>-<6位全局序号>-<语料级任务标签>。
"""
from .paths import data_path

import csv
import hashlib
import json
import math
import os
import re
from collections import OrderedDict

from .convert_to_jsonl import (
    AG_NEWS_LABELS,
    BANKING77_DESC,
    CLINC_DESC,
    EMOTION_LABELS,
    SMS_SPAM_LABELS,
    SRC,
)

DST = str(data_path("classification"))
DECISIONS_DST = str(data_path("decisions"))

DATASETS = {
    "ag_news": {
        "task": "news",
        "splits": [("train", "ag_news/train.csv"), ("test", "ag_news/test.csv")],
        "labels": lambda h, r: AG_NEWS_LABELS[r[h.index("label")]],
    },
    "emotion": {
        "task": "emotion",
        "splits": [
            ("train", "emotion/train.csv"),
            ("validation", "emotion/validation.csv"),
            ("test", "emotion/test.csv"),
        ],
        "labels": lambda h, r: EMOTION_LABELS[r[h.index("label")]],
    },
    "sms_spam": {
        "task": "spam_filtering",
        "splits": [("train", "sms_spam/train.csv")],
        "labels": lambda h, r: SMS_SPAM_LABELS[r[h.index("label")]],
        "noul": True,
        "expected_labels": {"ham", "spam"},
    },
    "banking77": {
        "task": "banking",
        "splits": [("train", "banking77/train.csv"), ("test", "banking77/test.csv")],
        "labels": lambda h, r: r[h.index("category")],
        "expected_criteria": sorted(BANKING77_DESC),
    },
    "clinc_oos_plus": {
        "task": "assistant_intent",
        "splits": [
            ("train", "clinc_oos_plus/train.csv"),
            ("validation", "clinc_oos_plus/validation.csv"),
            ("test", "clinc_oos_plus/test.csv"),
        ],
        "labels": lambda h, r: r[h.index("intent")],
        "expected_criteria": sorted(CLINC_DESC),
    },
    "clinc150": {
        "task": "assistant_intent",
        "splits": [
            ("train", "clinc_oos_plus/train_no_oos.csv"),
            ("validation", "clinc_oos_plus/validation_no_oos.csv"),
            ("test", "clinc_oos_plus/test_no_oos.csv"),
        ],
        "labels": lambda h, r: r[h.index("intent")],
        "expected_criteria": sorted(cid for cid in CLINC_DESC if cid != "oos"),
    },
}


def load_json_line(line):
    dup = []

    def hook(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            dup.append(keys)
        return OrderedDict(pairs)

    obj = json.loads(line, object_pairs_hook=hook)
    return obj, dup


def read_src_labels(src_rel, label_fn):
    with open(os.path.join(SRC, src_rel), encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        return [label_fn(header, row) for row in reader if row]


def validate_dataset(name, cfg):
    errors = []
    task = cfg["task"]
    is_noul = cfg.get("noul", False)
    id_re = re.compile(rf"^{re.escape(name)}-(\d{{6}})-{re.escape(task)}$")
    seen_seq = set()
    question_hash = None
    criteria_keys_ref = None
    total = 0
    label_coverage = set()

    for split, src_rel in cfg["splits"]:
        path = os.path.join(DST, name, f"{split}.jsonl")
        if not os.path.exists(path):
            errors.append(f"{name}/{split}.jsonl 缺失")
            continue
        src_labels = read_src_labels(src_rel, cfg["labels"])
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if len(lines) != len(src_labels):
            errors.append(f"{name}/{split}: 行数 {len(lines)} != 源 CSV 行数 {len(src_labels)}")
        for i, (line, src_label) in enumerate(zip(lines, src_labels)):
            loc = f"{name}/{split}:{i+1}"
            try:
                rec, dup = load_json_line(line)
            except json.JSONDecodeError as e:
                errors.append(f"{loc}: JSON 解析失败 {e}")
                continue
            if dup:
                errors.append(f"{loc}: 存在重复 JSON 键 {dup}")
                continue
            if not isinstance(rec.get("state"), str) or not rec["state"]:
                errors.append(f"{loc}: state 非空字符串")
            q_keys = list(rec["questions"].keys())
            g_keys = list(rec["gold"].keys())
            if len(q_keys) != 1 or q_keys != g_keys:
                errors.append(f"{loc}: questions 与 gold 键不一致 {q_keys} vs {g_keys}")
                continue
            qid = q_keys[0]
            m = id_re.match(qid)
            if not m:
                errors.append(f"{loc}: 问题 ID 不符合正则 {qid!r}（应为 {name}-XXXXXX-{task}）")
                continue
            seq = int(m.group(1))
            if seq in seen_seq:
                errors.append(f"{loc}: 序号重复 {seq}")
            seen_seq.add(seq)
            q = rec["questions"][qid]
            expected_type = "noul" if is_noul else "choice"
            if q.get("type") != expected_type:
                errors.append(f"{loc}: type 不是 {expected_type}")
            if not isinstance(q.get("instructions"), str) or not q["instructions"]:
                errors.append(f"{loc}: instructions 非空字符串")
            probs = rec["gold"][qid].get("probabilities")
            criteria = q.get("criteria")
            if not isinstance(criteria, dict) or not isinstance(probs, dict):
                errors.append(f"{loc}: criteria/probabilities 不是对象")
                continue
            if list(criteria.keys()) != list(probs.keys()):
                errors.append(f"{loc}: probabilities 键与 criteria 键不一致")
                continue
            if is_noul and set(criteria.keys()) != {"false", "true"}:
                errors.append(f"{loc}: noul criteria 键集合不是 {{'false', 'true'}}: {sorted(criteria.keys())}")
            if is_noul and set(probs.keys()) != {"false", "true"}:
                errors.append(f"{loc}: noul probabilities 键集合不是 {{'false', 'true'}}: {sorted(probs.keys())}")
            ck = set(criteria.keys())
            if criteria_keys_ref is None:
                criteria_keys_ref = ck
                if "expected_criteria" in cfg and sorted(ck) != cfg["expected_criteria"]:
                    errors.append(f"{loc}: criteria 键集合与描述字典不符")
            elif ck != criteria_keys_ref:
                errors.append(f"{loc}: criteria 键集合与同数据集其他记录不一致")
            h = hashlib.sha256(
                json.dumps(q, ensure_ascii=False, sort_keys=False).encode("utf-8")
            ).hexdigest()
            if question_hash is None:
                question_hash = h
            elif h != question_hash:
                errors.append(f"{loc}: questions 定义与同数据集其他记录不一致")
            if not is_noul and src_label not in criteria:
                errors.append(f"{loc}: 样本标签 {src_label!r} 不在 criteria 中")
                continue
            vals = list(probs.values())
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
                errors.append(f"{loc}: 概率非有限数或越出 [0,1]")
                continue
            if abs(sum(vals) - 1.0) > 1e-6:
                errors.append(f"{loc}: 概率和 {sum(vals)} 偏离 1")
            if all(v == 0.0 for v in vals):
                errors.append(f"{loc}: 全零分布")
            ones = [k for k, v in probs.items() if v == 1.0]
            zeros = [k for k, v in probs.items() if v == 0.0]
            if len(ones) != 1 or len(ones) + len(zeros) != len(vals):
                errors.append(f"{loc}: 非恰好一个 1.0 其余 0.0")
            elif is_noul:
                # noul: spam → true=1.0, ham → false=1.0
                if (ones[0] == "true") != (src_label == "spam"):
                    errors.append(f"{loc}: noul gold 1.0 位置 {ones[0]!r} 与源标签 {src_label!r} 不符")
                else:
                    label_coverage.add(src_label)
            elif ones[0] != src_label:
                errors.append(f"{loc}: gold 1.0 候选 {ones[0]!r} != 源样本标签 {src_label!r}")
            else:
                label_coverage.add(src_label)
            total += 1
    sorted_seq = sorted(seen_seq)
    if sorted_seq != list(range(len(sorted_seq))):
        errors.append(f"{name}: 序号不连续，共 {len(sorted_seq)} 个，期望 0..{len(sorted_seq)-1}")
    if "expected_labels" in cfg:
        expected_labels = cfg["expected_labels"]
    elif name == "banking77":
        expected_labels = set(BANKING77_DESC)
    elif name == "clinc_oos_plus":
        expected_labels = set(CLINC_DESC)
    elif name == "clinc150":
        expected_labels = {cid for cid in CLINC_DESC if cid != "oos"}
    else:
        expected_labels = None
    if expected_labels is not None and label_coverage != expected_labels:
        errors.append(f"{name}: 记录标签集合与预期不符 缺 {sorted(expected_labels - label_coverage)} 多 {sorted(label_coverage - expected_labels)}")
    return total, errors


def main():
    all_ok = True
    for name, cfg in DATASETS.items():
        total, errors = validate_dataset(name, cfg)
        status = "PASS" if not errors else f"FAIL ({len(errors)} errors)"
        print(f"{name}: {total} records, {status}")
        for e in errors[:5]:
            print("   ", e)
        if len(errors) > 5:
            print(f"    ... 共 {len(errors)} 条错误")
        all_ok &= not errors
    for name, (scenes, errors, notes) in validate_decision_folders().items():
        status = "PASS" if not errors else f"FAIL ({len(errors)} errors)"
        print(f"{name}: {scenes} scenes, {status}")
        for n in notes:
            print(f"    [info] {n}")
        for e in errors[:5]:
            print("   ", e)
        if len(errors) > 5:
            print(f"    ... 共 {len(errors)} 条错误")
        all_ok &= not errors
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1






# ================= 决策类数据集（convert_decisions.py 输出，扁平目录 + hard/soft 拆分） =================

from .convert_decisions import (
    OPEN_JEV_SPLITS,
    OPEN_JEV_TASKS,
    discover_open_jev_tasks,
    SRC as DSRC,
    decisionpivot_convert_row,
    eikos_convert_row,
    is_onehot,
    iter_decisionpivot,
    iter_eikos,
    iter_open_jev,
    iter_procedural,
    iter_synth,
    iter_tasksource,
    openjev_convert_row,
    procedural_convert_row,
    split_hard_soft,
    synth_convert_row,
    tasksource_convert_row,
)

EIKOS_SPLITS = ["train", "validation", "heldout"]
TASKSOURCE_SPLITS = ["train", "validation", "test"]
PROCEDURAL_SPLITS = ["train", "validation", "test"]


def replay_split(kind, split, start_seq, task=None):
    """重放一个 split 的源数据为完整记录，序号从 start_seq 连续。"""
    if kind == "procedural":
        rows = (r for r in iter_procedural(split) if str(r["task"]) == task)
    elif kind == "decisionpivot":
        rows = iter_decisionpivot(task)
    elif kind == "open_jev":
        rows = iter_open_jev(task, split)
    elif kind == "eikos":
        rows = iter_eikos(split)
    elif kind == "tasksource":
        rows = iter_tasksource(split)
    elif kind == "synth":
        rows = iter_synth(split)
    else:
        raise ValueError(kind)
    conv = {
        "eikos": eikos_convert_row,
        "tasksource": tasksource_convert_row,
        "synth": synth_convert_row,
        "decisionpivot": decisionpivot_convert_row,
        "open_jev": openjev_convert_row,
        "procedural": lambda r, s: procedural_convert_row(r, s)[0],
    }[kind]
    seq = start_seq

    def gen():
        nonlocal seq
        for row in rows:
            rec = conv(row, seq)
            if rec is not None:
                seq += 1
                yield rec

    return gen()


def decision_record_errors(rec, id_re, mode):
    """单条记录的通用规范检查；mode='hard' 强制全部决策项 one-hot，'soft' 强制全部非 one-hot。"""
    errors = []
    state = rec.get("state")
    if not isinstance(state, (str, dict, list)) or state in ("", [], {}):
        errors.append("state 非法（须为非空字符串或对象）")
    q = rec.get("questions")
    g = rec.get("gold")
    if not isinstance(q, dict) or not isinstance(g, dict) or not q:
        return errors + ["questions/gold 缺失或非对象"]
    if set(q) != set(g):
        errors.append("questions 与 gold 键集合不一致")
    seqs = set()
    for qid in q:
        m = id_re.match(qid)
        if not m:
            errors.append(f"问题 ID 不合正则: {qid[:100]!r}")
        else:
            seqs.add(int(m.group(1)))
    if len(seqs) > 1:
        errors.append(f"同一记录内含多个不同序号: {sorted(seqs)[:5]}")
    for qid, qd in q.items():
        if qid not in g:
            continue
        qt = qd.get("type")
        crit = qd.get("criteria")
        if qt not in ("choice", "noul", "score"):
            errors.append(f"{qid}: type 非法 {qt!r}")
            continue
        if qt == "score":
            if not isinstance(crit, list) or len(crit) < 2:
                errors.append(f"{qid}: score criteria 非数组或不足两级")
                continue
            keys = [str(i) for i in range(len(crit))]
        else:
            if not isinstance(crit, dict) or len(crit) < 2:
                errors.append(f"{qid}: criteria 非对象或不足两候选")
                continue
            keys = [str(k) for k in crit]
            if qt == "noul" and set(keys) != {"false", "true"}:
                errors.append(f"{qid}: noul criteria 键集合非 {{'false','true'}}")
        probs = g[qid].get("probabilities")
        if not isinstance(probs, dict):
            errors.append(f"{qid}: probabilities 非对象")
            continue
        if set(str(k) for k in probs) != set(keys):
            errors.append(f"{qid}: probabilities 键与 criteria 不对应")
            continue
        vals = list(probs.values())
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
            errors.append(f"{qid}: 概率非有限数或越出 [0,1]")
            continue
        if abs(sum(vals) - 1.0) > 1e-6:
            errors.append(f"{qid}: 概率和 {sum(vals)} 偏离 1")
        if all(v == 0.0 for v in vals):
            errors.append(f"{qid}: 全零分布")
        if mode == "hard" and not is_onehot(probs):
            errors.append(f"{qid}: hard 文件含非 one-hot 决策项")
        if mode == "soft" and is_onehot(probs):
            errors.append(f"{qid}: soft 文件含 one-hot 决策项")
    return errors


def walk_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                rec, dup = load_json_line(line)
            except json.JSONDecodeError as e:
                yield i, None, [str(e)]
                continue
            yield i, rec, dup


KIND = {}
TASK = {}


def check_folder(name, split_specs, id_re):
    """split_specs: [(split, {mode: 路径})]，mode ∈ {'hard','soft',None}。
    单遍重放源数据，按记录把 hard/soft 部分分别与两个文件流比对。"""
    kind, task = KIND[name], TASK[name]
    errors = []
    notes = []
    crit_variants = {}
    seqs = set()
    n_scenes = n_items = 0
    per_file = []
    start_seq = 0
    for split, mode_paths in split_specs:
        saw = {m: [0, 0] for m in mode_paths}  # mode -> [场景数, 决策项数]
        its = {m: (iter(walk_jsonl(p)) if os.path.exists(p) else None) for m, p in mode_paths.items()}
        n_split = 0
        for rec in replay_split(kind, split, start_seq, task=task):
            n_split += 1
            parts = split_hard_soft(rec) if len(mode_paths) > 1 else (rec, None)
            for mode in mode_paths:
                part = parts[0] if mode in ("hard", None) else parts[1]
                if part is None:
                    continue
                it = its[mode]
                if it is None:
                    errors.append(f"{name}/{split}: 重放有 {mode} 记录但文件不存在: {mode_paths[mode]}")
                    continue
                try:
                    i, got, dup = next(it)
                except StopIteration:
                    errors.append(f"{name}/{split}: {mode} 文件早于重放耗尽")
                    continue
                rel = os.path.relpath(mode_paths[mode], DECISIONS_DST)
                loc = f"{rel}:{i}"
                if got is None:
                    errors.append(f"{loc}: JSON 解析失败 {dup}")
                elif dup:
                    errors.append(f"{loc}: 存在重复 JSON 键 {dup}")
                else:
                    errors.extend(decision_record_errors(got, id_re, mode))
                    saw[mode][0] += 1
                    saw[mode][1] += len(got["questions"])
                    for qid, qd in got["questions"].items():
                        m = id_re.match(qid)
                        if m:
                            seqs.add(int(m.group(1)))
                        key = (qd.get("type"), qd.get("instructions"))
                        crit_variants.setdefault(key, set()).add(
                            hashlib.sha256(json.dumps(qd.get("criteria"), ensure_ascii=False, sort_keys=False).encode()).hexdigest()
                        )
                    if got != part:
                        errors.append(f"{loc}: 与源数据重放记录不一致")
        for mode, it in its.items():
            if it is None:
                if saw[mode][0] > 0:
                    errors.append(f"{name}/{split}: 重放有 {mode} 记录但文件缺失")
                continue
            extra = sum(1 for _ in it)
            if extra:
                errors.append(f"{name}/{split}: {mode} 文件比重放多 {extra} 行")
            if saw[mode][0] > 0 or os.path.exists(mode_paths[mode]):
                n_scenes += saw[mode][0]
                n_items += saw[mode][1]
                per_file.append(
                    f"{split}{'_' + mode if mode else ''}.jsonl scenes={saw[mode][0]} items={saw[mode][1]}"
                )
        start_seq += n_split
    if sorted(seqs) != list(range(len(seqs))):
        errors.append(f"{name}: 记录序号不连续/不唯一，共 {len(seqs)} 个")
    notes.append("; ".join(per_file) if per_file else "（无文件）")
    multi = {k: len(v) for k, v in crit_variants.items() if len(v) > 1}
    notes.append(
        f"(instructions,type) 分组 {len(crit_variants)}，criteria 多版本 {len(multi)}"
        "（决策类数据集 instructions 跨候选集复用，每记录问题 ID 独立，仅报告）"
    )
    return n_scenes, errors, notes


def folder_specs(name, splits, kind, task=None, hard_soft=True):
    """构造 split_specs 并登记 KIND/TASK 供 check_folder 重放。"""
    specs = []
    for split in splits:
        if hard_soft:
            mode_paths = {
                "hard": os.path.join(DECISIONS_DST, name, f"{split}_hard.jsonl"),
                "soft": os.path.join(DECISIONS_DST, name, f"{split}_soft.jsonl"),
            }
        else:
            mode_paths = {None: os.path.join(DECISIONS_DST, name, f"{split}.jsonl")}
        specs.append((split, mode_paths))
    KIND[name] = kind
    TASK[name] = task
    return specs


def rid(prefix):
    return re.compile(rf"^{prefix}-(\d{{6,}})-[a-z0-9_]+(-[a-z0-9_]+)*$")


def validate_decision_folders():
    OPEN_JEV_TASKS[:] = discover_open_jev_tasks()
    results = {}
    checks = [
        ("eikos_decisions", rid("eikos_decisions"), folder_specs("eikos_decisions", EIKOS_SPLITS, "eikos")),
        ("tasksource_jev", rid("tasksource_jev"), folder_specs("tasksource_jev", TASKSOURCE_SPLITS, "tasksource")),
    ]
    dp_tasks = sorted(
        d for d in os.listdir(os.path.join(DSRC, "DecisionPivot/tasks"))
        if os.path.isdir(os.path.join(DSRC, "DecisionPivot/tasks", d))
    )
    checks += [
        (f"decisionpivot-{t}", rid("decisionpivot"), folder_specs(f"decisionpivot-{t}", ["validation"], "decisionpivot", task=t))
        for t in dp_tasks
    ]
    checks += [
        (f"open_jev-{t}", rid("open_jev"), folder_specs(f"open_jev-{t}", OPEN_JEV_SPLITS, "open_jev", task=t))
        for t in OPEN_JEV_TASKS
    ]
    pj_path = os.path.join(DECISIONS_DST, "procedural_tasks.json")
    if not os.path.exists(pj_path):
        results["procedural_typed_decisions"] = (0, ["procedural_tasks.json 缺失（先运行 convert_decisions.py）"], [])
    else:
        for t in json.load(open(pj_path, encoding="utf-8"))["tasks"]:
            checks.append(
                (f"procedural_typed_decisions-{t}", rid("procedural_typed_decisions"),
                 folder_specs(f"procedural_typed_decisions-{t}", PROCEDURAL_SPLITS, "procedural", task=t))
            )
    checks.append(
        ("typed_decisions_synth", rid("typed_decisions_synth"),
         folder_specs("typed_decisions_synth", ["train", "validation"], "synth", hard_soft=False))
    )
    for name, id_re, specs in checks:
        results[name] = check_folder(name, specs, id_re)
    return results


if __name__ == "__main__":
    raise SystemExit(main())
