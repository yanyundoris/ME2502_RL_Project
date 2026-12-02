#!/usr/bin/env python3
"""将 soft_label_benchmark/ 七个来源的非 one-hot 软标签转换为《数据构造指南》JSONL 格式，
输出到 data/processed/softlabel_delivery/（每个数据集一个文件夹，<split>_soft.jsonl，一决策项一记录）。

记录格式（与 datasets_decisions_sample 一致）：
  {"state": <文本>,
   "questions": {"<数据集>-<6位序号>-<标签>": {"type": ..., "instructions": ..., "criteria": ...}},
   "gold":      {"<同ID>": {"probabilities": {选项: 概率}}}}

题型归一：boolean→noul；noul 选项统一 false/true（yes/no 重映射）；
score 概率补齐到完整等级（缺失等级填 0.0）；choice 的 criteria 值一律转为字符串。
校验：概率和=1（1e-6）、概率键与 criteria 完全一致、非全零、ID 唯一。
"""
from .paths import data_path, require_empty_output

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

SRC = data_path("soft_sources")
DST = data_path("soft_delivery")

# (dataset, glob pattern, split 取文件名, tag 函数名)
DATASETS = {
    's1_arena':     {'files': ['*.jsonl'], 'split_map': None},  # 全部 test
    'jev_bench':    {'files': ['*.jsonl'], 'split_map': None},
    'minojev':      {'files': ['*.jsonl'], 'split_map': None},
    'sys1cal':      {'files': ['*.jsonl'], 'split_map': None},
    'opendecisions': {'files': ['*.jsonl'], 'split_map': None},
    'jevalt_data':  {'files': ['*.jsonl'], 'split_map': None},
    'jevalt_bench': {'files': ['*.jsonl'], 'split_map': None},
}

BOOL_ALIAS = {'yes': 'true', 'no': 'false', 'true': 'true', 'false': 'false'}
DEFAULT_NOUL_CRITERIA = {
    'true': 'The statement in the instructions holds.',
    'false': 'The statement in the instructions does not hold.',
}
UNKNOWN_DESC = 'Unknown or cannot be determined from the given information.'


def slug(s):
    return re.sub(r'[^a-z0-9]+', '_', str(s).lower()).strip('_') or 'general'


def flatten_desc(v, opt):
    if v is None:
        return UNKNOWN_DESC if opt == 'unknown' else str(opt)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        parts = []
        if v.get('covers'):
            parts.append('Covers: ' + str(v['covers']))
        if v.get('not_for'):
            parts.append('Not for: ' + str(v['not_for']))
        if v.get('examples'):
            parts.append('Examples: ' + json.dumps(v['examples'], ensure_ascii=False))
        return '. '.join(parts) or str(opt)
    return str(v)


def norm_instructions(v):
    if isinstance(v, dict):
        v = v.get('question') or json.dumps(v, ensure_ascii=False)
    return str(v)


def build_choice(q, options, probs):
    raw = q.get('criteria') or q.get('options') or {}
    criteria = {opt: flatten_desc(raw.get(opt), opt) for opt in options}
    return {'type': 'choice', 'instructions': norm_instructions(q.get('instructions', '')),
            'criteria': criteria}, dict(zip(options, probs))


def build_noul(q, options, probs):
    raw = q.get('criteria') or {}
    remapped = {}
    for opt, p in zip(options, probs):
        remapped[BOOL_ALIAS.get(str(opt).lower(), str(opt))] = p
    criteria = {}
    for canon in ('false', 'true'):
        desc = None
        for alias, c in BOOL_ALIAS.items():
            if c == canon and alias in raw:
                desc = flatten_desc(raw[alias], alias)
                break
        criteria[canon] = desc if desc is not None else DEFAULT_NOUL_CRITERIA[canon]
    return {'type': 'noul', 'instructions': norm_instructions(q.get('instructions', '')),
            'criteria': criteria}, remapped


def build_score(q, options, probs):
    levels = q.get('criteria') or q.get('levels') or []
    dist_in = dict(zip((str(o) for o in options), probs))
    if isinstance(levels, dict):
        # 有序字典形式的等级定义：键即分布键（命名等级或数字串），转成指南的列表+数字键
        keys = [str(k) for k in levels.keys()]
        if set(keys) != set(dist_in):
            raise ValueError('score dict keys mismatch')
        criteria = [f'{k}: {flatten_desc(v, k)}' for k, v in levels.items()]
        full = {str(i): dist_in[k] for i, k in enumerate(keys)}
        return {'type': 'score', 'instructions': norm_instructions(q.get('instructions', '')),
                'criteria': criteria}, full
    if not isinstance(levels, list) or not levels:
        raise ValueError('score without level list')
    n = len(levels)
    dist = dict(zip((str(o) for o in options), probs))
    bad = [k for k in dist if not k.isdigit() or int(k) >= n]
    if bad:
        raise ValueError(f'score dist keys out of range: {bad}')
    full = {str(i): dist.get(str(i), 0.0) for i in range(n)}
    return {'type': 'score', 'instructions': norm_instructions(q.get('instructions', '')),
            'criteria': [str(x) for x in levels]}, full


def build_sys1cal(rec):
    """Sys1Cal 两个配置单独构造：binary→choice(A/not_A)，parallel→noul(proposition)。"""
    options, probs = rec['options'], rec['probability_vector']
    if rec['config'] == 'binary':
        prompt = rec['question'] if isinstance(rec['question'], str) else json.dumps(rec['question'])
        if set(options) == {'A', 'not_A'}:
            criteria = {'A': 'Event A occurs.', 'not_A': 'Event A does not occur.'}
        else:
            criteria = {o: str(o) for o in options}
        return ({'type': 'choice', 'instructions': prompt, 'criteria': criteria},
                dict(zip(options, probs)))
    queries = rec['question'] if isinstance(rec['question'], dict) else {}
    cq = queries.get('choice') or {}
    prop = (queries.get('noul') or {}).get('proposition') or cq.get('proposition') or ''
    instructions = f"{cq.get('question', 'Is the proposition true?')} Proposition: {prop}"
    remapped = {BOOL_ALIAS.get(str(o).lower(), str(o).lower()): p for o, p in zip(options, probs)}
    return ({'type': 'noul', 'instructions': instructions,
             'criteria': dict(DEFAULT_NOUL_CRITERIA)}, remapped)


def tag_of(ds, rec):
    if ds in ('s1_arena', 'jev_bench'):
        return slug(rec.get('config'))
    if ds in ('minojev', 'sys1cal', 'opendecisions'):
        return slug(rec.get('task') or rec.get('config'))
    # jevalt: 优先 tags 里的 domain:xxx，否则用任务字段（问题名）
    for t in rec.get('tags') or []:
        if isinstance(t, str) and t.startswith('domain:'):
            return slug(t.split(':', 1)[1])
    return slug(rec.get('task'))


def split_of(ds, fname, rec):
    """从提取文件名推 split：<config>__<split>.jsonl 或 <config>.jsonl。"""
    stem = fname[:-len('.jsonl')]
    parts = stem.split('__')
    if ds == 's1_arena':
        return 'test'
    if ds == 'sys1cal':
        return 'test'
    if ds == 'opendecisions':
        return 'validation'  # 无官方 split，暂全部计入 validation
    return parts[-1]  # jev_bench/minojev/jevalt_* 的最后一段即 split


def convert():
    require_empty_output(DST)
    missing = [ds for ds in DATASETS if not list((SRC / ds).glob("*.jsonl"))]
    if missing:
        raise FileNotFoundError(f"Missing extracted sources: {missing}")
    stats = defaultdict(Counter)
    for ds in DATASETS:
        outdir = DST / ds
        outdir.mkdir(parents=True)
        writers = {}
        counter = 0
        seen_ids = set()
        for path in sorted((SRC / ds).glob('*.jsonl')):
            split = split_of(ds, path.name, None)
            with path.open(encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    stats[(ds, split)]['src_records'] += 1
                    try:
                        if ds == 'sys1cal':
                            q, probs = build_sys1cal(rec)
                        else:
                            qsrc = rec.get('question') or {}
                            prim = rec.get('primitive')
                            if prim == 'choice':
                                q, probs = build_choice(qsrc, rec['options'], rec['probability_vector'])
                            elif prim in ('noul', 'boolean'):
                                q, probs = build_noul(qsrc, rec['options'], rec['probability_vector'])
                            elif prim == 'score':
                                q, probs = build_score(qsrc, rec['options'], rec['probability_vector'])
                            else:
                                raise ValueError(f'unknown primitive {prim}')
                        # 归一 + 校验
                        tot = sum(probs.values())
                        if tot <= 0:
                            raise ValueError('all-zero distribution')
                        probs = {k: v / tot for k, v in probs.items()}
                        if abs(sum(probs.values()) - 1.0) > 1e-6:
                            raise ValueError('sum!=1 after normalize')
                        crit = q['criteria']
                        expect = set(crit if isinstance(crit, dict) else (str(i) for i in range(len(crit))))
                        if set(probs) != expect:
                            raise ValueError(f'keys mismatch: {sorted(set(probs) ^ expect)}')
                        if sum(v > 1e-7 for v in probs.values()) < 2:
                            raise ValueError('lost nononehot')
                    except ValueError as e:
                        stats[(ds, split)]['error_' + str(e).split(':')[0][:40]] += 1
                        continue
                    qid = f"{ds}-{counter:06d}-{tag_of(ds, rec)}"
                    counter += 1
                    assert qid not in seen_ids
                    seen_ids.add(qid)
                    state = rec.get('state')
                    if not isinstance(state, str):
                        state = json.dumps(state, ensure_ascii=False, sort_keys=True)
                    out = {'state': state, 'questions': {qid: q},
                           'gold': {qid: {'probabilities': probs}}}
                    if split not in writers:
                        writers[split] = (outdir / f'{split}_soft.jsonl').open('w', encoding='utf-8')
                    writers[split].write(json.dumps(out, ensure_ascii=False, separators=(',', ':')) + '\n')
                    stats[(ds, split)]['written'] += 1
                    stats[(ds, split)]['type_' + q['type']] += 1
        for f in writers.values():
            f.close()
    return stats


def main():
    stats = convert()
    total = Counter()
    print(f'{"dataset":16s} {"split":12s} {"src":>8s} {"written":>8s}  types')
    for (ds, split), cnt in sorted(stats.items()):
        types = {k[5:]: v for k, v in cnt.items() if k.startswith('type_')}
        errs = {k: v for k, v in cnt.items() if k.startswith('error_')}
        print(f'{ds:16s} {split:12s} {cnt["src_records"]:8d} {cnt["written"]:8d}  {types}'
              + (f'  ERRORS: {errs}' if errs else ''))
        total.update(cnt)
    print('TOTAL written:', total['written'], 'errors:', sum(v for k, v in total.items() if k.startswith('error_')))
    (DST / 'convert_stats.json').write_text(json.dumps(
        {f'{ds} | {sp}': dict(cnt) for (ds, sp), cnt in sorted(stats.items())},
        ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
