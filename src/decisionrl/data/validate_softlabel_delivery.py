#!/usr/bin/env python3
"""按《数据构造指南》第 6 节对 datasets_softlabel_delivery/ 做交付前校验：
  - 每行独立解析为 JSON，无重复键，顶层恰为 state/questions/gold
  - questions 与 gold 的问题 ID 完全一致；每个 probabilities 覆盖全部候选，无缺失/多余键
  - 概率为有限数值且 ∈ [0,1]，每个问题概率和=1（容差 1e-6），禁止全零
  - type ∈ {choice, noul, score}；noul 键固定 false/true；score 键为 "0" 起始连续索引且与 criteria 数组等长
  - instructions 非空；choice ≥2 候选；score criteria ≥2 级
  - 问题 ID 符合 <数据集>-<≥6位序号>-<标签> 且全局唯一
输出 validation_report.json 并打印汇总；任何一条不通过即非零退出。
"""
from .paths import data_path

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = data_path("soft_delivery")
ID_RE = re.compile(r'[a-z0-9_]+-\d{6,}-[a-z0-9_]+')


def check_line(line, ids):
    r = json.loads(line)  # 重复键在 json.loads 下静默覆盖，用 object_pairs_hook 检测
    assert set(r) == {'state', 'questions', 'gold'}, 'top keys must be state/questions/gold'
    assert isinstance(r['state'], (str, dict, list)) and r['state'], 'state must be non-empty str/object/array'
    assert isinstance(r['questions'], dict) and isinstance(r['gold'], dict), 'questions/gold must be objects'
    assert set(r['questions']) == set(r['gold']), 'questions/gold id mismatch'
    assert len(r['questions']) >= 1, 'empty questions'
    for qid, q in r['questions'].items():
        assert ID_RE.fullmatch(qid), f'bad id format: {qid}'
        assert qid not in ids, f'duplicate id: {qid}'
        ids.add(qid)
        assert set(q) == {'type', 'instructions', 'criteria'}, f'{qid}: question keys'
        assert isinstance(q['instructions'], str) and q['instructions'].strip(), f'{qid}: empty instructions'
        t, crit = q['type'], q['criteria']
        probs = r['gold'][qid].get('probabilities')
        assert probs is not None and set(r['gold'][qid]) == {'probabilities'}, f'{qid}: gold must contain only probabilities'
        if t == 'choice':
            assert isinstance(crit, dict) and len(crit) >= 2, f'{qid}: choice needs >=2 candidates'
            assert all(isinstance(v, str) and v for v in crit.values()), f'{qid}: empty candidate description'
            assert set(probs) == set(crit), f'{qid}: probability keys != candidate ids'
        elif t == 'noul':
            assert isinstance(crit, dict) and set(crit) == {'false', 'true'}, f'{qid}: noul criteria keys must be false/true'
            assert set(probs) == {'false', 'true'}, f'{qid}: noul probability keys must be false/true'
        elif t == 'score':
            assert isinstance(crit, list) and len(crit) >= 2, f'{qid}: score needs >=2 levels'
            assert all(isinstance(v, str) and v for v in crit), f'{qid}: empty level description'
            assert set(probs) == {str(i) for i in range(len(crit))}, f'{qid}: score keys must be 0..n-1'
        else:
            raise AssertionError(f'{qid}: unknown type {t}')
        vals = list(probs.values())
        assert all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals), f'{qid}: non-finite probability'
        assert all(0.0 <= v <= 1.0 for v in vals), f'{qid}: probability out of [0,1]'
        assert abs(sum(vals) - 1.0) <= 1e-6, f'{qid}: probability sum != 1'
        assert any(v > 0 for v in vals), f'{qid}: all-zero distribution'
    return r


def no_dup_object(pairs):
    keys = [k for k, _ in pairs]
    dupes = [k for k, c in Counter(keys).items() if c > 1]
    if dupes:
        raise AssertionError(f'duplicate JSON keys: {dupes[:3]}')
    return dict(pairs)


def main():
    ids = set()
    per_file = {}
    bad = Counter()
    files = sorted(ROOT.glob("*/*.jsonl"))
    if not files:
        raise SystemExit(f"No JSONL files found in {ROOT}")
    for f in files:
        n = 0
        with f.open(encoding='utf-8') as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                n += 1
                try:
                    json.loads(line, object_pairs_hook=no_dup_object)
                    check_line(line, ids)
                except (AssertionError, json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as e:
                    bad[f'{f.parent.name}/{f.name}:{lineno} {str(e)[:80]}'] += 1
        per_file[f'{f.parent.name}/{f.name}'] = n
    total = sum(per_file.values())
    report = {'files': per_file, 'total_records': total, 'unique_ids': len(ids),
              'failures': dict(bad), 'verdict': 'PASS' if total > 0 and not bad and total == len(ids) else 'FAIL'}
    (ROOT / 'validation_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, n in sorted(per_file.items()):
        print(f'{name:45s} {n:8,d}')
    print(f'\nTOTAL {total:,} 唯一ID {len(ids):,}  失败 {sum(bad.values())}')
    print('VERDICT:', report['verdict'])
    if bad:
        for k in list(bad)[:10]:
            print('  FAIL:', k)
    sys.exit(0 if report['verdict'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
