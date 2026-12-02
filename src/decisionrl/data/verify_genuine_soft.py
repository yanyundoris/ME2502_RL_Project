#!/usr/bin/env python3
"""验证 datasets_softlabels/ 全部是"真正的软标签"：
逐条检查 gold.probabilities，按 max 概率分桶，识别冒充软标签的分布：
  - onehot        : max == 1.0（不应存在，提取阶段已过滤）
  - eps_smoothing : 0.999 <= max < 1.0（典型如 0.9999/0.0001 面板平滑）
  - near_onehot   : 0.99  <= max < 0.999（可疑）
  - borderline    : 0.95  <= max < 0.99（弱软标签）
  - genuine_soft  : max < 0.95（明确的概率分布）
输出报告到 verify_soft_report.json 并打印汇总表。
"""
from .paths import data_path

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = data_path("soft_delivery")


def bucket(mx):
    if mx >= 1.0 - 1e-12:
        return 'onehot'
    if mx >= 0.999:
        return 'eps_smoothing'
    if mx >= 0.99:
        return 'near_onehot'
    if mx >= 0.95:
        return 'borderline'
    return 'genuine_soft'


def main():
    per = defaultdict(Counter)          # (ds, split) -> bucket counts
    types = defaultdict(Counter)        # (ds, split, bucket) -> type counts
    examples = defaultdict(list)        # bucket -> 示例（最多3条）
    for f in sorted(ROOT.glob('*/*.jsonl')):
        ds = f.parent.name
        split = f.name.replace('_soft.jsonl', '')
        for line in f.open(encoding='utf-8'):
            r = json.loads(line)
            qid, q = next(iter(r['questions'].items()))
            probs = r['gold'][qid]['probabilities']
            mx = max(probs.values())
            b = bucket(mx)
            per[(ds, split)][b] += 1
            types[(ds, split, b)][q['type']] += 1
            if b in ('onehot', 'eps_smoothing') and len(examples[b]) < 3:
                examples[b].append({'file': f'{ds}/{split}', 'id': qid, 'probs': probs})
    report = {'buckets': {}, 'examples': dict(examples)}
    grand = Counter()
    print(f'{"dataset":15s} {"split":12s} {"total":>7s} {"genuine":>7s} {"0.95-0.99":>9s} '
          f'{"0.99-0.999":>10s} {">=0.999":>8s} {"onehot":>6s}   genuine%')
    for (ds, split), cnt in sorted(per.items()):
        tot = sum(cnt.values())
        grand.update(cnt)
        report['buckets'][f'{ds} | {split}'] = dict(cnt)
        print(f'{ds:15s} {split:12s} {tot:7,d} {cnt["genuine_soft"]:7,d} {cnt["borderline"]:9,d} '
              f'{cnt["near_onehot"]:10,d} {cnt["eps_smoothing"]:8,d} {cnt["onehot"]:6,d}   '
              f'{cnt["genuine_soft"]/tot*100:5.1f}%')
    tot = sum(grand.values())
    if not tot:
        raise SystemExit(f"No soft-label records found in {ROOT}")
    print(f'{"TOTAL":29s} {tot:7,d} {grand["genuine_soft"]:7,d} {grand["borderline"]:9,d} '
          f'{grand["near_onehot"]:10,d} {grand["eps_smoothing"]:8,d} {grand["onehot"]:6,d}   '
          f'{grand["genuine_soft"]/tot*100:5.1f}%')
    # 可疑桶的题型构成
    sus = Counter()
    for (ds, split, b), cnt in types.items():
        if b in ('onehot', 'eps_smoothing', 'near_onehot'):
            sus.update(cnt)
    print('\n可疑分布（max>=0.99）的题型构成:', dict(sus))
    (ROOT / 'verify_soft_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n报告已写入 verify_soft_report.json')


if __name__ == '__main__':
    main()
