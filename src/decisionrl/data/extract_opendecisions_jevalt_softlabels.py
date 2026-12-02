#!/usr/bin/env python3
"""Extract real non-onehot soft labels from:
  jgeuter/OpenDecisions   (target_probs when present, else 3-model panel mean)
  mertkayacs/jevalt-data  (targets.<q>.dist; de/en/tr x train/valid/calib)
  mertkayacs/jevalt-bench (targets.<q>.dist; de/en/tr x test / test-fix)

Writes directly into ./soft_label_benchmark/{opendecisions,jevalt_data,jevalt_bench}/.
Never convert hard labels to artificial soft labels.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

from extract_s1_jev_softlabels import normalize_distribution, category

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'soft_label_benchmark'


def save_jsonl(f, record):
    f.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')


def extract_opendecisions(stats):
    writers = {}
    path = ROOT / 'original_downloads/jgeuter/opendecisions.jsonl'
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get('question') or {}
            primitive = q.get('type')
            skey = ('jgeuter/OpenDecisions', r.get('family') or 'unknown')
            stats[skey]['rows'] += 1
            stats[skey]['decisions'] += 1
            if r.get('target_probs') is not None:
                raw, origin = r['target_probs'], 'target_probs_field'
            else:
                panel = r.get('panel') or {}
                labels, mean = r.get('labels'), panel.get('mean')
                raw = dict(zip(labels, mean)) if labels and mean else None
                origin = 'model_panel_mean_3_models_status_' + str(panel.get('status'))
            options, probs, err = normalize_distribution(raw, primitive)
            if err:
                stats[skey]['invalid_' + err] += 1
                continue
            flag = category(probs)
            stats[skey]['valid_' + flag] += 1
            if flag != 'nononehot':
                continue
            rec = {
                'dataset': 'jgeuter/OpenDecisions', 'config': 'default', 'split': 'unspecified',
                'id': r.get('id'), 'task': r.get('family'), 'primitive': primitive,
                'state': r.get('state'), 'question': q, 'label': r.get('expected'),
                'distribution': dict(zip(options, probs)),
                'probability_vector': probs, 'options': options,
                'distribution_kind': flag, 'distribution_origin': origin,
                'license': (r.get('provenance') or {}).get('license', 'CC BY-SA 4.0'),
                'source': (r.get('provenance') or {}).get('source'),
                'source_url': 'https://huggingface.co/datasets/jgeuter/OpenDecisions',
                'use_case': r.get('use_case'), 'topic': r.get('topic'), 'tier': r.get('tier'),
                'language': r.get('language'), 'trap_answer': r.get('trap_answer'),
                'training_eligibility': 'check_license_cc_by_sa',
            }
            wkey = 'all'
            if wkey not in writers:
                writers[wkey] = (OUT / 'opendecisions/all.jsonl').open('w', encoding='utf-8')
            save_jsonl(writers[wkey], rec)
    for f in writers.values():
        f.close()


def extract_jevalt(repo, subdir, files, stats):
    writers = {}
    for rel, name in files:
        path = ROOT / 'original_downloads/mertkayacs' / rel
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}')
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                questions = r.get('questions') or {}
                skey = (repo, name)
                stats[skey]['rows'] += 1
                for qname, ans in (r.get('targets') or {}).items():
                    stats[skey]['decisions'] += 1
                    q = questions.get(qname) or {}
                    primitive = q.get('type')
                    raw = ans.get('dist') if isinstance(ans, dict) else None
                    options, probs, err = normalize_distribution(raw, primitive)
                    if err:
                        stats[skey]['invalid_' + err] += 1
                        continue
                    flag = category(probs)
                    stats[skey]['valid_' + flag] += 1
                    if flag != 'nononehot':
                        continue
                    rec = {
                        'dataset': repo, 'config': r.get('lang'), 'split': r.get('split', name),
                        'id': r.get('id'), 'task': qname, 'question_key': qname,
                        'primitive': primitive,
                        'state': r.get('state'), 'question': q,
                        'label': ans.get('label'),
                        'distribution': dict(zip(options, probs)),
                        'probability_vector': probs, 'options': options,
                        'distribution_kind': flag,
                        'distribution_origin': 'source_supplied_dist_llm_generated_with_abstain',
                        'license': r.get('license', 'apache-2.0'), 'source': r.get('source'),
                        'source_url': f'https://huggingface.co/datasets/{repo}',
                        'tags': r.get('tags'), 'abstain': r.get('abstain'),
                        'training_eligibility': (
                            'train_ok_apache2' if name.endswith('train')
                            else 'holdout_do_not_train'),
                    }
                    if name not in writers:
                        writers[name] = (OUT / subdir / f'{name}.jsonl').open('w', encoding='utf-8')
                    save_jsonl(writers[name], rec)
    for f in writers.values():
        f.close()


def main():
    for d in ('opendecisions', 'jevalt_data', 'jevalt_bench'):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    stats = defaultdict(Counter)
    extract_opendecisions(stats)
    extract_jevalt(
        'mertkayacs/jevalt-data', 'jevalt_data',
        [(f'data/{l}/{s}.jsonl', f'{l}__{s}')
         for l in ('de', 'en', 'tr') for s in ('train', 'valid', 'calib')], stats)
    extract_jevalt(
        'mertkayacs/jevalt-bench', 'jevalt_bench',
        [(f'data/{l}/test.jsonl', f'{l}__test') for l in ('de', 'en', 'tr')]
        + [(f'data/{l}/test-fix-{l}.jsonl', f'{l}__test_fix') for l in ('de', 'en', 'tr')], stats)

    summary = {
        'verification': 'measured_from_downloaded_files',
        'source_revisions': {
            'jgeuter/OpenDecisions': 'ff0b640be2',
            'mertkayacs/jevalt-data': 'b168ce495b',
            'mertkayacs/jevalt-bench': '82da0ec503',
        },
        'by_source': {
            f'{ds} | {cfg}': dict(cnt) for (ds, cfg), cnt in sorted(stats.items())},
    }
    (OUT / 'stats_new_sources.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nFINAL AUDITED COUNTS (measured):')
    total = defaultdict(Counter)
    for (ds, cfg), cnt in stats.items():
        total[ds].update(cnt)
    for ds, cnt in total.items():
        print(f'{ds}: rows={cnt["rows"]}, decisions={cnt["decisions"]}, '
              f'valid_nononehot={cnt["valid_nononehot"]}, valid_onehot={cnt["valid_onehot"]}')


if __name__ == '__main__':
    main()
