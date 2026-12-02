#!/usr/bin/env python3
"""Extract real non-onehot reference distributions from:
  zeredy879/minojev-data  (teacher distributions; general/maze/synth splits)
  RPorcedda/Sys1Cal-v1    (gold_distribution; binary + parallel_primitives configs)

Never convert hard labels to artificial soft labels.
Expects originals already downloaded under ./original_downloads/
(see download step in README_minojev_sys1cal_extraction.md).
"""
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from extract_s1_jev_softlabels import normalize_distribution, category

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'minojev_sys1cal_softlabels'
MINOJEV_FILES = (
    [(f'general/{s}.jsonl', 'general', s) for s in ('train', 'dev', 'test', 'ood')]
    + [(f'maze/{s}.jsonl', 'maze', s) for s in ('train', 'dev', 'test')]
    + [(f'synth/{s}.jsonl', 'synth', s) for s in ('train', 'dev', 'test')]
)
SYS1CAL_FILES = [
    ('data/v0.1.0_tiny_cleanvars_binary.jsonl', 'binary'),
    ('data/v0.1.0_tiny_cleanvars_parallel_primitives.jsonl', 'parallel_primitives'),
]


def save_jsonl(f, record):
    f.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')


def make_files(out):
    d = out / 'data'
    d.mkdir(parents=True, exist_ok=True)
    writers = {}

    def emit(kind, name, rec):
        key = (kind, name)
        if key not in writers:
            writers[key] = (d / (kind + '__' + name + '.jsonl')).open('w', encoding='utf-8')
        save_jsonl(writers[key], rec)

    def close_all():
        for f in writers.values():
            f.close()

    return emit, close_all


def extract_minojev(emit, stats):
    root = ROOT / 'original_downloads' / 'zeredy879'
    for rel, group, split in MINOJEV_FILES:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}')
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                src = r.get('source') or group
                skey = ('zeredy879/minojev-data', group, split, str(src))
                stats[skey]['rows'] += 1
                questions = r.get('questions') or {}
                teacher = r.get('teacher') or {}
                gold = r.get('gold') or {}
                for qname, dist in teacher.items():
                    stats[skey]['decisions'] += 1
                    q = questions.get(qname) or {}
                    primitive = q.get('type')
                    options, probs, err = normalize_distribution(dist, primitive)
                    if err:
                        stats[skey]['invalid_' + err] += 1
                        continue
                    flag = category(probs)
                    stats[skey]['valid_' + flag] += 1
                    rec = {
                        'dataset': 'zeredy879/minojev-data', 'config': group, 'split': split,
                        'id': r.get('id'), 'task': str(src), 'question_key': qname,
                        'primitive': primitive,
                        'state': r.get('state'), 'question': q, 'label': gold.get(qname),
                        'distribution': dict(zip(options, probs)),
                        'probability_vector': probs, 'options': options,
                        'distribution_kind': flag,
                        'distribution_origin': 'synthetic_teacher_by_construction',
                        'license': r.get('license', 'mit'), 'source': r.get('source'),
                        'source_url': 'https://huggingface.co/datasets/zeredy879/minojev-data',
                        'training_eligibility': (
                            'train_ok_license_mit' if split == 'train' else 'holdout_do_not_train'),
                    }
                    emit('minojev_all_distributions', 'all', rec)
                    if flag == 'nononehot':
                        emit('minojev_nononehot', f'{group}__{split}', rec)
        print(f'minojev {rel}: done', flush=True)


def extract_sys1cal(emit, stats):
    root = ROOT / 'original_downloads' / 'RPorcedda'
    for rel, cfg in SYS1CAL_FILES:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}')
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                skey = ('RPorcedda/Sys1Cal-v1', cfg, 'test', r.get('family') or 'unknown')
                stats[skey]['rows'] += 1
                stats[skey]['decisions'] += 1
                options, probs, err = normalize_distribution(r.get('gold_distribution'), 'choice')
                if err:
                    stats[skey]['invalid_' + err] += 1
                    continue
                flag = category(probs)
                stats[skey]['valid_' + flag] += 1
                rec = {
                    'dataset': 'RPorcedda/Sys1Cal-v1', 'config': cfg, 'split': 'test',
                    'id': r.get('instance_id'), 'task': r.get('family'),
                    'primitive': 'noul/choice/score' if cfg == 'parallel_primitives' else 'choice',
                    'state': r.get('state'), 'question': r.get('queries') or r.get('prompt'),
                    'label': r.get('gold_argmax'),
                    'distribution': dict(zip(options, probs)),
                    'probability_vector': probs, 'options': options,
                    'distribution_kind': flag,
                    'distribution_origin': 'exact_gold_by_construction',
                    'license': 'mit', 'source': r.get('family'),
                    'source_url': 'https://huggingface.co/datasets/RPorcedda/Sys1Cal-v1',
                    'latent_instance_id': r.get('latent_instance_id'),
                    'representation': r.get('representation'),
                    'probability_band': r.get('probability_band'),
                    'training_eligibility': 'benchmark_test_only_do_not_train',
                }
                emit('sys1cal_all_distributions', 'all', rec)
                if flag == 'nononehot':
                    emit('sys1cal_nononehot', cfg, rec)
        print(f'sys1cal {cfg}: done', flush=True)


def summarize(out, stats):
    columns = ['dataset', 'config', 'split', 'task', 'rows', 'decisions', 'dist_present',
               'valid_onehot', 'valid_nononehot', 'invalid_total',
               'nononehot_fraction_of_decisions']
    with (out / 'stats_by_task.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for (ds, cfg, split, task), cnt in sorted(stats.items()):
            w.writerow(dict(
                dataset=ds, config=cfg, split=split, task=task,
                rows=cnt['rows'], decisions=cnt['decisions'],
                dist_present=cnt['dist_present'],
                valid_onehot=cnt['valid_onehot'], valid_nononehot=cnt['valid_nononehot'],
                invalid_total=sum(v for k, v in cnt.items() if k.startswith('invalid_')),
                nononehot_fraction_of_decisions=(
                    round(cnt['valid_nononehot'] / cnt['decisions'], 6) if cnt['decisions'] else None)))
    total = defaultdict(Counter)
    for (ds, cfg, split, task), cnt in stats.items():
        total[ds].update(cnt)
    summary = {
        'verification': 'measured_from_downloaded_files',
        'source_revisions': {'zeredy879/minojev-data': 'a562314997', 'RPorcedda/Sys1Cal-v1': '103602309f'},
        'totals': {ds: dict(cnt) for ds, cnt in total.items()},
        'by_config_split_task': {
            f'{ds} | {cfg} | {split} | {task}': dict(cnt)
            for (ds, cfg, split, task), cnt in sorted(stats.items())
        },
    }
    (out / 'stats.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nFINAL AUDITED COUNTS (measured):')
    for ds, cnt in total.items():
        print(f'{ds}: requests={cnt["rows"]}, decisions={cnt["decisions"]}, '
              f'valid_nononehot={cnt["valid_nononehot"]}, valid_onehot={cnt["valid_onehot"]}')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    emit, close_all = make_files(OUT)
    stats = defaultdict(Counter)
    try:
        extract_minojev(emit, stats)
        extract_sys1cal(emit, stats)
    finally:
        close_all()
    summarize(OUT, stats)
    zip_path = OUT / 'softlabels_extracted.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for src in sorted(OUT.rglob('*')):
            if src.is_file() and src != zip_path:
                z.write(src, src.relative_to(OUT))
    print('Packaged:', zip_path)


if __name__ == '__main__':
    main()
