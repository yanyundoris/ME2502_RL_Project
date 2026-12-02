#!/usr/bin/env python3
"""Download, validate, and extract real non-onehot reference distributions.

Datasets:
  C-Tianyu/S1-Arena (all 16 public test-only domain configs)
  Praveenrajus/jev-bench (four published human-vote configs, all public splits)

Never convert hard labels to artificial soft labels.
Requires: pip install 'huggingface_hub>=0.29' 'pyarrow>=17'
"""
from .paths import data_path, require_empty_output

import argparse
import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

S1_CONFIGS = [
    'basic_cls', 'know', 'social', 'pro', 'ret', 'struct', 'code', 'fore',
    'dialog', 'batch', 'judge', 'safety', 'route', 'step', 'game', 'embodied',
]
JEV_CONFIGS = {
    'go_emotions': ('train', 'validation', 'test'),
    'measuring_hate_speech': ('train', 'validation', 'test'),
    'civil_comments': ('train', 'validation', 'test'),
    'chaosnli': ('test',),
}
JEV_LICENSES = {
    'go_emotions':'apache-2.0', 'measuring_hate_speech':'cc-by-4.0',
    'civil_comments':'cc0-1.0','chaosnli':'cc-by-sa-4.0 (MNLI portion; verify upstream)',
}


def parse_jsonish(obj):
    if obj is None:
        return None
    if isinstance(obj, str):
        try: return json.loads(obj)
        except (json.JSONDecodeError, TypeError): return obj
    return obj


def normalize_distribution(obj, primitive=None):
    """Return (keys, probability_list, error) for list/dict/scalar distribution."""
    obj = parse_jsonish(obj)
    if obj is None:
        return None, None, 'null'
    if isinstance(obj, dict):
        keys = list(obj.keys())
        values = list(obj.values())
        if not values:
            return None, None, 'empty'
    elif isinstance(obj, (list, tuple)):
        keys = [str(i) for i in range(len(obj))]
        values = list(obj)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if primitive not in ('noul', 'boolean', 'bool'):
            return None, None, 'scalar_without_boolean_primitive'
        p = float(obj)
        keys, values = ['false','true'], [1.0-p, p]
    else:
        return None, None, 'bad_type'
    try:
        values = [float(v) for v in values]
    except (ValueError, TypeError):
        return None, None, 'non_numeric'
    if len(values) < 2:
        return None, None, 'fewer_than_two_outcomes'
    if not all(math.isfinite(v) and -1e-8 <= v <= 1.0+1e-8 for v in values):
        return None, None, 'out_of_range'
    values = [min(1.0, max(0.0, v)) for v in values]
    tot = sum(values)
    if abs(tot-1.0) > 0.005:
        return None, None, 'not_normalized'
    return [str(k) for k in keys], [v/tot for v in values], None


def category(values):
    if sum(v > 1e-7 for v in values) == 1 and max(values) >= 1-1e-7:
        return 'onehot'
    return 'nononehot'


def save_jsonl(f, record):
    f.write(json.dumps(record, ensure_ascii=False, separators=(',',':'))+'\n')


def make_files(out):
    d = out/'data'
    d.mkdir(parents=True, exist_ok=True)
    writers = {}
    def emit(kind, name, rec):
        key = (kind, name)
        if key not in writers:
            p = d / (kind+'__'+name+'.jsonl')
            writers[key] = p.open('w', encoding='utf-8')
        save_jsonl(writers[key], rec)
    def close_all():
        for f in writers.values():f.close()
    return emit, close_all


def extract_s1(input_root, emit, stats):
    import pyarrow.parquet as pq
    root = input_root/'s1_arena'
    nfiles = 0
    for cfg in S1_CONFIGS:
        paths=sorted((root/cfg).glob('test-*.parquet'))
        if not paths:
            raise FileNotFoundError(f'Missing S1-Arena {cfg}/test-*.parquet under {root}')
        for path in paths:
            nfiles += 1
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1024):
                for r in batch.to_pylist():
                    src = r.get('task') or r.get('source') or 'unknown'
                    skey = ('S1-Arena',cfg,'test',str(src))
                    stats[skey]['rows'] += 1
                    request = parse_jsonish(r.get('request'))
                    gold = parse_jsonish(r.get('gold'))
                    if not isinstance(gold,dict):
                        stats[skey]['bad_gold']+=1
                        continue
                    questions=(request.get('questions',{}) if isinstance(request,dict) else {})
                    for qname, ans in gold.items():
                        stats[skey]['decisions'] += 1
                        if not isinstance(ans,dict):
                            stats[skey]['hard_only']+=1
                            continue
                        q = questions.get(qname, {})
                        primitive = q.get('type') if isinstance(q,dict) else None
                        rawdist = ans.get('dist')
                        if rawdist is None:
                            stats[skey]['hard_only']+=1
                            continue
                        stats[skey]['dist_present']+=1
                        options, probs, err = normalize_distribution(rawdist,primitive)
                        if err:
                            stats[skey]['invalid_'+err]+=1
                            continue
                        flag = category(probs)
                        stats[skey]['valid_'+flag]+=1
                        # Keep all valid distributions in one file, while strictly separating genuine
                        # nononehot supervision from degenerate onehot dist fields.
                        rec = {
                            'dataset':'C-Tianyu/S1-Arena', 'config':cfg,'split':'test',
                            'id':r.get('id'),'task':r.get('task'),'leaf':r.get('leaf'),
                            'question_key':qname,'primitive':primitive,
                            'state':request.get('state') if isinstance(request,dict) else None,
                            'question':q,'label':ans.get('label'),
                            'distribution':dict(zip(options,probs)),
                            'probability_vector':probs,'options':options,
                            'distribution_kind':flag,
                            'distribution_origin':(
                                'human_votes_100_reported' if 'chaosnli' in str(src).lower()
                                else 'source_supplied_check_upstream'
                            ),
                            'license':r.get('license'),'source':r.get('source'),
                            'source_url':r.get('url'), 'tier':r.get('tier'),
                            'meta':parse_jsonish(r.get('meta')),
                            'training_eligibility':'test_only_do_not_train_for_s1_eval',
                        }
                        emit('s1_all_distributions','all',rec)
                        if flag == 'nononehot':
                            emit('s1_nononehot',cfg,rec)
    print(f'S1-Arena: parsed {nfiles} parquet shard(s)', flush=True)


def extract_jev(input_root, emit, stats):
    root=input_root/'jev_bench'/'data'
    nfiles=0
    for cfg,splits in JEV_CONFIGS.items():
        for split in splits:
            path=root/cfg/f'{split}.jsonl'
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}')
            nfiles+=1
            with path.open(encoding='utf-8') as f:
                for lineno,line in enumerate(f,1):
                    if not line.strip():continue
                    r=json.loads(line)
                    skey=('Praveenrajus/jev-bench',cfg,split,cfg)
                    stats[skey]['rows']+=1
                    stats[skey]['decisions']+=1
                    raw=r.get('soft_label')
                    if raw is None:
                        stats[skey]['hard_only']+=1
                        continue
                    stats[skey]['dist_present']+=1
                    primitive=r.get('primitive') or (parse_jsonish(r.get('question')) or {}).get('type')
                    options,probs,err=normalize_distribution(raw,primitive)
                    if err:
                        stats[skey]['invalid_'+err]+=1
                        continue
                    flag=category(probs)
                    stats[skey]['valid_'+flag]+=1
                    meta=parse_jsonish(r.get('meta'))
                    rec={
                        'dataset':'Praveenrajus/jev-bench','config':cfg,'split':split,
                        'id':r.get('id'),'task':cfg,'primitive':primitive,
                        'state':parse_jsonish(r.get('state')),
                        'question':parse_jsonish(r.get('question')),
                        'label':r.get('label'),
                        'distribution':dict(zip(options,probs)),
                        'probability_vector':probs,'options':options,
                        'distribution_kind':flag,
                        'distribution_origin':'human_rater_distribution_per_dataset_card',
                        'license':(meta or {}).get('license',JEV_LICENSES[cfg]) if isinstance(meta,dict) else JEV_LICENSES[cfg],
                        'source':r.get('source'), 'source_url':f'https://huggingface.co/datasets/Praveenrajus/jev-bench',
                        'meta':meta,
                        'training_eligibility':('train_only_after_license_and_overlap_check' if split=='train' else 'holdout_do_not_train'),
                    }
                    emit('jev_all_distributions','all',rec)
                    if flag=='nononehot':
                        emit('jev_nononehot',f'{cfg}__{split}',rec)
                        if split=='train':
                            emit('jev_nononehot','TRAIN_ONLY',rec)
    print(f'JevBench: parsed {nfiles} JSONL file(s)', flush=True)


def summarize(out,stats,repo_hashes):
    columns=['dataset','config','split','task','rows','decisions','hard_only','dist_present',
             'valid_onehot','valid_nononehot','invalid_total','nononehot_fraction_of_decisions']
    with (out/'stats_by_task.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for (ds,cfg,split,task),cnt in sorted(stats.items()):
            row=dict(dataset=ds,config=cfg,split=split,task=task,
                     rows=cnt['rows'],decisions=cnt['decisions'],hard_only=cnt['hard_only'],
                     dist_present=cnt['dist_present'],valid_onehot=cnt['valid_onehot'],
                     valid_nononehot=cnt['valid_nononehot'],
                     invalid_total=sum(v for k,v in cnt.items() if k.startswith('invalid_')),
                     nononehot_fraction_of_decisions=round(cnt['valid_nononehot']/cnt['decisions'],6) if cnt['decisions'] else None)
            w.writerow(row)
    aggregate=defaultdict(Counter)
    for (ds,cfg,split,task),cnt in stats.items():
        aggregate[(ds,cfg,split)].update(cnt)
    with (out/'stats_by_config_split.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=[x for x in columns if x!='task'])
        w.writeheader()
        for (ds,cfg,split),cnt in sorted(aggregate.items()):
            row=dict(dataset=ds,config=cfg,split=split,
                rows=cnt['rows'],decisions=cnt['decisions'],hard_only=cnt['hard_only'],
                dist_present=cnt['dist_present'],valid_onehot=cnt['valid_onehot'],
                valid_nononehot=cnt['valid_nononehot'],
                invalid_total=sum(v for k,v in cnt.items() if k.startswith('invalid_')),
                nononehot_fraction_of_decisions=round(cnt['valid_nononehot']/cnt['decisions'],6) if cnt['decisions'] else None)
            w.writerow(row)
    total=defaultdict(Counter)
    for (ds,cfg,split),cnt in aggregate.items():
        total[ds].update(cnt)
    summary={
       'verification':'measured_from_downloaded_files','source_revisions':repo_hashes,
       'totals':{ds:dict(cnt) for ds,cnt in total.items()},
       'by_config_split':{
           f'{ds} | {cfg} | {split}':dict(cnt)
           for (ds,cfg,split),cnt in sorted(aggregate.items())
       },
    }
    (out/'stats.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    readme = '''# S1-Arena + JevBench — actual soft-label extraction

Generated by extract_s1_jev_softlabels.py from the downloaded original dataset files.
The output directory records **actual measured counts** in stats.json and CSV files.

- `data/s1_nononehot__<config>.jsonl`: every S1-Arena decision with a valid non-onehot `gold.dist`.
- `data/s1_all_distributions__all.jsonl`: all valid S1-Arena `gold.dist` values, including degenerate one-hot vectors (if any).
- `data/jev_nononehot__<config>__<split>.jsonl`: valid non-onehot distributions in 4 human-vote JevBench configs.
- `data/jev_nononehot__TRAIN_ONLY.jsonl`: **only original JevBench train** non-onehot records, still subject to licensing/overlap checks.
- `data/jev_all_distributions__all.jsonl`: valid soft_label fields, including one-hot degenerates.
- `stats_by_config_split.csv`, `stats_by_task.csv`, `stats.json`: exact audit counts.

## Important provenance cautions

- **`nononehot` is a numerical definition, not a proof of a true event probability or human calibration.**
- S1-Arena official release is **test-only**. Its extracted soft labels must not be mixed into
  training data for evaluation on S1-Arena. Only the ChaosNLI source has explicit provenance
  inferred by name in this script; examine other task/source metadata individually.
- JevBench `civil_comments` uses scalar P(true); this is expanded to [P(false),P(true)].
- JevBench `go_emotions`, `measuring_hate_speech`, `civil_comments`, `chaosnli`
  are from human label/vote sources per its dataset card; some samples may be numerically onehot.
- Some underlying datasets have share-alike/research/noncommercial licensing rules. Verify
  upstream source rights, attribution and de-duplicate against official benchmark splits.
- Number of **requests** differs from number of **decisions** for multi-question S1-Arena rows.

## Definition

A *valid* probability vector has >= 2 outcomes, numeric finite values in [0, 1],
with a probability sum within 0.005 of 1 (tiny rounding discrepancies are normalized).
A *strict non-onehot* soft label has at least two outcomes with mass > 1e-7.
We keep onehot distributions in a separate complete-distribution export, never invent
soft labels from hard `label` values.
'''
    (out/'README.md').write_text(readme,encoding='utf-8')
    print('\nFINAL AUDITED COUNTS (measured):')
    for ds,cnt in total.items():
        print(f'{ds}: requests={cnt["rows"]}, decisions={cnt["decisions"]}, '
              f'valid_nononehot={cnt["valid_nononehot"]}, valid_onehot={cnt["valid_onehot"]}, '
              f'hard_only={cnt["hard_only"]}')
    print('Wrote:',out.resolve())


def download_files(out, no_download):
    root=data_path("benchmark_raw")
    hashes={}
    if no_download:
        return root, hashes
    try:
        from huggingface_hub import hf_hub_download, HfApi
    except ImportError as e:
        raise SystemExit('Please: pip install huggingface_hub pyarrow') from e
    api=HfApi()
    for repo,dirkey,paths in [
        ('C-Tianyu/S1-Arena','s1_arena', [f'{c}/test-00000-of-00001.parquet' for c in S1_CONFIGS]),
        ('Praveenrajus/jev-bench','jev_bench', [f'data/{c}/{s}.jsonl' for c,ss in JEV_CONFIGS.items() for s in ss]),
    ]:
        try:
            revision=api.dataset_info(repo).sha
        except Exception as e:
            raise RuntimeError(f'Cannot fetch dataset metadata for {repo}: {e}') from e
        hashes[repo]=revision
        print(f'Downloading {repo} @ {revision} ({len(paths)} files)',flush=True)
        for i,filename in enumerate(paths,1):
            print(f'  [{i}/{len(paths)}] {filename}',flush=True)
            # local_dir mode preserves repo-relative filenames; captures pinned revision.
            hf_hub_download(repo_id=repo, filename=filename, repo_type='dataset', revision=revision,
                local_dir=root/dirkey)
    return root, hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default=str(data_path("s1_jev")),help='Output directory')
    p.add_argument('--no-download',action='store_true',help='Use already-downloaded original files in OUTPUT/original_downloads')
    args=p.parse_args()
    out=Path(args.output)
    require_empty_output(out)
    input_root,hashes=download_files(out,args.no_download)
    emit,close_all=make_files(out)
    stats=defaultdict(Counter)
    try:
        extract_s1(input_root,emit,stats)
        extract_jev(input_root,emit,stats)
    finally:
        close_all()
    summarize(out,stats,hashes)
    zip_path=out/'softlabels_extracted.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for src in sorted(out.rglob('*')):
            if not src.is_file() or src==zip_path or 'original_downloads' in src.parts:
                continue
            z.write(src,src.relative_to(out))
    print('Packaged filtered labels and audit tables:', zip_path.resolve())


if __name__=='__main__':
    main()
