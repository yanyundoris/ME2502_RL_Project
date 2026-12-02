"""Strict, untruncated inputs for the one-stage EuroBERT experiment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from laya.common import QTYPES, encode_text, render_options, serialize_state
from laya.eurobert import save_encoder
from research.training.eurobert.capture import write_json
from safetensors.torch import save_file
from laya.train import target_from_gold, to_internal


def save_checkpoint(model, tok, cfg, directory):
    directory.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(weights, str(directory / 'model.safetensors.tmp'))
    (directory / 'model.safetensors.tmp').replace(directory / 'model.safetensors')
    if cfg.get("backbone") == "eurobert":
        save_encoder(model, directory / "encoder")
    else:
        model.encoder.config.save_pretrained(directory / "encoder")
    tok.save_pretrained(directory / 'tokenizer')
    write_json(directory / 'rl_agent_config.json', cfg)


def full_head(tok, q):
    ids = [tok.cls_token_id] + encode_text(
        tok, '%s question: %s' % (q['t'], str(q['ins']).replace(tok.mask_token, ' ')),
        add_special_tokens=False, truncation=False)['input_ids'] + [tok.sep_token_id]
    markers, options = [], []
    for text in render_options(q):
        option = encode_text(tok, ' ' + text.replace(tok.mask_token, ' '),
                             add_special_tokens=False, truncation=False)['input_ids']
        options.append(tuple(option))
        markers.append(len(ids))
        ids.extend([tok.mask_token_id] + option)
    if not options or len(set(options)) != len(options):
        raise ValueError('Empty or indistinguishable full candidates; no data silently skipped')
    return np.asarray(ids + [tok.sep_token_id], dtype=np.int32), markers


def strict_target(q, gold):
    keys = (list(q['crit']) if q['t'] == 'choice' else
            ['false', 'true'] if q['t'] == 'noul' else [str(i) for i in range(len(q['crit']))])
    probabilities = gold['probabilities']
    if set(map(str, probabilities)) != set(map(str, keys)):
        raise ValueError('Gold keys must exactly match the candidates')
    vals = np.asarray(list(probabilities.values()), dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any() or not np.isclose(vals.sum(), 1., atol=1e-5):
        raise ValueError('Gold must be a finite, nonnegative, normalized distribution')
    return target_from_gold(q, gold)


def stats(values):
    a = np.asarray(values, dtype=np.int64)
    return dict(min=int(a.min()), max=int(a.max()), mean=float(a.mean()), total=int(a.sum()),
                p50=float(np.quantile(a, .5)), p90=float(np.quantile(a, .9)),
                p95=float(np.quantile(a, .95)), p99=float(np.quantile(a, .99)))


def load_data(tok, root, sources):
    started = time.monotonic()
    items, audit, head_cache = [], {}, {}
    for name in sources:
        path = Path(root) / sources[name]['path']
        row_index = -1
        digest = hashlib.sha256()
        lengths, heads, states, candidates, types = [], [], [], [], Counter()
        state_hashes, decisions = Counter(), 0
        with path.open('rb') as f:
            for row_index, raw in enumerate(f):
                digest.update(raw)
                if not raw.strip():
                    raise ValueError('Blank source row: %s:%d' % (name, row_index))
                row = json.loads(raw)
                if not row.get('questions') or set(row['questions']) != set(row.get('gold', {})):
                    raise ValueError('Missing or extra questions/gold: %s:%d' % (name, row_index))
                state_text = serialize_state(row['state']).replace(tok.mask_token, ' ')
                if not state_text.strip():
                    raise ValueError('Empty state: %s:%d' % (name, row_index))
                state_hash = hashlib.sha256(state_text.encode()).hexdigest()
                state_hashes[state_hash] += 1
                state_ids = np.asarray(encode_text(tok, state_text, add_special_tokens=False,
                                                   truncation=False)['input_ids'], dtype=np.int32)
                for qid, question in row['questions'].items():
                    key = json.dumps(question, ensure_ascii=False)
                    if key not in head_cache:
                        q = to_internal(qid, question)
                        head, markers = full_head(tok, q)
                        head_cache[key] = (q, head, markers)
                    q, head, markers = head_cache[key]
                    try:
                        target = strict_target(q, row['gold'][qid])
                    except Exception as exc:
                        raise ValueError('%s row %d question %s: %s' % (name, row_index, qid, exc)) from exc
                    ids = np.concatenate((head, state_ids, np.asarray([tok.sep_token_id], dtype=np.int32)))
                    items.append(dict(ids=ids, markers=markers, qtype=QTYPES[q['t']], target=target,
                                      uid='%s:%d:%s' % (name, row_index, qid), source=name, row=row_index,
                                      state_hash=state_hash))
                    lengths.append(len(ids)); heads.append(len(head)); states.append(len(state_ids))
                    candidates.append(len(markers)); types[q['t']] += 1; decisions += 1
        if not decisions:
            raise ValueError('Empty dataset: ' + name)
        if decisions != sources[name]['decisions'] or digest.hexdigest() != sources[name]['sha256']:
            raise ValueError('Frozen source count or SHA256 changed: ' + name)
        audit[name] = dict(rows=row_index + 1, decisions=decisions, sha256=digest.hexdigest(),
                           lengths=stats(lengths), head=stats(heads), state=stats(states),
                           candidates=stats(candidates), types=dict(types),
                           above_8192=sum(n > 8192 for n in lengths),
                           repeated_state_rows=sum(n - 1 for n in state_hashes.values()))
        print(json.dumps(dict(dataset=name, **audit[name]), ensure_ascii=False), flush=True)
    audit['total'] = dict(decisions=len(items), tokens=sum(len(it['ids']) for it in items),
                          maximum=max(len(it['ids']) for it in items), skipped=0, truncated=0,
                          seconds=time.monotonic() - started,
                          initialization='/aoss-b-data/model/EuroBERT-610m',
                          source_revision='c5e71564c80176f7a9ac85a94749be86074bbc55',
                          max_len=None, head_max_len=None, candidate_max_len=None)
    return items, audit
