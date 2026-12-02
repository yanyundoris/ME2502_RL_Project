"""Versioned decision mixtures and deterministic, continuous shuffled cycles."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random

import yaml

DEFAULT_MIX = Path(__file__).parent / 'configs' / 'data_mix_softlabel_v4.yaml'


class UniqueLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError('Duplicate YAML key: ' + str(key))
        result[key] = loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def load_mix(path=DEFAULT_MIX, raw=None):
    raw = Path(path).read_bytes() if raw is None else raw
    cfg = yaml.load(raw, Loader=UniqueLoader)
    if not isinstance(cfg, dict) or set(cfg) != {'version', 'root', 'sampling', 'datasets'}:
        raise ValueError('Expected version, root, sampling and datasets')
    if not isinstance(cfg['version'], str) or not cfg['version']:
        raise ValueError('Missing mixture version')
    if not isinstance(cfg['root'], str) or not Path(cfg['root']).is_absolute():
        raise ValueError('Dataset root must be absolute')
    s = cfg['sampling']
    if (not isinstance(s, dict) or set(s) != {'unit', 'decisions_per_epoch', 'seed', 'strategy'}
            or s['unit'] != 'decision' or s['strategy'] != 'shuffled_cycles'
            or type(s['decisions_per_epoch']) is not int or s['decisions_per_epoch'] <= 0
            or type(s['seed']) is not int or s['seed'] < 0):
        raise ValueError('Invalid decision sampling configuration')
    if not isinstance(cfg['datasets'], dict) or not cfg['datasets']:
        raise ValueError('No datasets configured')
    for name, spec in cfg['datasets'].items():
        if not isinstance(name, str) or not name or '/' in name or name in ('.', '..'):
            raise ValueError('Invalid dataset name')
        if not isinstance(spec, dict) or set(spec) != {'enabled', 'weight', 'path', 'decisions', 'sha256'}:
            raise ValueError('Invalid dataset fields: ' + name)
        w = spec['weight']
        if (type(spec['enabled']) is not bool or type(w) not in (int, float)
                or not math.isfinite(w) or w < 0 or (spec['enabled'] and w <= 0)
                or (not spec['enabled'] and w != 0)):
            raise ValueError('Enabled sources need positive weights; disabled sources need zero: ' + name)
        if type(spec['decisions']) is not int or spec['decisions'] <= 0:
            raise ValueError('Expected positive source decision count: ' + name)
        path = spec['path']
        if not isinstance(path, str) or not path or Path(path).is_absolute() or '..' in Path(path).parts:
            raise ValueError('Source path must be relative to root: ' + name)
        digest = spec['sha256']
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid SHA256: ' + name)
    quotas(cfg)
    return cfg, hashlib.sha256(raw).hexdigest()


def quotas(cfg):
    weights = {n: Decimal(str(v['weight'])) for n, v in cfg['datasets'].items() if v['enabled']}
    if not weights:
        raise ValueError('At least one dataset must be enabled')
    total = cfg['sampling']['decisions_per_epoch']
    exact = {n: total * w / sum(weights.values()) for n, w in weights.items()}
    counts = {n: int(v) for n, v in exact.items()}
    # Largest remainder; YAML order breaks equal remainder ties.
    for n in sorted(weights, key=lambda n: exact[n] - counts[n], reverse=True)[:total - sum(counts.values())]:
        counts[n] += 1
    if any(v == 0 for v in counts.values()):
        raise ValueError('Epoch budget too small to sample every enabled source')
    return counts


def configure_recipe(cfg, mix, digest):
    cfg = dict(cfg)
    run_family = 'E610-CE2-MIX-V1'
    if mix['version'] == 'e610-softlabel-mix-v4':
        run_family = 'E610-CE2-SOFTLABEL-MIX-V4'
    if mix['version'] == 'e610-softlabel-mix-v5-balanced':
        run_family = 'E610-SFT%d-V5-BALANCED' % cfg['epochs']
    cfg.update(version='%s-S%d' % (run_family, mix['sampling']['seed']), data=mix['root'],
               seed=mix['sampling']['seed'], expected_decisions=mix['sampling']['decisions_per_epoch'],
               data_mixture=mix, data_mixture_sha256=digest,
               data_sha256={n: s['sha256'] for n, s in mix['datasets'].items() if s['enabled']},
               runtime_estimate=None)
    return cfg


class MixtureSampler:
    def __init__(self, items, cfg):
        self.items, self.cfg = items, cfg
        self.counts = quotas(cfg)
        self.pools = {n: [] for n in self.counts}
        for i, item in enumerate(items):
            self.pools[item['source']].append(i)
        self.rngs, self.queues, self.positions = {}, {}, {}
        for name, pool in self.pools.items():
            if len(pool) != cfg['datasets'][name]['decisions']:
                raise ValueError('Source decision count changed: ' + name)
            seed = hashlib.sha256(('%d:%s' % (cfg['sampling']['seed'], name)).encode()).digest()
            self.rngs[name] = random.Random(int.from_bytes(seed, 'big'))
            self.queues[name], self.positions[name] = [], 0
        self.epoch = 0

    def next_epoch(self):
        order = []
        for name, count in self.counts.items():
            for _ in range(count):
                if self.positions[name] == len(self.queues[name]):
                    self.queues[name] = self.pools[name].copy()
                    self.rngs[name].shuffle(self.queues[name])
                    self.positions[name] = 0
                order.append(self.queues[name][self.positions[name]])
                self.positions[name] += 1
        random.Random(self.cfg['sampling']['seed'] + self.epoch).shuffle(order)
        self.epoch += 1
        return order

    def manifest(self, order):
        sources = {}
        for name, count in self.counts.items():
            selected = [i for i in order if self.items[i]['source'] == name]
            unique = len(set(selected))
            sources[name] = dict(decisions=count, unique_decisions=unique, repeated_draws=count - unique,
                                 source_decisions=len(self.pools[name]), exposure=count / len(self.pools[name]),
                                 tokens=sum(len(self.items[i]['ids']) for i in selected),
                                 types=dict(Counter(str(self.items[i]['qtype']) for i in selected)))
        uids = [self.items[i]['uid'] for i in order]
        digest = hashlib.sha256(json.dumps(uids, separators=(',', ':')).encode()).hexdigest()
        return dict(epoch=self.epoch, sources=sources, decisions=len(order),
                    tokens=sum(v['tokens'] for v in sources.values()), sequence_sha256=digest, uids=uids)
