"""CPU checks for mixture quotas, cycling, source exclusion and reproducibility."""
import copy
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.training.eurobert.data import load_data
from research.training.eurobert.mixing import MixtureSampler, configure_recipe, load_mix, quotas
from research.training.eurobert.scripts.train_ce2 import CONFIG, plan, validate_config

default, default_digest = load_mix()
assert default['version'] == 'e610-softlabel-mix-v4'
counts = quotas(default)
for language in ('en', 'de', 'tr'):
    assert counts['jevalt_' + language] == 13000
for task in ('go_emotions', 'civil_comments', 'measuring_hate_speech', 'wanli'):
    assert counts[task] == 5000
assert counts['emotion'] == 12000
assert counts['minojev_other'] == 16579
assert sum(counts.values()) == 120000
default_cfg = configure_recipe(json.loads(CONFIG.read_text()), default, default_digest)
assert default_cfg['version'] == 'E610-CE2-SOFTLABEL-MIX-V4-S0'
assert plan(default_cfg)['total_updates'] == 3750
# Synthetic pools exercise cycling without depending on a historical recipe.
mix = copy.deepcopy(default)
mix['sampling']['decisions_per_epoch'] = 60
mix['datasets'] = {name: dict(enabled=enabled, weight=weight, decisions=count,
    path=name + '.jsonl', sha256='0' * 64) for name, enabled, weight, count in [
    ('large', True, 40, 120), ('medium', True, 20, 20), ('small', True, 15, 9),
    ('tiny', True, 5, 3), ('repeat', True, 20, 6), ('disabled', False, 0, 1)]}
assert quotas(mix) == dict(large=24, medium=12, small=9, tiny=3, repeat=12)
cfg = configure_recipe(json.loads(CONFIG.read_text()), mix, default_digest)
validate_config(cfg)
assert plan(cfg)['total_updates'] == 2 and plan(cfg)['tail_decisions'] == 60
assert 'disabled' not in cfg['data_sha256']
items = []
for name, spec in mix['datasets'].items():
    if spec['enabled']:
        items.extend(dict(source=name, uid='%s:%d' % (name, i), ids=[1, 2], qtype=0)
                     for i in range(spec['decisions']))
a, b = MixtureSampler(items, mix), MixtureSampler(items, mix)
seen_ag = set()
for epoch in range(5):
    order = a.next_epoch()
    assert order == b.next_epoch() and len(order) == 60
    manifest = a.manifest(order)
    assert manifest['tokens'] == 120
    assert manifest['sources']['repeat']['unique_decisions'] == 6
    assert manifest['sources']['repeat']['repeated_draws'] == 6
    ag = {i for i in order if items[i]['source'] == 'large'}
    assert len(ag) == 24 and not (ag & seen_ag)
    seen_ag.update(ag)
assert len(seen_ag) == 120
changed = copy.deepcopy(mix)
changed['sampling']['seed'] = 1
assert MixtureSampler(items, changed).next_epoch() != MixtureSampler(items, mix).next_epoch()
small = copy.deepcopy(mix)
small['sampling']['decisions_per_epoch'] = 7
small['datasets'] = {n: dict(v, weight=1) for n, v in mix['datasets'].items() if v['enabled']}
assert list(quotas(small).values()) == [2, 2, 1, 1, 1]

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'mix.yaml'
    for mutate in [lambda c: c['datasets']['large'].update(weight=-1),
                   lambda c: c['datasets']['large'].update(weight=float('nan')),
                   lambda c: c['datasets']['disabled'].update(weight=1),
                   lambda c: c['sampling'].update(decisions_per_epoch=1),
                   lambda c: c['sampling'].update(seed=True),
                   lambda c: c['datasets']['large'].update(path='../escape'),
                   lambda c: c.update(datasets={})]:
        invalid = copy.deepcopy(mix)
        mutate(invalid)
        path.write_text(json.dumps(invalid))
        try:
            load_mix(path)
            raise AssertionError('Invalid mixture accepted')
        except ValueError:
            pass
    path.write_text('version: one\nversion: two\n')
    try:
        load_mix(path)
        raise AssertionError('Duplicate key accepted')
    except ValueError:
        pass
    # Exercise the real loader with only one selected path. No CLINC file exists.
    row = {'state': 'hello', 'questions': {'q': {'type': 'choice', 'instructions': 'choose',
           'criteria': {'a': 'one', 'b': 'two'}}},
           'gold': {'q': {'probabilities': {'a': 1., 'b': 0.}}}}
    raw = (json.dumps(row) + '\n').encode()
    (Path(tmp) / 'tiny.jsonl').write_bytes(raw)
    import hashlib
    spec = {'tiny': dict(path='tiny.jsonl', decisions=1, sha256=hashlib.sha256(raw).hexdigest())}
    class Tokenizer:
        cls_token_id, sep_token_id, mask_token_id, mask_token = 1, 2, 3, '[MASK]'
        def __call__(self, text, **kwargs):
            return {'input_ids': [ord(c) + 4 for c in text]}
    loaded, audit = load_data(Tokenizer(), tmp, spec)
    assert len(loaded) == 1 and set(audit) == {'tiny', 'total'}
    spec['tiny']['sha256'] = '0' * 64
    try:
        load_data(Tokenizer(), tmp, spec)
        raise AssertionError('Changed source accepted')
    except ValueError:
        pass
print('PASS exact quotas, continuous coverage, oversampling, seeds, exclusions, validation and schedule')
