"""CPU-only recipe/schedule/checkpoint tests; no training data or CUDA required."""
import json
import math
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.training.eurobert.scripts.train_ce2 import CONFIG, plan, validate_config
from research.training.eurobert.runtime import lr_factor, save_state
from research.training.eurobert.packing import update_windows
from research.training.eurobert.mixing import configure_recipe, load_mix

mix, digest = load_mix()
cfg = configure_recipe(json.loads(CONFIG.read_text()), mix, digest)
validate_config(cfg)
try:
    validate_config(dict(cfg, logger='wandb'))
    raise AssertionError('Unsupported logger accepted')
except ValueError:
    pass
assert set(cfg['data_sha256']) == {n for n, v in mix['datasets'].items() if v['enabled']}
info = plan(cfg)
assert cfg['epochs'] == 2 and cfg['pack_tokens'] == 8192
assert info['total_updates'] == 2 * math.ceil(120000 / cfg['batch_decisions'])
assert info['tail_decisions'] == 0
assert cfg['max_len'] is cfg['head_max_len'] is cfg['candidate_max_len'] is None
assert cfg['logger'] == 'local_jsonl' and cfg['head_lr'] == 4 * cfg['encoder_lr']
warmup = cfg['warmup_updates']
factors = [lr_factor(i, info['total_updates'], warmup, cfg['min_lr_ratio'])
           for i in range(info['total_updates'])]
assert factors[0] == 1 / warmup and factors[warmup - 1] == factors[warmup] == 1.
assert abs(factors[-1] - cfg['min_lr_ratio']) < 1e-12
assert all(a <= b for a, b in zip(factors[:warmup - 1], factors[1:warmup]))
assert all(a >= b for a, b in zip(factors[warmup:], factors[warmup + 1:]))
for _ in range(2):
    windows = list(update_windows(list(range(120000)), cfg['batch_decisions']))
    assert len(windows) == info['updates_per_epoch'] and len(windows[-1]) == 64
    assert [i for w in windows for i in w] == list(range(120000))
model = torch.nn.Linear(2, 1)
opt = torch.optim.AdamW(model.parameters(), lr=cfg['encoder_lr'])
x = torch.ones(3, 2)
model(x).square().mean().backward(); opt.step(); opt.zero_grad(set_to_none=True)
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / 'epoch-1.pt'
    save_state(path, model, opt, cfg, {'total': {'decisions': 120000}}, 1, info['updates_per_epoch'])
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['completed_epochs'] == 1 and saved['completed_updates'] == info['updates_per_epoch']
    restored = torch.nn.Linear(2, 1)
    restored.load_state_dict(saved['model'])
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=cfg['encoder_lr'])
    restored_opt.load_state_dict(saved['optimizer'])
    for m, o in [(model, opt), (restored, restored_opt)]:
        m(x).square().mean().backward(); o.step()
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    try:
        save_state(path, model, opt, cfg, {}, 2, info['total_updates'])
        raise AssertionError('Checkpoint overwrite was allowed')
    except FileExistsError:
        pass
assert not torch.cuda.is_initialized()
print('PASS two-epoch plan, schedule boundaries, full coverage and atomic checkpoint roundtrip; CPU only')

# The numbered single-epoch recipe has its own complete schedule and saved metadata.
v5_mix, v5_digest = load_mix(CONFIG.parent / 'data_mix_softlabel_v5.yaml')
v5 = configure_recipe(json.loads((CONFIG.parent / 'sft1_v5_config.json').read_text()), v5_mix, v5_digest)
validate_config(v5)
assert v5['version'] == 'E610-SFT1-V5-BALANCED-S0'
assert plan(v5)['total_updates'] == 1875 and v5['epochs'] == 1
assert v5['encoder_lr'] == 1.25e-5 and v5['head_lr'] == 5e-5
assert lr_factor(0, 1875, 188, .1) == 1 / 188
assert lr_factor(187, 1875, 188, .1) == 1
assert abs(lr_factor(1874, 1875, 188, .1) - .1) < 1e-12
from research.training.eurobert.mixing import quotas
counts = quotas(v5_mix)
assert sum(counts.values()) == 120000
assert all(n <= min(30000, v5_mix['datasets'][k]['decisions']) for k, n in counts.items())
for invalid in (0, 3, True, 1.5):
    try:
        validate_config(dict(v5, epochs=invalid))
        raise AssertionError('Invalid epoch count accepted')
    except ValueError:
        pass
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / 'epoch-1.pt'
    save_state(path, model, opt, v5, {}, 1, 1875)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config']['epochs'] == saved['completed_epochs'] == 1
    assert saved['completed_updates'] == 1875
print('PASS v5 single-epoch quotas, schedule, validation and checkpoint metadata')
