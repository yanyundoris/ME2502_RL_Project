"""CPU regression for pure RL gradients, masked candidates and update accounting."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from laya.train import TrainConfig, soft_ce_loss, training_loss
from research.training.eurobert.scripts.train_rlonly import rl_only, run_update
from research.training.eurobert.packing import update_windows


torch.set_num_threads(2)
torch.manual_seed(123)
mask = torch.tensor([[True, True, False], [True, True, True], [True, True, False]])
y = torch.tensor([[.2, .8, 0.], [.1, .3, .6], [.7, .3, 0.]])
types = torch.tensor([0, 2, 1])
x = torch.randn(3, 3, requires_grad=True)
for sigma in (.4, .1):
    torch.manual_seed(42)
    pure, diag = rl_only(x, y, mask, types, sigma)
    grad = torch.autograd.grad(pure, x)[0]
    torch.manual_seed(42)
    reference = training_loss(TrainConfig(objective="rlcd"), x, y, mask, types, sigma)
    torch.testing.assert_close(pure, reference)
    torch.testing.assert_close(grad, torch.autograd.grad(reference, x)[0])
    assert torch.count_nonzero(grad[~mask]) == 0
    assert all(not v.requires_grad for v in diag.values())
    # The CE component is demonstrably absent, not just detached in a log.
    ce = training_loss(TrainConfig(objective="ce"), x, y, mask, types, sigma)
    torch.testing.assert_close(ce, soft_ce_loss(x, y, mask))
    ce_grad = torch.autograd.grad(ce, x)[0]
    assert not torch.allclose(grad, grad + ce_grad)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([.1, -.2, .3]))

    def forward(self, ids, attention, markers, mask, qtype):
        return self.weight[:mask.shape[1]].expand(len(ids), -1), None


items = [dict(ids=list(range(1, i + 5)), markers=[1, 2], target=[.3, .7], qtype=0) for i in range(5)]
model = Tiny()
expected = deepcopy(model)
opt = torch.optim.SGD(model.parameters(), lr=.01)
opt2 = torch.optim.SGD(expected.parameters(), lr=.01)
# Five-item tail, micro 2: verify 2/5, 2/5, 1/5 weighting against manual accumulation.
torch.manual_seed(9)
row = run_update(model, opt, items, list(range(5)), torch.device('cpu'), 0, .4, micro=2)
torch.manual_seed(9)
for n in [2, 2, 1]:
    loss, _ = rl_only(expected.weight[:2].expand(n, -1), torch.tensor([[.3, .7]] * n),
                      torch.ones(n, 2, dtype=torch.bool), torch.zeros(n, dtype=torch.long), .4)
    (loss * n / 5).backward()
torch.nn.utils.clip_grad_norm_(expected.parameters(), 1.)
opt2.step()
torch.testing.assert_close(model.weight, expected.weight)
assert row['decisions'] == 5 and row['microbatches'] == 3
assert row['tokens'] == sum(len(it['ids']) for it in items)
# Small boundary cases: empty input, partial window, full window and a one-item tail.
for count, sizes in [(0, []), (3, [3]), (4, [4]), (5, [4, 1])]:
    windows = list(update_windows(list(range(count)), 4))
    assert [len(window) for window in windows] == sizes
    assert [i for window in windows for i in window] == list(range(count))
# Nonfinite loss must not advance optimizer or weights.
before = model.weight.detach().clone()
with patch('research.training.eurobert.scripts.train_rlonly.rl_only', return_value=(torch.tensor(float('nan')), {})):
    try:
        run_update(model, opt, items, list(range(5)), torch.device('cpu'), 0, .4)
        raise AssertionError('Nonfinite objective accepted')
    except FloatingPointError:
        pass
torch.testing.assert_close(model.weight, before, atol=0, rtol=0)
print('Pure RL gradient parity, no CE gradient, masking, tail weighting and nonfinite guard PASS')

# Frozen stage-two quotas and continuous shuffled-cycle coverage across five epochs.
from research.training.eurobert.mixing import MixtureSampler, load_mix, quotas
mix, _ = load_mix(Path(__file__).resolve().parents[1] / 'configs' / 'data_mix_rlcd_softlabel_v1.yaml')
expected = dict(type_descion=9000, open_jev=150, jevalt_en=2400, jevalt_de=2400,
                jevalt_tr=2400, go_emotions=3600, civil_comments=3600,
                measuring_hate_speech=3600, wanli=1200, minojev_other=1650)
assert quotas(mix) == expected and sum(expected.values()) == 30000
pool = [dict(source=name, uid='%s:%d' % (name, i), ids=[1], qtype=0)
        for name in expected for i in range(mix['datasets'][name]['decisions'])]
sampler = MixtureSampler(pool, mix)
seen = {name: set() for name in expected}
for epoch in range(5):
    order = sampler.next_epoch()
    manifest = sampler.manifest(order)
    assert len(order) == 30000 and len(list(update_windows(order, 64))) == 469
    for name, count in expected.items():
        source = manifest['sources'][name]
        assert source['decisions'] == count
        assert source['exposure'] == count / mix['datasets'][name]['decisions']
    for i in order:
        seen[pool[i]['source']].add(i)
for name, count in expected.items():
    assert len(seen[name]) == min(count * 5, mix['datasets'][name]['decisions'])
assert MixtureSampler(pool, mix).next_epoch() == MixtureSampler(pool, mix).next_epoch()
print('RLCD mixture quotas, disabled sources, five-epoch coverage and update count PASS')

# Approved schedule reaches its requested peak and floor in the optimizer itself.
from research.training.eurobert.scripts.train_rlonly import set_learning_rates, scheduler_state
from research.training.eurobert.runtime import lr_factor
parameters = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
optimizer = torch.optim.AdamW([{'params': [v]} for v in parameters])
for encoder_lr, head_lr, warmup in [(5e-6, 2e-5, 20), (2.5e-6, 1e-5, 235)]:
    cfg = dict(encoder_lr=encoder_lr, head_lr=head_lr, warmup_updates=warmup,
               total_updates=2345, min_lr_ratio=.1)
    for step, expected in [(0, 1 / warmup), (warmup - 1, 1.), (warmup, 1.), (2344, .1)]:
        set_learning_rates(optimizer, cfg, step)
        for group, peak in zip(optimizer.param_groups, [encoder_lr, head_lr]):
            assert abs(group['lr'] / peak - expected) < 1e-12
    for step in range(2345):
        set_learning_rates(optimizer, cfg, step)
        assert optimizer.param_groups[0]['lr'] == encoder_lr * lr_factor(step, 2345, warmup, .1)
    state = scheduler_state(cfg, 10)
    assert state == dict(completed_updates=10, total_updates=2345, warmup=warmup, floor=.1)
    assert lr_factor(state['completed_updates'], state['total_updates'], state['warmup'], state['floor']) == 11 / warmup
print('RL optimizer schedule boundaries, legacy parity and capture metadata PASS')

# Completed single-epoch and legacy two-epoch CE sources retain truthful identity.
import tempfile
from research.training.eurobert.scripts.train_rlonly import source_checkpoint, validate_source
with tempfile.TemporaryDirectory() as temp:
    source = Path(temp) / 'source'
    source.mkdir(); (source / 'tokenizer').mkdir()
    for epoch in (1, 2):
        checkpoint = source / ('epoch-%d.pt' % epoch)
        checkpoint.touch()
        assert source_checkpoint(source, epoch) == checkpoint
        saved = dict(format='laya-eurobert-packed-training-v1',
                     config=dict(objective_version=2, objective='ce', epochs=epoch,
                                 expected_decisions=120000, batch_decisions=64),
                     completed_epochs=epoch, completed_updates=1875 * epoch)
        validate_source(saved, epoch)
        invalid = [dict(saved, completed_epochs=0), dict(saved, completed_updates=1875 * epoch - 1),
                   dict(saved, config=dict(saved['config'], epochs=3)),
                   dict(saved, config=dict(saved['config'], objective='rlcd'))]
        for value in invalid:
            try:
                validate_source(value, epoch)
                raise AssertionError('Incomplete or non-CE initialization accepted')
            except ValueError:
                pass
    (source / 'epoch-1.pt').unlink()
    (Path(temp) / 'outside.pt').touch()
    (source / 'epoch-1.pt').symlink_to(Path(temp) / 'outside.pt')
    try:
        source_checkpoint(source, 1)
        raise AssertionError('Escaping checkpoint symlink accepted')
    except ValueError:
        pass
v2, _ = load_mix(Path(__file__).resolve().parents[1] / 'configs' / 'data_mix_rlcd_softlabel_v2.yaml')
v2_counts = quotas(v2)
assert v2_counts == dict(type_descion=2636, open_jev=229, jevalt_en=5907, jevalt_de=3956,
                         jevalt_tr=5185, go_emotions=2822, civil_comments=1650,
                         measuring_hate_speech=2050, wanli=800, minojev_other=4765)
assert sum(v2_counts.values()) == 30000
assert all(count <= min(7500, v2['datasets'][name]['decisions']) for name, count in v2_counts.items())
print('Completed CE epoch selection, metadata rejection and balanced RL v2 quotas PASS')
