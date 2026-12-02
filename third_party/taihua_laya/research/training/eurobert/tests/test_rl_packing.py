"""Packing preserves logical RL groups, candidate masks and partial updates."""
from copy import deepcopy
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.training.eurobert.tests.test_packing import example, make_model
from research.training.eurobert.scripts.train_rlonly import run_update
from research.training.eurobert.mixing import load_mix, quotas


torch.set_num_threads(2)
torch.manual_seed(41)
base = make_model('/aoss-b-data/model/EuroBERT-610m').eval()
# Different candidate counts, mixed question types and oversized singletons.
for count in (5, 32, 64):
    items = [deepcopy(example()[i % 3]) for i in range(count)]
    reference = deepcopy(base)
    packed = deepcopy(base)
    rows = []
    for model, budget in ((reference, None), (packed, 15)):
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        torch.manual_seed(42)
        rows.append(run_update(model, optimizer, items, list(range(count)), torch.device('cpu'),
                               0, .25, micro=8, pack_tokens=budget, backend='sdpa'))
    for (name, p), (_, q) in zip(reference.named_parameters(), packed.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-4, msg=name)
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-4, msg=name)
    for key in ('loss', 'ce', 'soft_brier', 'reward', 'advantage_std', 'grad_norm'):
        assert abs(rows[0][key] - rows[1][key]) < 1e-5, (key, rows)
    assert rows[1]['processed_tokens'] == rows[1]['tokens']
    assert rows[0]['processed_tokens'] > rows[0]['tokens']
    print('PASS split logical groups, masked candidates and tail', count)
mix, _ = load_mix(Path(__file__).resolve().parents[1] / 'configs/data_mix_rlcd_softlabel_v3.yaml')
counts = quotas(mix)
assert counts == dict(type_descion=2400, open_jev=120, jevalt_en=1440, jevalt_de=960,
                      jevalt_tr=1200, go_emotions=1800, civil_comments=1200,
                      measuring_hate_speech=1440, wanli=360, minojev_other=1080)
assert sum(counts.values()) == 12000
assert 3 * ((12000 + 63) // 64) == 564
print('PASS frozen V3 quotas and three-round update accounting')
