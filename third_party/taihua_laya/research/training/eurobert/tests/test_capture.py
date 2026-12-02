"""CPU checks for retention, trigger priority, failures, controls and real state restore."""
import json
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.training.eurobert.capture import Capture, estimate_state_bytes, review_history, input_digest
from research.training.eurobert.runtime import save_state
from research.training.eurobert import runtime


def fixture(root, name, config=None):
    report = root / name
    report.mkdir()
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    def save(path, step, context):
        save_state(path, model, optimizer, {}, {}, 0, step, context)
    capture = Capture(report / 'states', report, save, estimate_state_bytes(model, optimizer), config)
    capture.start()
    return capture, model, optimizer


def row(loss=.3, grad=1):
    return dict(loss=loss, grad_norm=grad)


sample = dict(ids=np.asarray([1, 2], dtype=np.int32), target=[.2, .8], uid='test')
assert input_digest([sample]) == input_digest([dict(sample, ids=[1, 2])])
assert input_digest([sample]) != input_digest([dict(sample, ids=[2, 1])])

context = dict(completed_epochs=0, decision_offset=64, phase='after_optimizer_update')
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    c, model, optimizer = fixture(root, 'run')
    # Allocate real optimizer moments and check restoration can continue identically.
    model(torch.ones(1, 2)).square().mean().backward(); optimizer.step(); optimizer.zero_grad()
    rng = torch.get_rng_state().clone()
    for step in range(1, 110):
        c.observe(step, row(.3 if step < 101 else 2, 400), context)
    assert torch.equal(rng, torch.get_rng_state())
    assert c.event_saved and len(c.protected) == 2
    protected = {p: p.read_bytes() for p in c.protected}
    assert c.rolling.name == 'step-000100.pt'
    for step in range(110, 401):
        c.observe(step, row(2), context)
    assert len(list(c.output.glob('*.pt'))) == 3
    assert all(p.read_bytes() == data for p, data in protected.items())
    state = torch.load(c.rolling, weights_only=False)
    assert state['training_state'] == context and state['completed_updates'] == 400
    restored = torch.nn.Linear(2, 1); restored.load_state_dict(state['model'])
    opt2 = torch.optim.AdamW(restored.parameters()); opt2.load_state_dict(state['optimizer'])
    for m, opt in [(model, optimizer), (restored, opt2)]:
        opt.zero_grad(); m(torch.ones(1, 2)).square().mean().backward(); opt.step()
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    (c.report / 'capture-control.json').write_text('{"dense_steps":20}')
    for step in range(401, 422):
        c.observe(step, row(), context)
    assert c.rolling.name == 'step-000420.pt' and len(list(c.output.glob('*.pt'))) == 3
    c.observe(430, row(), context)
    assert c.rolling.name == 'step-000420.pt'
    c.finish()
    assert not review_history(root)['review_due']

    # Failed writes must preserve old snapshots, release temporary files, and not grow the event set.
    c, _, _ = fixture(root, 'failure')
    old = c.rolling
    def broken(path, step, context):
        path.with_suffix('.tmp').write_bytes(b'partial')
        raise OSError('simulated disk full')
    c.save = broken
    c.observe(100, row(), context)
    assert old.exists() and c.rolling == old and not list(c.output.glob('*.tmp'))
    for step in range(101, 301):
        c.observe(step, row(2), context)
    assert c.failures and len(c.protected) == 1 and old.exists()
    c.finish()
    assert not review_history(root)['review_due']

    c, _, _ = fixture(root, 'budget', dict(budget_gib=0))
    assert c.rolling is None and c.failures == 1
    c, _, _ = fixture(root, 'nonfinite')
    c.observe(0, {}, dict(context, phase='before_optimizer_update'), nonfinite=True)
    assert len(c.protected) == 2
    assert json.loads((c.report / 'capture-status.json').read_text())['status'] == 'failed'

    # A sustained CE window, not a single loss/gradient spike, owns the event slot.
    c, _, _ = fixture(root, 'isolated')
    for step in range(1, 151):
        c.observe(step, row(50 if step == 110 else .2, 500), context)
    assert not c.event_saved
    with patch('research.training.eurobert.capture.shutil.disk_usage') as disk:
        disk.return_value.free = 0
        previous = c.rolling
        c.observe(200, row(), context)
        assert c.rolling == previous and previous.exists()
    clean = root / 'history'; clean.mkdir()
    for i in range(5):
        report = clean / str(i); report.mkdir()
        (report / 'capture-status.json').write_text(json.dumps(dict(
            status='complete', alerts=0, save_failures=0, updates=2000, updated_ns=i)))
    assert review_history(clean)['review_due']
    report = clean / 'failed'; report.mkdir()
    (report / 'capture-status.json').write_text(json.dumps(dict(status='running', updates=400, updated_ns=10)))
    assert not review_history(clean)['review_due']
# Exercise the real training guard: nonfinite values must never advance AdamW.
model = torch.nn.Linear(2, 2)
optimizer = torch.optim.AdamW(model.parameters())
before = {k: v.clone() for k, v in model.state_dict().items()}
items = [dict(ids=[1, 2], markers=[0, 1], target=[.5, .5], qtype=0)]
def bad_forward(m, batch, **kwargs):
    return m(batch['target']) * float('nan')
with patch.object(runtime, 'forward_packed', bad_forward), patch.object(
        torch, 'autocast', lambda *a, **k: nullcontext()):
    try:
        runtime.run_update(model, optimizer, items, [0], torch.device('cpu'), 10, False)
        raise AssertionError('Nonfinite update accepted')
    except FloatingPointError:
        pass
assert not optimizer.state
assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
assert not torch.cuda.is_initialized()
print('PASS bounded capture, protected events, disk failures, controls, reminders, CPU state restore')
