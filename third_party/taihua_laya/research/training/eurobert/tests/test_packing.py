"""Run CPU tests by default; --cuda also verifies the native varlen kernel and AMP."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from laya.common import DecisionModel, collate_items
from laya.eurobert import prepare_tokenizer
from laya.train import soft_ce_loss
from research.training.eurobert.data import full_head, strict_target
from research.training.eurobert.packing import (collate_packed, forward_packed, ce_sum,
                                               microbatches, update_windows)


def make_model(base):
    cfg = AutoConfig.from_pretrained(base, trust_remote_code=True, local_files_only=True)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 2
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size, cfg.pad_token_id = 4, 2, 128, 0
    cfg._attn_implementation = 'sdpa'
    return DecisionModel(AutoModel.from_config(cfg, trust_remote_code=True), head_layers=2)


def example():
    return [dict(ids=np.asarray([1] + [i + 3] * (length - 1)), markers=list(range(1, k + 1)),
                 target=([1.] if k == 1 else [0.2] + [0.8 / (k - 1)] * (k - 1)), qtype=[0, 2, 1][i])
            for i, (length, k) in enumerate([(7, 1), (13, 2), (9, 4)])]


def reference(model, items, device):
    b = collate_items([items], 0)
    b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in b.items()}
    logits, _ = model(b['input_ids'], b['attention_mask'], b['marker_pos'], b['marker_mask'], b['qtype'])
    return logits, soft_ce_loss(logits, b['target'], b['marker_mask'])


def compare(model, items, device, backend, amp=False):
    model.eval()
    other = copy.deepcopy(model)
    b = collate_packed(items, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        expected, expected_loss = reference(model, items, device)
        actual = forward_packed(other, b, backend)
        loss = ce_sum(actual, b) / len(items)
    atol, rtol = (0.015, 0.08) if amp else (2e-6, 2e-4)
    print('Forward max error', (actual - expected).abs().max().item(), 'loss delta',
          (loss - expected_loss).item(), flush=True)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(loss, expected_loss, atol=atol, rtol=rtol)
    expected_loss.backward(); loss.backward()
    largest = 0.
    gradient_errors = []
    for (name, p), (_, q) in zip(model.named_parameters(), other.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            largest = max(largest, (p.grad - q.grad).abs().max().item())
            try:
                torch.testing.assert_close(p.grad, q.grad, atol=atol, rtol=rtol)
            except AssertionError as exc:
                delta = (p.grad - q.grad).float()
                gradient_errors.append(dict(name=name, max_abs=delta.abs().max().item(),
                                            ref_max=p.grad.abs().max().item(),
                                            relative_l2=(delta.norm() / p.grad.float().norm().clamp_min(1e-12)).item(),
                                            detail=str(exc)))
    if gradient_errors:
        print(json.dumps(gradient_errors, indent=2), flush=True)
        raise AssertionError('Gradient comparisons failed; see measured errors above')
    changed = copy.deepcopy(items)
    changed[0]['ids'][2:] = 80
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        neighbor = forward_packed(other, collate_packed(changed, device), backend)
    torch.testing.assert_close(actual[1:], neighbor[1:], atol=0, rtol=0)
    print('PASS', backend, 'AMP', amp, 'logit max error', (actual-expected).abs().max().item(),
          'gradient max error', largest, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='/aoss-b-data/model/EuroBERT-610m')
    p.add_argument('--cuda', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    items = example()
    model = make_model(a.base)
    compare(model, items, torch.device('cpu'), 'sdpa')
    # Unequal microbatches and final partial update preserve decision weights.
    model = make_model(a.base).eval()
    other = copy.deepcopy(model)
    b = collate_packed(items, 'cpu')
    reordered = copy.deepcopy(items)
    reordered[-1]['markers'] = list(reversed(reordered[-1]['markers']))
    reordered[-1]['target'] = list(reversed(reordered[-1]['target']))
    rb = collate_packed(reordered, 'cpu')
    with torch.no_grad():
        original_logits = forward_packed(model, b, 'sdpa')
        reordered_logits = forward_packed(model, rb, 'sdpa')
    torch.testing.assert_close(original_logits[-1].flip(0), reordered_logits[-1])
    torch.testing.assert_close(ce_sum(original_logits, b), ce_sum(reordered_logits, rb))
    (ce_sum(forward_packed(model, b, 'sdpa'), b) / 3).backward()
    for part in [items[:1], items[1:]]:
        b = collate_packed(part, 'cpu')
        (ce_sum(forward_packed(other, b, 'sdpa'), b) / 3).backward()
    for p1, p2 in zip(model.parameters(), other.parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-4)
    order = list(range(3)); random.Random(4).shuffle(order)
    seen = [i for w in update_windows(order, 2) for pack in microbatches(w, items, 5) for i in pack]
    assert seen == order and len(set(seen)) == 3  # oversized singletons and tail retained
    bad = copy.deepcopy(items); bad[0]['target'] = [0.]
    try:
        collate_packed(bad, 'cpu')
        raise AssertionError('Invalid target accepted')
    except ValueError:
        pass
    tok = prepare_tokenizer(a.base)
    prefix = 'candidate words ' * 100
    q = dict(t='choice', ins='instruction ' * 400, crit={'a': prefix + 'left', 'b': prefix + 'right'})
    head, markers = full_head(tok, q)
    assert len(head) > 256 and markers[1] - markers[0] > 48
    strict_target(q, dict(probabilities={'a': .25, 'b': .75}))
    for target in [{'a': 1.}, {'a': 0., 'b': 0.}, {'a': float('nan'), 'b': 1.}]:
        try:
            strict_target(q, dict(probabilities=target))
            raise AssertionError('Invalid gold accepted')
        except ValueError:
            pass
    if a.cuda:
        device = torch.device('cuda')
        compare(make_model(a.base).to(device), items, device, 'aten_efficient', amp=True)
        # Training dropout and checkpoint recomputation use the same RNG stream.
        model = make_model(a.base).to(device).train()
        other = copy.deepcopy(model)
        b = collate_packed(items, device)
        for m, cp in [(model, False), (other, True)]:
            torch.manual_seed(23)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = ce_sum(forward_packed(m, b, checkpointing=cp), b) / len(items)
            loss.backward()
        for (name, p1), (_, p2) in zip(model.named_parameters(), other.named_parameters()):
            if p1.grad is not None:
                torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4, msg=name)
        print('PASS native varlen dropout and checkpointed backward', flush=True)
    print('PASS decision normalization, full candidates, strict gold, oversized/tail coverage', flush=True)


if __name__ == '__main__':
    main()
