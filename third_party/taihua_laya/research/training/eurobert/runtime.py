"""当前 CE 与 RL 训练共用的优化器、更新及运行工具。"""
import json
import math
import os
import random

import numpy as np
import torch

from research.training.eurobert.packing import collate_packed, forward_packed, ce_sum, microbatches


def lr_factor(step, total, warmup, floor):
    if not 0 <= step < total or not 0 < warmup < total or not 0 <= floor <= 1:
        raise ValueError('Invalid schedule arguments')
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * progress))


def save_state(path, model, optimizer, cfg, audit, epoch, step, training_state=None):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp')
    torch.save(dict(format='laya-eurobert-packed-training-v1', model=model.state_dict(),
                    optimizer=optimizer.state_dict(), config=cfg, audit=audit,
                    completed_epochs=epoch, completed_updates=step, training_state=training_state,
                    rng_torch=torch.get_rng_state(), rng_python=random.getstate(),
                    rng_numpy=np.random.get_state(),
                    rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []), tmp)
    os.replace(tmp, path)


def timeout_handler(signum, frame):
    raise TimeoutError('Training wall-clock limit')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def run_update(model, optimizer, items, window, device, budget, checkpointing):
    packs = list(microbatches(window, items, budget))
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    padded_tokens = 0
    for indices in packs:
        selected = [items[i] for i in indices]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            batch = collate_packed(selected, device)
            logits = forward_packed(model, batch, checkpointing=checkpointing)
            loss = ce_sum(logits, batch)
            padded_tokens += len(batch['input_ids'])
        (loss / len(window)).backward()
        total += loss.detach()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    if not torch.isfinite(grad_norm) or not torch.isfinite(total):
        raise FloatingPointError('Nonfinite loss or gradient')
    optimizer.step()
    return dict(loss=total.item() / len(window), grad_norm=grad_norm.item(),
                decisions=len(window), tokens=sum(len(items[i]['ids']) for i in window),
                processed_tokens=padded_tokens, microbatches=len(packs))


def optimizer_for(model, lr):
    # action outputs have no supervision in this experiment.
    return torch.optim.AdamW([
        dict(params=[p for n, p in model.named_parameters() if n.startswith('encoder.')], lr=lr),
        dict(params=[p for n, p in model.named_parameters()
                     if not n.startswith(('encoder.', 'act_head.'))], lr=lr * 4)], weight_decay=.01)
