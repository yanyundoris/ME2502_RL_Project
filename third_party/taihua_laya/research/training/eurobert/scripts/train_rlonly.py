"""Continue a CE checkpoint with the RLCD policy-gradient term only."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from laya.common import build_model, collate_items, proper_reward
from laya.eurobert import prepare_tokenizer, save_encoder
from laya.train import sigma_at, soft_ce_loss
from research.training.eurobert.capture import Capture, DEFAULTS, estimate_state_bytes, input_digest
from research.training.eurobert.data import load_data
from research.training.eurobert.mixing import MixtureSampler, load_mix
from research.training.eurobert.packing import collate_packed, forward_packed, microbatches, update_windows
from research.training.eurobert.runtime import optimizer_for, timeout_handler, write_json
from research.training.eurobert.tracking import SwanTracker
from research.training.eurobert.runtime import lr_factor, save_state


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rl_only(logits, target, mask, qtype, sigma, samples=4):
    # Keep the legacy noise, reward and microbatch advantage normalization exactly.
    logits = logits.float()
    fmask = mask.float()
    k = mask.sum(-1, keepdim=True).float()
    eps = torch.randn((samples,) + logits.shape, device=logits.device) * sigma * fmask
    eps = (eps - eps.sum(-1, keepdim=True) / k) * fmask
    z = logits.detach().unsqueeze(0) + eps
    with torch.no_grad():
        q = torch.softmax(z.masked_fill(~mask, -1e4), -1)
        reward = proper_reward(q, target.unsqueeze(0), qtype, fmask, w_sph=.75, w_rps=1.)
        advantage = reward - reward.mean(0, keepdim=True)
        std = advantage.std()
        advantage = advantage / (std + 1e-6)
        probs = torch.softmax(logits.masked_fill(~mask, -1e4), -1)
        diagnostics = dict(ce=soft_ce_loss(logits, target, mask),
                           soft_brier=((probs - target).square() * fmask).sum(-1).mean(),
                           reward=reward.mean(), advantage_std=std,
                           logit_abs_max=logits.masked_select(mask).abs().max())
    logp = -(((z - logits.unsqueeze(0)) ** 2) * fmask).sum(-1) / (2 * sigma ** 2)
    return -(advantage * logp).mean(), diagnostics


def packed_logits(model, selected, device, token_budget, backend='aten_efficient'):
    # Physical packs must not change the logical group's advantage normalization.
    batch = collate_packed(selected, device)
    width = batch['mask'].shape[1]
    outputs = []
    for indices in microbatches(list(range(len(selected))), selected, token_budget):
        part = collate_packed([selected[i] for i in indices], device)
        logits = forward_packed(model, part, backend, checkpointing=True)
        outputs.append(torch.nn.functional.pad(logits, (0, width - logits.shape[1]), value=-1e4))
    batch['qtype'] = torch.tensor([it['qtype'] for it in selected], device=device)
    batch['marker_mask'] = batch['mask']
    return torch.cat(outputs), batch


def run_update(model, optimizer, items, window, device, pad_id, sigma, micro=8, pack_tokens=None, backend='aten_efficient'):
    optimizer.zero_grad(set_to_none=True)
    totals = dict(loss=0., ce=0., soft_brier=0., reward=0., advantage_std=0.)
    maximum, tokens, processed = 0., 0, 0
    for start in range(0, len(window), micro):
        selected = [items[i] for i in window[start:start + micro]]
        amp = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
        with amp:
            if pack_tokens is not None:
                logits, batch = packed_logits(model, selected, device, pack_tokens, backend)
            else:
                batch = collate_items([selected], pad_id)
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                logits, _ = model(batch['input_ids'], batch['attention_mask'], batch['marker_pos'],
                                  batch['marker_mask'], batch['qtype'])
        loss, diagnostic = rl_only(logits, batch['target'], batch['marker_mask'], batch['qtype'], sigma)
        if not torch.isfinite(loss) or not all(torch.isfinite(v) for v in diagnostic.values()):
            raise FloatingPointError('Nonfinite RL objective or diagnostics before optimizer step')
        weight = len(selected) / len(window)
        (loss * weight).backward()
        totals['loss'] += loss.detach().item() * weight
        for name in totals.keys() - {'loss'}:
            totals[name] += diagnostic[name].item() * weight
        maximum = max(maximum, diagnostic['logit_abs_max'].item())
        tokens += sum(len(it['ids']) for it in selected)
        processed += batch['input_ids'].numel()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite gradient before optimizer step')
    optimizer.step()
    return dict(totals, grad_norm=norm.item(), logit_abs_max=maximum,
                decisions=len(window), tokens=tokens, processed_tokens=processed,
                microbatches=(len(window) + micro - 1) // micro, sigma=sigma)


def set_learning_rates(optimizer, cfg, step):
    factor = lr_factor(step, cfg['total_updates'], cfg['warmup_updates'], cfg['min_lr_ratio'])
    optimizer.param_groups[0]['lr'] = cfg['encoder_lr'] * factor
    optimizer.param_groups[1]['lr'] = cfg['head_lr'] * factor


def scheduler_state(cfg, completed):
    return dict(completed_updates=completed, total_updates=cfg['total_updates'],
                warmup=cfg['warmup_updates'], floor=cfg['min_lr_ratio'])


def source_checkpoint(source, epoch):
    if type(epoch) is not int or epoch not in (1, 2):
        raise ValueError('Source epoch must be 1 or 2')
    checkpoint = source / ('epoch-%d.pt' % epoch)
    if checkpoint.resolve().parent != source.resolve():
        raise ValueError('Source checkpoint must stay inside the source directory')
    if not checkpoint.is_file() or not (source / 'tokenizer').is_dir():
        raise ValueError('Source checkpoint and tokenizer are required')
    return checkpoint


def validate_source(saved, epoch):
    cfg = saved['config']
    if (saved.get('format'), cfg.get('objective_version'), cfg.get('objective')) != (
            'laya-eurobert-packed-training-v1', 2, 'ce'):
        raise ValueError('Expected a version 2 packed CE initialization checkpoint')
    if cfg.get('epochs') != epoch or saved['completed_epochs'] != epoch:
        raise ValueError('Expected the final checkpoint of a completed CE run')
    decisions, batch = cfg.get('expected_decisions'), cfg.get('batch_decisions')
    if type(decisions) is not int or type(batch) is not int or min(decisions, batch) <= 0:
        raise ValueError('Invalid CE update accounting')
    expected = epoch * ((decisions + batch - 1) // batch)
    if saved['completed_updates'] != expected:
        raise ValueError('CE initialization update count does not match its recipe')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--source-epoch', type=int, choices=(1, 2), default=2,
                   help='Completed CE source epoch; default 2 preserves existing runs')
    p.add_argument('--smoke', action='store_true', help='10 updates, isolated states, no cloud logging')
    p.add_argument('--micro', type=int, default=8)
    p.add_argument('--pack-tokens', type=int, help='Enable padding-free packing with this token budget')
    p.add_argument('--mixture', type=Path, required=True, help='Frozen RL training mixture')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--swanlab', choices=['online', 'disabled'], default='online')
    p.add_argument('--encoder-lr', type=float, default=5e-6)
    p.add_argument('--head-lr', type=float, default=2e-5)
    p.add_argument('--warmup-updates', type=int, default=20)
    a = p.parse_args()
    if a.pack_tokens is not None and a.pack_tokens <= 0:
        p.error('pack-tokens must be positive')
    checkpoint = source_checkpoint(a.source, a.source_epoch)
    if not all(math.isfinite(v) and v > 0 for v in (a.encoder_lr, a.head_lr)):
        p.error('learning rates must be finite and positive')
    if a.epochs < 2:
        p.error('epochs must be at least two for the sigma schedule')
    if a.micro <= 0 or 64 % a.micro:
        p.error('micro must divide effective batch 64')
    if not a.out.resolve().is_relative_to(Path('/data/260010020/data/laya/models')):
        p.error('Checkpoints must use the local model root')
    if not a.report.resolve().is_relative_to(Path('outputs/agent-reports').resolve()):
        p.error('Reports must use outputs/agent-reports')
    if shutil.disk_usage(a.out.parent).free < 75 * 2 ** 30:
        raise OSError('Reserve at least 75 GiB for checkpoints, capture and exports')
    mix, mix_digest = load_mix(a.mixture)
    decisions = mix['sampling']['decisions_per_epoch']
    total_updates = a.epochs * ((decisions + 63) // 64)
    if not 0 < a.warmup_updates < total_updates:
        p.error('warmup updates must be positive and less than total updates')
    a.out.mkdir(parents=True, exist_ok=False)
    a.report.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(3500 if a.smoke else 14340)
    launch_time = time.monotonic()
    cfg = dict(version=a.out.name, initialization=str(checkpoint), initialization_epochs=a.source_epoch,
               epochs=a.epochs, seed=mix['sampling']['seed'], expected_decisions=decisions, batch_decisions=64, micro_batch=a.micro,
               encoder_lr=a.encoder_lr, head_lr=a.head_lr, warmup_updates=a.warmup_updates, min_lr_ratio=.1,
               weight_decay=.01, grad_clip=1., objective_version=2, objective='rlcd', target_type='soft', ce_weight=0.,
               rl_samples=4, sigma_start=.4, sigma_end=.1, w_sph=.75, w_rps=1.,
               precision='bf16_autocast_fp32_parameters_and_loss', calibration=False,
               gradient_checkpointing=True, packing=a.pack_tokens is not None, pack_tokens=a.pack_tokens,
               max_len=None, head_max_len=None,
               candidate_max_len=None, total_updates=total_updates, smoke=a.smoke,
               capture=dict(DEFAULTS, monitored_loss='detached_soft_ce'))
    torch.set_num_threads(4)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    tok = prepare_tokenizer(str(a.source / 'tokenizer'))
    sources = {n: v for n, v in mix['datasets'].items() if v['enabled']}
    items, audit = load_data(tok, mix['root'], sources)
    assert len(items) == sum(v['decisions'] for v in sources.values())
    cfg.update(data_mixture=mix, data_mixture_sha256=mix_digest)
    shutil.copyfile(a.mixture, a.out / 'data_mix.yaml')
    shutil.copyfile(a.mixture, a.report / 'data_mix.yaml')
    audit['total']['initialization'] = cfg['initialization']
    encoded_digest = input_digest(items)
    source_hash = sha(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    validate_source(saved, a.source_epoch)
    cfg.update(initialization_version=saved['config']['version'],
               initialization_updates=saved['completed_updates'])
    cfg.update(base=saved['config']['base'], source_revision=saved['config']['source_revision'],
               initialization_sha256=source_hash, encoded_items_sha256=encoded_digest)
    model = build_model(dict(backbone='eurobert', encoder=cfg['base'], head_layers=2,
                             option_layout='sequential'), pretrained=False)
    model.load_state_dict(saved['model'], strict=True)
    assert all(torch.equal(v, saved['model'][k]) for k, v in model.state_dict().items())
    del saved
    # No action supervision; inherited action head is preserved, as in MIX.
    for parameter in model.act_head.parameters():
        parameter.requires_grad_(False)
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.head_checkpointing = True
    model.to('cuda').train()
    optimizer = optimizer_for(model, cfg['encoder_lr'])
    tok.save_pretrained(a.out / 'tokenizer')
    save_encoder(model, a.out / 'encoder-config')
    write_json(a.report / 'config.json', cfg)
    write_json(a.out / 'config.json', cfg)
    write_json(a.report / 'audit.json', audit)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    write_json(a.report / 'environment.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0), git=revision, initialization=cfg['initialization'],
               initialization_sha256=source_hash, strict_tensor_parity=True, fresh_random_head=False,
               source_sha256=sha(Path(__file__)), encoded_items_sha256=encoded_digest))
    orders = []
    sampler = MixtureSampler(items, mix)
    for epoch in range(a.epochs):
        order = sampler.next_epoch()
        manifest = sampler.manifest(order)
        for source in manifest['sources'].values():
            source['cumulative_exposure'] = source['exposure'] * (epoch + 1)
        orders.append(order)
        write_json(a.report / ('sampling-%d.json' % (epoch + 1)), manifest)
    def capture_save(path, completed, context):
        context = dict(context, encoded_items_sha256=encoded_digest, report_directory=str(a.report.resolve()),
                       scheduler=scheduler_state(cfg, completed),
                       sigma=sigma_at(context['epoch'] - 1, a.epochs, .4, .1))
        save_state(path, model, optimizer, cfg, audit, context['completed_epochs'], completed, context)
    capture = Capture(a.out / 'capture', a.report, capture_save,
                      estimate_state_bytes(model, optimizer), cfg['capture'])
    # Cloud config is an explicit whitelist: no paths, hashes, data, weights or terminal capture.
    fields = ['epochs', 'seed', 'batch_decisions', 'micro_batch', 'encoder_lr', 'head_lr',
              'warmup_updates', 'min_lr_ratio', 'weight_decay', 'grad_clip', 'objective_version', 'objective', 'target_type', 'ce_weight',
              'rl_samples', 'sigma_start', 'sigma_end', 'w_sph', 'w_rps', 'precision',
              'calibration', 'gradient_checkpointing', 'packing', 'pack_tokens', 'total_updates']
    cloud = {k: cfg[k] for k in fields}
    cloud.update(initialization=cfg['initialization_version'] + ' epoch %d' % cfg['initialization_epochs'],
                 dataset=mix['version'],
                 train_decisions=decisions, full_input=True, capture_monitor='detached CE')
    cloud['mixture'] = {n: dict(pool=v['decisions'], sampled_per_epoch=sampler.counts[n],
                               proportion=sampler.counts[n] / decisions,
                               exposure_per_epoch=sampler.counts[n] / v['decisions'],
                               cumulative_exposure=a.epochs * sampler.counts[n] / v['decisions'])
                        for n, v in sources.items()}
    step = 0
    try:
        with SwanTracker('disabled' if a.smoke else a.swanlab, 'laya-euro', None,
                         a.out.name, a.report / 'swanlog', cloud) as tracker:
            if tracker.sdk is not None:
                run = tracker.sdk.get_run()
                write_json(a.report / 'swanlab.json', dict(id=run.id, url=run.url, name=a.out.name))
            capture.start()
            if capture.failures:
                raise OSError('Initial capture failed')
            startup_seconds = time.monotonic() - launch_time
            durations = []
            for epoch, order in enumerate(orders):
                count, means = 0, dict(loss=0., ce=0., soft_brier=0., reward=0.)
                for window in update_windows(order, 64):
                    set_learning_rates(optimizer, cfg, step)
                    context = dict(epoch=epoch + 1, completed_epochs=epoch, decision_offset=count,
                                   phase='before_optimizer_update', attempted_update=step + 1,
                                   window_uids=[items[i]['uid'] for i in window],
                                   manifest=str(a.report / ('sampling-%d.json' % (epoch + 1))))
                    torch.cuda.synchronize(); tick = time.monotonic()
                    try:
                        row = run_update(model, optimizer, items, window, torch.device('cuda'),
                                         tok.pad_token_id, sigma_at(epoch, a.epochs, .4, .1), a.micro, a.pack_tokens)
                    except FloatingPointError:
                        capture.observe(step, {}, context, nonfinite=True)
                        raise
                    torch.cuda.synchronize()
                    step += 1; count += len(window)
                    row.update(update=step, epoch=epoch + 1, decision_offset=count,
                               seconds=time.monotonic() - tick, elapsed_seconds=time.monotonic() - launch_time,
                               encoder_lr=optimizer.param_groups[0]['lr'], head_lr=optimizer.param_groups[1]['lr'],
                               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                    durations.append(row['seconds'])
                    for key in means:
                        means[key] += row[key] * len(window)
                    with (a.report / 'steps.jsonl').open('a') as f:
                        f.write(json.dumps(row) + '\n')
                    context.update(decision_offset=count, phase='after_optimizer_update',
                                   completed_epochs=epoch + int(count == len(order)))
                    capture.observe(step, dict(loss=row['ce'], grad_norm=row['grad_norm']), context)
                    tracker.step(row)
                    print(json.dumps(row), flush=True)
                    if a.smoke and step == 10:
                        tick = time.monotonic()
                        capture_save(a.out / 'smoke-final.pt', step, context)
                        restored = torch.load(a.out / 'smoke-final.pt', map_location='cpu', weights_only=False, mmap=True)
                        assert all(torch.equal(v.detach().cpu(), restored['model'][k]) for k, v in model.state_dict().items())
                        assert restored['completed_updates'] == 10 and restored['optimizer']['state']
                        save_seconds = time.monotonic() - tick
                        estimate = 1.3 * (max(durations[2:]) * total_updates + startup_seconds +
                                          (total_updates // 100 + a.epochs + 4) * save_seconds)
                        write_json(a.report / 'result.json', dict(status='smoke_complete', updates=step,
                                   estimate_seconds=estimate, startup_seconds=startup_seconds,
                                   save_reload_seconds=save_seconds, strict_tensor_parity=True,
                                   peak_gib=row['peak_gib'], within_local_limit=estimate < 14340))
                        capture.status('smoke_complete')
                        return
                assert count == decisions
                capture_save(a.out / ('epoch-%d.pt' % (epoch + 1)), step, context)
                epoch_row = {key: value / count for key, value in means.items()}
                with (a.report / 'epochs.jsonl').open('a') as f:
                    f.write(json.dumps(dict(epoch=epoch + 1, decisions=count, **epoch_row)) + '\n')
                if tracker.sdk is not None:
                    tracker.sdk.log({'epoch/' + key: value for key, value in epoch_row.items()}, step=step)
            assert step == total_updates
            capture.finish()
            write_json(a.report / 'result.json', dict(status='complete', updates=step, epochs=a.epochs,
                       final_checkpoint=str(a.out / ('epoch-%d.pt' % a.epochs)), seconds=time.monotonic() - launch_time))
    except BaseException as exc:
        capture.status('failed')
        write_json(a.report / 'failure.json', dict(type=type(exc).__name__, message=str(exc), updates=step))
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
