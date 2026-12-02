"""Configurable one/two-epoch SFT research recipe; --dry-run never loads data or starts CUDA."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from laya.common import build_model
from laya.eurobert import prepare_tokenizer
from research.training.eurobert.tracking import SwanTracker
from research.training.eurobert.data import load_data
from research.training.eurobert.mixing import DEFAULT_MIX, MixtureSampler, configure_recipe, load_mix, quotas
from research.training.eurobert.packing import update_windows
from research.training.eurobert.runtime import optimizer_for, run_update, timeout_handler, write_json, lr_factor, save_state
from research.training.eurobert.capture import Capture, DEFAULTS, estimate_state_bytes, input_digest

CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'ce2_config.json'


def validate_config(cfg):
    fixed = dict(objective_version=2, objective='ce', target_type='soft', precision='bf16_autocast_fp32_parameters',
                 logger='local_jsonl', attention_backend='aten_efficient',
                 gradient_checkpointing=False, calibration=False, dataset_reweighting=False,
                 max_len=None, head_max_len=None, candidate_max_len=None,
                 weight_decay=.01, grad_clip=1., schedule='linear_warmup_cosine')
    for key, value in fixed.items():
        if cfg.get(key) != value:
            raise ValueError('Unsupported fixed recipe setting: ' + key)
    if type(cfg.get('epochs')) is not int or cfg['epochs'] not in (1, 2):
        raise ValueError('Supported epoch counts are 1 and 2')
    if (not math.isfinite(cfg['encoder_lr']) or cfg['encoder_lr'] <= 0
            or cfg['head_lr'] != 4 * cfg['encoder_lr'] or cfg['batch_decisions'] <= 0
            or cfg['pack_tokens'] <= 0 or not 0 < cfg['max_seconds'] <= 14400):
        raise ValueError('Invalid optimizer, batch or time budget')


def plan(cfg):
    per_epoch = math.ceil(cfg['expected_decisions'] / cfg['batch_decisions'])
    return dict(config=cfg, updates_per_epoch=per_epoch, total_updates=per_epoch * cfg['epochs'],
                tail_decisions=cfg['expected_decisions'] % cfg['batch_decisions'],
                devices=1, runtime_estimate=cfg.get('runtime_estimate'),
                visualization='none; local JSON/JSONL only')


def load_inputs(tok, cfg, mix):
    sources = {n: v for n, v in mix['datasets'].items() if v['enabled']}
    items, audit = load_data(tok, cfg['data'], sources)
    expected = sum(v['decisions'] for v in sources.values())
    if len(items) != expected:
        raise ValueError('Dataset count changed; review the recipe before training')
    for name, digest in cfg['data_sha256'].items():
        if audit[name]['sha256'] != digest:
            raise ValueError('Frozen data source changed: ' + name)
    return items, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-capture', action='store_true', help='Explicitly disable Scheme A capture')
    p.add_argument('--capture-loss-threshold', type=float, default=1.5)
    p.add_argument('--audit-data', action='store_true', help='CPU tokenizer and sampling audit only')
    p.add_argument('--config', type=Path, default=CONFIG, help='Training parameters; defaults to the original two-epoch recipe')
    p.add_argument('--data-config', type=Path, default=DEFAULT_MIX)
    p.add_argument('--pack-tokens', type=int, help='Microbatch token budget only; never truncates inputs')
    p.add_argument('--out', type=Path)
    p.add_argument('--report', type=Path)
    p.add_argument('--swanlab', choices=['disabled', 'offline', 'local', 'online'],
                   default=os.environ.get('LAYA_SWANLAB_MODE', 'disabled'))
    p.add_argument('--swanlab-project', default=os.environ.get('LAYA_SWANLAB_PROJECT', 'laya-euro'))
    p.add_argument('--swanlab-workspace')
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    mix_snapshot = a.data_config.read_bytes()
    mix, digest = load_mix(a.data_config, raw=mix_snapshot)
    cfg = configure_recipe(cfg, mix, digest)
    if a.pack_tokens is not None:
        cfg['pack_tokens'] = a.pack_tokens
    validate_config(cfg)
    info = plan(cfg)
    if not math.isfinite(a.capture_loss_threshold) or a.capture_loss_threshold <= 0:
        p.error('--capture-loss-threshold must be finite and positive')
    info['capture'] = dict(DEFAULTS, enabled=not a.no_capture, loss_threshold=a.capture_loss_threshold)
    info['quotas'] = quotas(mix)
    info['initialization'] = 'original EuroBERT-610m with random decision head; CE2 experiment'
    info['tracking'] = dict(mode=a.swanlab, project=a.swanlab_project, workspace=a.swanlab_workspace)
    info['visualization'] = 'SwanLab ' + a.swanlab if a.swanlab != 'disabled' else info['visualization']
    lr_factor(0, info['total_updates'], cfg['warmup_updates'], cfg['min_lr_ratio'])
    if a.dry_run and a.audit_data:
        p.error('--dry-run and --audit-data are mutually exclusive')
    if a.audit_data:
        if a.report is None or a.report.resolve().is_relative_to(Path('/aoss-b-data')):
            p.error('--audit-data requires a new local --report directory')
        a.report.mkdir(parents=True, exist_ok=False)
        tok = prepare_tokenizer(cfg['base'])
        items, audit = load_inputs(tok, cfg, mix)
        write_json(a.report / 'audit.json', audit)
        write_json(a.report / 'config.json', info)
        (a.report / 'data_mix.yaml').write_bytes(mix_snapshot)
        sampler = MixtureSampler(items, mix)
        for epoch in range(cfg['epochs']):
            manifest = sampler.manifest(sampler.next_epoch())
            write_json(a.report / ('sampling-%d.json' % (epoch + 1)), manifest)
            print(json.dumps({k: v for k, v in manifest.items() if k != 'uids'}), flush=True)
        assert not torch.cuda.is_initialized()
        return
    if a.dry_run:
        print(json.dumps(info, indent=2))
        return
    if a.out is None or a.report is None:
        p.error('--out and --report are required for training')
    output_root = Path('/data/260010020/data/laya/models').resolve()
    if not a.out.resolve().is_relative_to(output_root):
        p.error('New checkpoints must be under the local models root')
    if a.report.resolve().is_relative_to(Path('/aoss-b-data')):
        p.error('Logs must be local')
    a.out.mkdir(parents=True, exist_ok=False)
    a.report.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(cfg['max_seconds'])
    with SwanTracker(a.swanlab, a.swanlab_project, a.swanlab_workspace,
                     a.out.name, a.report / 'swanlog', info) as tracker:
        torch.set_num_threads(4)
        random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
        tok = prepare_tokenizer(cfg['base'])
        items, audit = load_inputs(tok, cfg, mix)
        sampler = MixtureSampler(items, mix)
        (a.report / 'data_mix.yaml').write_bytes(mix_snapshot)
        (a.out / 'data_mix.yaml').write_bytes(mix_snapshot)
        write_json(a.report / 'audit.json', audit)
        write_json(a.report / 'config.json', info)
        write_json(a.out / 'config.json', info)
        tok.save_pretrained(a.out / 'tokenizer')
        model = build_model(dict(backbone='eurobert', encoder=cfg['base'], head_layers=2,
                                 option_layout='sequential')).to('cuda').train()
        model.encoder.config.save_pretrained(a.out / 'encoder-config')
        for parameter in model.act_head.parameters():
            parameter.requires_grad_(False)
        optimizer = optimizer_for(model, cfg['encoder_lr'])
        # Freeze every epoch before training to preserve the exact sampling order.
        orders = []
        for epoch in range(cfg['epochs']):
            order = sampler.next_epoch()
            manifest = sampler.manifest(order)
            orders.append(order)
            write_json(a.report / ('sampling-%d.json' % (epoch + 1)), manifest)
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
        encoded_digest = input_digest(items)
        write_json(a.report / 'environment.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0), git=revision.stdout.strip() or 'unavailable',
                   initialization=cfg['base'], fresh_random_head=True,
                   encoded_items_sha256=encoded_digest))
        def capture_save(path, completed, context):
            context = dict(context, encoded_items_sha256=encoded_digest,
                           report_directory=str(a.report.resolve()))
            save_state(path, model, optimizer, cfg, audit, context['completed_epochs'], completed, context)
        capture = None
        if not a.no_capture:
            capture = Capture(a.out / 'capture', a.report, capture_save,
                              estimate_state_bytes(model, optimizer), info['capture'])
            capture.start()
        started, step = time.monotonic(), 0
        for epoch in range(cfg['epochs']):
            order = orders[epoch]
            count, total_loss = 0, 0.
            for window in update_windows(order, cfg['batch_decisions']):
                factor = lr_factor(step, info['total_updates'], cfg['warmup_updates'], cfg['min_lr_ratio'])
                optimizer.param_groups[0]['lr'] = cfg['encoder_lr'] * factor
                optimizer.param_groups[1]['lr'] = cfg['head_lr'] * factor
                torch.cuda.synchronize()
                tick = time.monotonic()
                context = dict(epoch=epoch + 1, completed_epochs=epoch, decision_offset=count,
                               phase='before_optimizer_update', attempted_update=step + 1,
                               window_uids=[items[i]['uid'] for i in window],
                               encoded_items_sha256=encoded_digest,
                               manifest=str(a.report / ('sampling-%d.json' % (epoch + 1))))
                try:
                    record = run_update(model, optimizer, items, window, torch.device('cuda'),
                                        cfg['pack_tokens'], False)
                except FloatingPointError:
                    if capture:
                        capture.observe(step, {}, context, nonfinite=True)
                    raise
                torch.cuda.synchronize()
                step += 1
                count += len(window)
                total_loss += record['loss'] * len(window)
                record.update(epoch=epoch + 1, update=step, decision_offset=count,
                              seconds=time.monotonic() - tick,
                              encoder_lr=optimizer.param_groups[0]['lr'], head_lr=optimizer.param_groups[1]['lr'],
                              elapsed_seconds=time.monotonic() - started,
                              peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                with (a.report / 'steps.jsonl').open('a') as f:
                    f.write(json.dumps(record) + '\n')
                if capture:
                    context.update(decision_offset=count, phase='after_optimizer_update',
                                   completed_epochs=epoch + int(count == len(order)))
                    capture.observe(step, record, context)
                tracker.step(record)
                if step % 20 == 0 or count == len(order):
                    print(json.dumps(record), flush=True)
            assert count == len(order)
            save_state(a.out / ('epoch-%d.pt' % (epoch + 1)), model, optimizer, cfg, audit, epoch + 1, step)
            tracker.epoch(epoch + 1, total_loss / count, step)
            with (a.report / 'epochs.jsonl').open('a') as f:
                f.write(json.dumps(dict(epoch=epoch + 1, decisions=count, mean_ce=total_loss / count)) + '\n')
        if capture:
            capture.finish()
        write_json(a.report / 'result.json', dict(status='complete', updates=step, epochs=cfg['epochs'],
                                                final_checkpoint=str(a.out / ('epoch-%d.pt' % cfg['epochs']))))
    signal.alarm(0)


if __name__ == '__main__':
    main()
