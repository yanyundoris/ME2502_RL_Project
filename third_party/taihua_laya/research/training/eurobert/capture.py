"""Local, bounded Scheme A capture for CE2; no changes to optimizer updates."""
from collections import deque
import json
import hashlib
import math
from pathlib import Path
import shutil
import statistics
import time
import zipfile


GIB = 2 ** 30
DEFAULTS = dict(enabled=True, interval=100, rolling_states=1, event_windows=1,
                budget_gib=30, loss_threshold=1.5, loss_window=10, warmup=100,
                review_runs=5, review_updates=10000)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def input_digest(items):
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps(item, sort_keys=True, separators=(',', ':'),
                                 default=lambda value: value.tolist()).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def review_history(root, runs=5, updates=10000):
    # Count only the consecutive tail of successfully monitored complete runs.
    histories = []
    for path in Path(root).glob('*/capture-status.json'):
        try:
            value = json.loads(path.read_text())
            histories.append((value.get('updated_ns', path.stat().st_mtime_ns), value))
        except (OSError, ValueError):
            continue
    clean_runs = clean_updates = 0
    for _, value in sorted(histories, reverse=True, key=lambda row: row[0]):
        if value.get('status') != 'complete' or value.get('alerts') or value.get('save_failures'):
            break
        clean_runs += 1
        clean_updates += value['updates']
    return dict(clean_runs=clean_runs, clean_updates=clean_updates,
                review_due=clean_runs >= runs and clean_updates >= updates,
                note='Review disabling capture; absence of triggers does not prove stability. Never auto-disable.')


class Capture:
    def __init__(self, output, report, save, estimate_bytes, config=None):
        self.cfg = dict(DEFAULTS, **(config or {}))
        self.output, self.report, self.save = Path(output), Path(report), save
        self.output.mkdir(exist_ok=False)
        self.recent = deque(maxlen=self.cfg['loss_window'])
        self.rolling, self.protected = None, set()
        self.event_saved = False
        self.alerts = self.failures = self.updates = 0
        self.dense_until = 0
        self.estimate = estimate_bytes
        self.status('running')

    def log(self, **event):
        with (self.report / 'capture-events.jsonl').open('a') as f:
            f.write(json.dumps(event) + '\n')

    def status(self, status):
        write_json(self.report / 'capture-status.json', dict(
            status=status, updated_ns=time.time_ns(), event_slot_used=self.event_saved,
            updates=self.updates, alerts=self.alerts, save_failures=self.failures,
            config=self.cfg, rolling=str(self.rolling) if self.rolling else None,
            protected=sorted(str(p) for p in self.protected)))

    def snapshot(self, step, context):
        suffix = '-nonfinite' if context.get('phase') == 'before_optimizer_update' else ''
        path = self.output / ('step-%06d%s.pt' % (step, suffix))
        if path.exists():
            return path
        size = sum(p.stat().st_size for p in self.output.iterdir() if p.is_file())
        reserve = max(self.estimate, max((p.stat().st_size for p in self.output.glob('*.pt')), default=0))
        try:
            if size + reserve > self.cfg['budget_gib'] * GIB:
                raise OSError('Capture budget exhausted; preserving previous states')
            if shutil.disk_usage(self.output).free < reserve + GIB:
                raise OSError('Insufficient free space; preserving previous states')
            self.save(path, step, context)
            # Structural validation, not a full tensor/CRC reload of a multi-GiB state.
            with zipfile.ZipFile(path) as archive:
                if not any(n.endswith('/data.pkl') for n in archive.namelist()):
                    raise OSError('Invalid training checkpoint archive')
            if path.stat().st_size > reserve:
                raise OSError('Checkpoint exceeded reserved size')
            return path
        except (OSError, RuntimeError, zipfile.BadZipFile) as error:
            path.unlink(missing_ok=True)
            path.with_suffix('.tmp').unlink(missing_ok=True)
            self.failures += 1
            self.log(update=step, kind='save_failed', error=str(error))
            print('CAPTURE WARNING: ' + str(error), flush=True)
            return None

    def control(self, step):
        path = self.report / 'capture-control.json'
        if path.exists():
            try:
                command = json.loads(path.read_text())
                duration = command['dense_steps']
                if type(duration) is not int or not 1 <= duration <= 200:
                    raise ValueError('dense_steps must be an integer in 1..200')
                self.dense_until = step + duration - 1
                self.log(update=step, kind='dense_capture', through=self.dense_until)
            except (ValueError, KeyError, TypeError) as error:
                self.log(update=step, kind='invalid_control', error=str(error))
            path.unlink()

    def observe(self, step, row, context, nonfinite=False):
        self.updates = step
        self.control(step)
        if not nonfinite:
            self.recent.append(row['loss'])
        sustained = (step > self.cfg['warmup'] and len(self.recent) == self.recent.maxlen
                     and statistics.median(self.recent) > self.cfg['loss_threshold'])
        trigger = nonfinite or sustained
        if trigger:
            self.alerts += 1
            self.log(update=step, kind='nonfinite' if nonfinite else 'sustained_loss',
                     slot_used=self.event_saved, context=context)
            if not self.event_saved:
                self.event_saved = True
                # Freeze before attempting the write, even if disk space is exhausted.
                if self.rolling:
                    self.protected.add(self.rolling)
                path = self.snapshot(step, context)
                if path:
                    self.protected.add(path)
        elif row.get('grad_norm', 0) > 100:
            self.log(update=step, kind='gradient_warning', grad_norm=row['grad_norm'])
        interval = 10 if step <= self.dense_until else self.cfg['interval']
        if not nonfinite and step % interval == 0:
            path = self.snapshot(step, context)
            if path:
                old, self.rolling = self.rolling, path
                if old and old != path and old not in self.protected:
                    old.unlink()
        self.status('failed' if nonfinite else 'running')

    def start(self):
        self.rolling = self.snapshot(0, dict(completed_epochs=0, epoch=1, decision_offset=0,
                                            phase='initial'))
        self.status('running')

    def finish(self):
        self.status('complete')
        review = review_history(self.report.parent, self.cfg['review_runs'], self.cfg['review_updates'])
        write_json(self.report / 'capture-review.json', review)
        if review['review_due']:
            print('CAPTURE REVIEW: 5+ complete runs and 10,000+ updates without instability triggers. '
                  'Consider disabling after review; capture remains enabled.', flush=True)


def estimate_state_bytes(model, optimizer):
    # AdamW's moments may not exist until update 1. Reserve them from the outset.
    model_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    moments = sum(2 * p.numel() * p.element_size() for g in optimizer.param_groups for p in g['params'])
    return math.ceil((model_bytes + moments) * 1.05) + 16 * 1024 ** 2
