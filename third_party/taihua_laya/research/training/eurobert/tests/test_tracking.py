import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.training.eurobert.tracking import SwanTracker


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', choices=['offline', 'local', 'online'])
    p.add_argument('--logdir', type=Path)
    a = p.parse_args()
    record = dict(update=1, loss=.5, grad_norm=1.2, tokens=128, decisions=4, seconds=.25,
                  encoder_lr=1e-5, head_lr=4e-5, epoch=1, peak_gib=0.)
    fake = SimpleNamespace(init=Mock(), log=Mock(), finish=Mock(), Settings=Mock())
    with patch.dict(sys.modules, swanlab=fake):
        with SwanTracker('disabled', 'test', None, 'test', '.', {}) as tracker:
            tracker.step(record)
            tracker.epoch(1, .5, 1)
        fake.init.assert_not_called()
        fake.log.assert_not_called()
        fake.finish.assert_not_called()
        with SwanTracker('offline', 'test', None, 'test', '.', {}) as tracker:
            tracker.step(record)
            tracker.epoch(1, .5, 1)
        metrics = fake.log.call_args_list[0].args[0]
        assert metrics['train/tokens_per_second'] == 512
        assert metrics['train/decisions_per_second'] == 16
        assert fake.log.call_args_list[0].kwargs['step'] == 1
        fake.finish.assert_called_with(state='success')
        try:
            with SwanTracker('offline', 'test', None, 'test', '.', {}):
                raise RuntimeError('test failure')
        except RuntimeError:
            pass
        else:
            raise AssertionError('Training error swallowed')
        fake.finish.assert_called_with(state='crashed')
    print('PASS disabled mode, metric mapping, step alignment and failure lifecycle')
    if a.smoke:
        if a.logdir is None:
            p.error('--logdir is required for smoke test')
        with SwanTracker(a.smoke, 'laya-euro', None, 'integration-smoke', a.logdir,
                         {'smoke_test': True, 'training': False, 'initialization': 'none'}) as tracker:
            tracker.step(record)
            tracker.epoch(1, .5, 1)
        print('PASS real SDK smoke: ' + a.smoke + ' (synthetic metrics, no model or GPU)')


if __name__ == '__main__':
    main()
