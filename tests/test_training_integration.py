"""Check Taihua's source snapshot and project entry points without model data."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / 'third_party/taihua_laya'
TRAINING_DEPS = all(importlib.util.find_spec(name) for name in ('torch', 'transformers', 'safetensors', 'yaml'))


class TrainingIntegrationTests(unittest.TestCase):
    def run_cli(self, *arguments, cwd=None):
        env = {**os.environ, 'PYTHONPATH': str(PROJECT / 'src'),
               'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
               'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        return subprocess.run([sys.executable, '-m', 'decisionrl.training', *arguments],
                              cwd=cwd, env=env, text=True, capture_output=True, check=True, timeout=90)

    def test_upstream_provenance_and_file_hashes(self):
        origin = json.loads((VENDOR / 'UPSTREAM.json').read_text())
        self.assertEqual(origin['repository'], 'Private source provided by Taihua Chen')
        self.assertEqual(origin['contributor'], 'Taihua Chen')
        for item in origin['files']:
            self.assertEqual(hashlib.sha256((VENDOR / item['path']).read_bytes()).hexdigest(), item['sha256'], item['path'])
        self.assertFalse((VENDOR / '.git').exists())
        self.assertFalse((VENDOR / '.vscode').exists())
        self.assertEqual(origin['license'], 'Apache-2.0')

    def test_info_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            origin = json.loads(self.run_cli('info', cwd=directory).stdout)
        self.assertEqual(origin['commit'], '79e2bd2b15fb69791d20e25ae69084e658697e28')

    @unittest.skipUnless(TRAINING_DEPS, 'Install the training extra for entrypoint tests')
    def test_original_script_help_is_forwarded(self):
        for stage, flag in [('sft', '--data-config'), ('rlcd', '--source-epoch'), ('export', '--checkpoint')]:
            result = self.run_cli(stage, '--help')
            self.assertIn(flag, result.stdout)

    @unittest.skipUnless(TRAINING_DEPS, 'Install the training extra for entrypoint tests')
    def test_frozen_sft_v5_dry_run(self):
        configs = VENDOR / 'research/training/eurobert/configs'
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_cli('sft', '--dry-run', '--config', str(configs / 'sft1_v5_config.json'),
                                  '--data-config', str(configs / 'data_mix_softlabel_v5.yaml'), cwd=directory)
        plan = json.loads(output.stdout)
        self.assertEqual(plan['total_updates'], 1875)
        self.assertEqual(plan['config']['epochs'], 1)
        self.assertEqual(sum(plan['quotas'].values()), 120000)
        self.assertTrue(plan['capture']['enabled'])


if __name__ == '__main__':
    unittest.main()
