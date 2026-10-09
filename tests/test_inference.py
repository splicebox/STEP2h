import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

from step2h import load_model, model_manifest, predict_windows


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_six_models_load_and_predict(self):
        models = model_manifest()
        self.assertEqual(set(models), {'human_general', 'human_Alu', 'human_L1',
                                       'mouse_general', 'mouse_SINE', 'mouse_L1'})
        for name in models:
            with self.subTest(model=name):
                model = load_model(name)
                self.assertEqual(sum(p.numel() for p in model.parameters()), 2780036)
                scores = predict_windows(model, ['ACGT' * 3750])
                self.assertEqual(scores['exon'].shape, (1, 5000))
                self.assertEqual(scores['splice_site'].shape, (1, 5000, 3))
                self.assertTrue(np.isfinite(scores['exon']).all())
                np.testing.assert_allclose(scores['splice_site'].sum(-1), 1, atol=1e-6)

    def test_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            predict_windows(None, ['ACGT'])

    def test_cli_batches_preserve_names_and_channel_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/'windows.fa', Path(tmp)/'calls'
            sequence = 'ACGT' * 3750
            source.write_text(f'>one\n{sequence}\n>two\n{sequence}\n')
            subprocess.run([sys.executable, '-m', 'step2h.predict', '--model', 'mouse_SINE',
                            '--fasta', str(source), '--output', str(output), '--batch-size', '1'], check=True)
            complete = json.loads((output/'complete.json').read_text())
            self.assertEqual(complete['records'], 2)
            self.assertEqual(complete['splice_channels'], ['background', 'donor', 'acceptor'])
            expected = predict_windows(load_model('mouse_SINE'), [sequence])
            for index, name in enumerate(('one', 'two')):
                with np.load(output/f'batch_{index:05d}.npz') as data:
                    self.assertEqual(data['names'].tolist(), [name])
                    for task in ('exon', 'splice_site'):
                        np.testing.assert_allclose(data[task], expected[task], atol=2e-5, rtol=2e-5)

    def test_failed_run_removes_only_its_own_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/'windows.fa', Path(tmp)/'calls'
            source.write_text(f">good\n{'ACGT' * 3750}\n>short\nACGT\n")
            command = [sys.executable, '-m', 'step2h.predict', '--model', 'mouse_SINE',
                       '--fasta', str(source), '--output', str(output), '--batch-size', '1']
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('short: expected 15,000 nt, got 4', failed.stderr)
            self.assertFalse(output.exists())
            output.mkdir()
            (output/'keep.txt').write_text('existing')
            refused = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn(f'--output already exists: {output}', refused.stderr)
            self.assertEqual((output/'keep.txt').read_text(), 'existing')


if __name__ == '__main__':
    unittest.main()
