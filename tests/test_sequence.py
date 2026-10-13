import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO
from Bio.Seq import reverse_complement

from step2h import load_model, predict_windows
from step2h.postprocess import exon_blocks
from step2h.predict_sequence import predict_sequence, sequence_window


class SequenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = load_model('human_general')
        demo = Path(__file__).resolve().parents[1] / 'demo/hg38_windows.fa'
        with demo.open() as handle:
            cls.sequence = str(next(SeqIO.parse(handle, 'fasta')).seq).upper()

    def test_tiling_matches_fixed_window_api_on_both_strands(self):
        for strand in ('+', '-'):
            with self.subTest(strand=strand):
                tiled = predict_sequence(self.model, self.sequence, strand, batch_size=2)
                oriented = self.sequence if strand == '+' else reverse_complement(self.sequence)
                fixed = predict_windows(self.model, [oriented])
                for task in ('exon', 'splice_site'):
                    expected = fixed[task][0]
                    if strand == '-':
                        expected = expected[::-1]
                    np.testing.assert_allclose(tiled[task][5000:10000], expected,
                                               atol=2e-5, rtol=2e-5)

    def test_partial_minus_tile_is_reversed_before_padding_is_trimmed(self):
        sequence = self.sequence[:7003]
        window = sequence + 'N' * (15000 - len(sequence))
        expected = predict_windows(self.model, [reverse_complement(window)])
        tiled = predict_sequence(self.model, sequence, '-', batch_size=2)
        for task in ('exon', 'splice_site'):
            np.testing.assert_allclose(tiled[task][5000:], expected[task][0][::-1][:2003],
                                       atol=2e-5, rtol=2e-5)
        self.assertEqual(tiled['tiles'][-1]['right_padding_bases'], 7997)

    def test_unknown_mask_and_context_flags(self):
        sequence = 'N' * 5000 + self.sequence[5000:]
        tiled = predict_sequence(self.model, sequence, '+')
        self.assertTrue(tiled['tiles'][0]['inference_skipped'])
        self.assertEqual(tiled['tiles'][1]['unknown_window_bases'], 5000)
        self.assertEqual(tiled['tiles'][0]['left_padding_bases'], 5000)
        self.assertFalse(tiled['valid_base_mask'][:5000].any())
        np.testing.assert_array_equal(tiled['exon'][:5000], 0)
        np.testing.assert_array_equal(tiled['splice_site'][:5000],
                                      np.tile([1., 0., 0.], (5000, 1)))

    def test_chaining_across_target_boundary(self):
        scores = np.zeros(10000)
        scores[4990:5010] = 0.9
        self.assertEqual(exon_blocks(scores), [(4990, 5010)])
        for start in (0, 5000, 10000):
            window = sequence_window(self.sequence, start)
            self.assertEqual(len(window), 15000)
            self.assertEqual(window[5000:10000], self.sequence[start:start + 5000])

    def test_non_acgt_context_stays_unknown_after_reverse_complement(self):
        sequence = self.sequence[:3100] + 'U' * 100 + self.sequence[3200:7003]
        for strand in ('+', '-'):
            observed = predict_sequence(self.model, sequence, strand)
            expected = predict_sequence(self.model, sequence.replace('U', 'N'), strand)
            for task in ('exon', 'splice_site', 'valid_base_mask'):
                np.testing.assert_array_equal(observed[task], expected[task])

    def test_cli_exports_reference_coordinates_scores_and_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'sequence.fa', Path(tmp) / 'calls'
            source.write_text(f'>chr_demo\n{self.sequence}\n')
            command = [sys.executable, '-m', 'step2h.predict_sequence', '--model', 'human_general',
                       '--fasta', str(source), '--output', str(output), '--strands', '+',
                       '--threshold-rule', 'inclusive', '--save-scores']
            subprocess.run(command, check=True, capture_output=True, text=True)
            complete = json.loads((output / 'complete.json').read_text())
            self.assertEqual(complete['threshold_rule'], 'inclusive')
            self.assertEqual(complete['splice_selection_score'], 'collapsed')
            self.assertEqual(complete['records'][0]['record'], 'chr_demo')
            root = output / 'record_00000'
            valid = np.load(root / 'valid_base_mask.npy', allow_pickle=False)
            self.assertEqual(valid.shape, (15000,))
            with np.load(root / 'plus/scores.npz', allow_pickle=False) as saved:
                self.assertEqual(saved['exon'].shape, (15000,))
                blocks = exon_blocks(saved['exon'], inclusive=True, valid_base_mask=valid)
            actual = [tuple(map(int, row.split('\t')[1:3]))
                      for row in (root / 'plus/exons.bed').read_text().splitlines()]
            self.assertEqual(actual, blocks)
            refused = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertTrue((output / 'complete.json').exists())

    def test_failed_sequence_run_cleans_up_created_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'sequence.fa', Path(tmp) / 'calls'
            source.write_text('>empty\n')
            command = [sys.executable, '-m', 'step2h.predict_sequence', '--model', 'human_general',
                       '--fasta', str(source), '--output', str(output)]
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('nonempty ASCII DNA sequence', failed.stderr)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
