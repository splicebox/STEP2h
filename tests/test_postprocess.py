import unittest

import numpy as np

from step2h.postprocess import (
    chain_predicted_segments, collapse_splice_scores, exon_blocks, segment_counts,
)


class PostprocessTest(unittest.TestCase):
    def test_exact_merge_distance_and_length_filter_order(self):
        mask = np.zeros(200, dtype=bool)
        mask[5:15] = True
        mask[163:173] = True
        self.assertEqual(chain_predicted_segments(mask), [(5, 172)])
        mask[163] = False
        self.assertEqual(chain_predicted_segments(mask), [])

    def test_threshold_equality_is_explicit(self):
        self.assertEqual(exon_blocks([0.5] * 20), [])
        self.assertEqual(exon_blocks([0.5] * 20, inclusive=True), [(0, 20)])

    def test_short_introns_and_unknown_bases_can_be_bridged(self):
        scores = np.ones(329)
        scores[100:229] = 0
        self.assertEqual(exon_blocks(scores), [(0, 329)])
        valid = np.ones(329, dtype=bool)
        valid[100:229] = False
        self.assertEqual(exon_blocks(np.ones(329), valid_base_mask=valid), [(0, 329)])
        self.assertEqual(exon_blocks(scores, merge_distance=1), [(0, 100), (229, 329)])

    def test_matching_allows_multiple_truth_exons_per_block(self):
        truth = [(10, 20), (30, 40)]
        self.assertEqual(segment_counts(truth, [(15, 35), (100, 110)]),
                         {'TP': 2, 'FP': 1, 'FN': 0})
        self.assertEqual(segment_counts(truth, [(16, 34)]),
                         {'TP': 0, 'FP': 1, 'FN': 2})

    def test_splice_anchor_orientation_and_raw_scores(self):
        scores = np.tile([1., 0., 0.], (20, 1))
        scores[5:7] = [0.2, 0.6, 0.2]
        scores[10:12] = [0.2, 0.1, 0.7]
        plus = collapse_splice_scores(scores, '+', renormalize=False)
        minus = collapse_splice_scores(scores, '-', renormalize=False)
        self.assertAlmostEqual(plus[4, 1], 0.6)
        self.assertAlmostEqual(plus[12, 2], 0.7)
        self.assertAlmostEqual(minus[7, 1], 0.6)
        self.assertAlmostEqual(minus[9, 2], 0.7)
        self.assertEqual(collapse_splice_scores(scores, '+')[4, 1], 1.)
        self.assertEqual(collapse_splice_scores(scores, '-')[9, 2], 1.)

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(exon_blocks([]), [])
        self.assertEqual(segment_counts([], [(1, 5)]), {'TP': 0, 'FP': 1, 'FN': 0})
        self.assertEqual(collapse_splice_scores(np.zeros((0, 3))).shape, (0, 3))
        with self.assertRaises(ValueError):
            exon_blocks([np.nan])
        with self.assertRaises(ValueError):
            collapse_splice_scores(np.zeros((3, 2)))


if __name__ == '__main__':
    unittest.main()
