"""Exon chaining, overlap counts, and the published splice-site collapse."""

from __future__ import annotations

import numpy as np


def chain_predicted_segments(binary_arr, coords=None, minimal_gap=150, min_length=20):
    """Return inclusive intervals using the published start-to-end distance rule.

    Consecutive runs join when next_start - previous_end < minimal_gap.
    Length filtering follows joining. This can bridge genuine short introns.
    """
    mask = np.asarray(binary_arr, dtype=bool)
    if mask.ndim != 1:
        raise ValueError('binary_arr must be one-dimensional')
    coordinates = np.arange(len(mask)) if coords is None else np.asarray(coords)
    if coordinates.shape != mask.shape or np.any(np.diff(coordinates) <= 0):
        raise ValueError('coords must match the mask and increase strictly')
    if minimal_gap < 0 or min_length < 0:
        raise ValueError('Distance and minimum length must be nonnegative')
    if not mask.any():
        return []
    transitions = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = coordinates[np.flatnonzero(transitions == 1)]
    ends = coordinates[np.flatnonzero(transitions == -1) - 1]
    segments = []
    start, end = int(starts[0]), int(ends[0])
    for next_start, next_end in zip(starts[1:], ends[1:]):
        if next_start - end < minimal_gap:
            end = int(next_end)
        else:
            if end - start + 1 >= min_length:
                segments.append((start, end))
            start, end = int(next_start), int(next_end)
    if end - start + 1 >= min_length:
        segments.append((start, end))
    return segments


def exon_blocks(scores, threshold=0.5, merge_distance=150, min_length=20,
                inclusive=False, valid_base_mask=None):
    """Return 0-based half-open exon blocks in the supplied score orientation.

    inclusive=False reproduces the genome scan's > threshold rule;
    inclusive=True reproduces the segment benchmark's >= threshold rule.
    Invalid bases are masked before joining; joining can still bridge them.
    """
    probabilities = np.asarray(scores)
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
        raise ValueError('scores must be a finite one-dimensional array')
    if not 0 <= threshold <= 1:
        raise ValueError('threshold must be in [0, 1]')
    mask = probabilities >= threshold if inclusive else probabilities > threshold
    if valid_base_mask is not None:
        valid = np.asarray(valid_base_mask, dtype=bool)
        if valid.shape != mask.shape:
            raise ValueError('valid_base_mask must match scores')
        mask &= valid
    return [(start, end + 1) for start, end in chain_predicted_segments(
        mask, minimal_gap=merge_distance, min_length=min_length)]


def segment_counts(truth_blocks, predicted_blocks, overlap_threshold=5):
    """Count the published relaxed overlap matches for one gene.

    Inputs are 0-based half-open intervals. TP counts matched truth blocks,
    FP unmatched predicted blocks, and FN unmatched truth blocks. Multiple
    matches are allowed; matching does not require exact exon boundaries.
    """
    if overlap_threshold < 1:
        raise ValueError('overlap_threshold must be positive')
    truth = np.asarray(truth_blocks, dtype=np.int64).reshape(-1, 2)
    predicted = np.asarray(predicted_blocks, dtype=np.int64).reshape(-1, 2)
    if any(np.any(blocks[:, 1] <= blocks[:, 0]) for blocks in (truth, predicted)):
        raise ValueError('Intervals must have positive length')
    if len(truth) == 0 or len(predicted) == 0:
        return {'TP': 0, 'FP': len(predicted), 'FN': len(truth)}
    overlap = np.maximum(0, np.minimum(truth[:, None, 1], predicted[None, :, 1])
                         - np.maximum(truth[:, None, 0], predicted[None, :, 0]))
    matched = overlap >= overlap_threshold
    tp = int(matched.any(axis=1).sum())
    return {'TP': tp, 'FP': int((~matched.any(axis=0)).sum()), 'FN': len(truth) - tp}


def collapse_splice_scores(scores, strand='+', reduction='max', renormalize=True):
    """Map adjacent two-base labels onto the splice-bearing exonic base.

    Input channels are background, donor, acceptor, in reference-coordinate
    order. On +, donor anchors are pair_start-1 and acceptor pair_start+2;
    on -, donor anchors are pair_start+2 and acceptor pair_start-1.
    renormalize=True reproduces the historical collapse. Its resulting scores
    are candidate scores rather than raw model probabilities. With False,
    each anchor retains the combined raw head score and background is zero.
    """
    values = np.asarray(scores)
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('scores must be a finite array of shape [L, 3]')
    if strand not in ('+', '-'):
        raise ValueError('strand must be + or -')
    if reduction not in ('max', 'mean'):
        raise ValueError('reduction must be max or mean')
    collapsed = np.zeros_like(values)
    labels = values.argmax(axis=1)
    for column in (1, 2):
        pairs = np.flatnonzero((labels[:-1] == column) & (labels[1:] == column))
        shift = -1 if (strand, column) in (('+', 1), ('-', 2)) else 2
        positions = pairs + shift
        valid = (positions >= 0) & (positions < len(values))
        positions, pairs = positions[valid], pairs[valid]
        if reduction == 'max':
            combined = np.maximum(values[pairs, column], values[pairs + 1, column])
        else:
            combined = (values[pairs, column] + values[pairs + 1, column]) / 2
        np.maximum.at(collapsed[:, column], positions, combined)
    if renormalize:
        sums = collapsed.sum(axis=1)
        nonzero = sums > 0
        collapsed[nonzero] /= sums[nonzero, None]
        collapsed[~nonzero, 0] = 1
    return collapsed
