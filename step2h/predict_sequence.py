"""Tile long FASTA records and export strand-specific exon and splice calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO
from Bio.Seq import reverse_complement

from . import load_model, model_manifest, predict_windows
from .postprocess import collapse_splice_scores, exon_blocks


CENTER = FLANK = 5000
UNKNOWN_TO_N = str.maketrans({chr(code): 'N' for code in range(128)
                             if chr(code) not in 'ACGT'})


def sequence_window(sequence, start):
    """Extract one 15-kb window, padding beyond the record with N."""
    left, right = start - FLANK, start + CENTER + FLANK
    return ('N' * max(0, -left) + sequence[max(0, left):min(len(sequence), right)]
            + 'N' * max(0, right - len(sequence)))


def predict_sequence(model, sequence, strand='+', batch_size=32):
    """Return reference-ordered scores and gap metadata for one strand.

    Minus-strand windows are reverse-complemented before inference. Scores
    are reversed back before final-tile trimming. Unknown positions are set
    to exon=0 and splice=(1,0,0); known-position scores remain model outputs.
    Memory use scales with record length; process one strand at a time.
    """
    if strand not in ('+', '-') or batch_size < 1:
        raise ValueError('Use strand + or - and a positive batch size')
    sequence = str(sequence).upper()
    if not sequence or not sequence.isascii():
        raise ValueError('Provide a nonempty ASCII DNA sequence')
    valid = np.isin(np.frombuffer(sequence.encode('ascii'), dtype=np.uint8),
                    list(b'ACGT'))
    sequence = sequence.translate(UNKNOWN_TO_N)
    exon = np.zeros(len(sequence), dtype=np.float32)
    splice = np.zeros((len(sequence), 3), dtype=np.float32)
    splice[:, 0] = 1
    tiles, starts = [], []
    for start in range(0, len(sequence), CENTER):
        end = min(start + CENTER, len(sequence))
        left, right = max(0, start - FLANK), min(len(sequence), start + CENTER + FLANK)
        skipped = not valid[start:end].any()
        tiles.append({
            'start': start, 'end': end, 'strand': strand,
            'valid_target_bases': int(valid[start:end].sum()),
            'unknown_window_bases': int((~valid[left:right]).sum()),
            'left_padding_bases': max(0, FLANK - start),
            'right_padding_bases': max(0, start + CENTER + FLANK - len(sequence)),
            'inference_skipped': bool(skipped),
        })
        if not skipped:
            starts.append(start)
    for offset in range(0, len(starts), batch_size):
        positions = starts[offset:offset + batch_size]
        windows = [sequence_window(sequence, start) for start in positions]
        if strand == '-':
            windows = [reverse_complement(window) for window in windows]
        predicted = predict_windows(model, windows)
        if any(not np.isfinite(values).all() for values in predicted.values()):
            raise ValueError('Nonfinite model predictions')
        for index, start in enumerate(positions):
            length = min(CENTER, len(sequence) - start)
            exon_scores = predicted['exon'][index]
            splice_scores = predicted['splice_site'][index]
            if strand == '-':
                exon_scores, splice_scores = exon_scores[::-1], splice_scores[::-1]
            exon[start:start + length] = exon_scores[:length]
            splice[start:start + length] = splice_scores[:length]
    exon[~valid] = 0
    splice[~valid] = [1, 0, 0]
    return {'exon': exon, 'splice_site': splice, 'valid_base_mask': valid, 'tiles': tiles}


def save_calls(directory, record, strand, predicted, args):
    blocks = exon_blocks(predicted['exon'], threshold=args.threshold,
                         merge_distance=args.merge_distance, min_length=args.min_length,
                         inclusive=args.threshold_rule == 'inclusive',
                         valid_base_mask=predicted['valid_base_mask'])
    with (directory / 'exons.bed').open('x') as handle:
        for number, (start, end) in enumerate(blocks, 1):
            peak = round(1000 * float(predicted['exon'][start:end].max()))
            handle.write(f'{record}\t{start}\t{end}\texon_{number}\t{peak}\t{strand}\n')
    # Preserve raw anchor scores before applying the published renormalization.
    raw = collapse_splice_scores(predicted['splice_site'], strand, renormalize=False)
    counts = {'exons': len(blocks)}
    with (directory / 'splice_sites.tsv').open('x', newline='') as table:
        writer = csv.writer(table, delimiter='\t', lineterminator='\n')
        writer.writerow(('record', 'start', 'end', 'strand', 'site',
                         'raw_pair_peak', 'collapsed_score', 'selection_score'))
        for column, label in ((1, 'donor'), (2, 'acceptor')):
            positions = np.flatnonzero((raw[:, column] > 0) & predicted['valid_base_mask'])
            peaks = raw[positions, column]
            collapsed = peaks / raw[positions].sum(axis=1)
            selection = collapsed if args.splice_score == 'collapsed' else peaks
            keep = selection > args.splice_threshold
            positions, peaks = positions[keep], peaks[keep]
            collapsed, selection = collapsed[keep], selection[keep]
            with (directory / f'{label}.bed').open('x') as bed:
                for position, peak, candidate, score in zip(positions, peaks, collapsed, selection):
                    position = int(position)
                    bed.write(f'{record}\t{position}\t{position + 1}\t{label}\t'
                              f'{round(1000 * float(score))}\t{strand}\n')
                    writer.writerow((record, position, position + 1, strand, label,
                                     float(peak), float(candidate), float(score)))
            counts[label] = len(positions)
    return counts


def run(args):
    torch.set_num_threads(4)
    model = load_model(args.model, args.device)
    strands = ('+', '-') if args.strands == 'both' else (args.strands,)
    records, seen = [], set()
    for index, record in enumerate(SeqIO.parse(args.fasta, 'fasta')):
        if record.id in seen:
            raise ValueError(f'Duplicate FASTA record ID: {record.id}')
        seen.add(record.id)
        root = args.output / f'record_{index:05d}'
        root.mkdir()
        entry = {'record': record.id, 'length': len(record.seq),
                 'directory': root.name, 'strands': {}}
        for strand in strands:
            predicted = predict_sequence(model, record.seq, strand, args.batch_size)
            directory = root / ('plus' if strand == '+' else 'minus')
            directory.mkdir()
            if strand == strands[0]:
                np.save(root / 'valid_base_mask.npy', predicted['valid_base_mask'])
            with (directory / 'tiles.tsv').open('x', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(predicted['tiles'][0]),
                                        delimiter='\t', lineterminator='\n')
                writer.writeheader()
                writer.writerows(predicted['tiles'])
            counts = save_calls(directory, record.id, strand, predicted, args)
            if args.save_scores:
                np.savez_compressed(directory / 'scores.npz', exon=predicted['exon'],
                                    splice_site=predicted['splice_site'],
                                    valid_base_mask=predicted['valid_base_mask'])
            entry['strands'][strand] = counts
            print(f'{record.id} {strand}: {counts}', flush=True)
            del predicted
        records.append(entry)
    if not records:
        raise ValueError('No FASTA records')
    source_hash = hashlib.sha256()
    with args.fasta.open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            source_hash.update(chunk)
    with (args.output / 'complete.json').open('x') as handle:
        json.dump({
            'model': args.model, 'weights_sha256': model_manifest()[args.model]['weights_sha256'],
            'fasta_sha256': source_hash.hexdigest(),
            'center_nt': CENTER, 'flank_nt': FLANK,
            'coordinate_convention': '0-based, half-open, reference FASTA orientation',
            'splice_channels': ['background', 'donor', 'acceptor'],
            'exon_threshold': args.threshold, 'threshold_rule': args.threshold_rule,
            'merge_distance_inclusive': args.merge_distance, 'min_length': args.min_length,
            'splice_threshold': args.splice_threshold, 'splice_selection_score': args.splice_score,
            'saved_scores': args.save_scores, 'records': records,
        }, handle, indent=2)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=list(model_manifest()))
    parser.add_argument('--fasta', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--strands', choices=('both', '+', '-'), default='both')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--threshold-rule', choices=('strict', 'inclusive'), default='strict',
                        help='Exon threshold: strict > or inclusive >= (benchmark)')
    parser.add_argument('--merge-distance', type=int, default=150,
                        help='Join if next start minus previous inclusive end is below this distance')
    parser.add_argument('--min-length', type=int, default=20)
    parser.add_argument('--splice-threshold', type=float, default=0.5)
    parser.add_argument('--splice-score', choices=('collapsed', 'raw'), default='collapsed',
                        help='Select sites by historical renormalized score or raw pair peak')
    parser.add_argument('--save-scores', action='store_true',
                        help='Save per-base probabilities in reference-coordinate order')
    args = parser.parse_args()
    if args.batch_size < 1 or args.merge_distance < 0 or args.min_length < 1:
        parser.error('Use a positive batch size/minimum length and nonnegative merge distance')
    if not 0 <= args.threshold <= 1 or not 0 <= args.splice_threshold <= 1:
        parser.error('Thresholds must be in [0, 1]')
    if args.output.exists():
        parser.error(f'--output already exists: {args.output}')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except BaseException:
        shutil.rmtree(args.output, ignore_errors=True)
        raise


if __name__ == '__main__':
    main()
