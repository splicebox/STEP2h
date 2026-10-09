"""Predict FASTA records that each contain one 15,000-nt DNA window."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO

from . import load_model, model_manifest, predict_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=list(model_manifest()))
    parser.add_argument('--fasta', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.output.exists():
        parser.error(f'--output already exists: {args.output}')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except BaseException:
        # This run created the directory; remove it so the path can be reused.
        shutil.rmtree(args.output, ignore_errors=True)
        raise


def run(args):
    torch.set_num_threads(4)
    model = load_model(args.model, args.device)
    batch, names, parts, total = [], [], [], 0

    def save_batch():
        nonlocal total
        output = predict_windows(model, batch)
        name = f'batch_{len(parts):05d}.npz'
        np.savez_compressed(args.output / name, names=np.array(names), **output)
        parts.append({'file': name, 'records': len(names)})
        total += len(names)
        batch.clear()
        names.clear()

    for record in SeqIO.parse(args.fasta, 'fasta'):
        sequence = str(record.seq)
        if len(sequence) != 15000:
            raise ValueError(f'{record.id}: expected 15,000 nt, got {len(sequence)}')
        batch.append(sequence)
        names.append(record.id)
        if len(batch) == args.batch_size:
            save_batch()
    if batch:
        save_batch()
    if total == 0:
        raise ValueError('No FASTA records')
    (args.output / 'complete.json').write_text(json.dumps({
        'model': args.model, 'records': total, 'parts': parts,
        'input_nt': 15000, 'output_nt': 5000,
        'splice_channels': ['background', 'donor', 'acceptor']}, indent=2) + '\n')
    print(f'Predicted {total} windows in {len(parts)} batches: {args.output}')


if __name__ == '__main__':
    main()
