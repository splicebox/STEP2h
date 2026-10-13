"""STEP2h inference using the six frozen human and mouse checkpoints."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .model import STEP_Multi


MODELS = Path(__file__).resolve().parent / 'models'


def model_manifest():
    return json.loads((MODELS / 'manifest.json').read_text())['models']


def load_model(name, device='cpu'):
    info = model_manifest()[name]
    path = MODELS / info['weights']
    if hashlib.sha256(path.read_bytes()).hexdigest() != info['weights_sha256']:
        raise ValueError(f'Checkpoint checksum failed: {name}')
    model = STEP_Multi(**info['architecture'])
    state = torch.load(path, map_location='cpu', weights_only=True)['model']
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict_windows(model, sequences):
    """Return central-5kb probabilities for 15kb inputs in their supplied orientation.

    Splice channel order is background, donor, acceptor. Non-ACGT symbols
    encode as zeros. Inputs are not automatically reverse-complemented.
    For an exon [s,e) in input orientation, the acceptor spans [s-2,s)
    and donor [e,e+2). Output index i corresponds to input index 5000+i.
    """
    if not sequences or any(len(s) != 15000 for s in sequences):
        raise ValueError('Provide one or more DNA windows of exactly 15,000 nt')
    lookup = np.zeros((256, 4), dtype=np.float32)
    for column, base in enumerate(b'ACGT'):
        lookup[base, column] = 1
    encoded = lookup[np.stack([np.frombuffer(s.upper().encode('ascii'), dtype=np.uint8)
                               for s in sequences])]
    device = next(model.parameters()).device
    with torch.inference_mode():
        exon, splice = model(torch.from_numpy(encoded).to(device))
        exon = torch.sigmoid(exon).squeeze(1).cpu().numpy()
        splice = torch.softmax(splice, dim=1).permute(0, 2, 1).cpu().numpy()[:, :, [0, 2, 1]]
    return {'exon': exon, 'splice_site': splice}
