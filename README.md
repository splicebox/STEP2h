# STEP2h

STEP2h predicts exon, donor, and acceptor probabilities for the central
5,000 nucleotides of a 15,000-nucleotide DNA window. This repository
contains six human and mouse checkpoints:

| Model key | Training target |
|---|---|
| `human_general` | General human exons |
| `human_Alu` | Human Alu-overlapping exons |
| `human_L1` | Human L1-overlapping exons |
| `mouse_general` | Repeat-filtered general mouse exons |
| `mouse_SINE` | Mouse B1/B2/ID/PB1-overlapping exons |
| `mouse_L1` | Mouse L1-overlapping exons |

The human TE checkpoints were initialized from the human general model.
The mouse general model was initialized from the human general model;
the mouse TE checkpoints were then fine-tuned from the mouse general
model using all 14 mouse RNA-seq collections.

## Install

Use Python 3.10 or later and install a compatible PyTorch build. From
the repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Predict windows

Each FASTA record must be exactly 15,000 nucleotides. Predictions cover
positions 5,000-9,999 (0-based) in the supplied orientation. To predict
the opposite genomic strand, reverse-complement the input sequence.
Non-ACGT symbols are encoded as zero vectors.

```bash
step2h-predict --model human_Alu --fasta windows.fa \
  --output predictions/human_Alu --device cuda:0
```

Use `--device cpu` for CPU inference. The output directory must not
already exist. Each compressed NPZ contains `names`, `exon`, and
`splice_site` arrays. The splice channels are background, donor, and
acceptor, in that order. `complete.json` is written after all records
have been processed.

The Python API accepts a list of 15-kb sequences:

```python
from step2h import load_model, predict_windows

model = load_model("human_Alu", device="cpu")
scores = predict_windows(model, ["ACGT" * 3750])
```

## Benchmarks and training

The `docs/` directory contains [splice-site tables and radars](docs/splice_site_benchmark.md)
and [TE exon-block results split by internal and terminal exons](docs/segment_benchmark.md).
The segment tables include raw TP, FP, and FN counts alongside normalized
scores. Human and mouse panels use different annotations and test sets.

`training/` contains the trainer, dataset reader, evaluation helpers,
and configuration snapshots; see [training/README.md](training/README.md)
for input requirements. Raw RNA-seq reads and derived training frames
are not bundled with the repository.

The prediction command handles fixed windows. It does not tile whole
genomes or chain exon blocks. Checkpoints contain model weights without
optimizer state, so they cannot resume the original optimizer trajectory.
