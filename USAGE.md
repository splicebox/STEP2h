# STEP2h usage

STEP2h predicts exon, donor, and acceptor probabilities for the central
5,000 nucleotides of a 15,000-nucleotide input sequence. It includes six
human and mouse checkpoints:

| Model key | Training target |
|---|---|
| `human_general` | General human exons |
| `human_Alu` | Human Alu-overlapping exons |
| `human_L1` | Human L1-overlapping exons |
| `mouse_general` | Repeat-filtered general mouse exons |
| `mouse_SINE` | Mouse B1/B2/ID/PB1-overlapping exons |
| `mouse_L1` | Mouse L1-overlapping exons |

Mouse TE checkpoints were fine-tuned using all 14 RNA-seq collections.
The general mouse model was initialized from the human general model,
then the mouse TE models were initialized from the general mouse model.
The human TE models were initialized from the human general model.

## Install and test

Use Python 3.10 or later and install a compatible PyTorch build. From the
repository root:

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

Splice scores label the two intronic bases at a boundary. For an exon
`[s,e)` in transcript-oriented input, acceptor scores occupy `[s-2,s)`
and donor scores `[e,e+2)`. Output index `i` maps to input index `5000+i`.
See [post-processing and coordinate conventions](docs/postprocessing.md).

Python usage:

```python
from step2h import load_model, predict_windows

model = load_model("human_Alu", device="cpu")
scores = predict_windows(model, ["ACGT" * 3750])
```

## Scope

`training/` contains the model trainer, loss functions, dataset reader,
evaluation helpers, and configuration snapshots. See its README for
expected training inputs. Raw RNA-seq reads and derived training frames
are not bundled with the package.

Use `step2h-predict-sequence` to tile a longer FASTA record, run both
strands, and export candidate blocks and splice sites:

```bash
step2h-predict-sequence --model human_Alu --fasta regions.fa \
  --output predictions/regions --device cpu --save-scores
```

See [long-sequence outputs](docs/long_sequence_prediction.md) and
[model limitations](docs/model_use.md) before interpreting candidate calls.
Model weights contain parameter and buffer
tensors, without optimizer state; they support inference and new
fine-tuning, but cannot resume the original optimizer trajectory.
