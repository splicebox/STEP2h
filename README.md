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

## Demo

To check an installation against the bundled hg38 sample windows, run:

```bash
bash demo/run_demo.sh
```

See [demo/README.md](demo/README.md) for GPU use, the windows, and how
to read the output.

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
already exist. `complete.json` is written after all records have been
processed. Each compressed NPZ contains:

| Array | Shape | Dtype | Description |
|---|---|---|---|
| `names` | `(N,)` | str | FASTA record IDs |
| `exon` | `(N, 5000)` | float32 | Per-position exon probability (sigmoid, 0–1) |
| `splice_site` | `(N, 5000, 3)` | float32 | Per-position splice class probabilities (softmax); channels are background, donor, acceptor |

A position with `exon > 0.5` is predicted exonic. The splice-site
channels sum to 1.0 at every position.

Splice scores label **two intronic bases**, rather than the first or last
exonic base. For an exon `[s,e)` in the supplied 0-based, transcript-oriented
sequence, acceptor scores occupy `[s-2,s)` (usually AG) and donor scores
`[e,e+2)` (usually GT). Two adjacent high values can represent one site.
Output index `i` corresponds to input index `5000+i`. Training labels use
background, acceptor, donor; the API exports background, donor, acceptor.
For a reverse-complemented input, map positions back to the reference and
retain the negative strand. Donor and acceptor keep their transcriptional
meanings. See [coordinate examples](docs/postprocessing.md).

The Python API accepts a list of 15-kb sequences:

```python
from step2h import load_model, predict_windows

model = load_model("human_Alu", device="cpu")
scores = predict_windows(model, ["ACGT" * 3750])
```

## Predict long sequences

For FASTA records of any positive length:

```bash
step2h-predict-sequence --model human_Alu --fasta regions.fa \
  --output predictions/regions --device cpu --save-scores
```

This command scans both strands using 5-kb targets and 5-kb flanks,
pads record ends, maps scores to reference coordinates, and chains blocks
after stitching the targets. It exports exon, donor, and acceptor BEDs,
raw splice-score tables, a valid-base mask, and tile context flags. Optional
NPZ tracks contain per-base scores in reference-coordinate order. See
[output details and options](docs/long_sequence_prediction.md).

## Interpreting calls

Exon probabilities can oscillate around 0.5, producing short fragments.
The published chainer joins runs when the next start minus the previous
inclusive end is less than 150 bp, then keeps blocks of at least 20 nt.
This can merge exons across real short introns. The tools expose this rule
in [step2h/postprocess.py](step2h/postprocess.py); the resulting blocks have
approximate boundaries. For GAPDH's central 5-kb demo target, 208 raw runs above
0.5 become 12 runs of at least 20 nt, or three blocks after benchmark
chaining. These counts do not represent recovery of individual annotated
exons. The [benchmark protocol](docs/postprocessing.md) explains the
threshold-equality and overlap-matching rules.

TE checkpoints are intended for discovery of exons overlapping their
respective repeat families and can produce elevated exon scores elsewhere.
Predict the full contextual sequence, then select candidate blocks using
the matching repeat annotation. The September genome scan used at least
1 bp of repeat overlap, independent of strand, and recorded same/opposite
repeat-strand subsets. Requiring a general-model call would add a separate
selection rule. See [model use and limitations](docs/model_use.md).

Terminal exons, including 3' UTR sequence, can have incomplete predicted
coverage. The [internal/terminal tables](docs/segment_metrics_common.md)
report them separately. Non-ACGT bases are zero-encoded and can affect
scores up to 5 kb away through the model's context. Inspect calls near
gaps and record ends using the supplied context flags.

## Benchmarks and training

The `docs/` directory contains [splice-site tables and radars](docs/splice_site_benchmark.md)
and [TE exon-block results split by internal and terminal exons](docs/segment_benchmark.md).
The segment tables include raw TP, FP, and FN counts alongside normalized
scores. Human and mouse panels use different annotations and test sets.

`training/` contains the trainer, dataset reader, evaluation helpers,
and configuration snapshots; see [training/README.md](training/README.md)
for input requirements. Raw RNA-seq reads and derived training frames
are not bundled with the repository.

`step2h-predict` handles fixed windows; `step2h-predict-sequence` handles
long records and block export. Checkpoints contain model weights without
optimizer state, so they cannot resume the original optimizer trajectory.
