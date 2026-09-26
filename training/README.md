# Training source

The Python modules in this directory are copied from the experiment's
existing trainer. The release parses command-line arguments before CUDA/DDP
initialization so `--help` also works without a GPU. Training behavior is
otherwise unchanged. Configuration
snapshots preserve numerical hyperparameters. Machine-specific replay
paths are replaced with `REPLACE_WITH_STAGE1_TRAIN_TXT`; pass the actual
path with `--replay-dataset`.

Training requires CUDA and the training dependencies:

```bash
python -m pip install -e '.[training]'
python training/train_multi.py --help
```

Working directories contain `training/train.txt` and `training/val.txt`.
Each example has four lines: coordinate metadata, a 15,000-nt DNA sequence,
5,000 exon labels, and 5,000 splice labels. Model training splice labels
are 0=background, 1=acceptor, 2=donor; the inference API explicitly swaps
the last two channels to match the benchmarking output convention.

Example launch after preparing the documented datasets:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  training/train_multi.py --working-dir /path/to/mouse_SINE \
  --config training/configs/mouse_SINE.yaml \
  --pretrained step2h/models/mouse_general.pt \
  --replay-dataset /path/to/stage1/training/train.txt \
  --replay-ratio 0.3 --finetune-last-n-layers -1 --run-id mouse_SINE
```

For the September mouse experiments, use chromosome 2 for validation, chromosomes 1/19 for testing, and
the remaining represented chromosomes for training. Select the earliest
epoch attaining maximal validation exon MCC, not a test-selected epoch.
Checkpoints in this release omit optimizer state; use `--pretrained`, not
`--resume`. Reproducing source-data preparation requires the study inputs
and release permissions described in the Methods, which remain separate
from this code/weight package. Human configuration snapshots describe the
human experiments; they must not be replaced with the mouse settings.
The training source is the current retained workspace version, not a
recovered historical source snapshot for every human run.
