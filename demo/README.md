# Demo

Four 15,000-nt windows from the human reference genome (hg38) and the
output produced by the three human models on CPU, stored in
`sample_output_<model>/`. Use them to verify that the installation works
and to see what the output looks like on real genes.

| Record | hg38 window | Strand | Scored 5,000 nt | Content |
|---|---|---|---|---|
| `GAPDH_chr12` | chr12:6,528,944-6,543,943 | + | chr12:6,533,944-6,538,943 | All nine GAPDH exons (NM_002046.7) |
| `ACTB_chr7` | chr7:5,521,375-5,536,374 | − | chr7:5,526,375-5,531,374 | All six ACTB exons (NM_001101.5) |
| `ADARB1_AluExon_chr21` | chr21:45,177,034-45,192,033 | + | chr21:45,182,034-45,187,033 | Alu-derived alternative exon chr21:45,184,474-45,184,593 (inside an AluJb) and three flanking exons |
| `GSDMC_L1Exon_chr8` | chr8:129,745,259-129,760,258 | − | chr8:129,750,259-129,755,258 | L1-derived exon chr8:129,752,698-129,752,820 (inside an L1MA2) and four flanking exons |

Coordinates are 1-based and inclusive. The sequences come from the UCSC
hg38 assembly and keep its soft-masking; lower-case bases are scored the
same as upper-case ones. The two minus-strand windows are stored
reverse-complemented, so every record reads 5'→3' along its gene.

## Run

```bash
bash demo/run_demo.sh            # CPU
bash demo/run_demo.sh cuda:0     # GPU
```

The script runs the three human models on `hg38_windows.fa`, compares
each result with the matching `sample_output_<model>/` directory
(absolute tolerance 1e-4), and prints one line per model. It exits with a
non-zero status if anything differs.

The new predictions are written to a temporary directory inside `demo/`
and removed afterwards. To keep them, pass a directory that does not
exist yet:

```bash
bash demo/run_demo.sh cpu predictions/demo
```

To run a single model by hand:

```bash
step2h-predict --model human_general --fasta demo/hg38_windows.fa \
  --output predictions/demo/human_general --device cpu
```

Each output directory contains:

- `batch_00000.npz` — compressed NumPy arrays:
  - `names`: sequence IDs from the FASTA file (string array)
  - `exon`: exon probability per position, shape `(N, 5000)`, float32,
    range [0, 1] (sigmoid)
  - `splice_site`: splice-site class probabilities, shape `(N, 5000, 3)`,
    float32, channels are \[background, donor, acceptor\] (softmax, sums
    to 1.0 per position)
- `complete.json` — run metadata (model name, record count, channel order)

## Reading the output

Output index `i` (0–4999) is position `5000 + i` of the input record. For
a plus-strand record that is genomic position `core_start + i`; for a
reverse-complemented minus-strand record it is `core_end - i`, where
`core_start` and `core_end` are the ends of the scored 5,000 nt in the
table above.

In these outputs the donor probability peaks on the two intronic bases
that follow an exon (GT) and the acceptor probability on the two intronic
bases that precede it (AG).

For a half-open exon `[s,e)` in the oriented input, these intervals are
`[e,e+2)` for donor and `[s-2,s)` for acceptor. The raw arrays have two-base
labels; the [post-processing module](../docs/postprocessing.md) also exposes
the historical single-base collapse and explains its score renormalization.

## What to expect

With a threshold of 0.5, `human_general` reports every annotated splice
site of the two housekeeping genes: 8 of 8 donors and 8 of 8 acceptors in
GAPDH, 5 of 5 and 5 of 5 in ACTB.

The two TE-derived exons are found only by the model trained for that
repeat family. Values are the mean exon probability over the exon and the
peak acceptor and donor probabilities at its splice sites:

| Exon | Output index | Model | Exon | Acceptor | Donor |
|---|---|---|---|---|---|
| ADARB1 Alu exon | 2440–2559 | `human_general` | 0.003 | 0.003 | 0.002 |
| | | `human_Alu` | 0.667 | 0.682 | 0.712 |
| | | `human_L1` | 0.310 | 0.192 | 0.052 |
| GSDMC L1 exon | 2438–2560 | `human_general` | 0.183 | 0.465 | 0.425 |
| | | `human_Alu` | 0.291 | 0.295 | 0.356 |
| | | `human_L1` | 0.707 | 0.685 | 0.831 |

Orientation matters: if `ACTB_chr7` is given to `human_general` in genomic
plus-strand orientation instead of reverse-complemented, no position
exceeds 0.5 for exon, donor, or acceptor.

## Exon blocks

On GAPDH, `human_general` produces 208 connected runs above 0.5; 12 of
these runs have length >=20 nt. The published 150-distance chainer gives
three blocks. Chaining reduces fragments but can join exons across short
introns, so the blocks do not correspond one-to-one with the nine annotated
exons. Use the raw splice signals and [model limitations](../docs/model_use.md)
when interpreting them.

To apply the benchmark post-processing to saved scores:

```python
import numpy as np
from step2h.postprocess import exon_blocks

with np.load("demo/sample_output_human_general/batch_00000.npz") as data:
    gapdh = data["exon"][0]
    blocks = exon_blocks(gapdh, inclusive=True)
```

These intervals refer to the scored 5-kb region. The segment benchmark
uses `>=0.5`; the genome-scan rule uses `>0.5`. All example parameters are
the recorded parameters, rather than thresholds fitted to the demo.
