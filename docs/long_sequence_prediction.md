# Long-sequence prediction

```bash
step2h-predict-sequence --model human_Alu --fasta regions.fa \
  --output predictions/regions --device cpu --save-scores
```

Each FASTA record is treated as a reference sequence with 0-based coordinates.
Record IDs must be unique. The output directory must be new. Both strands
are scanned by default; use `--strands +` or `--strands -` for one strand.
Calls from a subregion FASTA remain relative to that subregion; the command
does not infer an assembly offset from its record name.
For sequence supplied in genomic reference orientation, negative-strand
windows are reverse-complemented internally. Every output track is returned
to the supplied reference orientation.

## Tiling and calls

The command uses nonoverlapping 5,000-nt targets with 5,000 nt of flanking
context per side. Record ends and incomplete final targets are padded with N.
It reconstructs the entire record's score track before calling exon blocks,
allowing calls to cross tile boundaries. Targets containing no A/C/G/T skip
model inference. At unknown target positions, exported scores are set to
exon zero and splice background one; known-position scores remain the model
outputs.

Defaults reproduce the September genome-scan post-processing: exon score
`>0.5`, join distance `<150` measured from the previous inclusive end, and
minimum block length 20 nt. Splice candidates use the historical two-base
collapse, maximum pair reduction, and collapsed score `>0.5`. The
[post-processing document](postprocessing.md) explains this score and its
coordinate anchors. The exon and splice BEDs use 0-based half-open intervals
and retain the inferred strand.

| Option | Default | Meaning |
|---|---|---|
| `--batch-size` | 32 | Number of 15-kb windows per model batch |
| `--strands` | `both` | `both`, `+`, or `-` |
| `--threshold` | 0.5 | Exon threshold |
| `--threshold-rule` | `strict` | `strict` uses >; `inclusive` uses >= |
| `--merge-distance` | 150 | Join when next start minus previous inclusive end is below this distance |
| `--min-length` | 20 | Minimum block length after joining |
| `--splice-threshold` | 0.5 | Threshold on the chosen splice score |
| `--splice-score` | `collapsed` | Historical renormalized candidate score, or `raw` maximum pair score |
| `--save-scores` | Off | Also save dense per-base NPZ arrays |

Changing a threshold or selection rule produces a different analysis from
the reported benchmark. An alternative such as `--splice-score raw` should
be identified explicitly in its results.

## Output files

Records have numeric directory names such as `record_00000`; `complete.json`
maps them to the original FASTA IDs. Inside each record directory:

- `valid_base_mask.npy`: Boolean A/C/G/T mask of shape `(record_length,)`.
- `plus/` and/or `minus/`: strand-specific output directories.
- `exons.bed`: candidate exon blocks, with BED score equal to 1,000 times
  the maximum exon probability in the block.
- `donor.bed`, `acceptor.bed`: one-base anchors. Their BED scores are 1,000
  times the selected raw or collapsed score, as recorded in the manifest.
- `splice_sites.tsv`: every exported splice call's raw maximum pair score,
  renormalized collapsed score, and score used for selection.
- `tiles.tsv`: genomic target bounds, valid target count, actual unknown
  bases in the 15-kb window, genomic left/right padding counts, and whether
  inference was skipped. Padding is recorded separately from unknown bases
  present in the source sequence. Minus-strand model inputs reverse these
  windows, while the table's bounds remain in reference order.
- `scores.npz`, when requested: `exon` shape `(L,)`, `splice_site` shape
  `(L,3)` with background/donor/acceptor channels, and `valid_base_mask`.

`complete.json` is written after every record finishes. It contains input
FASTA and model hashes, call parameters, strand counts, and record mappings.
Check it before treating a run as complete. Caught Python failures remove
the directory created by that run; abrupt process termination can leave
partial files without a completion marker.

The implementation processes one record and strand at a time. Memory grows
with record length, and optional dense tracks can occupy substantial disk
space for whole chromosomes. Gaps can affect known positions within 5 kb;
masking the gap positions does not eliminate those context effects. Block
joining can also bridge a short masked gap. Inspect the mask and tile
flags when interpreting such candidates.
