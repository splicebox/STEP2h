# Coordinates and benchmark post-processing

## Raw splice labels

In transcript-oriented sequence, an exon `[s,e)` has an upstream intronic
acceptor at `[s-2,s)` and a downstream intronic donor at `[e,e+2)`.
These are usually AG and GT, respectively. Each site is labeled at two
bases. The fixed-window API returns 5,000 scored positions; output index
`i` corresponds to input index `5000+i`.

The inference channels are background, donor, acceptor. Training labels
are background, acceptor, donor; the API swaps the last two channels on
export. A negative-strand input must be reverse-complemented into transcript
orientation. Reversing its output back to reference order changes the
positions, while donor and acceptor retain their transcriptional identities.

The historical collapse uses adjacent pairs whose winning class is donor
or acceptor. For a pair starting at reference index `p`:

| Strand | Donor anchor | Acceptor anchor |
|---|---|---|
| `+` | `p-1`, last exonic base | `p+2`, first exonic base |
| `-` | `p+2`, lowest exonic coordinate | `p-1`, highest exonic coordinate |

`collapse_splice_scores(..., renormalize=False)` places the maximum of
the pair's raw head scores at each anchor. With `renormalize=True`, it
rescales the candidate donor/acceptor row to sum to one, matching the
historical exporter. A row with only one candidate class consequently
receives score one even if its raw head probability is lower. These
collapsed scores are not calibrated probabilities. The long-sequence
command records both scores in `splice_sites.tsv` and identifies the
score used for selection in `complete.json`.

## Exon blocks

The package exposes the retained NumPy chainer:

```python
from step2h.postprocess import exon_blocks, segment_counts

blocks = exon_blocks(exon_scores, threshold=0.5, inclusive=True,
                     merge_distance=150, min_length=20)
counts = segment_counts(reference_blocks, blocks, overlap_threshold=5)
```

`exon_blocks` returns 0-based half-open intervals in the supplied score
orientation. The historical `chain_predicted_segments` function returns
inclusive ends; the wrapper converts them to half-open intervals.

The segment benchmark uses scores **>=0.5**. The September genome scan
uses scores **>0.5**, which is the wrapper and long-sequence command default.
Set `inclusive=True` in Python or `--threshold-rule inclusive` in the CLI
to use the benchmark inequality.

Runs join when `next_start - previous_end_inclusive <150`. The minimum
length of 20 nt is applied after joining. A 129-nt intron can therefore
be bridged, even when its bases fall below threshold. An intron that stays
above threshold is already part of a continuous run. Blocks are candidate
regions with approximate boundaries. Joining is performed on each complete
gene or contig track, rather than independently on each 5-kb tile.

## Segment matching and normalization

Reference and predicted intervals match at >=5 bp of overlap. Multiple
matches are allowed. TP counts distinct matched reference exons, FN
unmatched reference exons, and FP unmatched prediction blocks. A merged
prediction can match several reference exons. This measures overlap and
does not require exact boundaries or one-to-one exon recovery.

Counts are accumulated per gene, preventing cross-gene joining. Raw
precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)`, and F1 is
`2*TP/(2*TP+FP+FN)`; zero denominators give zero. Normalization uses the
nucleotide-derived negative/positive ratios in the published TSV:
`scale = reference_ratio / target_ratio`. Normalized precision is
`TP/(TP+scale*FP)` and normalized F1 combines it with unchanged recall.
Large false-positive counts remain visible in the count tables.

## Inputs needed for the published tables

Reproducing [the segment table](segment_metrics_common.tsv) requires:

- The selected checkpoints and cached, coordinate-aligned prediction tracks.
- The frozen TE annotations, including internal/terminal labels and the
  masks for other annotated exon classes. Intronic background remains scored.
- The shared human test coverage of 3,796 genes on chr1/chr21, or mouse
  coverage of 237 genes on chromosomes 1/19.
- The reference and target nucleotide ratios reported in the TSV. Segment
  normalization uses these ratios rather than a ratio of block counts.

The gene-frame benchmark uses transcript-oriented gene frames and their
retained coordinate maps, gene-end padding, and alignment convention. The
long-sequence command uses genomic context for its tiles. These input-context
differences can change probabilities near gene ends, so the cached gene
benchmark and whole-genome prediction have separate input requirements.

The derived target annotations and cached gene tracks are separate study
inputs. The repository includes post-processing and table source values;
it does not bundle those large inputs or imply that the demo reproduces
the complete held-out benchmark.
