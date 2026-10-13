# Model use and limitations

## TE models

Use the general model for general-exon predictions and the matching TE
checkpoint for candidate exons overlapping its repeat family. Mouse SINE
covers B1/B2/ID/PB1. TE checkpoints can give higher background scores in
ordinary sequence, including introns; high recall in a TE benchmark is
accompanied by false-positive calls in the raw count tables.

Predict with the complete sequence context. Cropping the input to a repeat
alone or replacing its flanks changes the input seen by the model. Select
candidate exon blocks after prediction using the relevant repeat annotation.
For example, with BEDTools installed:

```bash
bedtools intersect -u \
  -a predictions/regions/record_00000/plus/exons.bed \
  -b repeats_matching_model.bed > te_candidates.bed
```

The files must use the same assembly, contig names, and coordinate system.
For a FASTA record containing a genomic subregion, calls are relative to
that record. Convert them to assembly coordinates, or provide repeat
intervals relative to the same record, before intersection.
This selects blocks with >=1 bp of overlap, independent of repeat strand,
matching the September genome-scan selection. Process each record and strand
output, and report unfiltered and selected counts. Same- and opposite-repeat-
strand subsets can be obtained with `-s` and `-S`, respectively. A block
overlapping multiple repeats is counted once within each subset; those
subsets can overlap and should not be summed.

The RNA-seq training selections had stricter family-specific overlap and
terminal-boundary criteria. The >=1-bp discovery selection is a separate
rule. Adding general-model agreement, stronger repeat overlap, or proximity
to a gene end changes the candidate set and requires a stated rule. The
release does not require agreement with the general model, which can miss
the TE-derived examples shown in the demo.

## Terminal exons and gene ends

Terminal exons and 3' UTR sequence can have incomplete predicted coverage.
The [internal/terminal TE-exon tables](segment_metrics_common.md) document
the separate results. An internal exon has two splice-bearing boundaries;
a terminal exon has one, so requiring a donor and acceptor for every block
would exclude valid terminal candidates.

An optional restriction to within 1 kb of a transcript's 3' gene end needs
the annotation release and a precise distance rule. The 3' boundary is the
gene end on `+` and gene start on `-`. Such a restriction narrows discovery
to annotated gene ends; it does not recover uncalled parts of a terminal
exon. Retain its counts as a separately labeled subset.

## Fragmentation, short introns, and unknown sequence

Scores oscillating around a threshold can create short fragments. The
released chainer reproduces the published rule but can merge exons across
short introns, including introns whose entire exon score exceeds 0.5.
Overlap-based segment scores permit inexact boundaries and multiple matches.
Use raw splice evidence and the raw TP/FP/FN tables when assessing blocks.

None of the six training runs enabled exon smoothness regularization.
Turning it on requires a new training experiment and evaluation. A new
splice-aware decoder likewise needs validation and separately reported
results; the included chainer is the recorded post-processing rule.

Non-ACGT bases encode as zeros. The architecture's receptive-field radius
is 5,000 nt, so replacing sequence with N can change predictions hundreds
or thousands of bases away. Record-end padding uses the same encoding.
The long-sequence outputs record unknown bases, padding, and valid targets
so callers can inspect affected regions. Masking unknown output positions
does not remove their influence on neighboring known positions.

Genome-wide TE-overlapping blocks are model candidates. Establishing a
spliced exon requires additional evidence such as RNA junctions and an
appropriate transcript context; the model outputs alone do not establish
biological exonization.
