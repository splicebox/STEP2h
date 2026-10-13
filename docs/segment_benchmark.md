# TE exon-block benchmark by exon class

The [tables](segment_metrics_common.md) and [machine-readable counts](segment_metrics_common.tsv)
split TE-overlapping exons into internal and terminal classes. The
[internal](radar_te_segments_internal_20260926.pdf) and
[terminal](radar_te_segments_terminal_20260926.pdf) radars summarize
normalized F1, normalized precision, and raw recall. The tables are the
primary result: they also show raw F1 and TP/FP/FN counts. In particular,
normalization can raise F1 substantially when false-positive counts are
large, so normalized F1 should not be read as raw detection accuracy.

These scores reuse cached predictions and the existing 0.5 threshold,
block chaining, and at-least-5-bp overlap rule. Human models share 3,796
evaluated genes; mouse models share 237. Human Stage 2 uses the production
Alu and L1 splice-boosted checkpoints; mouse Stage 2 uses the all-14
RNA-seq checkpoints. Human and mouse panels have different annotations
and test sets and are not a controlled cross-species comparison.

The figures can be regenerated with `python docs/plot_segment_radar.py
--output-dir OUTPUT_DIR` after installing NumPy and Matplotlib. The
output directory must not already exist.

The package includes the [block chainer and relaxed overlap counter](../step2h/postprocess.py).
See the [benchmark protocol](postprocessing.md) for the exact threshold,
joining, matching, and normalization rules and the inputs needed to
reproduce these tables. The overlap benchmark allows merged or inexact
boundaries; its scores do not measure exact exon recovery.
