# TE splice-site benchmark

The [metric table](radar_te_splice_sites_20260926_final.tsv) reports
acceptor and donor predictions separately for human Alu, human L1, mouse
SINE, and mouse L1 test sets. The accompanying radars show
[acceptor](radar_te_splice_sites_20260926_final_acceptor.pdf) and
[donor](radar_te_splice_sites_20260926_final_donor.pdf) metrics. Each
radar axis uses the corresponding value in the table: normalized F1,
normalized precision, raw recall, or normalized PR-AUC. The decision
threshold for F1, precision, and recall is 0.5.

The three curves in each panel are SegmentNT, STEP2h Stage 1, and STEP2h
Stage 2. Human Stage-2 values use the production Alu or L1 splice-boosted
epoch-3 checkpoint; they are not the older human fine-tuning rows used by
an earlier exon radar. Mouse Stage-1 values use the repeat-filtered
epoch-6 checkpoint, and mouse Stage-2 values use the respective all-14
SINE or L1 checkpoint. Mouse SINE includes B1, B2, ID, and PB1 repeats.

Models within a panel are scored against the same target annotation.
Human and mouse panels use different species-specific annotations and
test sets, so panel shapes should not be interpreted as a controlled
human-versus-mouse comparison. Normalized precision and PR-AUC account
for the difference between the TE-target and reference class-imbalance
ratios; raw recall is unchanged.

The fixed-window API places splice scores on two intronic bases. See
[splice positions and collapse rules](postprocessing.md) for the difference
between raw head probabilities and derived single-base candidate scores.
