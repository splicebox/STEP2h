# TE splice-site predictions

These tables use the values plotted in the September 26 splice-site radars.
F1, precision, and PR-AUC are normalized for the target/reference
class-imbalance ratio; recall is raw. F1, precision, and recall use
a 0.5 decision threshold. Human Stage 2 uses the production ss10x
checkpoints; mouse Stage 2 uses all 14 RNA-seq collections.

## Acceptor

| Target | Model | F1 (norm.) | Precision (norm.) | Recall | PR-AUC (norm.) |
|---|---|---:|---:|---:|---:|
| Human Alu | SegmentNT | 0.2148 | 0.5577 | 0.1330 | 0.1351 |
| Human Alu | STEP2h Stage 1 | 0.1588 | 0.4823 | 0.0951 | 0.2888 |
| Human Alu | STEP2h Stage 2 | 0.5373 | 0.5653 | 0.5119 | 0.5387 |
| Human L1 | SegmentNT | 0.1496 | 0.4535 | 0.0896 | 0.0923 |
| Human L1 | STEP2h Stage 1 | 0.1922 | 0.5328 | 0.1173 | 0.3251 |
| Human L1 | STEP2h Stage 2 | 0.4914 | 0.5102 | 0.4739 | 0.4921 |
| Mouse SINE | SegmentNT | 0.2074 | 0.6184 | 0.1246 | 0.1318 |
| Mouse SINE | STEP2h Stage 1 | 0.2888 | 0.7646 | 0.1780 | 0.4714 |
| Mouse SINE | STEP2h Stage 2 | 0.4843 | 0.5990 | 0.4065 | 0.5028 |
| Mouse L1 | SegmentNT | 0.0104 | 0.0812 | 0.0055 | 0.0032 |
| Mouse L1 | STEP2h Stage 1 | 0.0571 | 0.4500 | 0.0305 | 0.2403 |
| Mouse L1 | STEP2h Stage 2 | 0.1354 | 0.2409 | 0.0942 | 0.1676 |

## Donor

| Target | Model | F1 (norm.) | Precision (norm.) | Recall | PR-AUC (norm.) |
|---|---|---:|---:|---:|---:|
| Human Alu | SegmentNT | 0.2172 | 0.5505 | 0.1353 | 0.1419 |
| Human Alu | STEP2h Stage 1 | 0.1847 | 0.5101 | 0.1128 | 0.3115 |
| Human Alu | STEP2h Stage 2 | 0.5717 | 0.6150 | 0.5341 | 0.5746 |
| Human L1 | SegmentNT | 0.1940 | 0.5160 | 0.1195 | 0.1159 |
| Human L1 | STEP2h Stage 1 | 0.2168 | 0.5538 | 0.1348 | 0.3444 |
| Human L1 | STEP2h Stage 2 | 0.5104 | 0.4804 | 0.5444 | 0.5124 |
| Mouse SINE | SegmentNT | 0.1862 | 0.6039 | 0.1101 | 0.1270 |
| Mouse SINE | STEP2h Stage 1 | 0.2707 | 0.6455 | 0.1713 | 0.4084 |
| Mouse SINE | STEP2h Stage 2 | 0.4872 | 0.6074 | 0.4067 | 0.5071 |
| Mouse L1 | SegmentNT | 0.0153 | 0.1251 | 0.0081 | 0.0038 |
| Mouse L1 | STEP2h Stage 1 | 0.0590 | 0.3156 | 0.0325 | 0.1742 |
| Mouse L1 | STEP2h Stage 2 | 0.1464 | 0.2529 | 0.1030 | 0.1780 |

Within each target, models share the evaluation annotation.
Human and mouse targets use different test sets and should not be
read as a controlled species comparison. Full raw and normalized
values are in `radar_te_splice_sites_20260926_final.tsv`.
