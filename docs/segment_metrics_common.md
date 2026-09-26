# TE exon-block benchmark by exon class

Scores were recomputed from cached model predictions using the
same 0.5 threshold, block chainer, and >=5-bp overlap match as
the prior TE benchmark. Internal and terminal TE-overlapping
exons are scored separately; other annotated exons are masked.
The human test set uses chromosomes 1 and 21, and the mouse
test set uses chromosomes 1 and 19. Human comparisons exclude
one 178-bp no-TE gene gap absent from STEP2h predictions,
giving all three models the same 3,796 evaluated genes. Mouse
scores use the common 237-gene prediction subset. Human
Stage 2 uses the
production splice-boosted checkpoints; mouse Stage 2 uses all
14 RNA-seq collections. The model predictions were not rerun.

## Internal TE exons

| Target | Model | Truth blocks | TP | FP | FN | F1 | F1 (norm.) | Precision (norm.) | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human Alu | SegmentNT | 1,498 | 544 | 9,262 | 954 | 0.0962 | 0.4375 | 0.5502 | 0.3632 |
| Human Alu | STEP2h Stage 1 | 1,498 | 379 | 8,741 | 1,119 | 0.0714 | 0.3300 | 0.4745 | 0.2530 |
| Human Alu | STEP2h Stage 2 | 1,498 | 1,406 | 39,014 | 92 | 0.0671 | 0.5886 | 0.4287 | 0.9386 |
| Human L1 | SegmentNT | 495 | 150 | 9,373 | 345 | 0.0299 | 0.3910 | 0.5511 | 0.3030 |
| Human L1 | STEP2h Stage 1 | 495 | 129 | 8,769 | 366 | 0.0275 | 0.3494 | 0.5301 | 0.2606 |
| Human L1 | STEP2h Stage 2 | 495 | 416 | 43,799 | 79 | 0.0186 | 0.5614 | 0.4215 | 0.8404 |
| Mouse SINE | SegmentNT | 281 | 69 | 323 | 212 | 0.2051 | 0.3541 | 0.6347 | 0.2456 |
| Mouse SINE | STEP2h Stage 1 | 281 | 93 | 532 | 188 | 0.2053 | 0.4233 | 0.5871 | 0.3310 |
| Mouse SINE | STEP2h Stage 2 | 281 | 186 | 1,675 | 95 | 0.1737 | 0.5528 | 0.4745 | 0.6619 |
| Mouse L1 | SegmentNT | 120 | 6 | 332 | 114 | 0.0262 | 0.0805 | 0.2061 | 0.0500 |
| Mouse L1 | STEP2h Stage 1 | 120 | 20 | 544 | 100 | 0.0585 | 0.2249 | 0.3456 | 0.1667 |
| Mouse L1 | STEP2h Stage 2 | 120 | 73 | 2,612 | 47 | 0.0520 | 0.3895 | 0.2864 | 0.6083 |

## Terminal TE exons

| Target | Model | Truth blocks | TP | FP | FN | F1 | F1 (norm.) | Precision (norm.) | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human Alu | SegmentNT | 2,861 | 360 | 9,172 | 2,501 | 0.0581 | 0.1940 | 0.4236 | 0.1258 |
| Human Alu | STEP2h Stage 1 | 2,861 | 29 | 8,761 | 2,832 | 0.0050 | 0.0173 | 0.0584 | 0.0101 |
| Human Alu | STEP2h Stage 2 | 2,861 | 1,791 | 38,478 | 1,070 | 0.0831 | 0.5340 | 0.4656 | 0.6260 |
| Human L1 | SegmentNT | 890 | 140 | 9,341 | 750 | 0.0270 | 0.2391 | 0.4977 | 0.1573 |
| Human L1 | STEP2h Stage 1 | 890 | 56 | 8,762 | 834 | 0.0115 | 0.1038 | 0.2971 | 0.0629 |
| Human L1 | STEP2h Stage 2 | 890 | 531 | 43,614 | 359 | 0.0236 | 0.5104 | 0.4460 | 0.5966 |
| Mouse SINE | SegmentNT | 148 | 4 | 329 | 144 | 0.0166 | 0.0479 | 0.2110 | 0.0270 |
| Mouse SINE | STEP2h Stage 1 | 148 | 1 | 540 | 147 | 0.0029 | 0.0115 | 0.0391 | 0.0068 |
| Mouse SINE | STEP2h Stage 2 | 148 | 17 | 1,729 | 131 | 0.0180 | 0.1396 | 0.1778 | 0.1149 |
| Mouse L1 | SegmentNT | 75 | 0 | 333 | 75 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Mouse L1 | STEP2h Stage 1 | 75 | 0 | 544 | 75 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Mouse L1 | STEP2h Stage 2 | 75 | 8 | 2,629 | 67 | 0.0059 | 0.1119 | 0.1176 | 0.1067 |

TP/FP/FN are segment counts. Normalization rescales false
positives using target and reference class-imbalance ratios;
recall is unchanged. Models share truth counts within each
target/class cell. Mouse SINE includes B1/B2/ID/PB1. Human
and mouse use different annotations and test sets.
