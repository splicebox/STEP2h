#!/usr/bin/env python3
"""Render internal and terminal TE-exon radars from the metric table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PANELS = ("Human Alu", "Human L1", "Mouse SINE", "Mouse L1")
MODELS = (("segmentnt", "SegmentNT", "#ff7f0e"),
          ("stage1", "STEP2h Stage 1", "#2ca02c"),
          ("stage2", "STEP2h Stage 2", "#e377c2"))
AXES = (("F1_seg_norm", "F1"),
        ("Precision_seg_norm", "Prec"),
        ("Recall_seg", "Rec"))


def load_table(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    lookup = {}
    for row in rows:
        key = row["target"], row["exon_class"], row["model"]
        if key in lookup:
            raise ValueError(f"Duplicate segment row: {key}")
        lookup[key] = [float(row[metric]) for metric, _ in AXES]
    expected = {(panel, kind, model) for panel in PANELS
                for kind in ("internal", "terminal")
                for model, _, _ in MODELS}
    if set(lookup) != expected:
        raise ValueError("Missing or unexpected segment rows")
    if any(not 0 <= value <= 1 for values in lookup.values()
           for value in values):
        raise ValueError("Radar values must be in [0, 1]")
    return lookup


def draw(lookup, kind, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42})
    figure, plots = plt.subplots(1, 4, figsize=(24, 6),
                                 subplot_kw={"projection": "polar"})
    angles = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False)
    closed = np.r_[angles, angles[0]]
    for plot, panel in zip(plots, PANELS):
        plot.set_theta_offset(np.pi / 2)
        plot.set_theta_direction(1)
        plot.set_xticks(angles)
        plot.set_xticklabels([])
        plot.set_ylim(0, 1)
        plot.set_yticks((0.2, 0.4, 0.6, 0.8, 1.0))
        plot.set_yticklabels(("0.2", "0.4", "0.6", "0.8", "1.0"),
                             fontsize=12, color="gray")
        for angle, (_metric, label) in zip(angles, AXES):
            radius = 1.14 + 0.13 * abs(np.sin(angle))
            plot.text(angle, radius, label, ha="center", va="center",
                      fontsize=14)
        for model, legend, color in MODELS:
            values = lookup[panel, kind, model]
            plot.plot(closed, values + values[:1], "o-", linewidth=2,
                      markersize=6, color=color, label=legend)
            plot.fill(closed, values + values[:1], color=color, alpha=0.15)
        plot.set_title(panel, y=1.18, fontsize=18, fontweight="bold")
    handles, labels = plots[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center",
                  bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=16)
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.05,
                           top=0.95, wspace=0.6)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    lookup = load_table(HERE / "segment_metrics_common.tsv")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for kind in ("internal", "terminal"):
        for extension in ("png", "pdf"):
            draw(lookup, kind, args.output_dir / f"{kind}.{extension}")


if __name__ == "__main__":
    main()
