#!/usr/bin/env python3
"""Render acceptor and donor radars from the published metric table."""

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
MODELS = (("SegmentNT", "#ff7f0e"),
          ("STEP2h Stage 1", "#2ca02c"),
          ("STEP2h Stage 2", "#e377c2"))
AXES = (("F1_norm", "F1"), ("Prec_norm", "Prec"),
        ("Rec_bw", "Rec"), ("PRAUC_norm", "PR-AUC"))


def load_table(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    lookup = {}
    for row in rows:
        key = row["panel"], row["site"], row["model"]
        if key in lookup:
            raise ValueError(f"Duplicate metric row: {key}")
        lookup[key] = [float(row[name]) for name, _ in AXES]
    expected = {(panel, site, model) for panel in PANELS
                for site in ("Acceptor", "Donor") for model, _ in MODELS}
    if set(lookup) != expected:
        raise ValueError("Missing or unexpected metric rows")
    if any(not 0 <= value <= 1 for values in lookup.values()
           for value in values):
        raise ValueError("Radar values must be between zero and one")
    return lookup


def draw(lookup, site, path):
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
            radius = 1.13 + 0.16 * abs(np.sin(angle))
            plot.text(angle, radius, label, ha="center", va="center",
                      fontsize=14)
        for model, color in MODELS:
            values = lookup[panel, site, model]
            plot.plot(closed, values + values[:1], "o-", linewidth=2,
                      markersize=6, color=color, label=model)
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
    table = HERE / "radar_te_splice_sites_20260926_final.tsv"
    lookup = load_table(table)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for site in ("Acceptor", "Donor"):
        for extension in ("png", "pdf"):
            draw(lookup, site, args.output_dir / f"{site.lower()}.{extension}")


if __name__ == "__main__":
    main()
