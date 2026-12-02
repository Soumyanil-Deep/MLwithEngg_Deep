#!/usr/bin/env python3
"""Elbow plot of train/val loss from a training log (rank-0.out).

Parses the per-epoch lines ``epoch N/M  train=...  val=...`` printed by
BaseTrainer.fit, plots both losses on a log axis, and marks
  - the elbow: the epoch past which val loss improves only slowly (largest
    distance below the chord from first to last epoch, on log10(val loss)),
  - the best (lowest) val loss epoch.
Also writes the parsed history as CSV next to the figure.

    python Postprocessing/PlotLoss.py BashScripts/slurm/<job>/rank-0.out Checkpoints/Domino/solid_lf_v1/plots/loss_curve.png
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LINE = re.compile(r"^epoch (\d+)/(\d+)\s+train=([\d.eE+-]+)\s+val=([\d.eE+-]+)\s+lr=([\d.eE+-]+)")

# Reference palette (dataviz skill): categorical slots 1-2, chart chrome.
TRAIN, VAL = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def parse(log: Path) -> np.ndarray:
    rows = [m.groups() for m in map(LINE.match, log.read_text().splitlines()) if m]
    if not rows:
        raise SystemExit(f"No 'epoch N/M train=... val=...' lines in {log}")
    # A resumed run can repeat epochs; keep the last occurrence of each.
    by_epoch = {int(r[0]): (float(r[2]), float(r[3]), float(r[4])) for r in rows}
    return np.array([(e, *by_epoch[e]) for e in sorted(by_epoch)])


def elbow(epochs: np.ndarray, loss: np.ndarray) -> int:
    """Index of max distance below the first-to-last chord of log10(loss)."""
    y = np.log10(loss)
    x = (epochs - epochs[0]) / max(epochs[-1] - epochs[0], 1)
    y = (y - y.min()) / max(np.ptp(y), 1e-12)
    chord = y[0] + (y[-1] - y[0]) * x
    return int(np.argmax(chord - y))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--title", default=None)
    args = p.parse_args()

    h = parse(args.log)
    ep, tr, va, lr = h.T
    # Smooth val loss for the elbow so a single noisy epoch can't pick it.
    k = max(1, len(va) // 20)
    va_s = np.exp(np.convolve(np.log(va), np.ones(k) / k, mode="same"))
    va_s[: k // 2], va_s[len(va) - k // 2:] = va[: k // 2], va[len(va) - k // 2:]
    i_elb, i_best = elbow(ep, va_s), int(np.argmin(va))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "lr"])
        w.writerows([[int(e), t, v, l] for e, t, v, l in h])

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(ep, tr, color=TRAIN, lw=2, label="Train")
    ax.plot(ep, va, color=VAL, lw=2, label="Validation")
    ax.set_yscale("log")
    ax.set_xlim(ep[0], ep[-1])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE, normalized)")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

    # Direct labels at the right end of each line.
    for y, name, c in ((tr[-1], "Train", TRAIN), (va[-1], "Validation", VAL)):
        ax.annotate(name, (ep[-1], y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK2, annotation_clip=False)
        ax.plot(ep[-1], y, "o", ms=6, color=c, mec=SURFACE, mew=2, clip_on=False)

    # Callouts sit in the empty space above the curves (upper-right of the
    # elbow, upper-left of the best epoch), on a surface-colored box.
    for i, label, xy_text in ((i_elb, f"Elbow: epoch {int(ep[i_elb])}\nval {va[i_elb]:.2e}", (0.30, 0.80)),
                              (i_best, f"Best: epoch {int(ep[i_best])}\nval {va[i_best]:.2e}", (0.80, 0.45))):
        ax.plot(ep[i], va[i], "o", ms=8, color=VAL, mec=SURFACE, mew=2, zorder=5)
        ax.annotate(label, (ep[i], va[i]), xytext=xy_text, textcoords="axes fraction",
                    ha="center", va="center", color=INK, fontsize=9, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID, lw=0.8),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

    ax.legend(frameon=False, loc="upper right")
    ax.set_title(args.title or f"Loss vs epoch — {args.log.parent.name}", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"elbow epoch {int(ep[i_elb])} (val {va[i_elb]:.3e}); best epoch {int(ep[i_best])} (val {va[i_best]:.3e})")
    print(f"wrote {args.out} and {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
