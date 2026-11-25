"""Exp B (#9) Fig 2: val CER vs electrode channels per hand, one line per model,
read from results/runs.csv.

    python scripts/plot_channel_sweep.py

A model's 16-channel point is its own full run (``A0`` for TDS, ``B-best-ch16``
for the best model); the others are ``B-<model>-ch{8,4,2}``. Missing runs are
skipped.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from emg2qwerty.runs_log import RUNS_CSV  # noqa: E402

CHANNELS = [16, 8, 4, 2]
MODELS = {  # label: exp_id per channel count
    "TDS": {16: "A0", 8: "B-tds-ch8", 4: "B-tds-ch4", 2: "B-tds-ch2"},
    "Conformer (best)": {c: f"B-best-ch{c}" for c in CHANNELS},
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--output", type=Path, default=REPO / "results" / "figs" / "B_channel_sweep.png"
    )
    args = p.parse_args()

    with open(RUNS_CSV, newline="") as f:
        cer = {r["exp_id"]: r["best_val_cer"] for r in csv.DictReader(f)}

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, runs in MODELS.items():
        points = [(c, float(cer[e])) for c, e in runs.items() if cer.get(e)]
        if not points:
            continue
        xs, ys = zip(*sorted(points))
        ax.plot(xs, ys, "o-", label=label)
        for x, y in points:
            ax.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
            )
        print(label, ", ".join(f"{x} ch: {y:.2f}" for x, y in sorted(points)))
    ax.set_xscale("log", base=2)
    ax.set_xticks(CHANNELS, [str(c) for c in CHANNELS])
    ax.set_xlabel("electrode channels per hand (evenly spaced)")
    ax.set_ylabel("val CER (%)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Exp B: CER vs number of electrodes (40 epochs, seed 1501)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output.relative_to(REPO)}")


if __name__ == "__main__":
    main()
