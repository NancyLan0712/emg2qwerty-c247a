"""Plot val/CER (solid) and train/CER (dashed) per epoch for several runs, read
from their TensorBoard logs. A large train-vs-val gap points to overfitting.

    python scripts/plot_curves.py A0=logs/<date>/<time>_A0 \
        A4=logs/<date>/<time>_A4-transformer --output results/figs/curves.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import (  # noqa: E402
    EventAccumulator,
)


def per_epoch(run_dir: Path, tag: str) -> dict[int, float]:
    """``tag`` by epoch. The final ``trainer.validate`` on the best checkpoint
    logs val/CER again at the last step; only the first value per epoch is
    kept, so the curve shows the training-time values."""
    version_dirs = sorted((run_dir / "lightning_logs").glob("version_*"))
    if not version_dirs:
        raise SystemExit(f"No lightning_logs/version_* in {run_dir}")
    events = EventAccumulator(str(version_dirs[-1]), size_guidance={"scalars": 0})
    events.Reload()
    epoch_of_step = {e.step: int(e.value) for e in events.Scalars("epoch")}
    values: dict[int, float] = {}
    for e in events.Scalars(tag):
        epoch = epoch_of_step.get(e.step)
        if epoch is not None and epoch not in values:
            values[epoch] = e.value
    return values


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="LABEL=run_dir")
    p.add_argument("--output", type=Path, default=Path("results/figs/curves.png"))
    p.add_argument("--ymax", type=float, default=100.0)
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, run in enumerate(args.runs):
        label, _, run_dir = run.partition("=")
        color = f"C{i}"
        for tag, style in (("val/CER", "-"), ("train/CER", "--")):
            curve = per_epoch(Path(run_dir), tag)
            epochs = sorted(curve)
            ax.plot(
                [e + 1 for e in epochs],
                [curve[e] for e in epochs],
                style,
                color=color,
                label=f"{label} {tag.split('/')[0]}",
            )
        val = per_epoch(Path(run_dir), "val/CER")
        print(f"{label}: best val CER {min(val.values()):.2f} ({len(val)} epochs)")

    ax.set_xlabel("epoch")
    ax.set_ylabel("CER (%)")
    ax.set_ylim(0, args.ymax)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("CER per epoch (solid: val, dashed: train)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
