# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Visual sanity check for the ``TimeStretch`` augmentation: plots the EMG
envelope of a window before and after stretching, with keystroke markers
scaled by the same factor. The bursts should stay under their markers.

    python scripts/plot_time_stretch.py data/<session>.hdf5 --factors 0.9 1.1
"""

from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import torch

from emg2qwerty.data import EMGSessionData
from emg2qwerty.transforms import ToTensor, TimeStretch

SAMPLE_RATE = 2000


def envelope(emg: torch.Tensor, width: int = 100) -> np.ndarray:
    """Smoothed rectified EMG averaged across all bands and channels."""
    rectified = emg.abs().flatten(1).mean(1).numpy()
    return np.convolve(rectified, np.ones(width) / width, mode="same")


@click.command()
@click.argument("session_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--start", default=60.0, help="Window start (secs into session)")
@click.option("--duration", default=4.0, help="Window length in secs")
@click.option("--factors", "-f", multiple=True, default=[0.9, 1.1], type=float)
@click.option("--output", default="time_stretch.png", type=click.Path())
def main(
    session_path: str,
    start: float,
    duration: float,
    factors: list[float],
    output: str,
):
    with EMGSessionData(Path(session_path)) as session:
        t0 = session.timestamps[0] + start
        window = session.slice(t0, t0 + duration)
        labels = session.ground_truth(window["time"][0], window["time"][-1])

    emg = ToTensor()(window)
    key_times = labels.timestamps - window["time"][0]

    rows = [1.0, *factors]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 2.2 * len(rows)))
    for ax, factor in zip(axes, rows):
        stretched = TimeStretch(low=factor, high=factor)(emg)
        t = np.arange(len(stretched)) / SAMPLE_RATE
        ax.plot(t, envelope(stretched), lw=0.8)
        for kt, char in zip(key_times * factor, labels.text):
            ax.axvline(kt, color="tab:red", lw=0.6, alpha=0.6)
            ax.text(kt, ax.get_ylim()[1], char, ha="center", va="bottom", fontsize=8)
        ax.set_xlim(0, duration * max(rows))
        ax.set_ylabel(f"x{factor:g}")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"TimeStretch check: {Path(session_path).stem}", y=1.0)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"Saved {output} ({len(labels.text)} keystrokes: {ascii(labels.text)})")


if __name__ == "__main__":
    main()
