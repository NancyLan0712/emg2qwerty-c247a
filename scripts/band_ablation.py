"""Exp C (#10), step 4: frequency-band ablation at evaluation time.

Re-evaluates a checkpoint on val with one band of the log-spectrogram replaced
by its time average within each window (``transforms.TimeAverageFreqBand``).
The band keeps its average power, so the input stays in distribution, but
loses its temporal modulation (the keystroke information). The CER increase
measures how much the model relies on that band. No retraining.

Loading, windowing and decoding come from scripts/evaluate.py, so the
unablated row matches ``evaluate.py --split val``.

    python scripts/band_ablation.py --ckpt <run>/checkpoints/<best>.ckpt

Writes results/tables/band_ablation_<exp_id>.csv and
results/figs/<exp_id>_band_ablation.png.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import torch
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emg2qwerty.error_analysis import ERROR_TYPES, ErrorSummary, summarize  # noqa: E402
from evaluate import decoder_config, load_run_config, predict, REPO  # noqa: E402

RESULTS = REPO / "results"
# Band edges in Hz, from #10. Bins are assigned by their centre frequency.
DEFAULT_BANDS = [(0, 60), (60, 125), (125, 250), (250, 500), (500, 1000)]


def band_bins(n_fft: int, fs: int, lo_hz: float, hi_hz: float, last: bool) -> list[int]:
    """STFT bins whose centre frequency is in [lo_hz, hi_hz), or in
    [lo_hz, hi_hz] for the last band so that Nyquist is included."""
    freqs = [k * fs / n_fft for k in range(n_fft // 2 + 1)]
    return [
        k for k, f in enumerate(freqs) if lo_hz <= f < hi_hz or (last and f == hi_hz)
    ]


def with_band_ablation(cfg: DictConfig, lo: int, hi: int) -> DictConfig:
    """A copy of the run config whose val pipeline ends with
    TimeAverageFreqBand(lo, hi)."""
    cfg = copy.deepcopy(cfg)
    val = OmegaConf.to_container(cfg.transforms.val, resolve=True)
    assert isinstance(val, list)
    val.append(
        {"_target_": "emg2qwerty.transforms.TimeAverageFreqBand", "lo": lo, "hi": hi}
    )
    cfg.transforms.val = val
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--data-root", type=Path, default=REPO / "data")
    args = p.parse_args()

    ckpt = args.ckpt.resolve()
    cfg, _ = load_run_config(ckpt.parent.parent)
    exp_id = cfg.get("exp_id")
    fs = int(cfg.get("sampling_rate", 2000))
    n_fft = int(cfg.logspec.n_fft)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = get_class(cfg.module._target_).load_from_checkpoint(
        str(ckpt), map_location=device, decoder=decoder_config(cfg, None)
    )
    module.to(device).eval()

    def evaluate(run_cfg: DictConfig) -> ErrorSummary:
        preds = predict(
            module, run_cfg, "val", args.data_root.resolve(), cfg.batch_size, device
        )
        return summarize(
            (r["prediction"], r["target"]) for rows in preds.values() for r in rows
        )

    header = ["band", "bins", "n_bins", "val_cer", "delta_cer", "delta_per_bin"]
    header += [f"{t}_pct" for t in ERROR_TYPES] + ["left_cer", "right_cer"]
    rows: list[list] = []

    def add(name: str, bins: str, n_bins: int, s: ErrorSummary, base: float) -> None:
        rows.append(
            [
                name,
                bins,
                n_bins,
                round(s.cer, 2),
                round(s.cer - base, 2),
                round((s.cer - base) / n_bins, 2) if n_bins else 0.0,
            ]
            + [round(s.rate(t), 2) for t in ERROR_TYPES]
            + [round(s.hand_cer("left"), 2), round(s.hand_cer("right"), 2)]
        )
        print(
            f"  {name:13s} bins {bins:6s} CER {s.cer:6.2f}% (+{s.cer - base:5.2f})  "
            + "  ".join(f"{t[:3]} {s.rate(t):5.2f}" for t in ERROR_TYPES)
        )

    base = evaluate(cfg)
    print(f"{exp_id}: fs={fs} Hz, n_fft={n_fft}, {n_fft // 2 + 1} bins")
    add("none", "-", 0, base, base.cer)
    bands = [(lo, min(hi, fs / 2)) for lo, hi in DEFAULT_BANDS if lo < fs / 2]
    for i, (lo, hi) in enumerate(bands):
        bins = band_bins(n_fft, fs, lo, hi, last=i == len(bands) - 1)
        if bins:
            s = evaluate(with_band_ablation(cfg, bins[0], bins[-1] + 1))
            add(f"{lo:g}-{hi:g} Hz", f"{bins[0]}-{bins[-1]}", len(bins), s, base.cer)
    s = evaluate(with_band_ablation(cfg, 0, n_fft // 2 + 1))
    add("all", f"0-{n_fft // 2}", n_fft // 2 + 1, s, base.cer)

    table = RESULTS / "tables" / f"band_ablation_{exp_id}.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with open(table, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header] + rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    band_rows = rows[1:-1]
    names = [r[0] for r in band_rows]
    x = range(len(band_rows))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.25
    colors = {"substitution": "#4C72B0", "deletion": "#DD8452", "insertion": "#55A868"}
    for j, t in enumerate(ERROR_TYPES):
        col = header.index(f"{t}_pct")
        deltas = [r[col] - rows[0][col] for r in band_rows]
        ax.bar(
            [i + (j - 1) * width for i in x],
            deltas,
            width,
            label=f"Δ {t}",
            color=colors.get(t),
        )
    ax.plot(list(x), [r[4] for r in band_rows], "ko-", label="Δ CER (total)")
    for i, r in enumerate(band_rows):
        ax.annotate(
            f"{r[2]} bins",
            (i, r[4]),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 4),
            textcoords="offset points",
        )
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("change vs. unablated (% of chars)")
    ax.set_title(
        f"{exp_id}: one band replaced by its time average "
        f"(val CER {base.cer:.2f}%)",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = RESULTS / "figs" / f"{exp_id}_band_ablation.png"
    fig.savefig(fig_path, dpi=200)
    print(f"Table: {table.relative_to(REPO)}\nFigure: {fig_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
