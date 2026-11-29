"""Exp B (#9): per-electrode importance and robustness to dead electrodes,
without retraining.

    python scripts/channel_importance.py \
        --ckpt logs/<date>/<time>_<exp_id>/checkpoints/<best>.ckpt

Takes a model trained on all 2 x 16 channels and evaluates it on the val split
(same windows and decoder as ``scripts/evaluate.py``):

- once as is (the reference CER),
- 32 times with one electrode removed, giving
  ``delta_cer = CER(electrode removed) - CER(full)`` per electrode (step 3),
- once with the odd electrodes 1, 3, ..., 15 of both hands removed, i.e. only
  the 8 electrodes the ``B-*-ch8`` runs were retrained on still work (step 4:
  remove at test time vs retrain).

An electrode is removed in two ways (``--modes``):

- ``raw``: its raw EMG is set to 0 (``ZeroChannels``), as #9 describes. Its
  log-spectrogram then sits at the floor, log10(1e-6) = -6, about 6.5 standard
  deviations below normal values, so this mostly measures how the model reacts
  to a far out-of-range input (a flat-lining electrode).
- ``mean``: its normalized spectrogram (the output of ``SpectrogramNorm``) is
  set to 0, the training mean, so the channel carries no information but stays
  in range. This is closer to "how much does the model use this electrode".

Writes ``results/channel_importance/<exp_id>.json`` and a heatmap per mode
``results/figs/<exp_id>_channel_importance.png``. The test split is never used.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra.utils import get_class  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from emg2qwerty.error_analysis import summarize  # noqa: E402
from emg2qwerty.hand_map import GROUPS  # noqa: E402
from emg2qwerty.modules import SpectrogramNorm  # noqa: E402
from emg2qwerty.transforms import HANDS  # noqa: E402
from evaluate import decoder_config, load_run_config, predict  # noqa: E402

RESULTS = REPO / "results"
NUM_CHANNELS = 16
ODD = list(range(1, NUM_CHANNELS, 2))  # removed for the dead-8 test
MODES = ("raw", "mean")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, type=Path, help="full 2 x 16 model")
    p.add_argument("--exp-id", help="output name (default: the run's exp_id)")
    p.add_argument("--data-root", type=Path, default=REPO / "data")
    p.add_argument("--batch-size", type=int, help="default: the run's batch_size")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    return p.parse_args()


def with_zeroed(cfg: DictConfig, left: list[int], right: list[int]) -> DictConfig:
    """A copy of ``cfg`` whose val pipeline zeroes the given electrodes right
    after ``ToTensor``, before any channel selection or spectrogram."""
    cfg = cfg.copy()
    val = list(OmegaConf.to_container(cfg.transforms.val, resolve=True))
    assert val[0]["_target_"].endswith("ToTensor"), val[0]
    zero = {
        "_target_": "emg2qwerty.transforms.ZeroChannels",
        "left": left,
        "right": right,
    }
    cfg.transforms.val = [val[0], zero, *val[1:]]
    return cfg


def main() -> None:
    args = parse_args()
    ckpt = args.ckpt.resolve()
    run_dir = ckpt.parent.parent
    cfg, _ = load_run_config(run_dir)
    exp_id = args.exp_id or cfg.get("exp_id")
    if cfg.get("hands", list(HANDS)) != list(HANDS) or cfg.get("channels"):
        sys.exit(f"{exp_id} was not trained on all 2 x 16 channels")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = get_class(cfg.module._target_).load_from_checkpoint(
        str(ckpt), map_location=device, decoder=decoder_config(cfg, None)
    )
    module.to(device).eval()
    batch_size = args.batch_size or cfg.batch_size
    data_root = args.data_root.resolve()

    norms = [m for m in module.modules() if isinstance(m, SpectrogramNorm)]
    assert len(norms) == 1, f"expected one SpectrogramNorm, found {len(norms)}"
    removed: dict[str, list[int]] = {"left": [], "right": []}

    def mean_impute(_module, _inputs, output: torch.Tensor) -> torch.Tensor:
        # output: (T, N, bands=2, C=16, freq), normalized per channel
        output = output.clone()
        for band, hand in enumerate(HANDS):
            if removed[hand]:
                output[:, :, band, removed[hand]] = 0
        return output

    def evaluate(mode: str, left: list[int], right: list[int]) -> dict[str, float]:
        removed.update(left=left, right=right)
        run_cfg = with_zeroed(cfg, left, right) if mode == "raw" else cfg
        hook = norms[0].register_forward_hook(mean_impute) if mode == "mean" else None
        try:
            preds = predict(module, run_cfg, "val", data_root, batch_size, device)
        finally:
            if hook is not None:
                hook.remove()
        summary = summarize(
            (r["prediction"], r["target"]) for rows in preds.values() for r in rows
        )
        out = {"cer": round(summary.cer, 2)}
        out.update({f"cer_{g}": round(summary.hand_cer(g), 2) for g in GROUPS})
        return out

    start = time.time()
    full = evaluate("raw", [], [])
    print(f"{exp_id}: full model val CER {full['cer']:.2f}")
    out = {
        "exp_id": exp_id,
        "ckpt": str(ckpt.relative_to(REPO)) if ckpt.is_relative_to(REPO) else str(ckpt),
        "split": "val",
        "full": full,
    }
    grids = {}
    for mode in args.modes:
        channels = []
        for hand in HANDS:
            for c in range(NUM_CHANNELS):
                left, right = ([c], []) if hand == "left" else ([], [c])
                res = evaluate(mode, left, right)
                res["delta_cer"] = round(res["cer"] - full["cer"], 2)
                channels.append({"hand": hand, "channel": c, **res})
                print(
                    f"  [{mode}] {hand:<5} ch{c:<2} CER {res['cer']:6.2f}"
                    f"  ({res['delta_cer']:+.2f})"
                )
        dead8 = evaluate(mode, ODD, ODD)
        dead8["delta_cer"] = round(dead8["cer"] - full["cer"], 2)
        print(
            f"  [{mode}] odd electrodes removed (8 left per hand): {dead8['cer']:.2f}"
        )
        out[mode] = {"channels": channels, "dead8": {"removed": ODD, **dead8}}
        grids[mode] = np.array(
            [[c["delta_cer"] for c in channels if c["hand"] == h] for h in HANDS]
        )
    out["minutes"] = round((time.time() - start) / 60, 1)

    out_file = RESULTS / "channel_importance" / f"{exp_id}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=1) + "\n")
    fig_file = RESULTS / "figs" / f"{exp_id}_channel_importance.png"
    plot_heatmaps(grids, full["cer"], exp_id, fig_file)
    print(f"\n{out_file.relative_to(REPO)}\n{fig_file.relative_to(REPO)}")


TITLES = {
    "raw": "raw EMG set to 0 (flat-lining electrode)",
    "mean": "normalized spectrogram set to its mean (no information)",
}


def plot_heatmaps(
    grids: dict[str, np.ndarray], full_cer: float, exp_id: str, out: Path
) -> None:
    """One 2 x 16 heatmap per mode, each with its own symmetric color scale."""
    fig, axes = plt.subplots(
        len(grids), 1, figsize=(11, 2.4 * len(grids)), squeeze=False
    )
    for ax, (mode, grid) in zip(axes[:, 0], grids.items()):
        lim = max(1.0, float(np.abs(grid).max()))
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for (r, c), v in np.ndenumerate(grid):
            ax.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(grid.shape[1]))
        ax.set_yticks(range(len(HANDS)), list(HANDS))
        ax.set_title(f"{TITLES[mode]}", fontsize=10)
        fig.colorbar(im, ax=ax, label="ΔCER (points)")
    axes[-1, 0].set_xlabel("electrode index")
    fig.suptitle(
        f"{exp_id}: val ΔCER when one electrode is removed (full CER {full_cer:.2f})"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
