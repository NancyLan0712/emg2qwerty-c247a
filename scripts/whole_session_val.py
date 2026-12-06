"""Whole-session vs windowed val CER (#33).

The test evaluation (#14) decodes whole sessions (window_length=None), but every
model was trained and selected on ~4 s windows. This evaluates a checkpoint on
the val sessions both ways, with the same decoder and transforms, to check
whether windowed val CER predicts whole-session CER. Uses only val; runs.csv is
not touched.

    python scripts/whole_session_val.py --ckpt <run>/checkpoints/<best>.ckpt

Appends a row to results/tables/whole_session_val.csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import torch
from hydra.utils import get_class
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emg2qwerty.error_analysis import ERROR_TYPES, ErrorSummary, summarize  # noqa: E402
from evaluate import (  # noqa: E402
    decoder_config,
    find_run_dir,
    load_run_config,
    predict,
    REPO,
)

TABLE = REPO / "results" / "tables" / "whole_session_val.csv"


def whole_session_cfg(cfg: DictConfig) -> DictConfig:
    """A copy of the run config whose "test" split is the val sessions with the
    val transforms, so evaluate.predict decodes them whole (one session per
    batch, window_length=None), exactly as the test evaluation does."""
    cfg = copy.deepcopy(cfg)
    cfg.dataset.test = cfg.dataset.val
    cfg.transforms.test = cfg.transforms.val
    return cfg


def describe(s: ErrorSummary) -> str:
    return f"CER {s.cer:6.2f}%  " + "  ".join(
        f"{t[:3]} {s.rate(t):5.2f}" for t in ERROR_TYPES
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--data-root", type=Path, default=REPO / "data")
    args = p.parse_args()

    ckpt = args.ckpt.resolve()
    cfg, _ = load_run_config(find_run_dir(ckpt))
    exp_id = cfg.get("exp_id")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = get_class(cfg.module._target_).load_from_checkpoint(
        str(ckpt), map_location=device, decoder=decoder_config(cfg, None)
    )
    module.to(device).eval()
    data_root = args.data_root.resolve()

    def run(run_cfg: DictConfig, split: str, batch_size: int) -> ErrorSummary:
        preds = predict(module, run_cfg, split, data_root, batch_size, device)
        return summarize(
            (r["prediction"], r["target"]) for rows in preds.values() for r in rows
        )

    t0 = time.time()
    windowed = run(cfg, "val", cfg.batch_size)
    print(f"{exp_id} windowed:      {describe(windowed)}  ({time.time() - t0:.0f} s)")

    t0 = time.time()
    try:
        whole = run(whole_session_cfg(cfg), "test", 1)
    except torch.cuda.OutOfMemoryError as e:
        print(f"{exp_id} whole-session: CUDA out of memory ({str(e).splitlines()[0]})")
        whole_cer, delta, note = "", "", "OOM"
    else:
        print(f"{exp_id} whole-session: {describe(whole)}  ({time.time() - t0:.0f} s)")
        whole_cer = f"{whole.cer:.2f}"
        delta = f"{whole.cer - windowed.cer:+.2f}"
        note = ""

    new = not TABLE.exists()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with open(TABLE, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(
                ["exp_id", "windowed_val_cer", "whole_session_val_cer", "delta", "note"]
            )
        w.writerow([exp_id, f"{windowed.cer:.2f}", whole_cer, delta, note])
    print(f"Appended to {TABLE.relative_to(REPO)}")


if __name__ == "__main__":
    main()
