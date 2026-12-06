"""Evaluate a checkpoint: CER with S/D/I breakdown, per-hand CER, character
confusion matrix, and a row in results/runs.csv.

    python scripts/evaluate.py --ckpt logs/<date>/<time>_A0/checkpoints/<best>.ckpt

Reads the run's own config (``hydra_configs/`` next to the checkpoint, or in the
run folder above ``checkpoints/``), so it works for any model trained with
``emg2qwerty.train``. The val split uses the same windows as
validation during training, so the CER should match the logged ``val/CER``.
The train split (for the train/val gap of Exp D) uses the val windows and the
val transforms, so no augmentation; its CER goes in the predictions file, not
runs.csv. The test split is only for the one final evaluation (#14) and needs
``--final-test`` and ``--test-mode`` (whole sessions or val-style windows,
#33). Its CER goes in runs.csv's ``test_cer_greedy`` or ``test_cer_beam``
column, by decoder, and nothing else in the row changes. ``scripts/run_test.sh``
runs this for every frozen checkpoint.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from emg2qwerty import transforms  # noqa: E402
from emg2qwerty.data import LabelData, WindowedEMGDataset  # noqa: E402
from emg2qwerty.error_analysis import ERROR_TYPES, ErrorSummary, summarize  # noqa: E402
from emg2qwerty.hand_map import GROUPS  # noqa: E402
from emg2qwerty.runs_log import log_run, read_runs, RUNS_CSV  # noqa: E402

RESULTS = REPO / "results"
DISPLAY = {" ": "SPACE", "⌫": "BKSP", "⏎": "ENTER", "⇧": "SHIFT"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, type=Path, help="checkpoint to evaluate")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--exp-id", help="row in runs.csv (default: the run's exp_id)")
    p.add_argument(
        "--decoder",
        choices=["ctc_greedy", "ctc_beam"],
        help="decoder config to use (default: the one the run trained with)",
    )
    p.add_argument("--data-root", type=Path, default=REPO / "data")
    p.add_argument("--description", help="runs.csv description")
    p.add_argument("--owner", help="runs.csv owner (default: git user.name)")
    p.add_argument("--hardware", help="GPU the run trained on (default: this GPU)")
    p.add_argument("--batch-size", type=int, help="default: the run's batch_size")
    p.add_argument("--no-log", action="store_true", help="don't touch runs.csv")
    p.add_argument(
        "--final-test",
        action="store_true",
        help="required with --split test: the test set is evaluated once (#14)",
    )
    p.add_argument(
        "--test-mode",
        choices=["whole", "windows"],
        help="required with --split test: whole sessions one at a time, or the "
        "val windowing (#33)",
    )
    return p.parse_args()


def find_run_dir(ckpt: Path) -> Path:
    """The folder holding ``hydra_configs/``: next to the checkpoint (a frozen
    copy in ``checkpoints/final/<exp_id>/``) or above it (a training run's
    ``<run>/checkpoints/``)."""
    for d in (ckpt.parent, ckpt.parent.parent):
        if (d / "hydra_configs" / "config.yaml").exists():
            return d
    sys.exit(f"No hydra_configs/config.yaml next to or above {ckpt}")


def load_run_config(run_dir: Path) -> tuple[DictConfig, list[str]]:
    cfg_dir = run_dir / "hydra_configs"
    if not (cfg_dir / "config.yaml").exists():  # callers may skip find_run_dir
        sys.exit(f"No {cfg_dir / 'config.yaml'}: use find_run_dir(ckpt) for the run")
    cfg = OmegaConf.load(cfg_dir / "config.yaml")
    overrides_file = cfg_dir / "overrides.yaml"
    overrides = list(OmegaConf.load(overrides_file)) if overrides_file.exists() else []
    assert isinstance(cfg, DictConfig)
    return cfg, overrides


def decoder_config(cfg: DictConfig, name: str | None) -> DictConfig:
    """The run's decoder, or a named one from config/decoder/. Paths that used
    Hydra's ``${hydra:runtime.cwd}`` are resolved against the repo."""
    if name is None:
        dec = OmegaConf.to_container(cfg.decoder, resolve=False)
    else:
        dec = OmegaConf.to_container(
            OmegaConf.load(REPO / "config" / "decoder" / f"{name}.yaml").decoder,
            resolve=False,
        )
    assert isinstance(dec, dict)
    for key, value in dec.items():
        if isinstance(value, str):
            dec[key] = value.replace("${hydra:runtime.cwd}", str(REPO))
    return OmegaConf.create(dec)


def sec_per_epoch(run_dir: Path) -> float | None:
    """Median seconds per epoch (training + validation), from the run's
    TensorBoard events: the learning-rate monitor logs once as an epoch starts
    and ``train/CER`` once as it ends."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        return None
    version_dirs = sorted((run_dir / "lightning_logs").glob("version_*"))
    if not version_dirs:
        return None
    events = EventAccumulator(str(version_dirs[-1]))
    events.Reload()
    scalars = events.Tags().get("scalars", [])
    lr_tags = [t for t in scalars if t.startswith("lr-")]
    if "train/CER" not in scalars or not lr_tags:
        return None
    start = events.Scalars(lr_tags[0])[0].wall_time
    ends = [e.wall_time for e in events.Scalars("train/CER")]
    times = [start] + ends
    gaps = [b - a for a, b in zip(times, times[1:])]
    return round(statistics.median(gaps), 1) if gaps else None


@torch.no_grad()
def predict(
    module,
    cfg: DictConfig,
    split: str,
    data_root: Path,
    batch_size: int,
    device: torch.device,
    test_mode: str | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Per-session lists of {prediction, target} texts, windowed exactly like
    the datamodule does for this split."""
    # train: measured without augmentation, i.e. with the val transforms
    transform_split = "val" if split == "train" else split
    transform = transforms.Compose(
        [instantiate(t) for t in cfg.transforms[transform_split]]
    )
    if split in ("train", "val") or test_mode == "windows":
        window_length = cfg.datamodule.window_length
        padding = tuple(cfg.datamodule.padding)
    else:  # test: whole sessions, one at a time (as in WindowedEMGDataModule)
        window_length, padding, batch_size = None, (0, 0), 1

    results: dict[str, list[dict[str, str]]] = {}
    for entry in cfg.dataset[split]:
        session = entry["session"]
        path = data_root / f"{session}.hdf5"
        if not path.exists():
            sys.exit(f"Missing {path}: put the subject's .hdf5 files directly in data/")
        dataset = WindowedEMGDataset(
            path,
            transform=transform,
            window_length=window_length,
            padding=padding,
            jitter=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=WindowedEMGDataset.collate,
        )
        rows = results.setdefault(session, [])
        for batch in loader:
            inputs = batch["inputs"].to(device)
            emissions = module(inputs, batch["input_lengths"].to(device))
            # Same length bookkeeping as the LightningModule's _step
            emission_lengths = module.emission_lengths(
                batch["input_lengths"], inputs.shape[0], emissions.shape[0]
            ).cpu()
            predictions = module.decoder.decode_batch(
                emissions=emissions.cpu().numpy(),
                emission_lengths=emission_lengths.numpy(),
            )
            targets = batch["targets"].numpy()
            target_lengths = batch["target_lengths"].numpy()
            for i, prediction in enumerate(predictions):
                target = LabelData.from_labels(targets[: target_lengths[i], i])
                rows.append({"prediction": prediction.text, "target": target.text})
    return results


def plot_confusion(summary: ErrorSummary, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Rows: target chars seen in this split. Columns: the same chars, plus
    # "deleted" (target char missing from the prediction). Row-normalized.
    chars = sorted(
        set(summary.matches)
        | set(summary.deletions)
        | {t for t, _ in summary.substitutions},
        key=lambda c: (c not in DISPLAY, c.lower(), c),
    )
    cols = chars + sorted({p for _, p in summary.substitutions} - set(chars))
    col_index = {c: j for j, c in enumerate(cols)}
    matrix = np.zeros((len(chars), len(cols) + 1))
    for i, c in enumerate(chars):
        matrix[i, col_index[c]] = summary.matches[c]
        matrix[i, -1] = summary.deletions[c]
    for (t, p), n in summary.substitutions.items():
        matrix[chars.index(t), col_index[p]] += n
    matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1)

    size = max(8.0, 0.22 * len(cols))
    fig, ax = plt.subplots(figsize=(size, size * len(chars) / (len(cols) + 1)))
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols) + 1))
    ax.set_xticklabels(
        [DISPLAY.get(c, c) for c in cols] + ["deleted"], rotation=90, fontsize=7
    )
    ax.set_yticks(range(len(chars)))
    ax.set_yticklabels([DISPLAY.get(c, c) for c in chars], fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, label="share of the true char's occurrences")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def git_user() -> str | None:
    try:
        name = subprocess.run(
            ["git", "config", "user.name"], capture_output=True, text=True, cwd=REPO
        ).stdout.strip()
    except OSError:
        return None
    return name or None


TEST_COLUMNS = {
    "CTCGreedyDecoder": "test_cer_greedy",
    "CTCBeamDecoder": "test_cer_beam",
}


def test_cer_already_set(exp_id: str, decoder_name: str) -> str | None:
    """The test CER already in runs.csv for this run and decoder, if any: the
    test set is evaluated once per checkpoint and decoder (#14)."""
    column = TEST_COLUMNS[decoder_name]
    row = next((r for r in read_runs() if r["exp_id"] == exp_id), None)
    return (row or {}).get(column) or None


def log_test_cer(exp_id: str, decoder_name: str, cer: float, no_log: bool) -> None:
    """Fill only the test column for this decoder, so the row's training
    details (owner, hardware, date, ...) stay as the run's owner logged them."""
    column = TEST_COLUMNS[decoder_name]
    if no_log:
        return
    if not any(r["exp_id"] == exp_id for r in read_runs()):
        print(f"runs.csv not updated: no {exp_id} row to add {column} to.")
        return
    fields: dict[str, Any] = {column: cer}
    log_run(exp_id, **fields)
    print(f"Logged {column}={cer} for {exp_id} in {RUNS_CSV.relative_to(REPO)}")


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.final_test:
        sys.exit(
            "The test set is evaluated once, at the end (#14). "
            "Pass --final-test if this is that run."
        )
    if args.split == "test" and args.test_mode is None:
        sys.exit("--split test needs --test-mode whole or windows (#33).")

    ckpt = args.ckpt.resolve()
    run_dir = find_run_dir(ckpt)
    cfg, overrides = load_run_config(run_dir)
    exp_id = args.exp_id or cfg.get("exp_id")
    if not exp_id or exp_id == "unnamed":
        sys.exit("The run has no exp_id; pass --exp-id (e.g. A0).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dec_cfg = decoder_config(cfg, args.decoder)
    decoder_name = dec_cfg._target_.rsplit(".", 1)[-1]
    if args.split == "test" and (done := test_cer_already_set(exp_id, decoder_name)):
        sys.exit(
            f"{exp_id} already has {TEST_COLUMNS[decoder_name]}={done} in runs.csv; "
            "the test set is evaluated once (#14)."
        )
    module_cls = get_class(cfg.module._target_)
    module = module_cls.load_from_checkpoint(
        str(ckpt), map_location=device, decoder=dec_cfg
    )
    module.to(device).eval()
    n_params = sum(p.numel() for p in module.parameters())

    preds = predict(
        module,
        cfg,
        args.split,
        args.data_root.resolve(),
        args.batch_size or cfg.batch_size,
        device,
        args.test_mode if args.split == "test" else None,
    )
    summary = summarize(
        (row["prediction"], row["target"]) for rows in preds.values() for row in rows
    )

    tag = f"{exp_id}_{args.split}" + (f"_{args.decoder}" if args.decoder else "")
    preds_file = RESULTS / "preds" / f"{tag}.json"
    preds_file.parent.mkdir(parents=True, exist_ok=True)
    preds_file.write_text(
        json.dumps(
            {
                "exp_id": exp_id,
                "split": args.split,
                "ckpt": str(ckpt),
                "decoder": decoder_name,
                "test_mode": args.test_mode if args.split == "test" else None,
                "cer": round(summary.cer, 2),
                "sessions": preds,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    fig_file = RESULTS / "figs" / f"{tag}_confusion.png"
    plot_confusion(summary, fig_file, f"{exp_id} {args.split} ({decoder_name})")

    print(f"\n{exp_id} on {args.split} ({decoder_name}), {n_params:,} params")
    print(
        f"CER {summary.cer:.2f}%  ({summary.errors} errors / "
        f"{summary.target_chars} target chars)"
    )
    for t in ERROR_TYPES:
        print(
            f"  {t:<13} {summary.counts[t]:>6}  {summary.rate(t):6.2f}% of chars"
            f"  {summary.share(t):5.1f}% of errors"
        )
    print("Per hand (sub/del by target char, ins by predicted char):")
    for g in GROUPS:
        e = summary.errors_by_hand[g]
        print(
            f"  {g:<6} CER {summary.hand_cer(g):6.2f}%  over "
            f"{summary.target_chars_by_hand[g]} chars  "
            + "  ".join(f"{t[:3]} {e[t]}" for t in ERROR_TYPES)
        )
    print("Top-10 confusions (true -> predicted):")
    for (t, p), n in summary.top_confusions(10):
        print(f"  {DISPLAY.get(t, t)!s:>5} -> {DISPLAY.get(p, p)!s:<5} {n}")
    print(
        "Deleted most often: "
        + ", ".join(
            f"{DISPLAY.get(c, c)} {n}" for c, n in summary.deletions.most_common(5)
        )
    )
    print(f"\nPredictions: {preds_file.relative_to(REPO)}")
    print(f"Confusion matrix: {fig_file.relative_to(REPO)}")

    if args.split == "train":
        print("runs.csv not updated: it only has val and test CER columns.")
        return
    if args.split == "test":
        log_test_cer(exp_id, decoder_name, round(summary.cer, 2), args.no_log)
        return
    if args.no_log or args.decoder is not None:
        if args.decoder is not None and not args.no_log:
            print(
                "runs.csv not updated: --decoder evaluates a different decoder "
                "than the run's row describes."
            )
        return
    fields = dict(
        description=args.description,
        config_overrides=" ".join(overrides),
        seed=cfg.get("seed"),
        n_params=n_params,
        epochs=cfg.trainer.max_epochs,
        sec_per_epoch=sec_per_epoch(run_dir),
        ckpt_path=(
            str(ckpt.relative_to(REPO)) if ckpt.is_relative_to(REPO) else str(ckpt)
        ),
        hardware=args.hardware
        or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        owner=args.owner or git_user(),
        date=date.today().isoformat(),
    )
    fields["best_val_cer"] = round(summary.cer, 2)
    log_run(exp_id, **fields)
    print(f"Logged {exp_id} in {RUNS_CSV.relative_to(REPO)}")


if __name__ == "__main__":
    main()
