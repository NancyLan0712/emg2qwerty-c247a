"""Copy frozen checkpoints into ``checkpoints/final/<exp_id>/`` (#33, #14).

    python scripts/freeze_checkpoints.py A4-transformer A5-conformer D0 D2
    python scripts/freeze_checkpoints.py --check        # list what's frozen

For each exp ID, copies the checkpoint at its ``ckpt_path`` in
``results/runs.csv`` and the run's ``hydra_configs/`` (the overrides it was
trained with, which ``scripts/run_test.sh`` needs). Each member runs this on the
machine with their runs, then copies their ``checkpoints/final/<exp_id>/``
folders to the machine that runs the test, and backs them up.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from emg2qwerty.runs_log import read_runs  # noqa: E402

FINAL = REPO / "checkpoints" / "final"


def frozen_ids() -> list[str]:
    return (
        sorted(d.name for d in FINAL.glob("*") if d.is_dir()) if FINAL.exists() else []
    )


def freeze(exp_id: str, rows: dict[str, dict[str, str]], src_root: Path) -> None:
    row = rows[exp_id]
    # One checkpoint, one test evaluation: e.g. D1 reuses A5-conformer's run
    same = [
        other
        for other in frozen_ids()
        if other != exp_id
        and other in rows
        and rows[other]["ckpt_path"] == row["ckpt_path"]
    ]
    if same:
        sys.exit(f"{exp_id}: same checkpoint as frozen {same[0]}; freeze it once")
    ckpt = Path(row["ckpt_path"])
    if not ckpt.is_absolute():
        ckpt = src_root / ckpt
    if not ckpt.exists():
        sys.exit(f"{exp_id}: no checkpoint at {ckpt} (use --src-root?)")
    cfg_dir = ckpt.parent.parent / "hydra_configs"
    if not (cfg_dir / "config.yaml").exists():
        sys.exit(f"{exp_id}: no {cfg_dir / 'config.yaml'}")
    out = FINAL / exp_id
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.ckpt"):
        old.unlink()
    shutil.copy2(ckpt, out / f"{exp_id}.ckpt")
    shutil.copytree(cfg_dir, out / "hydra_configs", dirs_exist_ok=True)
    print(f"{exp_id}: {ckpt} -> {out.relative_to(REPO)}")


def check(rows: dict[str, dict[str, str]]) -> None:
    folders = [FINAL / name for name in frozen_ids()]
    for d in folders:
        ckpts = list(d.glob("*.ckpt"))
        has_cfg = (d / "hydra_configs" / "config.yaml").exists()
        row = rows.get(d.name)
        problems = [
            msg
            for ok, msg in (
                (len(ckpts) == 1, f"{len(ckpts)} .ckpt files"),
                (has_cfg, "no hydra_configs/config.yaml"),
                (row is not None, "no runs.csv row"),
            )
            if not ok
        ]
        val = row["best_val_cer"] if row else "?"
        print(f"  {d.name:<24} val {val:>6}  " + ("; ".join(problems) or "ok"))
    print(f"{len(folders)} frozen checkpoints in {FINAL.relative_to(REPO)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("exp_ids", nargs="*")
    p.add_argument(
        "--src-root",
        type=Path,
        default=REPO,
        help="folder that runs.csv's relative ckpt_path values start from",
    )
    p.add_argument("--check", action="store_true", help="list checkpoints/final/")
    args = p.parse_args()

    rows = {r["exp_id"]: r for r in read_runs()}
    for exp_id in args.exp_ids:
        if exp_id not in rows:
            sys.exit(f"{exp_id}: not in results/runs.csv")
        freeze(exp_id, rows, args.src_root.resolve())
    if args.check or not args.exp_ids:
        check(rows)


if __name__ == "__main__":
    main()
