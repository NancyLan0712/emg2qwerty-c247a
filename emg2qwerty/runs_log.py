"""The shared results table, ``results/runs.csv``.

Add or update rows with ``log_run(...)`` instead of editing the CSV by hand.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

RUNS_CSV = Path(__file__).resolve().parent.parent / "results" / "runs.csv"

COLUMNS = (
    "exp_id",
    "description",
    "config_overrides",
    "seed",
    "n_params",
    "epochs",
    "sec_per_epoch",
    "best_val_cer",
    "test_cer",  # empty until the one final test-set evaluation (#14)
    "ckpt_path",
    "hardware",  # GPU the run trained on: sec_per_epoch only compares on the same one
    "owner",
    "date",
)


def read_runs(path: Path = RUNS_CSV) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def log_run(exp_id: str, path: Path = RUNS_CSV, **fields: Any) -> dict[str, str]:
    """Add a row for ``exp_id``, or update its row if it already exists.

    Only the fields passed (and not None) are written, so re-evaluating a run
    fills in or refreshes its numbers without wiping what's already there.
    """
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown runs.csv columns: {sorted(unknown)}")

    rows = read_runs(path)
    row = next((r for r in rows if r["exp_id"] == exp_id), None)
    if row is None:
        row = {c: "" for c in COLUMNS}
        row["exp_id"] = exp_id
        rows.append(row)
    for key, value in fields.items():
        if value is not None:
            row[key] = str(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({c: r.get(c, "") for c in COLUMNS} for r in rows)
    return row
