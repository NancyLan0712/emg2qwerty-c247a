"""Table 2 (Exp D): which augmentations help the best model (Conformer, #8).

    python scripts/make_table2.py

Val CER comes from results/runs.csv, train CER from the train-split predictions
(``scripts/evaluate.py --split train``, measured without augmentation). Writes
results/tables/table2_augmentations.{csv,md}.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from emg2qwerty.runs_log import read_runs  # noqa: E402

# D7 (D1 + every addition that helped) was planned but not run: none of D4-D6
# lowered val CER. D1 is not a separate run: its runs.csv row points at the
# A5-conformer checkpoint, so don't count both when aggregating by model.
RUNS = {
    "D0": "none (no rotation, jitter or SpecAugment)",
    "D1": "default: band rotation + temporal jitter + SpecAugment",
    "D2": "D1 without band rotation",
    "D3": "D1 without SpecAugment",
    "D4": "D1 + channel gain 0.8-1.2",
    "D5": "D1 + Gaussian noise, SNR 20-30 dB",
    "D6": "D1 + time stretch 0.9-1.1x",
}
COLUMNS = ["run", "augmentation", "train CER", "val CER", "gap", "Δ val vs D1"]
OUT = REPO / "results" / "tables" / "table2_augmentations"


def train_cer(exp_id: str) -> float | None:
    path = REPO / "results" / "preds" / f"{exp_id}_train.json"
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["cer"])


def main() -> None:
    val = {
        r["exp_id"]: float(r["best_val_cer"]) for r in read_runs() if r["best_val_cer"]
    }
    if "D1" not in val:
        sys.exit("No D1 row in runs.csv yet")
    rows = []
    for exp_id, aug in RUNS.items():
        if exp_id not in val:
            continue
        tr = train_cer(exp_id)
        rows.append(
            [
                exp_id,
                aug,
                "" if tr is None else f"{tr:.2f}",
                f"{val[exp_id]:.2f}",
                "" if tr is None else f"{val[exp_id] - tr:+.2f}",
                "–" if exp_id == "D1" else f"{val[exp_id] - val['D1']:+.2f}",
            ]
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    md = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
