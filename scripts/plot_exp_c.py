"""Exp C (#10), step 1: val CER vs sampling rate (draft of Fig 4).

Reads best val CER from results/runs.csv and plots it against the sampling
rate on a log x-axis, one line per model, with naive decimation at 500 Hz as
a hollow marker and 2 x 450 Hz marked. Runs missing from runs.csv are
skipped, so this can be re-run as the sweep fills in.

    python scripts/plot_exp_c.py

Writes results/figs/exp_c_cer_vs_fs.png and results/tables/exp_c_sampling_rate.md.
"""

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RATES = [2000, 1000, 500, 250, 125]
# model -> ({sampling rate: exp_id}, exp_id of naive decimation at 500 Hz)
SERIES = {
    "TDS": (
        {2000: "C-2000", 1000: "C-1000", 500: "C-500", 250: "C-250", 125: "C-125"},
        "C-500-naive",
    ),
    "Conformer": (
        {
            2000: "C-conf-2000",
            1000: "C-conf-1000",
            500: "C-conf-500",
            250: "C-conf-250",
            125: "C-conf-125",
        },
        "C-conf-500-naive",
    ),
}


def load_cer() -> dict:
    with open(REPO / "results" / "runs.csv", newline="") as f:
        return {
            row["exp_id"]: float(row["best_val_cer"])
            for row in csv.DictReader(f)
            if row.get("best_val_cer")
        }


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cer = load_cer()
    fig, ax = plt.subplots(figsize=(6, 4))
    lines = [
        "| model | " + " | ".join(f"{fs} Hz" for fs in RATES) + " | 500 Hz naive |"
    ]
    lines.append("|---" * (len(RATES) + 2) + "|")
    for (name, (runs, naive)), color in zip(SERIES.items(), ["#4C72B0", "#DD8452"]):
        points = [(fs, cer[runs[fs]]) for fs in RATES if runs[fs] in cer]
        if points:
            xs, ys = zip(*points)
            ax.plot(xs, ys, "o-", color=color, label=f"{name} (anti-aliased)")
        if naive in cer:
            ax.plot(
                [500],
                [cer[naive]],
                "o",
                mfc="none",
                color=color,
                ms=9,
                label=f"{name} (naive, 500 Hz)",
            )
        cells = [f"{cer[runs[fs]]:.2f}" if runs[fs] in cer else "–" for fs in RATES]
        cells.append(f"{cer[naive]:.2f}" if naive in cer else "–")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    ax.axvline(900, color="grey", linestyle="--", linewidth=1)
    ax.text(
        900,
        0.63,
        "2 × 450 Hz (EMG band edge)",
        rotation=90,
        ha="right",
        va="center",
        fontsize=8,
        color="grey",
        transform=ax.get_xaxis_transform(),
    )
    ax.set_xscale("log")
    ax.set_xticks(RATES)
    ax.set_xticklabels([str(fs) for fs in RATES])
    ax.minorticks_off()
    ax.invert_xaxis()
    top = ax.secondary_xaxis("top", functions=(lambda x: x / 2, lambda x: x * 2))
    top.set_xticks([fs / 2 for fs in RATES])
    top.set_xticklabels([f"{fs / 2:g}" for fs in RATES])
    top.minorticks_off()
    top.set_xlabel("Nyquist frequency (Hz): highest frequency kept", fontsize=9)
    ax.set_xlabel("sampling rate (Hz, log scale)")
    ax.set_ylabel("best val CER (%)")
    ax.set_title(
        "Exp C: CER vs. sampling rate (seed 1501, 40 epochs)", fontsize=10, pad=8
    )
    ax.legend(fontsize=8, loc="upper center")
    fig.tight_layout()
    out = REPO / "results" / "figs" / "exp_c_cer_vs_fs.png"
    fig.savefig(out, dpi=200)

    table = REPO / "results" / "tables" / "exp_c_sampling_rate.md"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(
        "Best val CER (%), seed 1501, 40 epochs.\n\n" + "\n".join(lines) + "\n"
    )
    print("\n".join(lines))
    print(f"Figure: {out.relative_to(REPO)}\nTable: {table.relative_to(REPO)}")


if __name__ == "__main__":
    main()
