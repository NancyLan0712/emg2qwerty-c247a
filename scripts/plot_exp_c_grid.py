"""Exp C (#10), step 5: CER vs data bandwidth for a channels x rate grid (TDS).

Data bandwidth = channels per band x 2 bands x sampling rate (samples/s).
Reads best val CER from results/runs.csv; missing runs are skipped.

    python scripts/plot_exp_c_grid.py

Writes results/figs/exp_c_grid_bandwidth.png and results/tables/exp_c_grid.md.
"""

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CHANNELS = [16, 8, 4]
RATES = [2000, 1000, 500, 250, 125]
# (channels per band, sampling rate) -> exp_id
GRID = {
    (16, 2000): "C-2000",
    (16, 1000): "C-1000",
    (16, 500): "C-500",
    (16, 250): "C-250",
    (16, 125): "C-125",
    (8, 2000): "B-tds-ch8",
    (8, 500): "C-ch8-500",
    (8, 250): "C-ch8-250",
    (4, 2000): "B-tds-ch4",
    (4, 500): "C-ch4-500",
    (4, 250): "C-ch4-250",
}


def bandwidth(channels: int, fs: int) -> int:
    return channels * 2 * fs


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(REPO / "results" / "runs.csv", newline="") as f:
        cer = {
            r["exp_id"]: float(r["best_val_cer"])
            for r in csv.DictReader(f)
            if r.get("best_val_cer")
        }

    colors = {16: "#4C72B0", 8: "#DD8452", 4: "#55A868"}
    markers = {2000: "o", 1000: "D", 500: "s", 250: "^", 125: "v"}
    fig, ax = plt.subplots(figsize=(6, 4))
    for ch in CHANNELS:
        pts = [
            (bandwidth(ch, fs), cer[GRID.get((ch, fs))], fs)
            for fs in RATES
            if GRID.get((ch, fs)) in cer
        ]
        if not pts:
            continue
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            "-",
            color=colors[ch],
            alpha=0.6,
            label=f"{ch} ch/band",
        )
        for x, y, fs in pts:
            ax.plot(x, y, markers[fs], color=colors[ch], ms=7)
            ax.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(7, -11 if ch == 4 else 4),
                fontsize=7,
                color=colors[ch],
            )
    for fs, m in markers.items():
        ax.plot([], [], m, color="grey", label=f"{fs} Hz")
    ax.set_xscale("log")
    ticks = [2000, 4000, 8000, 16000, 32000, 64000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 1000}k" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1700, 85000)  # room for the point labels
    ax.set_xlabel("data bandwidth (samples/s = channels × 2 bands × fs, log)")
    ax.set_ylabel("best val CER (%)")
    ax.set_title("Exp C × B: TDS, channels × sampling rate (seed 1501)", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = REPO / "results" / "figs" / "exp_c_grid_bandwidth.png"
    fig.savefig(out, dpi=200)

    lines = ["| channels/band | " + " | ".join(f"{fs} Hz" for fs in RATES) + " |"]
    lines.append("|---" * (len(RATES) + 1) + "|")
    for ch in CHANNELS:
        cells = []
        for fs in RATES:
            exp_id = GRID.get((ch, fs))
            bw = bandwidth(ch, fs)
            cells.append(
                f"{cer[exp_id]:.2f} ({bw:,})" if exp_id in cer else f"– ({bw:,})"
            )
        lines.append(f"| {ch} | " + " | ".join(cells) + " |")
    table = REPO / "results" / "tables" / "exp_c_grid.md"
    table.write_text(
        "Best val CER (%) with data bandwidth in samples/s, TDS, seed 1501.\n\n"
        + "\n".join(lines)
        + "\n"
    )
    print("\n".join(lines))
    print(f"Figure: {out.relative_to(REPO)}\nTable: {table.relative_to(REPO)}")


if __name__ == "__main__":
    main()
