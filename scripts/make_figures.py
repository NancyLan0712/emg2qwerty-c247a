"""Report tables and figures (#12), all read from committed results, so they can
be regenerated in one command when numbers change:

    python scripts/make_figures.py                  # everything
    python scripts/make_figures.py fig2 table1      # only some
    python scripts/make_figures.py --export-curves  # first: per-epoch curves

Sources:

- ``results/runs.csv``: one row per run. Extra seeds of a run are named
  ``<exp_id>-s<seed>`` (e.g. ``A5-conformer-s1502``); the row without a suffix
  is the seed-1501 run. Every number is mean ± std over the seeds found.
- ``results/preds/<exp_id>_val.json``: S/D/I shares (Table 1).
- ``results/preds/<exp_id>_test_ctc_<decoder>.json``: test S/D/I
  (``test_errors.csv``), saved by the one test run (#14).
- ``results/preds/<exp_id>_train.json``: Table 2's train CER, measured without
  augmentation (``scripts/evaluate.py --split train``, #11).
- ``results/curves/<exp_id>.csv``: train and val CER per epoch (Fig 1, and
  Table 2's train CER for a run with no train-split evaluation, marked with
  ``*``). TensorBoard logs stay on the machine a run trained on,
  so ``--export-curves`` writes this file for every run in ``runs.csv`` whose
  log folder is on this machine; commit it with the run.
- ``results/channel_importance/<exp_id>.json`` (Fig 3).

Writes PDF (for LaTeX) and PNG (for previews) to ``results/figs/`` and
``.tex`` / ``.csv`` tables to ``results/tables/``. Test CER comes from the one
test run (#14): ``runs.csv``'s test columns and its saved predictions. A
figure or table whose runs don't exist yet is skipped, or drawn with the points
that do.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from emg2qwerty.error_analysis import DEL, INS, SUB, summarize  # noqa: E402
from emg2qwerty.runs_log import read_runs  # noqa: E402

RESULTS = REPO / "results"
FIGS = RESULTS / "figs"
TABLES = RESULTS / "tables"
CURVES = RESULTS / "curves"
SEED_SUFFIX = re.compile(r"-s(\d+)$")

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,  # editable text in the PDF
    }
)

# One color per model, the same in every figure.
ARCHITECTURES = {  # base exp_id: (label, color)
    "A0": ("TDS", "#1f77b4"),
    "A1-bilstm": ("BiLSTM", "#ff7f0e"),
    "A1u-lstm": ("LSTM (uni.)", "#bcbd22"),
    "A2-bigru": ("BiGRU", "#2ca02c"),
    "A3-tds-lstm": ("TDS+BiLSTM", "#9467bd"),
    "A4-transformer": ("Transformer", "#8c564b"),
    "A4-6L": ("Transformer 6L", "#e377c2"),
    "A5-conformer": ("Conformer", "#d62728"),
}
TDS_COLOR = ARCHITECTURES["A0"][1]
BEST_COLOR = ARCHITECTURES["A5-conformer"][1]


# --- runs.csv --------------------------------------------------------------


def load_runs() -> dict[str, dict[str, str]]:
    return {r["exp_id"]: r for r in read_runs()}


def seeds_of(runs: dict[str, dict[str, str]], base: str) -> list[dict[str, str]]:
    """The run ``base`` and its extra seeds ``base-s<seed>``, with a val CER."""
    rows = [
        r
        for exp_id, r in runs.items()
        if exp_id == base or SEED_SUFFIX.sub("", exp_id) == base
    ]
    return [r for r in rows if r["best_val_cer"]]


# Test CER columns of runs.csv (#14, #34). Older files have one ``test_cer``
# column, which holds greedy decoding.
TEST_GREEDY = ("test_cer_greedy", "test_cer")
TEST_BEAM = ("test_cer_beam",)
# Table 1's caption: val is decoded on 4 s windows, the one test run (#14) on
# whole sessions. On whole val sessions, CER moved by -1.29 to +1.36 points for
# the TDS, BiLSTM, TDS+BiLSTM and Conformer runs checked (#33, #54; A0, A1-bilstm,
# A3 and all three A5 seeds), but both Transformers output nothing (100%, all
# deletions; results/tables/whole_session_val_attention.csv), so their test CER
# measures that failure, not accuracy. Some Exp B/C Conformers fail too, so the
# caption names only this table's models.
TEST_VS_VAL_NOTE = (
    "Val CER is decoded on 4\\,s windows and test CER on whole sessions, so the "
    "two are not directly comparable: on the validation session, whole-session "
    "decoding changes CER by at most 1.4 points for the TDS, BiLSTM, TDS+BiLSTM "
    "and Conformer models of this table that were checked, but both Transformers "
    "output nothing on whole sessions (100\\%, also on validation), so their test "
    "CER reflects that failure, not accuracy."
)


def cer_value(row: dict[str, str], columns: tuple[str, ...]) -> str:
    """The first non-empty value among ``columns`` (``""`` if none)."""
    return next((row[c] for c in columns if row.get(c)), "")


def cer_stats(
    runs, base: str, columns: tuple[str, ...] = ("best_val_cer",)
) -> tuple[float, float, int] | None:
    """Mean, sample std (0 for a single run) and number of seeds, over the
    seeds that have a value in ``columns`` (val CER by default)."""
    cers = [float(v) for r in seeds_of(runs, base) if (v := cer_value(r, columns))]
    if not cers:
        return None
    std = statistics.stdev(cers) if len(cers) > 1 else 0.0
    return statistics.mean(cers), std, len(cers)


def fmt(stats: tuple[float, float, int] | None) -> str:
    if stats is None:
        return "–"
    mean, std, n = stats
    return f"{mean:.2f} ± {std:.2f} (n={n})" if n > 1 else f"{mean:.2f} (n=1)"


def fmt_short(stats: tuple[float, float, int] | None, n_val: int, missing: str) -> str:
    """Table 1's compact form: mean ± std, or the value for one seed. The seed
    count is in the caption, so it shows only when it differs from val's."""
    if stats is None:
        return missing
    mean, std, n = stats
    text = f"{mean:.2f} ± {std:.2f}" if n > 1 else f"{mean:.2f}"
    return text if n == n_val else f"{text} (n={n})"


def save(fig: plt.Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  results/figs/{name}.pdf (+ .png)")


# LaTeX special characters, then the non-ASCII characters that pdflatex's
# default setup can't typeset (Overleaf: "Unicode character not set up").
LATEX_ESCAPES = [
    ("%", r"\%"),
    ("&", r"\&"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("±", r"$\pm$"),
    ("Δ", r"$\Delta$"),
    ("†", r"$^\dagger$"),
]


def latex_text(value: object) -> object:
    """``value`` with LaTeX's special characters escaped, if it's a string."""
    if not isinstance(value, str):
        return value
    for char, escaped in LATEX_ESCAPES:
        value = value.replace(char, escaped)
    return value


# Inserted after \begin{table}: centered, one size smaller and with narrower
# column gaps, so a six-column table fits the NeurIPS text width (5.5 in).
TABLE_LAYOUT = "\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"


def save_table(
    df: pd.DataFrame, name: str, caption: str, column_format: str | None = None
) -> None:
    """Write ``df`` as CSV and as a LaTeX table. Headers and cells are escaped
    here; ``caption`` is LaTeX already and is written as given.
    ``column_format`` (e.g. ``"lp{4cm}l"``) lets a long text column wrap."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8")
    # Series.map per column: DataFrame.map needs pandas >= 2.1, and
    # environment.yml (CI) pins 2.0.3.
    tex = df.rename(columns=latex_text).apply(lambda col: col.map(latex_text))
    latex = tex.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=f"tab:{name}",
        position="t",
        column_format=column_format,
    )
    latex = latex.replace(
        "\\begin{table}[t]\n", "\\begin{table}[t]\n" + TABLE_LAYOUT, 1
    )
    (TABLES / f"{name}.tex").write_text(latex, encoding="utf-8")
    print(f"  results/tables/{name}.tex (+ .csv)")
    print(df.to_string(index=False))


# --- per-epoch curves ------------------------------------------------------


def export_curves() -> None:
    """Write results/curves/<exp_id>.csv for each run whose TensorBoard log is
    on this machine."""
    from plot_curves import per_epoch

    CURVES.mkdir(parents=True, exist_ok=True)
    for exp_id, r in load_runs().items():
        ckpt = r["ckpt_path"]
        if not ckpt:
            continue
        run_dir = (REPO / ckpt).parent.parent
        if not (run_dir / "lightning_logs").is_dir():
            continue
        val = per_epoch(run_dir, "val/CER")
        train = per_epoch(run_dir, "train/CER")
        out = CURVES / f"{exp_id}.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_cer", "val_cer"])
            # The final validate() on the best checkpoint logs one more val
            # point after the last epoch; keep only epochs that trained.
            for e in sorted(train):
                w.writerow([e + 1, _round(train.get(e)), _round(val.get(e))])
        print(f"  {out.relative_to(REPO)} ({len(train)} epochs)")


def _round(x: float | None) -> str:
    return "" if x is None else f"{x:.3f}"


def read_curve(exp_id: str) -> pd.DataFrame | None:
    path = CURVES / f"{exp_id}.csv"
    return pd.read_csv(path) if path.exists() else None


# --- Table 1 ---------------------------------------------------------------


def sdi_shares(exp_ids: list[str]) -> tuple[float, float, float] | None:
    """S / D / I as % of all errors, pooled over the given runs' val preds."""
    pairs = []
    for exp_id in exp_ids:
        path = RESULTS / "preds" / f"{exp_id}_val.json"
        if path.exists():
            sessions = json.loads(path.read_text(encoding="utf-8"))["sessions"]
            pairs += [
                (r["prediction"], r["target"]) for s in sessions.values() for r in s
            ]
    if not pairs:
        return None
    s = summarize(pairs)
    return s.share(SUB), s.share(DEL), s.share(INS)


def short_gpu(name: str) -> str:
    return re.sub(r"^(NVIDIA )?(GeForce )?|( Laptop GPU)|( \(Colab\))", "", name)


def fastest_on(seeds: list[dict[str, str]], gpu: str) -> dict[str, str]:
    """The seed run to take s/epoch from: one on ``gpu`` (TDS's GPU) if any, so
    the column compares like with like, and the fastest one, since a machine
    that sleeps or is busy only ever slows a run down."""
    timed = [r for r in seeds if r["sec_per_epoch"]]
    same = [r for r in timed if r["hardware"] == gpu] or timed or seeds
    return min(same, key=lambda r: float(r["sec_per_epoch"] or "inf"))


def table1() -> None:
    runs = load_runs()
    ref_gpu = runs["A0"]["hardware"] if "A0" in runs else ""
    other_gpus: set[str] = set()
    rows = []
    for base, (label, _) in ARCHITECTURES.items():
        seeds = seeds_of(runs, base)
        if not seeds:
            continue
        sdi = sdi_shares([r["exp_id"] for r in seeds])
        first = runs.get(base, seeds[0])
        timing = fastest_on(seeds, ref_gpu)
        mark = ""
        if timing["hardware"] != ref_gpu:
            mark = "†"
            other_gpus.add(short_gpu(timing["hardware"]))
        val = cer_stats(runs, base)
        n_val = val[2] if val else 0
        rows.append(
            {
                "Model": label,
                "Params (M)": f"{int(first['n_params']) / 1e6:.2f}",
                "s/epoch": f"{float(timing['sec_per_epoch']):.0f}{mark}",
                "Val CER (%)": fmt_short(val, n_val, "–"),
                "Test greedy (%)": fmt_short(
                    cer_stats(runs, base, TEST_GREEDY), n_val, "TBD"
                ),
                "Test beam (%)": fmt_short(
                    cer_stats(runs, base, TEST_BEAM), n_val, "TBD"
                ),
                "S/D/I (%)": ("/".join(f"{x:.0f}" for x in sdi) if sdi else "–"),
            }
        )
    timing_note = f"s/epoch on an {short_gpu(ref_gpu)}" if ref_gpu else "s/epoch"
    if other_gpus:
        timing_note += (
            f"; $^\\dagger$ on a {', '.join(sorted(other_gpus))}, not comparable"
        )
    save_table(
        pd.DataFrame(rows),
        "table1_architectures",
        "Architecture comparison (40 epochs). CER is mean $\\pm$ std over three "
        "seeds where a std is shown, otherwise one seed; test CER with greedy and "
        "with language-model beam-search decoding. "
        f"{TEST_VS_VAL_NOTE} "
        f"{timing_note}. "
        "S/D/I: substitutions / deletions / insertions as \\% of all val errors.",
    )


def test_errors() -> None:
    """Test S/D/I per Table 1 run and decoder (#50), from the predictions the
    one test run (#14) saved; nothing is re-evaluated. Rates are % of target
    characters (they add up to CER), and ``output/ref`` is predicted over target
    length: far below 1 (as for the Transformers) means the whole-session
    failure (missing output); TDS sits near 0.96 on its own."""
    runs = load_runs()
    rows = []
    for base, (label, _) in ARCHITECTURES.items():
        for run in seeds_of(runs, base):
            for decoder in ("greedy", "beam"):
                path = RESULTS / "preds" / f"{run['exp_id']}_test_ctc_{decoder}.json"
                if not path.exists():
                    continue
                sessions = json.loads(path.read_text(encoding="utf-8"))["sessions"]
                pairs = [
                    (r["prediction"], r["target"]) for s in sessions.values() for r in s
                ]
                summary = summarize(pairs)
                rows.append(
                    {
                        "exp_id": run["exp_id"],
                        "Model": label,
                        "Decoder": decoder,
                        "Test CER (%)": round(summary.cer, 2),
                        "Sub (%)": round(summary.rate(SUB), 2),
                        "Del (%)": round(summary.rate(DEL), 2),
                        "Ins (%)": round(summary.rate(INS), 2),
                        "output/ref": round(
                            sum(len(p) for p, _ in pairs)
                            / sum(len(t) for _, t in pairs),
                            3,
                        ),
                    }
                )
    if not rows:
        print("  no test predictions yet, skipped")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "test_errors.csv", index=False, encoding="utf-8")
    print("  results/tables/test_errors.csv")
    print(df.to_string(index=False))


# --- Fig 1 -----------------------------------------------------------------


def fig1() -> None:
    runs = load_runs()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    drawn = 0
    for base, (label, color) in ARCHITECTURES.items():
        curves = [
            c
            for r in seeds_of(runs, base)
            if (c := read_curve(r["exp_id"])) is not None
        ]
        if not curves:
            continue
        val = pd.concat([c.set_index("epoch")["val_cer"] for c in curves], axis=1)
        mean, std = val.mean(axis=1), val.std(axis=1).fillna(0)
        ax.plot(
            mean.index, mean, color=color, lw=1.2, label=f"{label} (n={len(curves)})"
        )
        if len(curves) > 1:
            ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.2)
        drawn += 1
    if not drawn:
        print("  fig1: no results/curves/*.csv yet (run --export-curves)")
        plt.close(fig)
        return
    ax.set_xlabel("epoch")
    ax.set_ylabel("val CER (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "fig1_val_cer_per_epoch")


# --- Fig 2 -----------------------------------------------------------------

CHANNELS = [16, 8, 4, 2]
SWEEPS = {  # label: (color, exp_id per channel count)
    "TDS": (TDS_COLOR, {16: "A0", 8: "B-tds-ch8", 4: "B-tds-ch4", 2: "B-tds-ch2"}),
    "Conformer": (
        BEST_COLOR,
        {16: "A5-conformer", 8: "B-best-ch8", 4: "B-best-ch4", 2: "B-best-ch2"},
    ),
}
SINGLE_HAND = {  # label: (color, {band: exp_id})
    "TDS": (TDS_COLOR, {"left": "B-tds-left", "right": "B-tds-right"}),
    "Conformer": (BEST_COLOR, {"left": "B-best-left", "right": "B-best-right"}),
}


def fig2() -> None:
    runs = load_runs()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for label, (color, ids) in SWEEPS.items():
        pts = [(c, s) for c, e in ids.items() if (s := cer_stats(runs, e))]
        if not pts:
            continue
        xs = [c for c, _ in pts]
        ys = [s[0] for _, s in pts]
        errs = [s[1] for _, s in pts]
        ax.errorbar(
            xs, ys, yerr=errs, fmt="o-", color=color, ms=4, capsize=3, label=label
        )
        print(f"  {label}: " + ", ".join(f"{c} ch {fmt(s)}" for c, s in pts))
    markers = {"left": "<", "right": ">"}
    for label, (color, bands) in SINGLE_HAND.items():
        for band, exp_id in bands.items():
            if s := cer_stats(runs, exp_id):
                ax.plot(
                    16 * (0.93 if band == "left" else 1.07),
                    s[0],
                    markers[band],
                    color=color,
                    ms=6,
                    mfc="none",
                    label=f"{label}, {band} band only",
                )
    ax.set_xscale("log", base=2)
    ax.set_xticks(CHANNELS, [str(c) for c in CHANNELS])
    ax.minorticks_off()
    ax.set_xlabel("electrodes per hand (evenly spaced)")
    ax.set_ylabel("val CER (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, "fig2_cer_vs_channels")


# --- Fig 3 -----------------------------------------------------------------

IMPORTANCE = {"Conformer": "B-best-ch16", "TDS": "A0"}  # full 2 x 16 models


def fig3(mode: str = "mean") -> None:
    grids = {}
    for label, exp_id in IMPORTANCE.items():
        path = RESULTS / "channel_importance" / f"{exp_id}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            grids[f"{label} (full CER {d['full']['cer']:.1f})"] = np.array(
                [
                    [c["delta_cer"] for c in d[mode]["channels"] if c["hand"] == h]
                    for h in ("left", "right")
                ]
            )
    if not grids:
        print("  fig3: no results/channel_importance/*.json yet")
        return
    lim = max(float(np.abs(g).max()) for g in grids.values())
    fig, axes = plt.subplots(
        len(grids),
        1,
        figsize=(7, 1.5 * len(grids) + 0.4),
        squeeze=False,
        layout="constrained",
    )
    for ax, (label, grid) in zip(axes[:, 0], grids.items()):
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for (r, c), v in np.ndenumerate(grid):
            ax.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(16))
        ax.set_yticks([0, 1], ["left", "right"])
        ax.set_title(label)
    axes[-1, 0].set_xlabel("electrode index")
    fig.colorbar(im, ax=axes[:, 0].tolist(), label="ΔCER (%)", shrink=0.9)
    save(fig, "fig3_electrode_importance")


# --- Fig 4 -----------------------------------------------------------------

# Exp C series: label -> (exp_id prefix, 2000 Hz fallback run, colour)
SAMPLING_RATE_MODELS = {
    "TDS": ("C-", "A0", TDS_COLOR),
    "Conformer": ("C-conf-", "A5-conformer", BEST_COLOR),
}


def sampling_rate_runs(
    runs, prefix: str = "C-", fallback: str = "A0"
) -> tuple[dict[int, str], dict[int, str]]:
    """Exp C runs of one model by sampling rate: ``<prefix><rate>`` /
    ``<prefix>fs<rate>`` (anti-aliased) and ``<prefix><rate>-naive`` (plain
    decimation), e.g. ``C-500`` for TDS and ``C-conf-500`` for the Conformer.
    2000 Hz falls back to the Exp A run (A0 / A5-conformer)."""
    clean: dict[int, str] = {}
    naive: dict[int, str] = {}
    pattern = re.escape(prefix) + r"(?:fs)?(\d+)(-naive)?"
    for exp_id in runs:
        m = re.fullmatch(pattern, exp_id)
        if m:
            (naive if m.group(2) else clean)[int(m.group(1))] = exp_id
    clean.setdefault(2000, fallback)
    return clean, naive


def fig4() -> None:
    runs = load_runs()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    rates: set[int] = set()
    for name, (prefix, fallback, color) in SAMPLING_RATE_MODELS.items():
        clean, naive = sampling_rate_runs(runs, prefix, fallback)
        pts = sorted((f, s) for f, e in clean.items() if (s := cer_stats(runs, e)))
        if len(pts) < 2:
            print(f"  fig4: fewer than 2 sampling rates for {name} in runs.csv")
            continue
        rates.update(f for f, _ in pts)
        ax.errorbar(
            [f for f, _ in pts],
            [s[0] for _, s in pts],
            yerr=[s[1] for _, s in pts],
            fmt="o-",
            color=color,
            ms=4,
            capsize=3,
            label=f"{name}, anti-aliased",
        )
        print(f"  {name}: " + ", ".join(f"{f} Hz {fmt(s)}" for f, s in pts))
        for f, e in naive.items():
            if s := cer_stats(runs, e):
                ax.plot(
                    f,
                    s[0],
                    "o",
                    mfc="none",
                    color=color,
                    ms=7,
                    label=f"{name}, naive ({f} Hz)",
                )
    if not rates:
        plt.close(fig)
        return
    ax.axvline(900, ls="--", color="gray", lw=0.8, label="2 × 450 Hz")
    ax.set_xscale("log", base=2)
    ticks = sorted(rates)
    ax.set_xticks(ticks, [str(f) for f in ticks])
    ax.minorticks_off()
    ax.set_xlabel("sampling rate (Hz)")
    ax.set_ylabel("val CER (%)")
    ax.set_ylim(0, 1.25 * ax.get_ylim()[1])
    ax.grid(alpha=0.3)
    top = ax.secondary_xaxis("top", functions=(lambda x: x / 2, lambda x: x * 2))
    top.set_xticks([f / 2 for f in ticks], [f"{f / 2:g}" for f in ticks])
    top.minorticks_off()
    top.set_xlabel("Nyquist frequency (Hz)", fontsize=8)
    ax.legend(fontsize=6.5, loc="upper right")
    save(fig, "fig4_cer_vs_sampling_rate")


# --- Table 2 ---------------------------------------------------------------


# Short labels for Table 2 (the runs.csv descriptions are too long for a table),
# short enough to keep every row on one line; the caption says what "default" is.
AUGMENTATIONS = {
    "D0": "none",
    "D1": "default (rotation, jitter, SpecAugment)",
    "D2": "D1 without band rotation",
    "D3": "D1 without SpecAugment",
    "D4": "D1 + channel gain 0.8–1.2",
    "D5": "D1 + Gaussian noise, SNR 20–30 dB",
    "D6": "D1 + time stretch 0.9–1.1",
    "D7": "D1 + all helpful ones",
}


def train_cer(exp_id: str) -> tuple[float, bool] | None:
    """A run's train CER and whether it was measured without augmentation.

    #11's train CER is ``scripts/evaluate.py --split train`` (the val
    transforms, so no augmentation), saved as ``"cer"`` in
    ``results/preds/<exp_id>_train.json``. Without that file it falls back to
    the curve's ``train/CER`` at the best val epoch, which was logged on
    augmented batches.
    """
    path = RESULTS / "preds" / f"{exp_id}_train.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["cer"]), True
    curve = read_curve(exp_id)
    if curve is None:
        return None
    return float(curve.loc[curve["val_cer"].idxmin(), "train_cer"]), False


def table2() -> None:
    runs = load_runs()
    bases = sorted(
        {SEED_SUFFIX.sub("", e) for e in runs if re.fullmatch(r"D\d+[a-z]?(-s\d+)?", e)}
    )
    if not bases:
        print("  table2: no D* runs in runs.csv yet (#11)")
        return
    d1 = cer_stats(runs, "D1")
    rows = []
    val_stats: list[tuple[float, float, int] | None] = []
    any_augmented = False
    for base in bases:
        val = cer_stats(runs, base)
        val_stats.append(val)
        found = [t for r in seeds_of(runs, base) if (t := train_cer(r["exp_id"]))]
        train = [cer for cer, _ in found]
        augmented = not all(clean for _, clean in found)
        any_augmented |= bool(found) and augmented
        mark = "*" if found and augmented else ""
        train_mean = statistics.mean(train) if train else None
        description = runs[base]["description"] if base in runs else ""
        rows.append(
            {
                "Run": base,
                "Augmentation": AUGMENTATIONS.get(base, description),
                "Train CER (%)": (
                    f"{train_mean:.2f}{mark}" if train_mean is not None else "–"
                ),
                "Val CER (%)": "",  # filled in below
                "Gap": (
                    f"{val[0] - train_mean:.2f}{mark}"
                    if val and train_mean is not None
                    else "–"
                ),
                "Δ vs D1": f"{val[0] - d1[0]:+.2f}" if val and d1 else "–",
            }
        )
    # One seed per variant so far: say so once in the caption, not in each cell.
    single_seed = all(s is None or s[2] == 1 for s in val_stats)
    for r, stats in zip(rows, val_stats):
        r["Val CER (%)"] = f"{stats[0]:.2f}" if single_seed and stats else fmt(stats)
    caption = (
        "Augmentation ablation (Conformer, 40 epochs"
        + (", one seed per variant" if single_seed else "")
        + "). Default: band rotation, temporal jitter and SpecAugment. Train CER "
        "is measured on the train split without augmentation; gap = val $-$ train."
    )
    if any_augmented:
        caption += (
            " *: no train-split evaluation yet, so train CER is the one logged "
            "during training (on augmented batches) at the best val epoch."
        )
    save_table(pd.DataFrame(rows), "table2_augmentation", caption)


OUTPUTS: dict[str, Callable[[], None]] = {
    "table1": table1,
    "fig1": fig1,
    "fig2": fig2,
    "fig3": fig3,
    "fig4": fig4,
    "table2": table2,
    "test_errors": test_errors,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "only", nargs="*", help=f"any of {', '.join(OUTPUTS)} (default: all)"
    )
    p.add_argument(
        "--export-curves",
        action="store_true",
        help="write results/curves/<exp_id>.csv from this machine's logs first",
    )
    args = p.parse_args()
    unknown = set(args.only) - set(OUTPUTS)
    if unknown:
        p.error(f"unknown output(s): {', '.join(sorted(unknown))}")
    if args.export_curves:
        print("curves")
        export_curves()
    for name in args.only or OUTPUTS:
        print(name)
        OUTPUTS[name]()


if __name__ == "__main__":
    main()
