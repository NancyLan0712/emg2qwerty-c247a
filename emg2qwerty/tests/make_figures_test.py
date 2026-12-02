"""Tests for scripts/make_figures.py (#12): grouping seeds, Exp C runs, the
LaTeX tables and Table 2's train CER."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import make_figures  # noqa: E402
from make_figures import cer_stats, fmt, sampling_rate_runs, seeds_of  # noqa: E402


def _runs(**cers):
    return {e: {"exp_id": e, "best_val_cer": c} for e, c in cers.items()}


def test_seeds_are_grouped_by_suffix():
    runs = _runs(
        **{
            "A5-conformer": "15.2",
            "A5-conformer-s1502": "16.0",
            "A5-conformer-s1503": "15.4",
            "A5-conformer-big": "14.0",  # another config, not a seed
            "A0-t4": "22.2",  # a rerun on another GPU, not a seed of A0
            "A0": "22.62",
        }
    )
    assert {r["exp_id"] for r in seeds_of(runs, "A5-conformer")} == {
        "A5-conformer",
        "A5-conformer-s1502",
        "A5-conformer-s1503",
    }
    assert [r["exp_id"] for r in seeds_of(runs, "A0")] == ["A0"]
    stats = cer_stats(runs, "A5-conformer")
    assert stats is not None
    mean, std, n = stats
    assert (round(mean, 2), round(std, 2), n) == (15.53, 0.42, 3)
    assert fmt(cer_stats(runs, "A0")) == "22.62 (n=1)"
    assert cer_stats(runs, "missing") is None


def test_runs_without_a_cer_are_skipped():
    runs = _runs(A0="22.62", **{"A0-s1502": ""})
    assert cer_stats(runs, "A0") == pytest.approx((22.62, 0.0, 1))


def test_test_cer_stats_read_both_schemas():
    runs = {
        # runs.csv before #53: one test_cer column, which is greedy
        "A0": {"exp_id": "A0", "best_val_cer": "22.0", "test_cer": "23.0"},
        "A0-s1502": {
            "exp_id": "A0-s1502",
            "best_val_cer": "23.0",
            "test_cer_greedy": "24.0",
            "test_cer_beam": "14.0",
        },
        "A0-s1503": {"exp_id": "A0-s1503", "best_val_cer": "22.0"},
    }
    greedy = cer_stats(runs, "A0", make_figures.TEST_GREEDY)
    assert greedy == pytest.approx((23.5, 0.7071, 2), abs=1e-4)
    assert cer_stats(runs, "A0", make_figures.TEST_BEAM) == pytest.approx(
        (14.0, 0.0, 1)
    )
    val = cer_stats(runs, "A0")
    assert val is not None and val[2] == 3
    # the seed count shows only where it differs from val's
    assert make_figures.fmt_short(val, 3, "TBD") == "22.33 ± 0.58"
    assert make_figures.fmt_short(greedy, 3, "TBD") == "23.50 ± 0.71 (n=2)"
    assert make_figures.fmt_short(None, 3, "TBD") == "TBD"
    assert make_figures.fmt_short((37.44, 0.0, 1), 1, "–") == "37.44"


def test_dagger_is_latex_in_the_table_and_plain_in_the_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(make_figures, "TABLES", tmp_path)
    make_figures.save_table(pd.DataFrame([{"s/epoch": "50†"}]), "t", "Caption.")
    assert r"50$^\dagger$ \\" in (tmp_path / "t.tex").read_text(encoding="utf-8")
    assert "50†" in (tmp_path / "t.csv").read_text(encoding="utf-8")


def test_sampling_rate_runs():
    clean, naive = sampling_rate_runs(
        _runs(**{"C-500": "", "C-fs1000": "", "C-500-naive": ""})
    )
    assert clean == {500: "C-500", 1000: "C-fs1000", 2000: "A0"}
    assert naive == {500: "C-500-naive"}
    clean, _ = sampling_rate_runs(_runs(**{"C-2000": ""}))
    assert clean == {2000: "C-2000"}


def test_latex_table_escapes_special_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(make_figures, "TABLES", tmp_path)
    df = pd.DataFrame([{"Val CER (%)": "15.39 ± 0.33 (n=3)", "Δ vs D1": "+0.62"}])
    make_figures.save_table(df, "t", "Caption with $\\pm$.")
    tex = (tmp_path / "t.tex").read_text(encoding="utf-8")
    assert r"Val CER (\%) & $\Delta$ vs D1 \\" in tex
    assert r"15.39 $\pm$ 0.33 (n=3) & +0.62 \\" in tex
    assert "Caption with $\\pm$." in tex
    assert "Δ" not in tex and "±" not in tex
    # every % is escaped, so none starts a LaTeX comment
    assert all(
        line[i - 1] == "\\"
        for line in tex.splitlines()
        for i, ch in enumerate(line)
        if ch == "%"
    )
    # the CSV keeps the plain text
    assert (
        (tmp_path / "t.csv")
        .read_text(encoding="utf-8")
        .startswith("Val CER (%),Δ vs D1")
    )


def _results(tmp_path, monkeypatch, runs):
    monkeypatch.setattr(make_figures, "RESULTS", tmp_path)
    monkeypatch.setattr(make_figures, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(make_figures, "CURVES", tmp_path / "curves")
    monkeypatch.setattr(
        make_figures,
        "load_runs",
        lambda: {
            e: {"exp_id": e, "best_val_cer": c, "description": f"Exp D: {e}"}
            for e, c in runs.items()
        },
    )
    (tmp_path / "preds").mkdir()
    (tmp_path / "curves").mkdir()


def _curve(tmp_path, exp_id, train_at_best):
    pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_cer": [90.0, train_at_best, 5.0],
            "val_cer": [95.0, 15.0, 16.0],
        }
    ).to_csv(tmp_path / "curves" / f"{exp_id}.csv", index=False)


def test_latex_table_fits_the_text_width(tmp_path, monkeypatch):
    monkeypatch.setattr(make_figures, "TABLES", tmp_path)
    df = pd.DataFrame([{"Run": "D1", "Augmentation": "a long description"}])
    make_figures.save_table(df, "t", "Caption.", column_format="lp{4cm}")
    tex = (tmp_path / "t.tex").read_text(encoding="utf-8")
    assert tex.startswith("\\begin{table}[t]\n" + make_figures.TABLE_LAYOUT)
    assert "\\begin{tabular}{lp{4cm}}" in tex


def test_train_cer_prefers_the_unaugmented_train_split(tmp_path, monkeypatch):
    _results(tmp_path, monkeypatch, {})
    _curve(tmp_path, "D1", 11.0)
    assert make_figures.train_cer("D1") == (11.0, False)  # best val epoch
    (tmp_path / "preds" / "D1_train.json").write_text(
        json.dumps({"cer": 7.83, "sessions": {}}), encoding="utf-8"
    )
    assert make_figures.train_cer("D1") == (7.83, True)
    assert make_figures.train_cer("D9") is None


def test_table2_marks_train_cer_from_augmented_batches(tmp_path, monkeypatch):
    _results(tmp_path, monkeypatch, {"D1": "15.20", "D4": "16.42"})
    (tmp_path / "preds" / "D1_train.json").write_text(
        json.dumps({"cer": 7.83, "sessions": {}}), encoding="utf-8"
    )
    _curve(tmp_path, "D4", 12.0)  # no D4_train.json: falls back, marked *
    make_figures.table2()
    table = pd.read_csv(tmp_path / "tables" / "table2_augmentation.csv", dtype=str)
    d1, d4 = table.to_dict("records")
    assert d1["Augmentation"] == make_figures.AUGMENTATIONS["D1"]
    assert (d1["Train CER (%)"], d1["Gap"]) == ("7.83", "7.37")
    assert (d4["Train CER (%)"], d4["Gap"], d4["Δ vs D1"]) == (
        "12.00*",
        "4.42*",
        "+1.22",
    )
    tex = (tmp_path / "tables" / "table2_augmentation.tex").read_text(encoding="utf-8")
    assert "Conformer" in tex and "TDS" not in tex and "augmented batches" in tex
    # Single-seed variants: n is said once in the caption, not in every cell
    assert d1["Val CER (%)"] == "15.20" and "one seed per variant" in tex
    assert "(n=1)" not in tex
