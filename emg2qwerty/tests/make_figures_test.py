"""Tests for scripts/make_figures.py (#12): grouping seeds and Exp C runs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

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


def test_sampling_rate_runs():
    clean, naive = sampling_rate_runs(
        _runs(**{"C-500": "", "C-fs1000": "", "C-500-naive": ""})
    )
    assert clean == {500: "C-500", 1000: "C-fs1000", 2000: "A0"}
    assert naive == {500: "C-500-naive"}
    clean, _ = sampling_rate_runs(_runs(**{"C-2000": ""}))
    assert clean == {2000: "C-2000"}
