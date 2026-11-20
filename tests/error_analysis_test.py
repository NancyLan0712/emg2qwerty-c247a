import csv

import pytest

from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData
from emg2qwerty.error_analysis import DEL, edit_ops, INS, SUB, summarize
from emg2qwerty.hand_map import GROUPS, hand_of
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.runs_log import COLUMNS, log_run, read_runs


def test_every_charset_character_has_a_hand():
    for c in charset().allowed_chars:
        assert hand_of(c) in GROUPS


def test_hand_examples():
    assert hand_of("q") == hand_of("B") == hand_of("!") == "left"
    assert hand_of("p") == hand_of("M") == hand_of("?") == "right"
    assert hand_of(" ") == hand_of("⌫") == "other"


def test_error_types_use_the_models_point_of_view():
    # prediction misses the "c" of the target: a deletion
    assert edit_ops("ab", "abc") == [(DEL, "c", None)]
    # prediction has an extra "x": an insertion
    assert edit_ops("axb", "ab") == [(INS, None, "x")]
    # "c" predicted as "x": a substitution
    assert edit_ops("axd", "acd") == [(SUB, "c", "x")]


def test_cer_matches_the_training_metric():
    pairs = [("hello wrld", "hello world"), ("tpying", "typing"), ("", "abc")]
    metric = CharacterErrorRates()
    for prediction, target in pairs:
        metric.update(LabelData(prediction), LabelData(target))
    expected = metric.compute()

    summary = summarize(pairs)
    assert summary.cer == pytest.approx(expected["CER"])
    assert summary.rate(SUB) == pytest.approx(expected["SER"])
    # The training metric's IER/DER are named from the prediction's side.
    assert summary.rate(DEL) == pytest.approx(expected["IER"])
    assert summary.rate(INS) == pytest.approx(expected["DER"])


def test_hand_cer_and_confusions():
    summary = summarize([("qp", "qo"), ("a", "ab")])
    # o -> p substitution (right), missing b (left)
    assert summary.top_confusions() == [(("o", "p"), 1)]
    assert summary.target_chars_by_hand["right"] == 1
    assert summary.hand_cer("right") == 100.0
    assert summary.hand_cer("left") == pytest.approx(100 / 3)
    assert summary.matches == {"q": 1, "a": 1}


def test_log_run_adds_then_updates(tmp_path):
    path = tmp_path / "runs.csv"
    log_run("A0", path=path, seed=1501, best_val_cer=30.1)
    log_run("A1", path=path, seed=1)
    log_run("A0", path=path, sec_per_epoch=90.0, best_val_cer=None)

    rows = read_runs(path)
    assert [r["exp_id"] for r in rows] == ["A0", "A1"]
    assert rows[0]["best_val_cer"] == "30.1"
    assert rows[0]["sec_per_epoch"] == "90.0"
    with path.open() as f:
        assert next(csv.reader(f)) == list(COLUMNS)


def test_log_run_rejects_unknown_columns(tmp_path):
    with pytest.raises(ValueError):
        log_run("A0", path=tmp_path / "runs.csv", val_cer=1.0)
