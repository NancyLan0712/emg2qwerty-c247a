"""Tests for Exp C (#18): anti-aliased resampling and the config resolvers
that keep the spectrogram at 125 frames/s for any sampling rate.

Run with ``pytest -s`` to print the tensor shape after every transform."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.resolvers import (
    hop_length_for,
    n_fft_for,
    scaled_freq_mask_param,
    spectrogram_in_features,
)
from emg2qwerty.transforms import LogSpectrogram, Resample

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")
RATES = [2000, 1000, 500, 250, 125]
T = 8000 + 1800 + 200  # training window + padding, in 2 kHz samples


def _amplitude(x: torch.Tensor, fs: int, freq: float) -> float:
    """Amplitude of the sinusoid at ``freq`` Hz in a 1-D signal."""
    spectrum = torch.fft.rfft(x)
    freqs = torch.fft.rfftfreq(x.shape[0], d=1 / fs)
    k = int(torch.argmin((freqs - freq).abs()))
    return float(2 * spectrum[k].abs() / x.shape[0])


def _compose(sampling_rate: int):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            "base",
            overrides=["user=single_user", f"sampling_rate={sampling_rate}"],
        )


@pytest.mark.parametrize("naive", [False, True])
@pytest.mark.parametrize("fs", RATES)
def test_frame_count_is_independent_of_rate(fs, naive):
    x = torch.randn(T, 2, 16)
    y = Resample(orig_freq=2000, new_freq=fs, naive=naive)(x)
    spec = LogSpectrogram(n_fft=n_fft_for(fs), hop_length=hop_length_for(fs))(y)
    ref = LogSpectrogram(n_fft=64, hop_length=16)(x)
    print(f"fs={fs} naive={naive}: {tuple(y.shape)} -> {tuple(spec.shape)}")
    assert y.shape == (T * fs // 2000, 2, 16)
    assert spec.shape[0] == ref.shape[0]  # same frames -> same CTC alignment
    assert spec.shape[-1] == n_fft_for(fs) // 2 + 1


def test_antialiasing_removes_content_above_new_nyquist():
    # A 900 Hz tone is above the 250 Hz Nyquist of 500 Hz. Naive decimation
    # folds it to |900 - 2 * 500| = 100 Hz; the low-pass filter removes it.
    t = torch.arange(20000) / 2000
    x = torch.sin(2 * math.pi * 900 * t)[:, None]
    filtered = Resample(2000, 500)(x)[:, 0]
    naive = Resample(2000, 500, naive=True)(x)[:, 0]
    assert _amplitude(naive, 500, 100) > 0.9
    assert _amplitude(filtered, 500, 100) < 0.1 * _amplitude(naive, 500, 100)


def test_antialiasing_keeps_content_below_new_nyquist():
    t = torch.arange(20000) / 2000
    x = torch.sin(2 * math.pi * 50 * t)[:, None]
    filtered = Resample(2000, 500)(x)[:, 0]
    assert abs(_amplitude(filtered, 500, 50) - 1.0) < 0.05


def test_resolvers():
    assert [hop_length_for(fs) for fs in RATES] == [16, 8, 4, 2, 1]
    assert [n_fft_for(fs) for fs in RATES] == [64, 32, 16, 8, 4]
    assert spectrogram_in_features(64, 16) == 528
    assert spectrogram_in_features(16, 8) == 72
    assert [scaled_freq_mask_param(4, n_fft_for(fs)) for fs in RATES] == [
        4,
        2,
        1,
        1,
        1,
    ]
    with pytest.raises(ValueError):
        hop_length_for(300)
    with pytest.raises(ValueError):
        Resample(2000, 750)


@pytest.mark.parametrize(
    "fs, n_fft, hop, in_features",
    [(2000, 64, 16, 528), (1000, 32, 8, 272), (500, 16, 4, 144), (125, 4, 1, 48)],
)
def test_config_follows_sampling_rate(fs, n_fft, hop, in_features):
    cfg = _compose(fs)
    assert cfg.resample.new_freq == fs
    assert cfg.logspec.n_fft == n_fft
    assert cfg.logspec.hop_length == hop
    assert cfg.module.in_features == in_features


@pytest.mark.parametrize("fs", [2000, 500])
def test_print_shapes_through_pipeline(fs):
    cfg = _compose(fs)
    window = {
        "emg_left": np.random.randn(T, 16).astype(np.float32),
        "emg_right": np.random.randn(T, 16).astype(np.float32),
    }
    for split in ["val", "train"]:
        x: Any = window  # dict -> tensor
        print(f"\nsampling_rate={fs}, {split} pipeline")
        for transform_cfg in cfg.transforms[split]:
            transform = instantiate(transform_cfg)
            x = transform(x)
            print(f"  {type(transform).__name__:24s} -> {tuple(x.shape)}")
        if split == "val":
            assert x.shape == (622, 2, 16, cfg.logspec.n_fft // 2 + 1)
