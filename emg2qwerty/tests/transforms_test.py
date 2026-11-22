# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.transforms import GaussianNoise, RandomChannelGain, TimeStretch


CONFIG_DIR = str(Path(__file__).parents[2].joinpath("config").resolve())
AUG_ON = ["time_stretch.p=1.0", "channel_gain.p=1.0", "gaussian_noise.p=1.0"]
AUG_TYPES = (TimeStretch, RandomChannelGain, GaussianNoise)


def _emg(T: int = 10000, seed: int = 0) -> torch.Tensor:
    """Random EMG-like tensor of shape (T, bands, channels)."""
    return torch.randn(T, 2, 16, generator=torch.Generator().manual_seed(seed))


def _window(T: int = 10000) -> np.ndarray:
    """Synthetic session window, the input format of the transform pipeline.
    8000 samples + (1800, 200) padding as in config/model/tds_conv_ctc.yaml."""
    dtype = [("time", "f8"), ("emg_left", "f4", (16,)), ("emg_right", "f4", (16,))]
    window = np.zeros(T, dtype=dtype)
    window["time"] = np.arange(T) / 2000
    window["emg_left"] = np.random.randn(T, 16)
    window["emg_right"] = np.random.randn(T, 16)
    return window


def _transforms(overrides: list[str]):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        config = compose(config_name="base", overrides=overrides)
    return {
        split: [instantiate(cfg) for cfg in config.transforms[split]]
        for split in ("train", "val", "test")
    }


@pytest.mark.parametrize("overrides", [[], AUG_ON])
def test_pipeline_shapes(overrides: list[str]):
    """Prints the tensor shape after each transform (run with ``pytest -s``)."""
    np.random.seed(0)
    for split, transforms in _transforms(overrides).items():
        data = _window()
        print(f"\n[{split}] overrides={overrides}")
        for transform in transforms:
            data = transform(data)
            print(f"  {type(transform).__name__:28s} -> {tuple(data.shape)}")

        T, N, C, F = data.shape
        assert (N, C, F) == (2, 16, 33)
        if split == "train" and overrides:
            # (10000 * [0.9, 1.1] - jitter - 64) // 16 + 1 spectrogram frames
            assert 548 <= T <= 684
        else:
            assert T <= 622


def test_augmentations_are_train_only():
    transforms = _transforms(AUG_ON)
    assert sum(isinstance(t, AUG_TYPES) for t in transforms["train"]) == 3
    for split in ("val", "test"):
        assert not any(isinstance(t, AUG_TYPES) for t in transforms[split])


def test_augmentations_off_by_default():
    for transform in _transforms([])["train"]:
        if isinstance(transform, AUG_TYPES):
            assert transform.p == 0.0


@pytest.mark.parametrize(
    "transform", [RandomChannelGain(p=0), GaussianNoise(p=0), TimeStretch(p=0)]
)
def test_disabled_is_identity_and_consumes_no_rng(transform):
    x = _emg()
    np.random.seed(0)
    assert transform(x) is x
    # Disabled transforms must not perturb the RNG stream of the baseline
    assert np.random.rand() == np.random.RandomState(0).rand()


def test_random_channel_gain():
    x = _emg()
    y = RandomChannelGain(low=0.8, high=1.2)(x)
    gains = (y / x)[0]  # (bands, channels)

    assert y.shape == x.shape
    assert torch.allclose(y / x, gains.expand_as(x), atol=1e-4)
    assert ((gains >= 0.8) & (gains <= 1.2)).all()
    assert gains.unique().numel() > 1  # independent per channel


@pytest.mark.parametrize("snr_db", [20.0, 30.0])
def test_gaussian_noise_snr(snr_db: float):
    x = _emg(T=100000) * torch.linspace(0.1, 10, 16)  # varied channel power
    y = GaussianNoise(snr_db=(snr_db, snr_db))(x)
    noise = y - x
    measured = 10 * torch.log10(x.pow(2).mean(0) / noise.pow(2).mean(0))

    assert y.shape == x.shape
    assert torch.allclose(measured, torch.full_like(measured, snr_db), atol=0.2)


@pytest.mark.parametrize("factor", [0.9, 0.95, 1.05, 1.1])
def test_time_stretch_preserves_event_alignment(factor: float):
    """Keystroke-like bursts at known times must move to ``factor`` x their
    original time, i.e. the window content stays aligned with its labels."""
    T = 10000
    t = torch.arange(T, dtype=torch.float32)
    peaks = [1000, 3000, 5000, 7000, 9000]
    burst = sum(torch.exp(-0.5 * ((t - p) / 20) ** 2) for p in peaks)
    x = burst[:, None, None].expand(T, 2, 16).contiguous()

    y = TimeStretch(low=factor, high=factor)(x)
    assert y.shape[1:] == x.shape[1:]
    assert abs(y.shape[0] - T * factor) <= 1

    signal = y[:, 0, 0]
    for p in peaks:
        expected = p * factor
        lo, hi = int(expected) - 100, int(expected) + 100
        found = lo + signal[lo:hi].argmax().item()
        assert abs(found - expected) <= 2
