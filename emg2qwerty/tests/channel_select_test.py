"""Tests for Exp B (#17): ChannelSelect, the hands / channels config and
models built for fewer bands or channels.

Run with ``pytest -s`` to print the tensor shape after every transform."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_class, instantiate

from emg2qwerty.resolvers import num_hands, num_selected_channels
from emg2qwerty.transforms import (
    ChannelDropout,
    ChannelSelect,
    Compose,
    RandomBandRotation,
    ZeroChannels,
)

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")
T = 8000 + 1800 + 200  # training window + padding, in 2 kHz samples
EVEN_8 = "channels=[0,2,4,6,8,10,12,14]"
MODELS = ["tds_conv_ctc", "lstm", "gru", "tds_lstm", "transformer", "conformer"]


def _emg() -> torch.Tensor:
    """(T=1, bands=2, channels=16) with value 100 * band + channel."""
    return (100 * torch.arange(2)[:, None] + torch.arange(16)).float()[None]


def _window() -> np.ndarray:
    dtype = [("time", "f8"), ("emg_left", "f4", (16,)), ("emg_right", "f4", (16,))]
    window = np.zeros(T, dtype=dtype)
    window["emg_left"] = np.random.randn(T, 16)
    window["emg_right"] = np.random.randn(T, 16)
    return window


def _compose(*overrides: str, model: str = "tds_conv_ctc"):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            "base", overrides=["user=single_user", f"model={model}", *overrides]
        )


def _run(cfg, split: str, verbose: bool = False) -> torch.Tensor:
    x: Any = _window()
    for transform_cfg in cfg.transforms[split]:
        transform = instantiate(transform_cfg)
        x = transform(x)
        if verbose:
            print(f"  {type(transform).__name__:24s} -> {tuple(x.shape)}")
    return x


def test_default_keeps_everything():
    x = _emg()
    assert torch.equal(ChannelSelect()(x), x)


def test_same_indices_for_both_hands():
    y = ChannelSelect([0, 8])(_emg())
    assert y.tolist() == [[[0, 8], [100, 108]]]


def test_per_hand_indices():
    y = ChannelSelect([[0, 1], [2, 3]])(_emg())
    assert y.tolist() == [[[0, 1], [102, 103]]]


@pytest.mark.parametrize(
    "hands, expected", [(["left"], [[0, 4]]), (["right"], [[100, 104]])]
)
def test_single_hand(hands, expected):
    y = ChannelSelect([0, 4], hands=hands)(_emg())
    assert y.shape == (1, 1, 2)
    assert y.tolist() == [expected]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hands": []},
        {"hands": ["left", "left"]},
        {"hands": ["middle"]},
        {"indices": []},
        {"indices": [0, 0]},
        {"indices": [16]},
        {"indices": [-1]},
        {"indices": [[0, 1], [2]]},  # per-hand lists must match in length
        {"indices": [[0, 1]]},  # one list for two hands
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        ChannelSelect(**kwargs)


@pytest.mark.parametrize("indices", [None, [0, 8], [[0, 1], [2, 3]]])
def test_survives_omegaconf(indices):
    """train.py passes the built transforms to ``instantiate`` as kwargs,
    which merges them into a config: every field type must be one OmegaConf
    supports (a union of containers is not)."""
    built = instantiate(
        {"_target_": "builtins.dict"},
        transform=Compose([ChannelSelect(indices)]),
        _convert_="object",
    )
    assert isinstance(built["transform"], Compose)


def test_resolvers():
    assert num_selected_channels(None) == 16
    assert num_selected_channels([0, 2, 4, 6, 8, 10, 12, 14]) == 8
    assert num_selected_channels([[0, 4, 8, 12], [2, 6, 10, 14]]) == 4
    assert num_hands(["left", "right"]) == 2
    assert num_hands(["right"]) == 1


@pytest.mark.parametrize(
    "overrides, bands, channels, in_features",
    [
        ([], 2, 16, 528),
        ([EVEN_8], 2, 8, 264),
        (["channels=[0,4,8,12]"], 2, 4, 132),
        (["channels=[0,8]"], 2, 2, 66),
        (["hands=[left]"], 1, 16, 528),
        (["hands=[right]", EVEN_8], 1, 8, 264),
        (["channels=[[0,4,8,12],[2,6,10,14]]"], 2, 4, 132),
        ([EVEN_8, "sampling_rate=500"], 2, 8, 72),  # with Exp C's n_fft
    ],
)
def test_config_follows_selection(overrides, bands, channels, in_features):
    cfg = _compose(*overrides)
    assert cfg.module.num_bands == bands
    assert cfg.module.electrode_channels == channels
    assert cfg.module.in_features == in_features
    freq = cfg.logspec.n_fft // 2 + 1
    for split in ["train", "val"]:
        assert _run(cfg, split).shape[1:] == (bands, channels, freq)


def test_rotation_happens_before_selection():
    """Train pipeline: the band rotates on the full 16-electrode ring, and
    only then are channels picked, so channel 15 can rotate into slot 0."""
    cfg = _compose(
        "channels=[0,8]",
        "band_rotation.transform.offsets=[1]",
        "temporal_jitter.max_offset=0",
    )
    x: Any = _window()
    expected = torch.as_tensor(np.stack([x["emg_left"], x["emg_right"]], axis=1))
    expected = expected.roll(1, dims=-1)[..., [0, 8]]  # electrodes 15 and 7
    for transform_cfg in cfg.transforms.train:
        transform = instantiate(transform_cfg)
        x = transform(x)
        if isinstance(transform, ChannelSelect):
            break
    else:
        pytest.fail("ChannelSelect is not in the train pipeline")
    torch.testing.assert_close(x, expected)
    # Sanity check of the helper: a rotation by 1 moves electrode 15 to 0
    assert RandomBandRotation(offsets=[1])(torch.arange(16))[0] == 15


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("overrides", [["hands=[left]", "channels=[0,4,8,12]"]])
def test_models_build_and_run(model, overrides):
    cfg = _compose(*overrides, model=model)
    kwargs = {k: v for k, v in cfg.module.items() if k != "_target_"}
    module = get_class(cfg.module._target_)(
        **kwargs,
        optimizer=cfg.optimizer,
        lr_scheduler=cfg.lr_scheduler,
        decoder=cfg.decoder,
    ).eval()
    x = _run(cfg, "val")[:, None]  # (T, N=1, bands=1, C=4, freq)
    with torch.no_grad():
        out = module(x, torch.tensor([x.shape[0]]))
    assert out.shape[1] == 1
    assert module.hparams.num_bands == 1
    assert module.hparams.electrode_channels == 4


def test_defaults_match_the_old_modules():
    """Checkpoints saved before #17 have no num_bands / electrode_channels in
    their hyperparameters; the defaults must rebuild the same 2 x 16 model."""
    cfg = _compose()
    kwargs = {
        k: v
        for k, v in cfg.module.items()
        if k not in ("_target_", "num_bands", "electrode_channels")
    }
    module = get_class(cfg.module._target_)(
        **kwargs,
        optimizer=cfg.optimizer,
        lr_scheduler=cfg.lr_scheduler,
        decoder=cfg.decoder,
    )
    assert (module.num_bands, module.electrode_channels) == (2, 16)
    assert module.model[0].channels == 32  # SpectrogramNorm over 2 x 16


@pytest.mark.parametrize("overrides", [[EVEN_8], ["hands=[left]"]])
def test_print_shapes_through_pipeline(overrides):
    cfg = _compose(*overrides)
    for split in ["train", "val"]:
        print(f"\n{' '.join(overrides)}, {split} pipeline")
        _run(cfg, split, verbose=True)


def test_zero_channels():
    x = _emg() + 1  # no zeros to begin with
    y = ZeroChannels(left=[0, 15], right=[3])(x)
    assert y.shape == x.shape
    assert (y == 0).sum() == 3
    assert y[0, 0, 0] == 0 and y[0, 0, 15] == 0 and y[0, 1, 3] == 0
    assert torch.equal(ZeroChannels()(x), x)
    assert (x != 0).all()  # the input is not modified in place


def test_channel_dropout():
    x = torch.ones(100, 2, 16)
    assert torch.equal(ChannelDropout(p=0.0, rate=0.5)(x), x)  # off by default
    np.random.seed(0)
    y = ChannelDropout(p=1.0, rate=0.5)(x)
    dead = (y == 0).all(dim=0)  # whole channels, over all time steps
    assert ((y == 0) == dead).all()
    assert 0 < dead.sum() < 32


def test_channel_dropout_is_train_only():
    cfg = _compose("channel_dropout.p=1.0")
    train = [t._target_.rsplit(".", 1)[-1] for t in cfg.transforms.train]
    val = [t._target_.rsplit(".", 1)[-1] for t in cfg.transforms.val]
    assert train.index("ChannelDropout") == train.index("LogSpectrogram") - 1
    assert "ChannelDropout" not in val
