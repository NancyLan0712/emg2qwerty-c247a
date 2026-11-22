"""Tests for the TDS + RNN hybrid encoder (Exp A3)."""

import pytest
import torch
from omegaconf import OmegaConf

from emg2qwerty.lightning import TDSRNNCTCModule

FREQ = 33  # n_fft=64 -> 64 // 2 + 1
KERNEL_WIDTH = 32


def _module(block_channels=(24,)):
    torch.manual_seed(0)
    return TDSRNNCTCModule(
        in_features=FREQ * 16,
        mlp_features=[384],
        block_channels=list(block_channels),
        kernel_width=KERNEL_WIDTH,
        rnn_type="lstm",
        hidden_size=32,
        num_layers=2,
        dropout=0.0,
        bidirectional=True,
        optimizer=OmegaConf.create({}),
        lr_scheduler=OmegaConf.create({}),
        decoder=OmegaConf.create(
            {"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"}
        ),
    ).eval()


@pytest.mark.parametrize("block_channels", [(24,), (24, 24)])
def test_output_shape(block_channels):
    module = _module(block_channels)
    T, N = 200, 3
    inputs = torch.randn(T, N, 2, 16, FREQ)
    lengths = torch.tensor([200, 150, 120])
    with torch.no_grad():
        out = module(inputs, lengths)
    T_diff = len(block_channels) * (KERNEL_WIDTH - 1)
    print(f"block_channels={block_channels}: in {tuple(inputs.shape)} -> out {tuple(out.shape)}")
    assert out.shape == (T - T_diff, N, module.head[0].out_features)


def test_padding_does_not_change_valid_outputs():
    """A short sequence must give the same valid outputs alone and when
    padded inside a batch with a longer one."""
    module = _module()
    T_short, T_long = 150, 200
    T_diff = KERNEL_WIDTH - 1
    short = torch.randn(T_short, 1, 2, 16, FREQ)
    long = torch.randn(T_long, 1, 2, 16, FREQ)
    batch = torch.zeros(T_long, 2, 2, 16, FREQ)
    batch[:, 0] = long[:, 0]
    batch[:T_short, 1] = short[:, 0]
    with torch.no_grad():
        alone = module(short, torch.tensor([T_short]))
        batched = module(batch, torch.tensor([T_long, T_short]))
    valid = T_short - T_diff
    torch.testing.assert_close(batched[:valid, 1], alone[:valid, 0])
