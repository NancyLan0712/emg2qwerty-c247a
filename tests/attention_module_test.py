from pathlib import Path

import pytest
import torch

from emg2qwerty.lightning import AttentionCTCModule
from emg2qwerty.modules import TransformerEncoder
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = str(Path(__file__).parents[1].joinpath("config").resolve())
DECODER = OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})
EMPTY = OmegaConf.create({})
ENCODERS = {
    "transformer-sinusoidal": {
        "_target_": "emg2qwerty.modules.TransformerEncoder",
        "pos_encoding": "sinusoidal",
    },
    "transformer-alibi": {
        "_target_": "emg2qwerty.modules.TransformerEncoder",
        "pos_encoding": "alibi",
    },
    "conformer": {"_target_": "emg2qwerty.modules.ConformerEncoder"},
}


def make(encoder: dict, subsample: int = 1) -> AttentionCTCModule:
    small = {"d_model": 32, "num_heads": 4, "num_layers": 2, "dropout": 0.0}
    module = AttentionCTCModule(
        in_features=528,
        mlp_features=[384],
        encoder=OmegaConf.create({**encoder, **small, "subsample": subsample}),
        optimizer=EMPTY,
        lr_scheduler=EMPTY,
        decoder=DECODER,
    )
    module.eval()
    return module


@pytest.mark.parametrize("name", ENCODERS)
@pytest.mark.parametrize("subsample", [1, 2])
def test_output_shape_and_lengths(name: str, subsample: int):
    module = make(ENCODERS[name], subsample)
    x = torch.randn(41, 3, 2, 16, 33)  # (T, N, bands, channels, freq)
    lengths = torch.tensor([41, 30, 7])
    out = module(x, lengths)

    T_out = 41 if subsample == 1 else 21
    assert out.shape[:2] == (T_out, 3)
    emission_lengths = module.emission_lengths(lengths, 41, out.shape[0])
    expected = [41, 30, 7] if subsample == 1 else [21, 15, 4]
    assert emission_lengths.tolist() == expected


@pytest.mark.parametrize("name", ["transformer-sinusoidal", "transformer-alibi"])
def test_padding_does_not_change_a_shorter_sequence(name: str):
    torch.manual_seed(0)
    module = make(ENCODERS[name])
    x = torch.randn(50, 2, 2, 16, 33)
    batched = module(x, torch.tensor([50, 30]))[:30, 1]
    alone = module(x[:30, 1:2], torch.tensor([30]))[:, 0]
    assert torch.allclose(batched, alone, atol=1e-5)


@pytest.mark.parametrize("pos_encoding", TransformerEncoder.POS_ENCODINGS)
def test_positional_encoding_breaks_permutation_equivariance(pos_encoding: str):
    # Plain self-attention is permutation-equivariant; with positional
    # information, shuffling the time steps must change the outputs.
    torch.manual_seed(0)
    encoder = TransformerEncoder(
        num_features=8, d_model=16, num_layers=1, dropout=0.0, pos_encoding=pos_encoding
    ).eval()
    x = torch.randn(20, 1, 8)
    perm = torch.randperm(20)
    assert not torch.allclose(encoder(x[perm]), encoder(x)[perm], atol=1e-4)


def test_alibi_bias():
    encoder = TransformerEncoder(num_features=8, d_model=16, pos_encoding="alibi")
    # Bias is 0 on the diagonal and decreases with distance, per head
    bias = encoder._alibi_bias(4, 2, torch.device("cpu"))
    assert bias.shape == (2 * 4, 4, 4)
    assert (bias.diagonal(dim1=1, dim2=2) == 0).all()
    assert (bias[:, 0, 1] > bias[:, 0, 3]).all()


@pytest.mark.parametrize("model", ["transformer", "conformer"])
def test_model_configs_build(model: str):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        config = compose(config_name="base", overrides=[f"model={model}"])
    module = AttentionCTCModule(
        **{k: v for k, v in config.module.items() if k != "_target_"},
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=DECODER,
    )
    n_params = sum(p.numel() for p in module.parameters())
    assert 3e6 < n_params < 8e6  # same ballpark as TDS (5.29M)
    assert config.trainer.gradient_clip_val == 1.0
    assert {"encoder", "optimizer", "decoder"} <= set(module.hparams)
