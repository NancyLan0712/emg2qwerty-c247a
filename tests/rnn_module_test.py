import torch

from emg2qwerty.lightning import RNNCTCModule
from omegaconf import OmegaConf

DECODER = OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})
EMPTY = OmegaConf.create({})


def make(rnn_type="lstm", bidirectional=True):
    return RNNCTCModule(
        in_features=528,
        mlp_features=[384],
        rnn_type=rnn_type,
        hidden_size=32,
        num_layers=2,
        dropout=0.0,
        bidirectional=bidirectional,
        optimizer=EMPTY,
        lr_scheduler=EMPTY,
        decoder=DECODER,
    ).eval()


def test_output_keeps_sequence_length():
    x = torch.randn(40, 3, 2, 16, 33)  # (T, N, bands, channels, freq)
    for rnn_type in ("lstm", "gru"):
        out = make(rnn_type)(x, torch.tensor([40, 40, 40]))
        assert out.shape[:2] == (40, 3)


def test_padding_does_not_change_a_shorter_sequence():
    torch.manual_seed(0)
    module = make()
    x = torch.randn(50, 2, 2, 16, 33)
    batched = module(x, torch.tensor([50, 30]))[:30, 1]
    alone = module(x[:30, 1:2], torch.tensor([30]))[:, 0]
    assert torch.allclose(batched, alone, atol=1e-5)


def test_hyperparameters_are_saved():
    # load_from_checkpoint rebuilds the module from these
    assert {"rnn_type", "hidden_size", "optimizer", "decoder"} <= set(make().hparams)
