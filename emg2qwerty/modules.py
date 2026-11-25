# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Sequence

import torch
import torchaudio
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


class RNNEncoder(nn.Module):
    """A recurrent (LSTM or GRU) encoder over time for inputs of shape
    (T, N, num_features). Returns (T, N, out_features) with
    ``out_features = hidden_size * (2 if bidirectional else 1)``.

    When ``lengths`` is given, the batch is packed so that padding at the end
    of shorter sequences never reaches the recurrence (it would otherwise be
    the first thing the backward direction reads). Outputs at padded steps are
    zero.

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        rnn_type (str): ``"lstm"`` or ``"gru"``.
        hidden_size (int): Hidden units per direction.
        num_layers (int): Number of stacked recurrent layers.
        dropout (float): Dropout between recurrent layers.
        bidirectional (bool): Whether to also run a backward direction.
    """

    RNN_TYPES = {"lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(
        self,
        num_features: int,
        rnn_type: str = "lstm",
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        assert rnn_type in self.RNN_TYPES, f"Unsupported rnn_type: {rnn_type}"
        self.rnn = self.RNN_TYPES[rnn_type](
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )  # batch_first=False: (T, N, C), the pipeline's layout
        self.out_features = hidden_size * (2 if bidirectional else 1)

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        if lengths is None:
            outputs, _ = self.rnn(inputs)
            return outputs  # (T, N, out_features)

        packed = nn.utils.rnn.pack_padded_sequence(
            inputs, lengths.cpu(), enforce_sorted=False
        )
        outputs, _ = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs, total_length=inputs.shape[0]
        )
        return outputs  # (T, N, out_features)


class _AttentionEncoderBase(nn.Module):
    """Shared front of the attention encoders: a linear projection of
    (T, N, num_features) to ``d_model``, then an optional strided conv that
    shortens the sequence by ``subsample`` (attention cost is O(T^2)).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        d_model (int): Model width.
        subsample (int): 1 (none) or 2 (kernel-3 conv with stride 2).
    """

    def __init__(self, num_features: int, d_model: int, subsample: int) -> None:
        super().__init__()
        assert subsample in (1, 2), f"Unsupported subsample: {subsample}"
        self.out_features = d_model
        self.input_proj = nn.Linear(num_features, d_model)
        self.conv = (
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
            if subsample == 2
            else None
        )

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Sequence lengths after subsampling."""
        if self.conv is None:
            return lengths
        return torch.div(lengths - 1, 2, rounding_mode="floor") + 1

    def _prepare(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects and subsamples the inputs. Returns ``x`` (T', N, d_model),
        its ``lengths`` (N,) and a ``padding_mask`` (N, T') that is True at
        padded steps."""
        T, N = inputs.shape[:2]
        if lengths is None:
            lengths = torch.full((N,), T, dtype=torch.long)
        lengths = self.output_lengths(lengths.to(inputs.device))

        x = self.input_proj(inputs)  # (T, N, d_model)
        if self.conv is not None:
            # (T, N, d_model) -> (N, d_model, T) -> (T', N, d_model)
            x = self.conv(x.permute(1, 2, 0)).permute(2, 0, 1)

        steps = torch.arange(x.shape[0], device=x.device)
        padding_mask = steps[None, :] >= lengths[:, None]  # (N, T')
        return x, lengths, padding_mask


class TransformerEncoder(_AttentionEncoderBase):
    """A pre-LayerNorm Transformer encoder over time for inputs of shape
    (T, N, num_features). Returns (T', N, d_model), with T' = T unless
    ``subsample`` is 2. Padded steps are masked out of attention.

    Positional encodings:

    - ``"sinusoidal"``: absolute sin/cos encodings added to the input.
    - ``"alibi"``: relative; a per-head attention bias of -slope * |i - j|
      (bidirectional ALiBi, Press et al. 2022). Suits training windows that
      are cropped at random offsets, and extends to longer sequences.

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        d_model (int): Model width. (default: 256)
        num_heads (int): Attention heads. (default: 4)
        num_layers (int): Encoder layers. (default: 4)
        dim_feedforward (int): FFN hidden size. (default: 1024)
        dropout (float): Dropout in attention and FFN. (default: 0.1)
        pos_encoding (str): ``"sinusoidal"`` or ``"alibi"``.
            (default: ``"sinusoidal"``)
        subsample (int): 1 or 2, see ``_AttentionEncoderBase``. (default: 1)
    """

    POS_ENCODINGS = ("sinusoidal", "alibi")

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        pos_encoding: str = "sinusoidal",
        subsample: int = 1,
    ) -> None:
        super().__init__(num_features, d_model, subsample)
        assert pos_encoding in self.POS_ENCODINGS, f"Unsupported: {pos_encoding}"
        self.pos_encoding = pos_encoding
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            norm_first=True,  # pre-LN trains more stably than post-LN
        )  # batch_first=False: (T, N, C), the pipeline's layout
        self.layers = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        # ALiBi slopes: the geometric sequence 2^(-8/H), 2^(-16/H), ..., 2^-8
        slopes = 2.0 ** (-8.0 * torch.arange(1, num_heads + 1) / num_heads)
        self.register_buffer("alibi_slopes", slopes, persistent=False)

    def _sinusoids(self, T: int, device: torch.device) -> torch.Tensor:
        d_model = self.out_features
        position = torch.arange(T, device=device, dtype=torch.float32)[:, None]
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(T, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        return pe[:, None, :]  # (T, 1, d_model)

    def _alibi_bias(self, T: int, N: int, device: torch.device) -> torch.Tensor:
        steps = torch.arange(T, device=device)
        distance = (steps[None, :] - steps[:, None]).abs()  # (T, T)
        bias = -self.alibi_slopes[:, None, None] * distance  # (H, T, T)
        # nn.MultiheadAttention takes a 3D mask as (N * H, T, T), batch-major
        return bias.repeat(N, 1, 1)

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        x, _, padding_mask = self._prepare(inputs, lengths)
        T, N = x.shape[:2]

        mask = None
        if self.pos_encoding == "sinusoidal":
            x = x + self._sinusoids(T, x.device).to(x.dtype)
        else:
            mask = self._alibi_bias(T, N, x.device).to(x.dtype)
            # Both masks must be float when one is (bool is deprecated here)
            padding_mask = torch.zeros_like(padding_mask, dtype=x.dtype).masked_fill(
                padding_mask, float("-inf")
            )
        x = self.dropout(x)
        return self.layers(x, mask=mask, src_key_padding_mask=padding_mask)


class ConformerEncoder(_AttentionEncoderBase):
    """A Conformer encoder (``torchaudio.models.Conformer``: FFN,
    self-attention, depthwise conv, FFN in each block) over time for inputs of
    shape (T, N, num_features). Returns (T', N, d_model). No positional
    encoding is added: the depthwise convolutions provide relative position.

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        d_model (int): Model width. (default: 256)
        num_heads (int): Attention heads. (default: 4)
        num_layers (int): Conformer blocks. (default: 4)
        ffn_dim (int): FFN hidden size. (default: 1024)
        kernel_size (int): Depthwise conv kernel size. (default: 31)
        dropout (float): Dropout. (default: 0.1)
        subsample (int): 1 or 2, see ``_AttentionEncoderBase``. (default: 1)
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 1024,
        kernel_size: int = 31,
        dropout: float = 0.1,
        subsample: int = 1,
    ) -> None:
        super().__init__(num_features, d_model, subsample)
        self.conformer = torchaudio.models.Conformer(
            input_dim=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=kernel_size,
            dropout=dropout,
        )

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        x, lengths, _ = self._prepare(inputs, lengths)
        x, _ = self.conformer(x.transpose(0, 1), lengths)  # batch-first
        return x.transpose(0, 1)  # (T', N, d_model)
