# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class RandomChannelGain:
    """Multiplies each electrode channel by an independent gain factor
    sampled uniformly from [``low``, ``high``], simulating variability in
    electrode contact and impedance. The input must be of shape (T, ...).

    Args:
        low (float): Minimum gain factor. (default: 0.8)
        high (float): Maximum gain factor. (default: 1.2)
        p (float): Probability of applying the transform. (default: 1.0)
    """

    low: float = 0.8
    high: float = 1.2
    p: float = 1.0

    def __post_init__(self) -> None:
        assert 0 < self.low <= self.high

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or np.random.rand() >= self.p:
            return tensor
        gains = np.random.uniform(self.low, self.high, size=tensor.shape[1:])
        return tensor * torch.as_tensor(gains, dtype=tensor.dtype)


@dataclass
class GaussianNoise:
    """Adds white Gaussian noise at a signal-to-noise ratio sampled uniformly
    from ``snr_db`` (in dB). The noise is scaled to the signal power of each
    channel within the window. The input must be of shape (T, ...).

    Args:
        snr_db (tuple): Range (min, max) of the SNR in dB. (default: (20, 30))
        p (float): Probability of applying the transform. (default: 1.0)
    """

    snr_db: Sequence[float] = (20.0, 30.0)
    p: float = 1.0

    def __post_init__(self) -> None:
        assert len(self.snr_db) == 2 and self.snr_db[0] <= self.snr_db[1]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or np.random.rand() >= self.p:
            return tensor
        snr_db = np.random.uniform(*self.snr_db)
        signal_power = tensor.pow(2).mean(dim=0, keepdim=True)  # (1, ...)
        noise_std = torch.sqrt(signal_power / (10 ** (snr_db / 10)))
        return tensor + torch.randn_like(tensor) * noise_std


@dataclass
class TimeStretch:
    """Stretches the window in time by a factor sampled uniformly from
    [``low``, ``high``] via band-limited resampling, simulating faster or
    slower typing. A factor > 1 lengthens the window (slower typing) and a
    factor < 1 shortens it. The input must be of shape (T, ...).

    Labels need no adjustment: the whole window (including its contextual
    padding) is stretched uniformly, so it still contains exactly the same
    keystrokes in the same order, and CTC labels carry no timing.

    Args:
        low (float): Minimum stretch factor. (default: 0.9)
        high (float): Maximum stretch factor. (default: 1.1)
        resolution (int): The factor is quantized to multiples of
            1 / ``resolution`` to keep resampling kernels small. (default: 100)
        p (float): Probability of applying the transform. (default: 1.0)
    """

    low: float = 0.9
    high: float = 1.1
    resolution: int = 100
    p: float = 1.0

    def __post_init__(self) -> None:
        assert 0 < self.low <= self.high

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or np.random.rand() >= self.p:
            return tensor
        factor = np.random.uniform(self.low, self.high)
        new_freq = int(round(factor * self.resolution))
        if new_freq == self.resolution:
            return tensor
        x = tensor.movedim(0, -1)  # (T, ...) -> (..., T)
        x = torchaudio.functional.resample(x, self.resolution, new_freq)
        return x.movedim(-1, 0)  # (..., T) -> (T, ...)


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # Frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=self.mask_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)


@dataclass
class Resample:
    """Resamples raw EMG of shape (T, ...) along time from ``orig_freq`` to
    ``new_freq`` Hz. Apply before ``LogSpectrogram``.

    By default this uses ``torchaudio.functional.resample`` (windowed sinc
    with a built-in anti-aliasing low-pass filter). With ``naive=True`` it
    keeps every k-th sample with no filter, so content above the new Nyquist
    frequency aliases into the band (the comparison for Exp C, #10).

    Args:
        orig_freq (int): Input sampling rate in Hz. (default: 2000)
        new_freq (int): Output sampling rate in Hz. Must divide
            ``orig_freq``. (default: 2000, a no-op)
        naive (bool): Decimate without filtering. (default: False)
    """

    orig_freq: int = 2000
    new_freq: int = 2000
    naive: bool = False

    def __post_init__(self) -> None:
        if self.new_freq <= 0 or self.orig_freq % self.new_freq != 0:
            raise ValueError(
                f"new_freq ({self.new_freq}) must divide "
                f"orig_freq ({self.orig_freq})"
            )
        self.factor = self.orig_freq // self.new_freq

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.factor == 1:
            return tensor
        if self.naive:
            return tensor[:: self.factor]
        x = tensor.movedim(0, -1)  # (T, ...) -> (..., T)
        x = torchaudio.functional.resample(x, self.orig_freq, self.new_freq)
        return x.movedim(-1, 0).contiguous()  # (T / factor, ...)


@dataclass
class TimeAverageFreqBand:
    """Replaces log-spectrogram bins ``lo:hi`` with their mean over time within
    the window (per band and channel). Each bin keeps its average power, so the
    input stays in distribution, but loses its temporal modulation. Used for
    the frequency-band ablation of Exp C (#10); apply after ``LogSpectrogram``.

    Args:
        lo (int): First frequency bin to replace.
        hi (int): One past the last frequency bin to replace.
    """

    lo: int
    hi: int

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clone()  # (T, ..., freq)
        band = slice(self.lo, self.hi)
        out[..., band] = tensor[..., band].mean(dim=0, keepdim=True)
        return out


HANDS = ("left", "right")  # band order of ToTensor(fields=[emg_left, emg_right])


@dataclass
class ChannelSelect:
    """Keeps a subset of hands (bands) and electrode channels of raw EMG of
    shape (T, bands=2, channels=16), for the channel ablations of Exp B (#9).
    Returns (T, len(hands), #channels).

    Apply it after ``RandomBandRotation`` (so rotation acts on the full ring
    of electrodes) and ``TemporalAlignmentJitter`` (which needs both bands),
    and before ``LogSpectrogram``.

    Args:
        indices (list): Electrode indices to keep, in order. Either one list
            used for every kept hand, or one list per kept hand (in the order
            of ``hands``, all the same length). ``None`` keeps all channels.
            (default: None)
        hands (list): Hands to keep, a subset of ``("left", "right")`` in
            any order. (default: both)
        num_channels (int): Electrode channels per band in the input.
            (default: 16)
    """

    # Any: OmegaConf (train.py merges the built transforms into a config)
    # can't type a union of containers.
    indices: Any = None
    hands: Sequence[str] = HANDS
    num_channels: int = 16

    def __post_init__(self) -> None:
        self.hands = list(self.hands)
        if not self.hands or len(set(self.hands)) != len(self.hands):
            raise ValueError(f"hands must be non-empty and unique, got {self.hands}")
        unknown = set(self.hands) - set(HANDS)
        if unknown:
            raise ValueError(f"Unknown hands {sorted(unknown)}, expected {HANDS}")
        self.band_indices = [HANDS.index(hand) for hand in self.hands]

        per_hand = channel_indices_per_hand(self.indices, len(self.hands))
        for idx in per_hand:
            if idx is None:
                continue
            if len(set(idx)) != len(idx):
                raise ValueError(f"Duplicate channel indices: {idx}")
            if not all(0 <= i < self.num_channels for i in idx):
                raise ValueError(
                    f"Channel indices must be in [0, {self.num_channels}), got {idx}"
                )
        self.per_hand = per_hand

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[1:] == (len(HANDS), self.num_channels), tensor.shape
        bands = []
        for band, idx in zip(self.band_indices, self.per_hand):
            x = tensor[:, band]  # (T, C)
            bands.append(x if idx is None else x[:, list(idx)])
        return torch.stack(bands, dim=1)  # (T, len(hands), #channels)


def channel_indices_per_hand(
    indices: Sequence[int] | Sequence[Sequence[int]] | None, num_hands: int
) -> list[list[int] | None]:
    """``ChannelSelect``'s ``indices`` as one list (or ``None``) per hand.
    Per-hand lists must all have the same length, so the bands still stack."""
    if indices is None:
        return [None] * num_hands
    items: list[Any] = list(indices)
    if not items:
        raise ValueError("indices must not be empty (use None to keep all)")
    if all(isinstance(i, int) for i in items):
        return [[int(i) for i in items] for _ in range(num_hands)]
    per_hand: list[list[int] | None] = [[int(i) for i in idx] for idx in items]
    if len(per_hand) != num_hands:
        raise ValueError(
            f"Got {len(per_hand)} per-hand index lists for {num_hands} hands"
        )
    if len({len(idx or []) for idx in per_hand}) != 1:
        raise ValueError(f"Per-hand index lists differ in length: {per_hand}")
    return per_hand


@dataclass
class ZeroChannels:
    """Sets the given electrode channels of raw EMG of shape (T, bands=2,
    channels) to 0, simulating dead electrodes at evaluation time without
    changing the model's input shape (Exp B, #9: per-electrode importance and
    robustness to sensor failure). Apply it right after ``ToTensor``.

    Args:
        left (list): Electrode indices of the left band to zero. (default: none)
        right (list): Electrode indices of the right band to zero.
            (default: none)
    """

    left: Sequence[int] = ()
    right: Sequence[int] = ()

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[1] == len(HANDS), tensor.shape
        tensor = tensor.clone()
        for band, idx in enumerate([self.left, self.right]):
            if len(idx) > 0:
                tensor[:, band, list(idx)] = 0
        return tensor


@dataclass
class ChannelDropout:
    """Train-only augmentation for robustness to dead electrodes (Exp B, #9
    step 4): with probability ``p`` per window, sets each electrode channel's
    raw EMG to 0 independently with probability ``rate``. The input must be of
    shape (T, ...). Apply it last among the raw-EMG augmentations (after
    ``GaussianNoise``, which would otherwise un-zero the channel).

    Args:
        p (float): Probability of applying the transform. (default: 1.0)
        rate (float): Fraction of channels dropped when applied. (default: 0.25)
    """

    p: float = 1.0
    rate: float = 0.25

    def __post_init__(self) -> None:
        assert 0 <= self.rate < 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or np.random.rand() >= self.p:
            return tensor
        keep = np.random.rand(*tensor.shape[1:]) >= self.rate
        return tensor * torch.as_tensor(keep, dtype=tensor.dtype)
