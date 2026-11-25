"""OmegaConf resolvers shared by the configs.

Exp C (#18, #10) changes the sampling rate, which changes the STFT size,
and Exp B (#17, #9) changes the number of channels and hands. Both change the model's
``in_features``, so it is computed from the config in one place.
"""

from omegaconf import OmegaConf

# Spectrogram frames per second: 2000 Hz / hop 16 = 125 Hz in the baseline.
# Keeping it fixed keeps the output length (and the CTC alignment) unchanged.
FRAME_RATE_HZ = 125
BASELINE_FREQ_BINS = 64 // 2 + 1  # n_fft=64 at 2 kHz


def hop_length_for(sampling_rate: int) -> int:
    """STFT hop that gives FRAME_RATE_HZ frames per second."""
    sampling_rate = int(sampling_rate)
    if sampling_rate < FRAME_RATE_HZ or sampling_rate % FRAME_RATE_HZ != 0:
        raise ValueError(
            f"sampling_rate must be a multiple of {FRAME_RATE_HZ} Hz, "
            f"got {sampling_rate}"
        )
    return sampling_rate // FRAME_RATE_HZ


def n_fft_for(sampling_rate: int) -> int:
    """STFT size: 4 hops, as in the baseline (n_fft=64, hop_length=16)."""
    return 4 * hop_length_for(sampling_rate)


def spectrogram_in_features(n_fft: int, num_channels: int) -> int:
    """Per-band input size of the front-end MLP: freq bins x channels."""
    return (int(n_fft) // 2 + 1) * int(num_channels)


def scaled_freq_mask_param(base: int, n_fft: int) -> int:
    """SpecAugment frequency-mask width scaled to the number of freq bins, so
    the masked fraction matches the baseline (``base`` of 33 bins at 2 kHz)."""
    n_bins = int(n_fft) // 2 + 1
    return max(1, round(int(base) * n_bins / BASELINE_FREQ_BINS))


def num_selected_channels(indices, num_channels: int = 16) -> int:
    """Electrode channels per band kept by ``ChannelSelect(indices)`` (Exp B,
    #17): all ``num_channels`` for ``None``, else the length of the index list
    (or of each per-hand list; ``ChannelSelect`` checks they match)."""
    if indices is None:
        return int(num_channels)
    indices = list(indices)
    if indices and not isinstance(indices[0], int):
        return len(indices[0])
    return len(indices)


def num_hands(hands) -> int:
    """Bands kept by ``ChannelSelect(hands=...)``: 2, or 1 for one hand."""
    return len(list(hands))


RESOLVERS = {
    "hop_length_for": hop_length_for,
    "n_fft_for": n_fft_for,
    "spectrogram_in_features": spectrogram_in_features,
    "scaled_freq_mask_param": scaled_freq_mask_param,
    "num_selected_channels": num_selected_channels,
    "num_hands": num_hands,
}


def register_resolvers() -> None:
    for name, fn in RESOLVERS.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)
