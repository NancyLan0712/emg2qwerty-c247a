"""Tests for TimeAverageFreqBand (Exp C frequency-band ablation, #10)."""

import torch

from emg2qwerty.transforms import TimeAverageFreqBand


def test_band_is_constant_over_time_and_keeps_its_mean():
    torch.manual_seed(0)
    spec = torch.randn(100, 2, 16, 33)
    out = TimeAverageFreqBand(lo=8, hi=16)(spec)
    band = out[..., 8:16]
    assert torch.equal(band, band[:1].expand_as(band))
    torch.testing.assert_close(band.mean(dim=0), spec[..., 8:16].mean(dim=0))


def test_other_bins_and_input_unchanged():
    torch.manual_seed(0)
    spec = torch.randn(100, 2, 16, 33)
    before = spec.clone()
    out = TimeAverageFreqBand(lo=8, hi=16)(spec)
    torch.testing.assert_close(out[..., :8], spec[..., :8])
    torch.testing.assert_close(out[..., 16:], spec[..., 16:])
    torch.testing.assert_close(spec, before)  # not modified in place
