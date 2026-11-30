| run | augmentation | train CER | val CER | gap | Δ val vs D1 |
|---|---|---|---|---|---|
| D0 | none (no rotation, jitter or SpecAugment) | 3.61 | 15.82 | +12.21 | +0.62 |
| D1 | default: band rotation + temporal jitter + SpecAugment | 7.83 | 15.20 | +7.37 | – |
| D2 | D1 without band rotation | 6.88 | 14.64 | +7.76 | -0.56 |
| D3 | D1 without SpecAugment | 8.73 | 15.46 | +6.73 | +0.26 |
| D4 | D1 + channel gain 0.8-1.2 | 10.36 | 16.42 | +6.06 | +1.22 |
| D5 | D1 + Gaussian noise, SNR 20-30 dB | 10.40 | 16.37 | +5.97 | +1.17 |
| D6 | D1 + time stretch 0.9-1.1x | 12.01 | 16.35 | +4.34 | +1.15 |
