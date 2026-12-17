# SDGSAT-1 Night-CDP

A **real-night change detection benchmark** built from [SDGSAT-1](https://www.sdgsat.ac.cn/) glimmer (night-light) imagery. It accompanies the paper:

> S. You, X. Zhao, and Y. Xiong, "Enabling Nighttime Remote Sensing: Detection-Aware Retinex Enhancement for Object Detection and Change Detection," submitted to *IEEE Transactions on Geoscience and Remote Sensing*.

## Overview

Most change detection (CD) benchmarks are built on daytime imagery. To evaluate CD under **real nighttime** conditions — rather than synthetic darkening — we construct **Night-CDP** from two temporally aligned SDGSAT-1 glimmer images (40 m) over the Po Valley plain, acquired in 2022 and 2023. The benchmark captures *real illumination change* between dates.

## Construction protocol

1. **Normalization** — `clip(uint16, 0, 255) → uint8`, using a shared linear scale between the two dates (preserves cross-date relative brightness).
2. **Brightness** — per-pixel mean over the 3 channels.
3. **Difference map** — `D = |B − A| / 255` (brightening, dimming, appearance, and disappearance are all treated as change).
4. **Denoising** — 3×3 median filter on `D`.
5. **Pseudo-label** — `label = D > τ`, with `τ` the 92nd percentile of `D` (change-pixel fraction ≈ **7.88%**).
6. **Tiling** — non-overlapping 256×256 tiles on a 19×58 grid (1102 tiles).
7. **Split** — spatial split by row to avoid leakage (see table below).

## Splits

| Split | Rows  | Tiles |
|-------|-------|-------|
| train | 0–12  | 754   |
| val   | 13–15 | 174   |
| test  | 16–18 | 174   |

## Directory layout

```
data/
├── train/{A,B,label}/tile_XXXX.png
├── val/{A,B,label}/tile_XXXX.png
└── test/{A,B,label}/tile_XXXX.png
```

- `A/`     — 2022 night-light image (RGB PNG, 0–255)
- `B/`     — 2023 night-light image (RGB PNG, 0–255)
- `label/` — binary change mask (grayscale PNG, 0 = no change, 255 = change)

Tiles sharing the same index are spatially aligned across `A`, `B`, and `label`.

## Reproducibility

- `build/sdgsat_build_benchmark.py` — full build script (exact hyper-parameters).
- `stats/sdgsat_benchmark_stats.json` — per-split statistics and threshold value.

## Citation

If you use this benchmark, please cite the paper above.

## License

The benchmark is released for research use. The underlying SDGSAT-1 imagery is subject to the SDGSAT-1 data policy; please acknowledge SDGSAT-1 as the original data source.
