# Why these compression settings

One-off measurements on real samples, 2026-11-12/13. The samples are not in the repository (not ours to share); the settings
are pinned by `tests/test_compression_policy.py`.

## Images: jpg q95 (default), or lossless png

Images that already are jpg files: `fmt="keep"` stores them byte for byte. Encoding a jpg once more only loses quality.

One 891 x 247 crop; `pixi run smoke-img IMAGE` repeats it on any image.

| format | KB | PSNR dB | SSIM | pixels changed by > 1 |
|---|---|---|---|---|
| png | 112.1 | lossless | 1 | 0 % |
| jpg q100 | 55.9 | 47.43 | 0.9965 | 8.7 % |
| jpg q99 | 47.8 | 47.34 | 0.9963 | 9.6 % |
| **jpg q95** | 32.8 | 46.98 | 0.9951 | 8.9 % |
| jpg q90 | 24.7 | 43.39 | 0.9852 | 27.1 % |

## Depth, mask, confidence, K, T

2 x 2 frames of 640 x 640.

| data | setting | size |
|---|---|---|
| depth u16 | **gzip4 + shuffle** | 3200 -> 1025 KB (gzip4 alone 1283) |
| mask bool | **gzip4** | 1602 -> 8.6 KB; one byte per value, nothing to shuffle |
| depth_conf f16 | **gzip4** | 90.8 KB (with shuffle 93.6) |
| K, T | **raw** | gzip is larger below about 100 / 64 frames |

## Geometry

Totals over 5 point clouds / meshes, 12 filters x 3 chunk sizes.

| data | setting | rows per chunk | notes |
|---|---|---|---|
| P, N (f32) | **gzip4 + shuffle** | 262144 | gzip6 + shuffle is 1 % smaller and 10 % faster to read: not worth a second convention |
| ptnum (i32) | **gzip4 + shuffle** | 65536 | gzip1 + shuffle reads a little faster |
| Cd (u8) | **gzip4** | 262144 | shuffle does not help |

zstd, blosc and lz4 (hdf5plugin): the best of them was 1-19 % larger than gzip4 + shuffle and no faster to read; only on one
grid-like point cloud 21 % smaller. Not worth a dependency.
