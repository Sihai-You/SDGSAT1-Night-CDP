#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建 SDGSAT-1 夜间灯光变化检测基准 (灯光差异伪真值 / "快" 方案)。

输入:
  - ROOT/data/GHS_SDGSAT1_RGB_TOTAL_POPLAIN_E2022_54009_40.tif  (uint16, 5000x15000x3)
  - ROOT/data/GHS_SDGSAT1_RGB_TOTAL_POPLAIN_E2023_54009_40.tif  (uint16, 5000x15000x3)

输出:
  - ROOT/data/sdgsat_night_cd/{train,val,test}/{A,B,label}/
      A     = 2022 图 (uint8 RGB PNG, 0~255)
      B     = 2023 图 (uint8 RGB PNG, 0~255)
      label = 变化二值掩膜 (uint8 灰度 PNG, 0/255, 255=变化)
  - ROOT/results/sdgsat_benchmark_stats.json

方案 (全部可复现, 关键超参在此定义):
  1. 归一化: uint16 -> uint8 用 clip(x, 0, 255) (等价于 /255 后 *255)。
     实测两幅影像 99.5% 像元 <= 238, 仅约 0.4% 极亮像元 (>255) 被饱和,
     因此该映射几乎无损, 且两期使用同一线性尺度 (保留相对亮度, 可跨期比较)。
  2. 亮度: 逐像元对 3 通道取平均 (通道平均亮度)。
  3. 差异图: D = |B - A| / 255  (float32, 值域 [0,1])。
     灯光变亮 / 变暗 / 新增 / 消失均体现为 D 增大, 均视为变化。
  4. 去孤立噪声: 对 D 做 3x3 中值滤波 (scipy.ndimage.median_filter, mode='nearest')。
  5. 阈值: 取 D 的 92 分位作为阈值 tau, mask = (D > tau)。
     由于 tau 取自分位, 变化像元占比约为 8%, 落在建议的 5%~20% 区间。
  6. 切块: 256x256 非重叠切块, 丢弃右/下边界余量:
     5000//256 = 19 行, 15000//256 = 58 列, 共 19*58 = 1102 个 tile
     (丢弃右侧 15000-58*256=152 列, 下侧 5000-19*256=136 行)。
  7. 划分: 按行(空间位置)切分, 保证无重叠、无泄漏:
     train = 第 0~12 行 (13 行, 754 tile), val = 第 13~15 行 (174 tile),
     test = 第 16~18 行 (174 tile)。比例约 68.4/15.8/15.8%。
  8. 文件命名: 全局行优先编号 tile_0000.png ~ tile_1101.png,
     A/B/label 三者在同一 tile 索引下严格一一对应、同一切割位置。
  9. 不剔除任何 tile (保留完整空间覆盖), 仅在统计中报告含变化 tile 数
     与近黑无变化 tile 数。

不修改 / 不删除 ROOT/data 下任何已有文件 (尤其 levir/ 与两个 .tif)。
"""

import os
import json
import time

import numpy as np
import tifffile
from PIL import Image

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:  # 若环境无 scipy, 退化为不做中值滤波
    HAS_SCIPY = False

# --------------------------- 可复现超参 ---------------------------
ROOT = "/data/lowlight_research/nighttime_remote_sensing"
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(DATA_DIR, "sdgsat_night_cd")
RESULTS_DIR = os.path.join(ROOT, "results")
STATS_PATH = os.path.join(RESULTS_DIR, "sdgsat_benchmark_stats.json")

TIF_2022 = os.path.join(DATA_DIR, "GHS_SDGSAT1_RGB_TOTAL_POPLAIN_E2022_54009_40.tif")
TIF_2023 = os.path.join(DATA_DIR, "GHS_SDGSAT1_RGB_TOTAL_POPLAIN_E2023_54009_40.tif")

TILE = 256                      # tile 边长
THRESHOLD_PERCENTILE = 92       # D 的 92 分位作为二值化阈值
MEDIAN_KERNEL = 3               # 3x3 中值滤波
NEAR_BLACK_MEAN = 1.0           # A 亮度均值 < 1.0 (uint8) 判为近黑

# 按行空间切分: (起始行, 结束行), 左闭右开
SPLIT_ROW_RANGES = {
    "train": (0, 13),   # 13 行
    "val": (13, 16),    #  3 行
    "test": (16, 19),   #  3 行
}


def log(msg):
    print("[sdgsat_benchmark] " + msg, flush=True)


def build_stats():
    stats = {
        "description": "SDGSAT-1 nighttime change detection benchmark "
                       "(light-difference pseudo-label, fast scheme)",
        "image_2022": os.path.basename(TIF_2022),
        "image_2023": os.path.basename(TIF_2023),
        "normalization": "clip(uint16, 0, 255) -> uint8 (approx /255, "
                         "shared linear scale between dates)",
        "brightness": "per-pixel channel mean over 3 channels",
        "difference": "D = |B_u8 - A_u8| / 255, channel-mean",
        "denoise": "3x3 median filter on D (scipy.ndimage.median_filter, "
                   "mode=nearest)" if HAS_SCIPY else "none (scipy unavailable)",
        "threshold_percentile": THRESHOLD_PERCENTILE,
    }
    return stats


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. 读取两期影像
    log("reading 2022 tif ...")
    A = tifffile.imread(TIF_2022)
    log("reading 2023 tif ...")
    B = tifffile.imread(TIF_2023)
    assert A.shape == B.shape, f"shape mismatch: {A.shape} vs {B.shape}"
    H, W, C = A.shape

    stats = build_stats()
    stats["image_shape"] = [H, W, C]
    stats["image_dtype"] = str(A.dtype)
    stats["raw_2022"] = {"min": int(A.min()), "max": int(A.max()),
                         "mean": float(A.mean())}
    stats["raw_2023"] = {"min": int(B.min()), "max": int(B.max()),
                         "mean": float(B.mean())}

    # 2. 归一化到 uint8 (clip 到 0~255, 共享线性尺度)
    A_u8 = np.clip(A, 0, 255).astype(np.uint8)
    B_u8 = np.clip(B, 0, 255).astype(np.uint8)
    del A, B

    # 3. 通道平均亮度 + 差异图
    La = A_u8.astype(np.float32).mean(axis=2)
    Lb = B_u8.astype(np.float32).mean(axis=2)
    D = np.abs(Lb - La) / 255.0
    del La, Lb

    # 4. 3x3 中值滤波去孤立噪声点
    if HAS_SCIPY:
        D = ndimage.median_filter(D, size=MEDIAN_KERNEL, mode="nearest")

    # 5. 分位统计 + 阈值
    qs = [50, 80, 90, 92, 95, 99]
    quantile_vals = np.quantile(D, [q / 100.0 for q in qs])
    quantiles = {f"p{q}": float(v) for q, v in zip(qs, quantile_vals)}
    tau = float(np.quantile(D, THRESHOLD_PERCENTILE / 100.0))
    stats["D_quantiles"] = quantiles
    stats["threshold_value"] = tau

    # 6. 二值化
    mask = D > tau
    change_frac = float(mask.mean())
    stats["change_pixel_fraction"] = change_frac
    log(f"threshold tau={tau:.6f} (p{THRESHOLD_PERCENTILE}), "
        f"change fraction={change_frac*100:.2f}%")

    label_full = (mask * 255).astype(np.uint8)
    del D, mask

    # 7. 切块 + 划分 + 写出
    n_rows = H // TILE
    n_cols = W // TILE
    n_total = n_rows * n_cols
    dropped_rows = H - n_rows * TILE
    dropped_cols = W - n_cols * TILE
    stats["tile_size"] = TILE
    stats["tiles_grid"] = [n_rows, n_cols]
    stats["total_tiles"] = n_total
    stats["dropped_bottom_rows"] = dropped_rows
    stats["dropped_right_cols"] = dropped_cols
    stats["split"] = {"train": {"row_range": list(SPLIT_ROW_RANGES["train"]),
                                "rows": SPLIT_ROW_RANGES["train"][1] - SPLIT_ROW_RANGES["train"][0],
                                "tiles": 0, "tiles_with_change": 0,
                                "change_pixels": 0, "total_pixels": 0,
                                "near_black_no_change": 0},
                      "val": {"row_range": list(SPLIT_ROW_RANGES["val"]),
                              "rows": SPLIT_ROW_RANGES["val"][1] - SPLIT_ROW_RANGES["val"][0],
                              "tiles": 0, "tiles_with_change": 0,
                              "change_pixels": 0, "total_pixels": 0,
                              "near_black_no_change": 0},
                      "test": {"row_range": list(SPLIT_ROW_RANGES["test"]),
                               "rows": SPLIT_ROW_RANGES["test"][1] - SPLIT_ROW_RANGES["test"][0],
                               "tiles": 0, "tiles_with_change": 0,
                               "change_pixels": 0, "total_pixels": 0,
                               "near_black_no_change": 0}}

    def split_of_row(r):
        for s, (r0, r1) in SPLIT_ROW_RANGES.items():
            if r0 <= r < r1:
                return s
        raise ValueError(f"row {r} out of split ranges")

    # 预建目录
    for s in SPLIT_ROW_RANGES:
        for sub in ("A", "B", "label"):
            os.makedirs(os.path.join(OUT_DIR, s, sub), exist_ok=True)

    log(f"writing {n_total} tiles ({n_rows}x{n_cols}) ...")
    for r in range(n_rows):
        split = split_of_row(r)
        y0 = r * TILE
        for c in range(n_cols):
            x0 = c * TILE
            idx = r * n_cols + c
            name = f"tile_{idx:04d}.png"

            a_tile = A_u8[y0:y0 + TILE, x0:x0 + TILE]
            b_tile = B_u8[y0:y0 + TILE, x0:x0 + TILE]
            l_tile = label_full[y0:y0 + TILE, x0:x0 + TILE]

            Image.fromarray(a_tile, "RGB").save(
                os.path.join(OUT_DIR, split, "A", name))
            Image.fromarray(b_tile, "RGB").save(
                os.path.join(OUT_DIR, split, "B", name))
            Image.fromarray(l_tile, "L").save(
                os.path.join(OUT_DIR, split, "label", name))

            s = stats["split"][split]
            s["tiles"] += 1
            has_change = bool(l_tile.max() == 255)
            if has_change:
                s["tiles_with_change"] += 1
            s["change_pixels"] += int((l_tile == 255).sum())
            s["total_pixels"] += int(l_tile.size)
            if (not has_change) and (float(a_tile.astype(np.float32).mean()) < NEAR_BLACK_MEAN):
                s["near_black_no_change"] += 1

    # 8. 汇总每 split 的变化像素占比
    for s in stats["split"].values():
        s["change_pixel_fraction"] = (
            s["change_pixels"] / s["total_pixels"] if s["total_pixels"] else 0.0)

    stats["elapsed_seconds"] = float(time.time() - t0)

    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log("done. stats written to " + STATS_PATH)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
