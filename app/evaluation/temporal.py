"""视频前后帧稳不稳：闪不闪、动得多不多、有没有突然崩掉的帧。

三个思路都来自公开的评测集，这里换成 CPU 上能算的版本：
- 闪烁（VBench 的 temporal flickering）：相邻两帧逐像素相减，差得越多越闪。
- 运动量（VBench 的 dynamic degree）：用光流算每个像素挪了多远。
  光流（optical flow）就是「这一帧的每个点，到下一帧跑到哪儿去了」的箭头图。
- 扭曲误差（EvalCrafter 的 warping error）：按光流把下一帧「挪回去」，
  和上一帧比。正常运动挪回去能对上；画面凭空变形、长出东西就对不上，误差就大。
原版用神经网络 RAFT 算光流，这里用 OpenCV 自带的 Farneback 算法，精度低一些但不用显卡。

切镜头的那几帧，画面整个换了，闪烁、亮度跳变、扭曲误差都一定很大，但那不是画面崩了。
所以切镜头单独数（cut_count），那几对帧不算进闪烁、亮度和扭曲误差，也不算突变帧。运动量照旧全算。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import Clip, resize_to_side, to_gray
from app.evaluation.shots import Cut

FLOW_SIDE = 320
ABRUPT_RATIO = 3.0  # 某一对帧的扭曲误差超过中位数这么多倍，记成「突变」
ABRUPT_FLOOR = 0.03  # 同时还得超过这个绝对值，免得几乎不动的片子被误报


def measure_temporal(clip: Clip, cuts: list[Cut] | None = None) -> dict | None:
    """cuts：片子里的切镜头（app.evaluation.shots.find_cuts 找出来的）。不给就当没有切镜头。"""
    if len(clip.frames) < 2:
        return None
    cuts = cuts or []
    # 第 n 对帧是「第 n 帧和第 n+1 帧」。正在切镜头的那几对不算突变
    cutting = {pair for cut in cuts for pair in range(cut.last_before, cut.first_after)}
    grays = [to_gray(resize_to_side(frame, FLOW_SIDE)) for frame in clip.frames]
    diagonal = float(np.hypot(*grays[0].shape))
    flicker, brightness_jump, motion, warp_error = [], [], [], []
    for earlier, later in zip(grays, grays[1:]):
        flicker.append(float(np.mean(cv2.absdiff(earlier, later))) / 255)
        brightness_jump.append(abs(float(earlier.mean()) - float(later.mean())) / 255)
        flow = cv2.calcOpticalFlowFarneback(earlier, later, None, 0.5, 3, 21, 3, 5, 1.1, 0)
        motion.append(float(np.mean(np.linalg.norm(flow, axis=2))) / diagonal)
        warp_error.append(_warp_error(earlier, later, flow))

    steady = [pair for pair in range(len(flicker)) if pair not in cutting] or list(range(len(flicker)))  # 从头切到尾的，只好全算
    flicker, brightness_jump = [flicker[pair] for pair in steady], [brightness_jump[pair] for pair in steady]
    kept_warp = [warp_error[pair] for pair in steady]
    median = float(np.median(kept_warp))
    limit = max(ABRUPT_RATIO * median, ABRUPT_FLOOR)
    abrupt = [
        round(clip.time_of(position + 1), 2)
        for position, value in enumerate(warp_error)
        if value > limit and position not in cutting
    ]
    return {
        "sample_interval_seconds": round(clip.sample_interval_seconds, 3),
        "flicker_mean": round(float(np.mean(flicker)), 4),
        "flicker_max": round(max(flicker), 4),
        "brightness_jump_max": round(max(brightness_jump), 4),
        "motion_mean": round(float(np.mean(motion)), 5),
        "warp_error_mean": round(float(np.mean(kept_warp)), 4),
        "warp_error_max": round(max(kept_warp), 4),
        "abrupt_count": len(abrupt),
        "abrupt_times": abrupt,
        "cut_count": len(cuts),
        "cut_times": [round(clip.time_of(cut.last_before + 1), 2) for cut in cuts],
    }


def _warp_error(earlier: np.ndarray, later: np.ndarray, flow: np.ndarray) -> float:
    height, width = earlier.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    # flow 说的是「上一帧的点 (x, y) 在下一帧的 (x+dx, y+dy)」，所以去下一帧那个位置取颜色
    pulled_back = cv2.remap(later, map_x, map_y, cv2.INTER_LINEAR)
    inside = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    if not inside.any():
        return 1.0
    difference = np.abs(pulled_back.astype(np.float32) - earlier.astype(np.float32))
    return float(difference[inside].mean()) / 255
