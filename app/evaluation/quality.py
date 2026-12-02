"""画面糊不糊。

做法：拉普拉斯算子（Laplacian）专门找「亮度突然变化的地方」，也就是边缘。
清楚的画面边缘多而且锐，算出来的数值忽大忽小，方差大；糊的画面边缘被抹平，方差小。
所以「拉普拉斯方差」越大越清楚。这个数和画面内容有关（一面白墙天生就低），
所以除了看绝对值，更该看「和第一帧比掉了多少」。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import Clip, resize_to_side, to_gray

ANALYSIS_SIDE = 512


def sharpness_of(frame: np.ndarray) -> float:
    gray = to_gray(resize_to_side(frame, ANALYSIS_SIDE))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def measure_sharpness(clip: Clip) -> dict:
    values = [sharpness_of(frame) for frame in clip.frames]
    worst = int(np.argmin(values))
    first = values[0]
    return {
        "mean": round(float(np.mean(values)), 2),
        "min": round(values[worst], 2),
        "worst_frame_time": round(clip.time_of(worst), 2),
        # 最糊的一帧相当于第一帧的几成清楚。1 表示没变糊，0.5 表示清晰度掉了一半
        # 图片只有一帧，没有「前后」可比，记成 None
        "retention": round(values[worst] / first, 3) if first > 0 and len(values) > 1 else None,
    }
