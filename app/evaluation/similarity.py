"""SSIM（结构相似度）：两张图像不像，1 表示一模一样。

它不是逐像素比颜色，而是在每个小窗口里比三样东西：平均亮度、明暗反差、纹理走向。
所以整体变亮一点分数掉得不多，但线条断了、歪了分数掉得多，比较接近人眼的感觉。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import resize_to_side, to_gray

COMPARE_SIDE = 640
_C1 = (0.01 * 255) ** 2  # 两个小常数，防止分母接近 0
_C2 = (0.03 * 255) ** 2


def ssim_gray(first: np.ndarray, second: np.ndarray, window: int = 11) -> float:
    """两张一样大的灰度图的 SSIM。"""
    a, b = first.astype(np.float64), second.astype(np.float64)

    def blur(image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (window, window), 1.5)

    mean_a, mean_b = blur(a), blur(b)
    variance_a = blur(a * a) - mean_a**2
    variance_b = blur(b * b) - mean_b**2
    covariance = blur(a * b) - mean_a * mean_b
    score_map = ((2 * mean_a * mean_b + _C1) * (2 * covariance + _C2)) / (
        (mean_a**2 + mean_b**2 + _C1) * (variance_a + variance_b + _C2)
    )
    return float(score_map.mean())


def ssim(first: np.ndarray, second: np.ndarray) -> float:
    """两张彩色图的 SSIM：先都缩到一样大、转成灰度再比。"""
    a = to_gray(resize_to_side(first, COMPARE_SIDE))
    b = cv2.resize(to_gray(second), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return ssim_gray(a, b)
