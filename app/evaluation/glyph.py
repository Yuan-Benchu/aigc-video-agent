"""字形保持：字的「样子」有没有变，和「认不认得出」分开量。

为什么要单独量：认字程序会「脑补」。字被扭成波浪、笔画粘在一起，只要大体轮廓还在，
它照样能读对，准确率还是满分。所以「读对了」不等于「字没坏」。

做法：
1. 认字程序给出每串字的四个角。按这四个角把字从画面里「抠出来、拉正」成一样大的小图
   （透视变换），这样镜头推近、平移、倾斜都被抵消掉。
2. 认字框每帧会差一两个像素，再用 ECC 算法做一次微调对齐。
3. 拿每帧抠出来的小图和「参考小图」算 SSIM。参考小图来自输入图；没有输入图就用第一次读到这串字的那一帧。
笔画扭了、断了、糊了、换成别的字，SSIM 都会掉。
已知的短板：字后面的背景如果在动（字是透明叠在画面上的），背景变化也会拉低一点分数。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import to_gray
from app.evaluation.similarity import ssim_gray

CROP_HEIGHT = 64
MAX_CROP_WIDTH = 640
MARGIN = 0.08  # 四个角往外扩一点，免得贴着笔画裁
ECC_ITERATIONS = 60
ECC_PRECISION = 1e-4
SSIM_WINDOW = 7


def crop_width_for(corners: np.ndarray) -> int:
    """按参考框的宽高比定小图的宽。之后每一帧都拉成这个宽，才能逐像素比。"""
    width = np.linalg.norm(corners[1] - corners[0])
    height = np.linalg.norm(corners[3] - corners[0])
    if height <= 0:
        return CROP_HEIGHT
    return int(np.clip(round(CROP_HEIGHT * width / height), CROP_HEIGHT // 2, MAX_CROP_WIDTH))


def rectify(frame: np.ndarray, corners: np.ndarray, crop_width: int) -> np.ndarray:
    """corners 是左上、右上、右下、左下四个点。返回拉正后的灰度小图。"""
    center = corners.mean(axis=0)
    expanded = (center + (corners - center) * (1 + MARGIN)).astype(np.float32)
    target = np.float32([[0, 0], [crop_width - 1, 0], [crop_width - 1, CROP_HEIGHT - 1], [0, CROP_HEIGHT - 1]])
    matrix = cv2.getPerspectiveTransform(expanded, target)
    return cv2.warpPerspective(to_gray(frame), matrix, (crop_width, CROP_HEIGHT), flags=cv2.INTER_LINEAR)


def glyph_similarity(reference_crop: np.ndarray, crop: np.ndarray) -> float:
    aligned = _align(reference_crop, crop)
    return max(0.0, ssim_gray(reference_crop, aligned, window=SSIM_WINDOW))


def _align(reference_crop: np.ndarray, crop: np.ndarray) -> np.ndarray:
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERATIONS, ECC_PRECISION)
    try:
        _, warp = cv2.findTransformECC(reference_crop, crop, warp, cv2.MOTION_AFFINE, criteria, None, 5)
    except cv2.error:
        # 两张小图差太多时 ECC 会算不收敛。这时不对齐、直接比，分数自然会低
        return crop
    height, width = reference_crop.shape
    return cv2.warpAffine(crop, warp, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
