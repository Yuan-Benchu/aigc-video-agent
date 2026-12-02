"""东西前后还是不是同一个：形状有没有变、颜色有没有漂、第一帧像不像给的图。

- 形状：在参考图上找一批「特征点」（角、花纹这类好认的小块，用 ORB 算法），
  再到后面的帧里找同一批点。硬的东西（商品、盔甲、招牌）不管镜头怎么动，
  这批点应该整体按同一个透视变换（单应矩阵 homography）移动。
  用 RANSAC 找出「服从同一个变换」的点占多少，占比低就说明东西自己变形了。
  人物转头、头发飘这类本来就不是硬的运动，也会拉低这个数，所以它只适合看商品这类硬物。
- 颜色：比色相和饱和度的直方图，看整体色调漂没漂。
- 首帧保真：图生视频时，第一帧应该就是给的那张图，用 SSIM（结构相似度）量。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import Clip, pick_evenly, resize_to_side, to_gray
from app.evaluation.similarity import ssim

ANALYSIS_SIDE = 640
FEATURE_COUNT = 1500
RATIO_TEST = 0.75  # 最像的那个点要比第二像的明显更像，才算配对上
MIN_MATCHES = 12  # 配对太少就不算变换，直接记 0
RANSAC_PIXELS = 4.0
FRAMES_TO_CHECK = 8


def measure_consistency(clip: Clip, input_image: np.ndarray | None = None) -> dict | None:
    """input_image 是图生视频时给模型的那张图；没有就拿第一帧当参考。"""
    if input_image is None and len(clip.frames) < 2:
        return None
    if not clip.is_video:
        # 图生图本来就是要把图改掉，像不像输入图没有对错，只报数、不设线
        return {
            "reference": "input_image",
            "input_similarity_ssim": round(ssim(input_image, clip.frames[0]), 3),
            "input_color_similarity": round(
                _color_similarity(
                    resize_to_side(input_image, ANALYSIS_SIDE), resize_to_side(clip.frames[0], ANALYSIS_SIDE)
                ),
                3,
            ),
        }
    reference = input_image if input_image is not None else clip.frames[0]
    positions = pick_evenly(len(clip.frames), FRAMES_TO_CHECK)
    if input_image is None:
        positions = [position for position in positions if position != 0]

    reference_small = resize_to_side(reference, ANALYSIS_SIDE)
    orb = cv2.ORB_create(nfeatures=FEATURE_COUNT)
    reference_points, reference_descriptors = orb.detectAndCompute(to_gray(reference_small), None)
    inlier_ratios, match_rates, color_scores = [], [], []
    for position in positions:
        frame_small = resize_to_side(clip.frames[position], ANALYSIS_SIDE)
        inlier_ratio, match_rate = _rigid_match(orb, reference_points, reference_descriptors, frame_small)
        inlier_ratios.append(inlier_ratio)
        match_rates.append(match_rate)
        color_scores.append(_color_similarity(reference_small, frame_small))

    worst = int(np.argmin(inlier_ratios))
    result = {
        "reference": "input_image" if input_image is not None else "first_frame",
        "rigid_inlier_ratio_mean": round(float(np.mean(inlier_ratios)), 3),
        "rigid_inlier_ratio_min": round(inlier_ratios[worst], 3),
        "worst_frame_time": round(clip.time_of(positions[worst]), 2),
        "feature_match_rate_mean": round(float(np.mean(match_rates)), 3),
        "color_similarity_min": round(min(color_scores), 3),
    }
    if input_image is not None:
        result["first_frame_ssim"] = round(ssim(input_image, clip.frames[0]), 3)
    return result


def _rigid_match(orb, reference_points, reference_descriptors, frame: np.ndarray) -> tuple[float, float]:
    points, descriptors = orb.detectAndCompute(to_gray(frame), None)
    if reference_descriptors is None or descriptors is None or len(points) < 2:
        return 0.0, 0.0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference_descriptors, descriptors, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < RATIO_TEST * pair[1].distance]
    match_rate = len(good) / len(reference_points)
    if len(good) < MIN_MATCHES:
        return 0.0, match_rate
    source = np.float32([reference_points[match.queryIdx].pt for match in good]).reshape(-1, 1, 2)
    target = np.float32([points[match.trainIdx].pt for match in good]).reshape(-1, 1, 2)
    _, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_PIXELS)
    if inlier_mask is None:
        return 0.0, match_rate
    return float(inlier_mask.sum()) / len(good), match_rate


def _color_similarity(first: np.ndarray, second: np.ndarray) -> float:
    histograms = []
    for image in (first, second):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        histograms.append(cv2.normalize(histogram, None).flatten())
    return float(cv2.compareHist(histograms[0], histograms[1], cv2.HISTCMP_CORREL))

