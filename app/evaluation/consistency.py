"""东西前后还是不是同一个：形状有没有变、颜色有没有漂、第一帧像不像给的图。

- 形状：在参考图上找一批「特征点」（角、花纹这类好认的小块，用 ORB 算法），
  再到后面的帧里找同一批点。硬的东西（商品、盔甲、招牌）不管镜头怎么动，
  这批点应该整体按同一个透视变换（单应矩阵 homography）移动。
  用 RANSAC 找出「服从同一个变换」的点占多少，占比低就说明东西自己变形了。
  人物转头、头发飘这类本来就不是硬的运动，也会拉低这个数，所以它只适合看商品这类硬物。
- 颜色：比色相和饱和度的直方图，看整体色调漂没漂。这里比的是整幅画面，只报数；
  设了及格线的是 alignment.py 里「只比两帧都看得到的那一块」的版本，镜头推近时不会误报。
- 首帧保真：图生视频时，第一帧应该就是给的那张图，用 SSIM（结构相似度）量。
"""

from __future__ import annotations

import numpy as np

from app.evaluation.alignment import ANALYSIS_SIDE, FRAMES_TO_CHECK, ReferenceMatcher, color_similarity
from app.evaluation.media import Clip, pick_evenly, resize_to_side
from app.evaluation.similarity import ssim


def measure_consistency(clip: Clip, input_image: np.ndarray | None = None) -> dict | None:
    """input_image 是图生视频时给模型的那张图；没有就拿第一帧当参考。"""
    if not clip.is_video or (input_image is None and len(clip.frames) < 2):
        return None  # 图片没有前后可比；图生图和原图的关系在 edit.py 里量
    reference = input_image if input_image is not None else clip.frames[0]
    positions = pick_evenly(len(clip.frames), FRAMES_TO_CHECK)
    if input_image is None:
        positions = [position for position in positions if position != 0]

    reference_small = resize_to_side(reference, ANALYSIS_SIDE)
    matcher = ReferenceMatcher(reference_small)
    inlier_ratios, match_rates, color_scores = [], [], []
    for position in positions:
        frame_small = resize_to_side(clip.frames[position], ANALYSIS_SIDE)
        match = matcher.match(frame_small)
        inlier_ratios.append(match.inlier_ratio)
        match_rates.append(match.match_rate)
        color_scores.append(color_similarity(reference_small, frame_small))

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
