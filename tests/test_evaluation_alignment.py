"""镜头推近时，清晰度和颜色只比两帧都看得到的那一块：好片子不误报，真毛病照样抓。"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.alignment import measure_shared_region
from app.evaluation.consistency import measure_consistency
from app.evaluation.quality import measure_sharpness
from tests.evaluation_helpers import clip_of, pushed_in, textured_frame

ZOOMS = (1.0, 1.2, 1.5, 1.8)


def scene() -> np.ndarray:
    """四周一圈鲜艳色块、中间是灰底细纹：推近以后画面的颜色成分和细节多少都会变。"""
    frame = textured_frame()
    frame[:70] = (40, 40, 220)
    frame[-70:] = (40, 200, 40)
    cv2.rectangle(frame, (4, 4), (60, 60), (255, 255, 255), -1)
    return frame


def push_in_clip(change=lambda frame: frame) -> list[np.ndarray]:
    base = scene()
    frames = [pushed_in(base, zoom) for zoom in ZOOMS]
    frames[-1] = change(frames[-1])
    return frames


def test_push_in_does_not_count_as_blur_or_color_drift():
    frames = push_in_clip()

    result = measure_shared_region(clip_of(frames))

    assert result["frames_aligned"] == result["frames_checked"] == 3
    assert 1.6 < result["zoom_max"] < 2.0
    assert result["sharpness_retention_min"] > 0.6
    assert result["color_similarity_min"] > 0.8
    # 整幅画面比的老办法在同一条片子上是会掉下去的，这正是要修的误报
    assert measure_consistency(clip_of(frames))["color_similarity_min"] < result["color_similarity_min"] - 0.1


def test_real_blur_during_a_push_in_is_still_caught():
    result = measure_shared_region(clip_of(push_in_clip(lambda frame: cv2.GaussianBlur(frame, (0, 0), 6))))

    assert result["sharpness_retention_min"] < 0.4
    assert result["sharpness_worst_time"] == round(3 / 24, 2)


def test_real_color_drift_during_a_push_in_is_still_caught():
    def tint(frame: np.ndarray) -> np.ndarray:
        tinted = frame.copy()
        tinted[..., 2] = 255  # 红色通道拉满，整体偏红
        return tinted

    result = measure_shared_region(clip_of(push_in_clip(tint)))

    assert result["color_similarity_min"] < 0.5


def test_still_camera_keeps_full_marks():
    base = textured_frame()

    result = measure_shared_region(clip_of([base, base, base]))

    assert (result["zoom_min"], result["zoom_max"], result["shared_area_min"]) == (1.0, 1.0, 1.0)
    assert result["sharpness_retention_min"] > 0.95
    assert result["color_similarity_min"] > 0.99


def test_something_vanishing_in_one_corner_is_not_blur():
    base = textured_frame()
    emptied = base.copy()
    emptied[:80, :80] = 90  # 左上角的东西没了，别处没变

    result = measure_shared_region(clip_of([base, base, emptied]))

    assert result["sharpness_retention_min"] > 0.9
    # 整幅算的老指标会因为少了一块细节而下降
    assert measure_sharpness(clip_of([base, base, emptied]))["retention"] < result["sharpness_retention_min"]


def test_frame_with_nothing_in_common_is_not_called_blurry_or_discolored():
    """最后一帧换成了别的画面，但一样清楚：颜色不比，清晰度用不看内容的量法，不误报。"""
    base = textured_frame()
    other = textured_frame(seed=7)
    other[..., 1:] //= 4  # 整体颜色也不一样

    result = measure_shared_region(clip_of([base, base, other]))

    assert (result["frames_aligned"], result["frames_unmatched"]) == (1, 1)
    assert result["sharpness_retention_min"] > 0.8 and result["color_similarity_min"] > 0.9


def test_frame_with_nothing_in_common_that_is_blurry_is_still_caught():
    base = textured_frame()
    unrelated = cv2.GaussianBlur(textured_frame(seed=7), (0, 0), 8)

    result = measure_shared_region(clip_of([base, base, unrelated]))

    assert result["frames_unmatched"] == 1
    assert result["sharpness_retention_min"] < 0.5


def test_camera_that_leaves_the_first_frame_is_compared_step_by_step():
    """镜头一路平移，最后一帧里已经没有第一帧的东西了：改和上一个抽查帧比，不误报。"""
    wide = np.hstack([textured_frame(seed) for seed in (1, 2, 3)])
    size = wide.shape[0]
    frames = [wide[:, left : left + size] for left in range(0, 2 * size + 1, size // 2)]

    result = measure_shared_region(clip_of(frames))

    assert result["frames_compared_to_previous"] >= 1 and result["frames_unmatched"] == 0
    assert result["sharpness_retention_min"] > 0.9 and result["color_similarity_min"] > 0.5


def test_image_has_no_shared_region_result():
    assert measure_shared_region(clip_of([textured_frame()])) is None


def test_foreground_covering_part_of_the_background_is_not_blur():
    """近处的东西变大、盖住一部分背景（视差）：被盖住的格子两帧内容不同，不参加比较。"""
    base = textured_frame()
    covered = base.copy()
    cv2.rectangle(covered, (70, 0), (170, 239), (60, 110, 150), -1)  # 中间竖着一大块木牌色

    result = measure_shared_region(clip_of([base, base, covered]))

    assert result["frames_aligned"] == 2
    assert result["sharpness_retention_min"] > 0.9
