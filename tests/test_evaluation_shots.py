"""片子中途切了镜头：单独报出来，不把它误报成变糊、偏色、画面崩了。"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.alignment import measure_shared_region
from app.evaluation.media import read_clip
from app.evaluation.shots import Cut, find_cuts, find_cuts_in_file, shot_starts, transition_frames
from app.evaluation.temporal import measure_temporal
from tests.evaluation_helpers import clip_of, pushed_in, textured_frame


def other_shot() -> np.ndarray:
    """另一个镜头：东西不一样，整体颜色也不一样（偏蓝）。"""
    frame = textured_frame(7)
    frame[..., 1:] //= 4
    return frame


def two_shot_clip():
    first, second = textured_frame(1), other_shot()
    return clip_of([first, first, first, second, second, second])


def test_a_hard_cut_is_found_where_the_picture_changes():
    assert find_cuts(two_shot_clip()) == [Cut(last_before=2, first_after=3)]


def test_a_quick_dissolve_counts_as_one_cut():
    first, second = textured_frame(1), other_shot()
    half_way = (first * 0.5 + second * 0.5).astype(np.uint8)

    cuts = find_cuts(clip_of([first, first, half_way, second, second]))

    assert len(cuts) == 1 and cuts[0].first_after == 3  # 新镜头从画面换完的那一帧算起
    assert shot_starts(cuts) == [0, 3]
    # 夹在中间、两个画面叠在一起的帧，哪个镜头都不算
    assert transition_frames(cuts) == set(range(cuts[0].last_before + 1, 3))


def test_a_flash_that_returns_to_the_same_picture_is_not_a_cut():
    base = textured_frame(1)
    white = np.full_like(base, 255)
    white[::4] = 0  # 闪的那一帧和前后完全不像

    assert find_cuts(clip_of([base, base, white, base, base])) == []


def test_a_fast_push_in_is_not_a_cut():
    base = textured_frame(1)

    assert find_cuts(clip_of([pushed_in(base, zoom) for zoom in (1.0, 1.3, 1.7, 2.2)])) == []


def test_a_cut_is_reported_as_a_cut_not_as_blur_or_a_broken_frame():
    clip = two_shot_clip()
    cuts = find_cuts(clip)

    temporal = measure_temporal(clip, cuts)
    by_shot = measure_shared_region(clip, shot_starts(cuts), transition_frames(cuts))
    as_one_shot = measure_shared_region(clip)

    assert (temporal["cut_count"], temporal["abrupt_count"]) == (1, 0)
    assert temporal["cut_times"] == [round(clip.time_of(3), 2)]
    assert by_shot["shots"] == 2 and by_shot["sharpness_retention_min"] > 0.9 and by_shot["color_similarity_min"] > 0.9
    assert by_shot["frames_unmatched"] == 0
    # 不分段、全都和第一帧比的话，切过去的那几帧和第一帧没有共同的东西
    assert as_one_shot["frames_unmatched"] >= 1
    assert measure_temporal(clip)["abrupt_count"] >= 1  # 不告诉它哪里切了镜头，切点就会被当成突变


# ---- 两处靠真实视频查出来的毛病：黑边、取样间隔 ----


def boxed(frame: np.ndarray) -> np.ndarray:
    """竖的画面放进横的画框里：左右两边是纯黑的边，中间才是画面。"""
    height, width = frame.shape[:2]
    canvas = np.zeros((height, width * 3, 3), np.uint8)
    canvas[:, width:width * 2] = frame
    return canvas


def test_a_cut_inside_black_bars_is_still_found():
    first, second = boxed(textured_frame(1)), boxed(other_shot())

    # 不去黑边的话，两帧的小图都是「两边黑、中间亮」，看着很像，切点会漏掉
    assert find_cuts(clip_of([first, first, first, second, second, second])) == [Cut(last_before=2, first_after=3)]


def write_video(path, frames, fps: float = 30.0) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_cuts_in_a_long_file_are_found_at_a_fixed_time_step_and_mapped_to_the_sampled_frames(tmp_path):
    # 8 秒的片子，第 5 秒整切镜头。评测只抽 48 帧，隔 5 帧抽一帧；找切点自己隔 2 帧取一帧
    first, second = textured_frame(1), other_shot()
    path = tmp_path / "long.mp4"
    write_video(path, [first] * 150 + [second] * 90)
    clip = read_clip(path)
    assert clip.frame_indexes[1] - clip.frame_indexes[0] == 5

    [cut] = find_cuts_in_file(path, clip)

    assert cut.first_after == cut.last_before + 1  # 换算回评测抽的那些帧里，是挨着的两帧
    assert clip.time_of(cut.last_before) < 5.0 <= clip.time_of(cut.first_after)
    assert shot_starts([cut]) == [0, cut.first_after] and transition_frames([cut]) == set()


def test_a_picture_is_not_a_video_and_has_no_cuts(tmp_path):
    path = tmp_path / "still.png"
    cv2.imwrite(str(path), textured_frame(1))

    assert find_cuts_in_file(path, read_clip(path)) == []
