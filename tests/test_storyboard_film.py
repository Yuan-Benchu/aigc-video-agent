"""分镜的几段视频：相邻两镜接不接得上，以及接成一条文件。不联网，视频是测试里现画的。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.storyboard.film import Ends, FilmError, assemble, check_joins, read_ends, split_at_cuts

LINES = {"min_tone_similarity": 0.3, "max_brightness_jump": 0.15}
WARM, COLD = 15, 110  # 色相：橙黄、蓝


def scene(hue: int, brightness: int = 150, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """一幅整体是一个色调、带点明暗起伏的画面。"""
    width, height = size
    noise = np.random.default_rng(1).integers(-20, 20, (height, width))
    hsv = np.zeros((height, width, 3), np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = np.clip(160 + noise, 0, 255)
    hsv[..., 2] = np.clip(brightness + noise, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def ends_of(first: np.ndarray, last: np.ndarray | None = None, fps: float = 24.0) -> Ends:
    return Ends(first, first if last is None else last, fps)


def write_clip(path: Path, frame: np.ndarray, frames: int, fps: float) -> Path:
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path


def frames_of(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        decoded, frame = capture.read()
        if not decoded:
            break
        frames.append(frame)
    capture.release()
    return frames


# ---- 接不接得上 ----


def test_two_shots_of_the_same_occasion_join():
    [join] = check_joins([(1, ends_of(scene(WARM))), (2, ends_of(scene(WARM, brightness=165)))], LINES)

    assert join["passed"] and (join["from"], join["to"]) == (1, 2)
    assert join["tone_similarity"] > 0.9 and "接得上" in join["words"]


def test_a_warm_shot_followed_by_a_cold_one_is_flagged_for_tone():
    [join] = check_joins([(1, ends_of(scene(WARM))), (2, ends_of(scene(COLD)))], LINES)

    assert not join["passed"] and join["tone_similarity"] < 0.3
    assert "色调差得多" in join["words"] and "亮度" not in join["words"]


def test_a_sudden_jump_in_brightness_is_flagged_even_when_the_tone_is_the_same():
    [join] = check_joins([(1, ends_of(scene(WARM, brightness=60))), (2, ends_of(scene(WARM, brightness=220)))], LINES)

    assert not join["passed"] and join["brightness_jump"] > 0.15
    assert "亮度跳得多" in join["words"] and "色调" not in join["words"]


def test_the_join_looks_at_the_last_frame_before_and_the_first_frame_after():
    # 第一镜开头是冷色、结尾变成暖色；第二镜从头到尾是暖色。接的地方两边都是暖色，接得上。
    first, second = ends_of(scene(COLD), last=scene(WARM)), ends_of(scene(WARM))

    assert check_joins([(1, first), (2, second)], LINES)[0]["passed"]
    assert not check_joins([(2, second), (1, first)], LINES)[0]["passed"]  # 倒过来接：暖色的结尾撞上冷色的开头


def test_every_neighbouring_pair_gets_its_own_result_and_size_differences_are_said():
    clips = [(1, ends_of(scene(WARM))), (2, ends_of(scene(WARM, size=(240, 240)))), (4, ends_of(scene(COLD)))]

    joins = check_joins(clips, LINES)

    assert [(join["from"], join["to"], join["passed"]) for join in joins] == [(1, 2, True), (2, 4, False)]
    assert not joins[0]["same_size"] and "320×240 和 240×240" in joins[0]["words"]
    assert check_joins(clips[:1], LINES) == []  # 只有一镜，没有接的地方


# ---- 接成一条 ----


def test_clips_are_joined_in_order_at_the_size_and_frame_rate_of_the_first(tmp_path):
    first = write_clip(tmp_path / "a.mp4", scene(WARM), frames=10, fps=10)  # 1 秒
    second = write_clip(tmp_path / "b.mp4", scene(COLD, size=(240, 240)), frames=10, fps=20)  # 0.5 秒，方的

    film = assemble([first, second], tmp_path / "film.mp4")

    assert (film["parts"], film["width"], film["height"], film["fps"]) == (2, 320, 240, 10.0)
    assert (film["frames"], film["seconds"]) == (15, 1.5)  # 第二段按时间算是 0.5 秒，在每秒 10 帧的成片里占 5 帧
    assert (film["resized_parts"], film["retimed_parts"], film["has_audio"]) == ([2], [2], False)
    written = frames_of(tmp_path / "film.mp4")
    assert len(written) == 15 and written[0].shape[:2] == (240, 320)
    blue, green, red = written[2][120, 160].astype(int)
    assert red > blue  # 前面是暖色的那一段
    late = written[13]
    assert late[120, 5].max() < 40 and late[120, 315].max() < 40  # 方的那段放进宽画面，左右补了黑边
    blue, green, red = late[120, 160].astype(int)
    assert blue > red  # 中间是冷色的那一段，没有被拉伸成满屏
    assert not list(tmp_path.glob("*.part*"))  # 没留下写到一半的文件


def test_an_odd_sized_first_clip_loses_one_pixel_and_is_not_reported_as_resized(tmp_path):
    first = write_clip(tmp_path / "a.mp4", scene(WARM, size=(321, 241)), frames=4, fps=10)
    second = write_clip(tmp_path / "b.mp4", scene(WARM, size=(321, 241)), frames=4, fps=10)

    film = assemble([first, second], tmp_path / "film.mp4")

    assert (film["width"], film["height"], film["frames"]) == (320, 240, 8)
    assert film["resized_parts"] == [] and film["retimed_parts"] == []


def test_one_clip_is_not_a_film_and_a_broken_clip_leaves_nothing_behind(tmp_path):
    good = write_clip(tmp_path / "a.mp4", scene(WARM), frames=4, fps=10)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")

    with pytest.raises(FilmError, match="至少要有两段"):
        assemble([good], tmp_path / "film.mp4")
    with pytest.raises(FilmError, match="broken.mp4"):
        assemble([good, broken], tmp_path / "film.mp4")
    assert not (tmp_path / "film.mp4").exists() and not list(tmp_path.glob("*.part*"))


def test_reading_the_ends_of_a_clip(tmp_path):
    ends = read_ends(write_clip(tmp_path / "a.mp4", scene(WARM), frames=6, fps=12))

    assert ends.size == (320, 240) and ends.fps == 12.0
    with pytest.raises(FilmError):
        read_ends(tmp_path / "missing.mp4")


# ---- 切：把一条片子按切镜头的位置切开 ----


def write_two_shot_clip(path: Path, first_frames: int, second_frames: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    assert writer.isOpened()
    for frame, count in ((scene(WARM), first_frames), (scene(COLD), second_frames)):
        for _ in range(count):
            writer.write(frame)
    writer.release()
    return path


def test_a_clip_is_split_exactly_where_the_picture_changes(tmp_path):
    video = write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)  # 第 45 帧换画面，是个单数帧

    shots = split_at_cuts(video, tmp_path / "shots")

    assert [(shot["file"], shot["start_frame"], shot["frames"]) for shot in shots] == [("shot_01.mp4", 0, 45), ("shot_02.mp4", 45, 30)]
    assert [(shot["start_seconds"], shot["seconds"]) for shot in shots] == [(0.0, 1.5), (1.5, 1.0)]
    assert len(frames_of(tmp_path / "shots" / "shot_02.mp4")) == 30
    first_frame = cv2.imread(str(tmp_path / "shots" / "shot_02_first.png"))
    blue, green, red = first_frame[120, 160].astype(int)
    assert blue > red  # 第二段的第一帧已经是新画面


def test_split_then_join_gives_back_a_clip_of_the_same_length(tmp_path):
    video = write_two_shot_clip(tmp_path / "two.mp4", first_frames=40, second_frames=20)
    shots = split_at_cuts(video, tmp_path / "shots")

    film = assemble([tmp_path / "shots" / shot["file"] for shot in shots], tmp_path / "again.mp4")

    assert film["frames"] == 60 and film["resized_parts"] == [] and film["retimed_parts"] == []


def test_a_clip_with_no_cut_stays_in_one_piece(tmp_path):
    video = write_clip(tmp_path / "one.mp4", scene(WARM), frames=20, fps=30)

    shots = split_at_cuts(video, tmp_path / "shots")

    assert [(shot["shot"], shot["frames"]) for shot in shots] == [(1, 20)]
    with pytest.raises(FilmError):
        split_at_cuts(tmp_path / "missing.mp4", tmp_path / "nothing")
