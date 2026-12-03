"""把每一镜的视频接成一条，并检查相邻两镜接不接得上。

为什么要查「接不接得上」：每一镜是分开生成的，各有各的首帧和 seed。单看每一段都没毛病，
接在一起可能一眼穿帮：上一镜是黄昏暖色，下一镜突然变成冷色；或者突然亮了一大截。
改片子中间的一段也是这一步：重出一镜以后，要看它和前一镜、后一镜还接不接得上。

怎么查：取前一镜的最后一帧和后一镜的第一帧，量两样：
- 色调像不像：比色相和饱和度的直方图（和 alignment.py 里的 color_similarity 是同一个算法），1 是一样，0 是不相干。
- 亮度跳了多少：两帧平均亮度的差，占满量程的几分之几。
两镜本来就该是不同的画面（景别、角度都换了），所以不比构图、不比清晰度，只看像不像同一个场合。

线是起步值（thresholds.json 的 joins），拿 7 条真实视频量出来的：同一张图出的两段互相接，
色调相似度是 0.64 到 0.99；7 条两两互接（42 种接法）的中位数是 0.07，其中同一句提示词让两个型号各出的两段只有 0.04。
靠不住的地方：内容不相干的两段碰巧色调接近也有 0.46；同一条片子里从全身切到特写会掉到 0.24。
所以这一项只是提醒人去看一眼，不拿它判不过。

切：反过来，把一条现成的片子按切镜头的位置切成几段（split_at_cuts），每段另存一个文件和它的第一帧。
改片子中间一段时先用它：切开，拿那一段的第一帧去改图、重新出这一段，再和别的段接回去，看接不接得上。

合成：尺寸和帧率都按第一段来。尺寸不一样的缩放后补黑边（不拉伸、不裁），帧率不一样的按时间取最近的一帧。
只接画面，不带声音（OpenCV 写不了声音轨）；段和段之间是硬切，不加转场。
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.evaluation.alignment import ANALYSIS_SIDE, color_similarity
from app.evaluation.media import resize_to_side, to_gray
from app.evaluation.shots import find_cut_frames
from app.evaluation.thresholds import THRESHOLDS_FILE

CODECS = ("avc1", "mp4v")  # 先试浏览器能直接放的 H.264；这台机器写不了就退回 mp4v（下载后用播放器看）
# 不用在浏览器里放的文件一律用 mp4v：有的机器上 OpenCV 的 H.264 编码器会在程序退出的那一刻崩掉
# （实测 10 次里 2 次，文件已经写完，不影响结果）。一直开着的后端不受影响，跑一下就退出的命令行和测试会。
PLAIN_CODECS = ("mp4v",)
FALLBACK_FPS = 24.0  # 有的文件不写帧率
FULL_BRIGHTNESS = 255.0


class FilmError(Exception):
    """接不成：原因写给页面上的人看。"""


@dataclass(frozen=True)
class Ends:
    """一段视频的头和尾：接的时候只用得着这两帧。"""

    first: np.ndarray
    last: np.ndarray
    fps: float

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.first.shape[:2]
        return width, height


def load_join_lines(path: Path = THRESHOLDS_FILE) -> dict[str, float]:
    lines = json.loads(path.read_text(encoding="utf-8"))["joins"]
    return {"min_tone_similarity": float(lines["min_tone_similarity"]), "max_brightness_jump": float(lines["max_brightness_jump"])}


def _fps_of(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    try:
        return float(capture.get(cv2.CAP_PROP_FPS)) or FALLBACK_FPS
    finally:
        capture.release()


def _each_frame(path: Path) -> Iterator[np.ndarray]:
    """一帧一帧往外给，不把整段视频放进内存。"""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise FilmError(f"视频打不开：{path.name}")
        while True:
            decoded, frame = capture.read()
            if not decoded:
                return
            yield frame
    finally:
        capture.release()


def read_ends(path: Path) -> Ends:
    first = last = None
    for frame in _each_frame(path):
        if first is None:
            first = frame
        last = frame
    if first is None:
        raise FilmError(f"视频里一帧都读不出来：{path.name}")
    return Ends(first, last, _fps_of(path))


def _tone_and_brightness(before: np.ndarray, after: np.ndarray) -> tuple[float, float]:
    before, after = resize_to_side(before, ANALYSIS_SIDE), resize_to_side(after, ANALYSIS_SIDE)
    jump = abs(float(to_gray(before).mean()) - float(to_gray(after).mean())) / FULL_BRIGHTNESS
    return color_similarity(before, after), jump


def check_joins(clips: list[tuple[int, Ends]], lines: dict[str, float] | None = None) -> list[dict]:
    """clips 是按顺序排好的（镜头号，这一镜视频的头尾）。每两个挨着的出一条结果。"""
    lines = lines or load_join_lines()
    joins = []
    for (before_index, before), (after_index, after) in zip(clips, clips[1:]):
        tone, jump = _tone_and_brightness(before.last, after.first)
        problems = []
        if tone < lines["min_tone_similarity"]:
            problems.append(f"色调差得多（相似度 {tone:.2f}，低于 {lines['min_tone_similarity']}）")
        if jump > lines["max_brightness_jump"]:
            problems.append(f"亮度跳得多（差 {jump:.2f}，高于 {lines['max_brightness_jump']}）")
        name = f"镜头 {before_index} → {after_index}"
        words = f"{name}：可能接不上，{'，'.join(problems)}" if problems else f"{name}：接得上（色调相似度 {tone:.2f}，亮度差 {jump:.2f}）"
        if before.size != after.size:
            words += f"。两段尺寸不一样（{before.size[0]}×{before.size[1]} 和 {after.size[0]}×{after.size[1]}），接成一条时会缩放并补黑边"
        joins.append({
            "from": before_index,
            "to": after_index,
            "tone_similarity": round(tone, 3),
            "brightness_jump": round(jump, 3),
            "same_size": before.size == after.size,
            "same_fps": abs(before.fps - after.fps) < 0.01,
            "passed": not problems,
            "words": words,
        })
    return joins


def _fit(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """把一帧放进目标尺寸里：等比缩放，四周补黑边，不拉伸、不裁掉东西。"""
    width, height = size
    frame_height, frame_width = frame.shape[:2]
    if (frame_width, frame_height) == size:
        return frame
    scale = min(width / frame_width, height / frame_height)
    new_width, new_height = min(width, max(1, round(frame_width * scale))), min(height, max(1, round(frame_height * scale)))
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (width - new_width) // 2, (height - new_height) // 2
    return cv2.copyMakeBorder(resized, top, height - new_height - top, left, width - new_width - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _open_writer(path: Path, fps: float, size: tuple[int, int], codecs: tuple[str, ...] | None = None) -> tuple[cv2.VideoWriter, str]:
    for codec in codecs or CODECS:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise FilmError("这台机器写不了 mp4 视频")


def assemble(paths: list[Path], output: Path, codecs: tuple[str, ...] | None = None) -> dict:
    """把几段视频按顺序接成一条 mp4，返回这条片子的基本情况。codecs 不给就先试 H.264。"""
    if len(paths) < 2:
        raise FilmError("至少要有两段视频，才用得着接成一条")
    fps = _fps_of(paths[0])
    part = output.with_name(output.stem + ".part" + output.suffix)  # 先写到旁边，写完再改名：不会留下半条片子
    writer, codec, size, first_size, total = None, "", (0, 0), (0, 0), 0
    resized, retimed = [], []
    try:
        for position, path in enumerate(paths, start=1):
            source_fps = _fps_of(path)
            seen = wrote = 0
            for frame in _each_frame(path):
                if writer is None:
                    height, width = frame.shape[:2]
                    first_size = (width, height)
                    size = (width - width % 2, height - height % 2)  # H.264 只收偶数的宽高，单数的去掉一个像素
                    writer, codec = _open_writer(part, fps, size, codecs)
                if seen == 0 and (frame.shape[1], frame.shape[0]) != first_size:
                    resized.append(position)
                seen += 1
                # 这一帧在原来那段里放到第 seen / source_fps 秒为止；成片按自己的帧率，补写到同一个时间点
                due = round(seen / source_fps * fps)
                fitted = _fit(frame, size)
                while wrote < due:
                    writer.write(fitted)
                    wrote += 1
            if seen == 0:
                raise FilmError(f"视频里一帧都读不出来：{path.name}")
            if abs(source_fps - fps) >= 0.01:
                retimed.append(position)
            total += wrote
    except BaseException:
        if writer is not None:
            writer.release()
        part.unlink(missing_ok=True)
        raise
    writer.release()
    try:
        os.replace(part, output)
    except OSError as error:  # Windows 上旧的成片正被别的程序打开着（比如正在播），换不掉
        part.unlink(missing_ok=True)
        raise FilmError("旧的成片文件正被占用，换不掉。把正在播的那条停掉，过几秒再接一次") from error
    return {
        "parts": len(paths),
        "frames": total,
        "seconds": round(total / fps, 2),
        "fps": round(fps, 2),
        "width": size[0],
        "height": size[1],
        "codec": codec,
        "plays_in_browser": codec == "avc1",
        "has_audio": False,
        "resized_parts": resized,  # 第几段的尺寸和第一段不一样、缩放补了黑边
        "retimed_parts": retimed,  # 第几段的帧率和第一段不一样、按时间重新取了帧
    }


def split_at_cuts(path: Path, output_dir: Path, codecs: tuple[str, ...] | None = None) -> list[dict]:
    """把一条片子按切镜头的位置切成几段。每段存成 shot_01.mp4 这样的文件，第一帧另存一张 png。

    正在换画面的那几帧（叠化、快速过渡）算在前一段里。只切画面，不带声音。
    codecs 不给就用 mp4v：切出来的段一般是拿去再接的。页面上要直接放，才传 CODECS 先试 H.264。
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise FilmError(f"视频打不开：{path.name}")
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or FALLBACK_FPS
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    starts = [0] + [after for _, after in find_cut_frames(path, fps, total)]
    output_dir.mkdir(parents=True, exist_ok=True)
    shots, writer, number = [], None, 0
    try:
        for index, frame in enumerate(_each_frame(path)):
            if number < len(starts) and index == starts[number]:
                if writer is not None:
                    writer.release()
                number += 1
                height, width = frame.shape[:2]
                size = (width - width % 2, height - height % 2)
                clip_path, image_path = output_dir / f"shot_{number:02d}.mp4", output_dir / f"shot_{number:02d}_first.png"
                writer, codec = _open_writer(clip_path, fps, size, codecs or PLAIN_CODECS)
                cv2.imencode(".png", frame)[1].tofile(str(image_path))  # imwrite 写不了中文路径
                shots.append({"shot": number, "file": clip_path.name, "first_frame": image_path.name, "start_frame": index, "frames": 0, "plays_in_browser": codec == "avc1"})
            writer.write(_fit(frame, size))
            shots[-1]["frames"] += 1
    finally:
        if writer is not None:
            writer.release()
    if not shots:
        raise FilmError(f"视频里一帧都读不出来：{path.name}")
    for shot in shots:
        shot["start_seconds"] = round(shot["start_frame"] / fps, 2)
        shot["seconds"] = round(shot["frames"] / fps, 2)
    return shots
