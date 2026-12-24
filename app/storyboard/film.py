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

接：有 ffmpeg 就原样搬，画面一帧不改，声音一起带上（怎么搬、什么时候搬不了，写在 lossless.py 里）。
找不到 ffmpeg 才用 OpenCV 整条逐帧重写：会重新编码，也没有声音（OpenCV 写不了声音轨）。
尺寸和帧率都按第一段来，改现成片子的一段时按原片来；尺寸不一样的缩放后补黑边（不拉伸、不裁）；段和段之间是硬切，不加转场。

切：反过来，把一条现成的片子按切镜头的位置切成几段（split_at_cuts），给出每段的头尾两帧，能原样切出来的另存一个文件。
改片子中间一段时先用它：切开，拿那一段的第一帧去改图、重新出这一段，再和别的段接回去，看接不接得上。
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
from app.evaluation.media import MediaReadError, open_video, resize_to_side, to_gray
from app.evaluation.shots import find_cut_frames
from app.evaluation.thresholds import THRESHOLDS_FILE
from app.storyboard.lossless import PLAYABLE, FilmError, NeedsRewrite, Piece, find_ffmpeg, join, read_spec

CODECS = ("avc1", "mp4v")  # OpenCV 写视频先试浏览器能直接放的 H.264；这台机器写不了就退回 mp4v（下载后用播放器看）
# 不用在浏览器里放的文件一律用 mp4v：有的机器上 OpenCV 的 H.264 编码器会在程序退出的那一刻崩掉
# （实测 10 次里 2 次，文件已经写完，不影响结果）。一直开着的后端不受影响，跑一下就退出的命令行和测试会。
PLAIN_CODECS = ("mp4v",)
FALLBACK_FPS = 24.0  # 有的文件不写帧率
FULL_BRIGHTNESS = 255.0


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


def _open(path: Path) -> cv2.VideoCapture:
    try:
        return open_video(path)
    except MediaReadError as error:
        raise FilmError(str(error)) from error


def _fps_of(path: Path) -> float:
    capture = _open(path)
    try:
        return float(capture.get(cv2.CAP_PROP_FPS)) or FALLBACK_FPS
    finally:
        capture.release()


def _each_frame(path: Path, start: int = 0, stop: int | None = None) -> Iterator[np.ndarray]:
    """一帧一帧往外给，不把整段视频放进内存。"""
    capture = _open(path)
    try:
        index = 0
        while stop is None or index < stop:
            decoded, frame = capture.read()
            if not decoded:
                return
            if index >= start:
                yield frame
            index += 1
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
            words += f"。两段尺寸不一样（{before.size[0]}×{before.size[1]} 和 {after.size[0]}×{after.size[1]}），不重新编码接不到一起"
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


def _redraw(pieces: list[Piece], output: Path, codecs: tuple[str, ...] | None, lead: Path) -> dict:
    """没有 ffmpeg 时的老办法：用 OpenCV 一帧一帧解开再压一遍。画质会有损失，也没有声音。

    codecs 不给就先试 H.264。lead 是尺寸和帧率照哪个文件来。
    """
    model = next(_each_frame(lead), None)
    if model is None:
        raise FilmError(f"视频里一帧都读不出来：{lead.name}")
    fps, (height, width) = _fps_of(lead), model.shape[:2]
    size, total = (width - width % 2, height - height % 2), 0  # H.264 只收偶数的宽高，单数的去掉一个像素
    writer, codec = _open_writer(output, fps, size, codecs)
    resized, retimed = [], []
    try:
        for position, piece in enumerate(pieces, start=1):
            source_fps = _fps_of(piece.path)
            seen = wrote = 0
            for frame in _each_frame(piece.path, piece.start, piece.stop):
                if seen == 0 and frame.shape[:2] != (height, width):
                    resized.append(position)
                seen += 1
                # 这一帧在原来那段里放到第 seen / source_fps 秒为止；成片按自己的帧率，补写到同一个时间点
                due = round(seen / source_fps * fps)
                fitted = _fit(frame, size)
                while wrote < due:
                    writer.write(fitted)
                    wrote += 1
            if seen == 0:
                raise FilmError(f"视频里一帧都读不出来：{piece.path.name}")
            if abs(source_fps - fps) >= 0.01:
                retimed.append(position)
            total += wrote
    finally:
        writer.release()
    return {
        "parts": len(pieces),
        "frames": total,
        "copied_frames": 0,
        "seconds": round(total / fps, 2),
        "fps": round(fps, 2),
        "width": size[0],
        "height": size[1],
        "codec": codec,
        "plays_in_browser": codec == "avc1",
        "has_audio": False,
        "resized_parts": resized,  # 第几段的尺寸和成片不一样、缩放补了黑边
        "retimed_parts": retimed,  # 第几段的帧率和成片不一样、按时间重新取了帧
        "words": f"没有用 ffmpeg，{total} 帧全都重新编码过，也没有声音。",
    }


def assemble(parts: list[Path | Piece], output: Path, codecs: tuple[str, ...] | None = None, *, rewrite: bool = False, like: Path | None = None) -> dict:
    """把几段视频按顺序接成一条 mp4，返回这条片子的基本情况。

    成片的尺寸、帧率照第一段来。like 是改片时的原片：只要还有一段是从它里面拿的，就照它的来。
    有 ffmpeg 就原样搬。有哪一帧非重新编码不可、又没人点头（rewrite），就不接，用 NeedsRewrite 把原因说出来。
    没有 ffmpeg，或者明说了要用哪种编码写（codecs），才用 OpenCV 整条重写。
    """
    if len(parts) < 2:
        raise FilmError("至少要有两段视频，才用得着接成一条")
    pieces = [part if isinstance(part, Piece) else Piece(part) for part in parts]
    lead = like if like in [piece.path for piece in pieces] else pieces[0].path
    ffmpeg = None if codecs else find_ffmpeg()
    waiting = output.with_name(output.stem + ".part" + output.suffix)  # 先写到旁边，写完再改名：不会留下半条片子
    try:
        film = join(ffmpeg, pieces, waiting, rewrite, like=lead) if ffmpeg else _redraw(pieces, waiting, codecs, lead)
        try:
            os.replace(waiting, output)
        except OSError as error:  # Windows 上旧的成片正被别的程序打开着（比如正在播），换不掉
            raise FilmError("旧的成片文件正被占用，换不掉。把正在播的那条停掉，过几秒再接一次") from error
    finally:
        waiting.unlink(missing_ok=True)
    return film


def _save_png(path: Path, frame: np.ndarray) -> None:
    cv2.imencode(".png", frame)[1].tofile(str(path))  # imwrite 写不了中文路径


def _cut_out(ffmpeg: str, path: Path, shots: list[dict], output_dir: Path) -> None:
    """把每一段原样切出来，另存成文件。切不出来的，file 改成 None，why 说为什么。"""
    originals: dict[Path, list[str]] = {}  # 切完都要和原片核对，原片只解开一遍
    for shot in shots:
        piece = Piece(path, shot["start_frame"], shot["start_frame"] + shot["frames"])
        try:
            film = join(ffmpeg, [piece], output_dir / shot["file"], originals=originals)
            shot |= {"lossless": True, "plays_in_browser": film["plays_in_browser"], "why": ""}
        except NeedsRewrite as error:
            why = "；".join(why for _, why in error.reasons)
            shot |= {"file": None, "lossless": False, "plays_in_browser": read_spec(ffmpeg, path).codec in PLAYABLE, "why": why}


def split_at_cuts(path: Path, output_dir: Path, codecs: tuple[str, ...] | None = None) -> list[dict]:
    """把一条片子按切镜头的位置切成几段，每段的第一帧、最后一帧各存一张 png。正在换画面的那几帧（叠化、快速过渡）算在前一段里。

    能原样切出来的，连声音一起存成 shot_01.mp4 这样的文件。切口不在关键帧上的不偷偷重新编码：file 是 None，why 说为什么。
    没有 ffmpeg 才用 OpenCV 把每一段重写一遍，没有声音。这时 codecs 不给就用 mp4v：切出来的段一般是拿去再接的；
    页面上要直接放，才传 CODECS 先试 H.264。
    """
    capture = _open(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or FALLBACK_FPS
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    ffmpeg = find_ffmpeg()
    starts = [0] + [after for _, after in find_cut_frames(path, fps, total)]
    output_dir.mkdir(parents=True, exist_ok=True)
    shots, writer, last = [], None, None
    try:
        for index, frame in enumerate(_each_frame(path)):
            if len(shots) < len(starts) and index == starts[len(shots)]:
                if shots:
                    _save_png(output_dir / shots[-1]["last_frame"], last)
                name = f"shot_{len(shots) + 1:02d}"
                shots.append({"shot": len(shots) + 1, "file": f"{name}.mp4", "first_frame": f"{name}_first.png", "last_frame": f"{name}_last.png",
                              "start_frame": index, "frames": 0, "fps": round(fps, 3)})
                _save_png(output_dir / shots[-1]["first_frame"], frame)
                if ffmpeg is None:
                    if writer is not None:
                        writer.release()
                    height, width = frame.shape[:2]
                    size = (width - width % 2, height - height % 2)
                    writer, codec = _open_writer(output_dir / shots[-1]["file"], fps, size, codecs or PLAIN_CODECS)
                    shots[-1] |= {"lossless": False, "plays_in_browser": codec == "avc1", "why": "没有用 ffmpeg，是重新编码出来的，没有声音"}
            if writer is not None:
                writer.write(_fit(frame, size))
            shots[-1]["frames"] += 1
            last = frame
    finally:
        if writer is not None:
            writer.release()
    if not shots:
        raise FilmError(f"视频里一帧都读不出来：{path.name}")
    _save_png(output_dir / shots[-1]["last_frame"], last)
    for shot in shots:
        shot["start_seconds"] = round(shot["start_frame"] / fps, 2)
        shot["seconds"] = round(shot["frames"] / fps, 2)
    if ffmpeg is not None:
        _cut_out(ffmpeg, path, shots, output_dir)
    return shots
