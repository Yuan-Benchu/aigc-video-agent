"""把图片或视频读成一组画面（帧）。评测的每一项都从这里拿画面。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".gif"})
DEFAULT_MAX_FRAMES = 48  # 视频太长就隔几帧取一帧，最多留这么多帧


class MediaReadError(Exception):
    """文件读不出来：路径不对、格式不认识或文件坏了。"""


@dataclass(frozen=True)
class Clip:
    """一段素材。图片当成只有一帧的视频，后面的代码就不用分两套。"""

    frames: tuple[np.ndarray, ...]  # 每帧是 OpenCV 的 BGR 彩色数组
    frame_indexes: tuple[int, ...]  # 每帧在原视频里是第几帧
    fps: float
    total_frames: int
    is_video: bool

    @property
    def duration_seconds(self) -> float:
        return self.total_frames / self.fps if self.is_video and self.fps > 0 else 0.0

    def time_of(self, position: int) -> float:
        """第 position 个取样帧在原视频里是第几秒。"""
        return self.frame_indexes[position] / self.fps if self.fps > 0 else 0.0

    @property
    def sample_interval_seconds(self) -> float:
        """相邻两个取样帧隔多久。闪烁、光流这些「相邻帧」指标都按这个间隔算。"""
        if len(self.frame_indexes) < 2 or self.fps <= 0:
            return 0.0
        return (self.frame_indexes[1] - self.frame_indexes[0]) / self.fps


def read_image(path: Path) -> np.ndarray:
    # 用 fromfile + imdecode 而不是 imread：Windows 上 imread 读不了中文路径
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError as error:
        raise MediaReadError(f"读不到文件：{path}（{error}）") from error
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise MediaReadError(f"这个文件不是能认的图片：{path}")
    return image


def read_clip(path: Path, max_frames: int = DEFAULT_MAX_FRAMES) -> Clip:
    extension = path.suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return Clip((read_image(path),), (0,), 0.0, 1, is_video=False)
    if extension in VIDEO_EXTENSIONS:
        return _read_video(path, max_frames)
    raise MediaReadError(f"不认识的文件类型：{extension or '没有后缀'}")


def open_video(path: Path) -> cv2.VideoCapture:
    """打开一段视频。打不开的、里面没有画面的，当场报出来。

    只有声音的 mp4，Windows 上 OpenCV 也说打得开，可是一去取帧就再也不回来。看宽是不是 0 就认得出。
    不能看帧数：浏览器录的 webm 没写长度，帧数是个负数，画面好好的。
    """
    capture = cv2.VideoCapture(str(path))
    opened = capture.isOpened()
    if not opened or capture.get(cv2.CAP_PROP_FRAME_WIDTH) <= 0:
        capture.release()
        raise MediaReadError(f"{'视频里没有画面' if opened else '视频打不开'}：{path.name}")
    return capture


def _read_video(path: Path, max_frames: int) -> Clip:
    capture = open_video(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
        announced = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, math.ceil(announced / max_frames)) if announced > 0 else 1
        frames: list[np.ndarray] = []
        indexes: list[int] = []
        index = 0
        while True:
            if not capture.grab():  # grab 只往前走一帧，不解码，跳帧很快
                break
            if index % stride == 0:
                decoded, frame = capture.retrieve()
                if decoded:
                    frames.append(frame)
                    indexes.append(index)
            index += 1
    finally:
        capture.release()
    if not frames:
        raise MediaReadError(f"视频里一帧都读不出来：{path}")
    return Clip(tuple(frames), tuple(indexes), fps, index, is_video=True)


def to_gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def resize_to_side(frame: np.ndarray, longest_side: int) -> np.ndarray:
    """把长边缩到固定大小。先统一大小再算，不同分辨率的素材分数才能互相比。"""
    height, width = frame.shape[:2]
    scale = longest_side / max(height, width)
    if abs(scale - 1.0) < 1e-6:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, size, interpolation=interpolation)


def pick_evenly(count: int, wanted: int) -> list[int]:
    """从 count 个位置里均匀挑 wanted 个（含头尾）。"""
    if count <= wanted:
        return list(range(count))
    return sorted({round(i * (count - 1) / (wanted - 1)) for i in range(wanted)})
