"""评测测试共用的小工具：造画面、造假的认字程序。全部在内存里做，不读写文件、不联网。"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import Clip
from app.evaluation.text import OcrBox

FRAME_SIZE = 240
FPS = 24.0


def clip_of(frames: list[np.ndarray]) -> Clip:
    return Clip(tuple(frames), tuple(range(len(frames))), FPS, len(frames), is_video=len(frames) > 1)


def textured_frame(seed: int = 0) -> np.ndarray:
    """一张有很多角和线条的图：特征点算法、光流、清晰度都需要画面里有东西可看。"""
    rng = np.random.default_rng(seed)
    frame = np.full((FRAME_SIZE, FRAME_SIZE, 3), 90, dtype=np.uint8)
    for _ in range(40):
        left, top = (int(value) for value in rng.integers(0, FRAME_SIZE - 30, size=2))
        width, height = (int(value) for value in rng.integers(8, 30, size=2))
        color = tuple(int(value) for value in rng.integers(0, 255, size=3))
        cv2.rectangle(frame, (left, top), (left + width, top + height), color, -1)
    return frame


def shifted(frame: np.ndarray, pixels: int) -> np.ndarray:
    matrix = np.float32([[1, 0, pixels], [0, 1, 0]])
    return cv2.warpAffine(frame, matrix, frame.shape[1::-1], borderMode=cv2.BORDER_REFLECT)


def pushed_in(frame: np.ndarray, zoom: float) -> np.ndarray:
    """镜头推近：只留中间那一块，再放大回原来的大小。"""
    size = frame.shape[0]
    kept = round(size / zoom)
    start = (size - kept) // 2
    middle = frame[start : start + kept, start : start + kept]
    return cv2.resize(middle, (size, size), interpolation=cv2.INTER_CUBIC)


def wavy(frame: np.ndarray, strength: float) -> np.ndarray:
    """把画面扭成水波纹：每一行左右错开的量不一样，直线变成波浪线。"""
    height, width = frame.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x = grid_x + strength * np.sin(grid_y / 6)
    map_y = grid_y + strength * np.sin(grid_x / 7)
    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def box(text: str, confidence: float = 0.95, left: float = 20, top: float = 20, width: float = 100, height: float = 30.0) -> OcrBox:
    corners = ((left, top), (left + width, top), (left + width, top + height), (left, top + height))
    return OcrBox(text, confidence, corners)


def numbered_frames(count: int) -> list[np.ndarray]:
    """每帧左上角第一个像素写上自己的序号，假认字程序靠它知道现在读的是第几帧。"""
    frames = []
    for number in range(count):
        frame = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
        frame[0, 0, 0] = number
        frames.append(frame)
    return frames


def scripted_engine(script: list[list[OcrBox]]):
    """假的认字程序：第 n 帧就返回 script[n]。测的是我们自己的计算，不是认字模型。"""

    def read(frame: np.ndarray) -> list[OcrBox]:
        return script[int(frame[0, 0, 0])]

    return read
