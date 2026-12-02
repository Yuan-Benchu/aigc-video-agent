"""造几条「我们自己知道哪里坏了」的测试视频，用来验证文字评测的指标灵不灵。

思路：评测工具自己也得被检验。拿一张图，写上已知的字，然后人为做出五种情况：
  clean   字完全正常，只有镜头慢慢推近     → 各项应该接近满分
  wobble  字越来越扭（像水波纹）           → 把握度掉、准确率掉
  swap    字中途被换成错别字，中间还闪几下  → 准确率掉、稳定度掉
  blur    画面越来越糊                     → 清晰度掉、后半段读不出字
  melt    字慢慢消失                       → 丢字率上升
如果指标在 clean 上给高分、在另外四条上各自报出对应的问题，说明指标是管用的。

用法：python scripts/make_text_test_clips.py 输入图 输出文件夹 --title 江东周瑜 --subtitle "火烧赤壁 208"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.media import read_image, resize_to_side  # noqa: E402

DEFAULT_FONT = "C:/Windows/Fonts/msyhbd.ttc"  # 微软雅黑粗体；别的系统用 --font 指定一个中文字体
FRAME_COUNT = 48
FPS = 24
OUTPUT_SIDE = 720
WRONG_CHARACTERS = {"瑜": "愉", "壁": "碧", "东": "乐", "8": "3"}  # swap 用的错别字


def draw_texts(image: np.ndarray, title: str, subtitle: str, font_path: str, opacity: float = 1.0) -> np.ndarray:
    height = image.shape[0]
    base = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    alpha = round(255 * opacity)
    title_font = ImageFont.truetype(font_path, round(height * 0.10))
    subtitle_font = ImageFont.truetype(font_path, round(height * 0.065))
    pen.text((height * 0.06, height * 0.06), title, font=title_font, fill=(255, 255, 255, alpha),
             stroke_width=round(height * 0.006), stroke_fill=(120, 20, 20, alpha))
    pen.text((height * 0.06, height * 0.86), subtitle, font=subtitle_font, fill=(255, 230, 120, alpha),
             stroke_width=round(height * 0.005), stroke_fill=(0, 0, 0, alpha))
    merged = Image.alpha_composite(base, layer).convert("RGB")
    return cv2.cvtColor(np.asarray(merged), cv2.COLOR_RGB2BGR)


def zoom(frame: np.ndarray, progress: float) -> np.ndarray:
    """镜头慢慢推近 8%，模拟正常的运镜。"""
    height, width = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0, 1 + 0.08 * progress)
    return cv2.warpAffine(frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def wobble(frame: np.ndarray, progress: float) -> np.ndarray:
    height, width = frame.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    strength = height * 0.02 * progress
    phase = progress * 6 * np.pi
    map_x = grid_x + strength * np.sin(grid_y / (height * 0.03) + phase)
    map_y = grid_y + strength * np.sin(grid_x / (height * 0.04) + phase)
    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def misspell(text: str) -> str:
    return "".join(WRONG_CHARACTERS.get(char, char) for char in text)


def build_frames(kind: str, plain: np.ndarray, title: str, subtitle: str, font_path: str) -> list[np.ndarray]:
    right = draw_texts(plain, title, subtitle, font_path)
    wrong = draw_texts(plain, misspell(title), misspell(subtitle), font_path)
    frames = []
    for number in range(FRAME_COUNT):
        progress = number / (FRAME_COUNT - 1)
        if kind == "clean":
            frame = right
        elif kind == "wobble":
            frame = wobble(right, progress)
        elif kind == "swap":
            flickering = 0.35 <= progress < 0.5 and number % 2 == 0
            frame = wrong if progress >= 0.5 or flickering else right
        elif kind == "blur":
            sigma = 0.01 * plain.shape[0] * progress
            frame = cv2.GaussianBlur(right, (0, 0), sigma) if sigma > 0.1 else right
        elif kind == "melt":
            frame = draw_texts(plain, title, subtitle, font_path, opacity=max(0.0, 1 - 1.6 * progress))
        else:
            raise ValueError(f"不认识的类型：{kind}")
        frames.append(zoom(frame, progress))
    return frames


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"写不了视频：{path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="造五条已知问题的文字测试视频")
    parser.add_argument("image", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--title", default="江东周瑜")
    parser.add_argument("--subtitle", default="火烧赤壁 208")
    parser.add_argument("--font", default=DEFAULT_FONT)
    args = parser.parse_args()

    plain = resize_to_side(read_image(args.image), OUTPUT_SIDE)
    plain = plain[: plain.shape[0] // 2 * 2, : plain.shape[1] // 2 * 2]  # 视频编码要求宽高是偶数
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", draw_texts(plain, args.title, args.subtitle, args.font))[1].tofile(
        str(args.output_dir / "input_with_text.png")
    )
    for kind in ("clean", "wobble", "swap", "blur", "melt"):
        target = args.output_dir / f"text_{kind}.mp4"
        write_video(target, build_frames(kind, plain, args.title, args.subtitle, args.font))
        print("写好了", target)


if __name__ == "__main__":
    main()
