"""字号阶梯：回答「视频里多大的字会坏」。

思路（先测量具，再测模型）：
1. 造一张首帧：同一张背景上，把内容已知的字按几档像素高度画上去，分两种载体：
   画在包装盒上的字（商品上的字）、压在画面底部的字（字幕）。字是程序画的，首帧里一定是对的。
2. 造一条「干净」的对照视频：只把首帧慢慢推近，字没有任何损坏。
   先拿它跑一遍认字程序。哪一档连干净的字都读不准，这一档就超出了量具的量程，不能拿它下结论。
3. 拿首帧去做图生视频。视频里某一档的字读错了、扭了，而对照视频里同一档读得对，
   那就只能是生视频这一步造成的。

用法：
    python scripts/make_text_ladder.py make 背景图 输出文件夹
    python scripts/make_text_ladder.py report 输出文件夹/ladder.json 视频1 [视频2 ...] --out 表.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.media import read_clip, read_image  # noqa: E402
from app.evaluation.text import build_rapidocr_engine, measure_text, with_edge_retry  # noqa: E402
from make_text_test_clips import write_video, zoom  # noqa: E402

FRAME_SIZE = (832, 480)  # 万相 480P、16:9 的出片尺寸
BOX = (56, 36, 496, 400)  # 包装盒正面：左、上、右、下
BOX_FONT = "C:/Windows/Fonts/msyh.ttc"  # 包装上的小字一般是常规粗细
CAPTION_FONT = "C:/Windows/Fonts/msyhbd.ttc"
CLEAN_FRAMES = 48
# （字高，像素；写什么）。每一档的字都不一样，读到哪一串就知道是哪一档
ON_PRODUCT = [
    (48, "净白洗衣液"),
    (36, "深层去渍配方"),
    (24, "天然植物萃取"),
    (16, "一瓶可洗六十次"),
    (12, "请放在儿童拿不到的地方"),
    (8, "生产日期见瓶底保质期三年"),
    (6, "本品不可食用如误入眼请冲洗"),
]
CAPTIONS = [(28, "今天的衣服真干净"), (14, "广告画面仅供参考")]


def fit_background(image: np.ndarray) -> Image.Image:
    """把背景图裁成出片的比例再缩到出片的大小。"""
    width, height = FRAME_SIZE
    source = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    scale = max(width / source.width, height / source.height)
    source = source.resize((round(source.width * scale), round(source.height * scale)), Image.LANCZOS)
    left, top = (source.width - width) // 2, (source.height - height) // 2
    return source.crop((left, top, left + width, top + height))


def draw_ladder(background: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    canvas = fit_background(background)
    pen = ImageDraw.Draw(canvas)
    left, top, right, bottom = BOX
    pen.rounded_rectangle(BOX, radius=14, fill=(250, 250, 246), outline=(40, 70, 130), width=3)
    targets, y = [], top + 18
    for size, text in ON_PRODUCT:
        pen.text((left + 24, y), text, font=ImageFont.truetype(BOX_FONT, size), fill=(25, 45, 95))
        targets.append({"text": text, "pixel_height": size, "carrier": "商品上的字"})
        y += round(size * 1.45) + 6
    assert y < bottom, "包装盒放不下这么多行字"
    y = FRAME_SIZE[1] - 78
    for size, text in CAPTIONS:
        font = ImageFont.truetype(CAPTION_FONT, size)
        x = (FRAME_SIZE[0] - pen.textlength(text, font=font)) / 2
        pen.text((x, y), text, font=font, fill=(255, 255, 255), stroke_width=max(1, size // 12), stroke_fill=(0, 0, 0))
        targets.append({"text": text, "pixel_height": size, "carrier": "字幕"})
        y += round(size * 1.45)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR), targets


def make(args: argparse.Namespace) -> None:
    frame, targets = draw_ladder(read_image(args.background))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    first_frame = args.output_dir / "ladder_first_frame.png"
    cv2.imencode(".png", frame)[1].tofile(str(first_frame))
    clean = args.output_dir / "ladder_clean.mp4"
    write_video(clean, [zoom(frame, number / (CLEAN_FRAMES - 1)) for number in range(CLEAN_FRAMES)])
    spec = {"frame_height": FRAME_SIZE[1], "first_frame": first_frame.name, "clean_video": clean.name, "targets": targets}
    (args.output_dir / "ladder.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"首帧 {first_frame}，对照视频 {clean}，一共 {len(targets)} 档字")


def measure(video: Path, spec: dict, first_frame: np.ndarray, engine) -> list[dict]:
    clip = read_clip(video)
    scale = clip.frames[0].shape[0] / spec["frame_height"]  # 出片比首帧大或小时，字高跟着变
    result = measure_text(clip, [target["text"] for target in spec["targets"]], engine, reference_image=first_frame)
    rows = []
    for target, measured in zip(spec["targets"], result["targets"]):
        seen = list(dict.fromkeys(step["observed"] or "（没读到）" for step in measured["trace"]))
        rows.append({**target, "pixel_height_in_video": round(target["pixel_height"] * scale, 1), **measured, "seen": seen})
    return rows


def show(value) -> str:
    return "—" if value is None else str(value)


def table(name: str, rows: list[dict]) -> list[str]:
    lines = [
        f"### {name}",
        "",
        "| 载体 | 字高（像素） | 应该是 | 字符准确率 | 每帧全对的比例 | 没读到的帧占比 | 相邻帧读得一样的比例 | 字形保持（最差一帧） | 第一次读错在第几秒 | 逐帧读到过的 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        seen = " / ".join(row["seen"][:3]) + ("……" if len(row["seen"]) > 3 else "")
        cells = [row["carrier"], row["pixel_height_in_video"], row["text"], row["char_accuracy"], row["exact_rate"],
                 row["missing_rate"], show(row["tts"]), show(row["glyph_similarity_min"]), show(row["first_wrong_time"]), seen]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return lines + [""]


def report(args: argparse.Namespace) -> None:
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    first_frame = read_image(args.spec.parent / spec["first_frame"])
    engine = with_edge_retry(build_rapidocr_engine())
    lines, everything = [], {}
    for video in [args.spec.parent / spec["clean_video"], *args.videos]:
        rows = measure(video, spec, first_frame, engine)
        everything[video.name] = rows
        lines += table(video.name, rows)
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(everything, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="字号阶梯：多大的字在视频里会坏")
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("make", help="造首帧和干净的对照视频")
    making.add_argument("background", type=Path)
    making.add_argument("output_dir", type=Path)
    making.set_defaults(run=make)
    reporting = commands.add_parser("report", help="量对照视频和生成的视频，出一张按字高分档的表")
    reporting.add_argument("spec", type=Path)
    reporting.add_argument("videos", type=Path, nargs="*")
    reporting.add_argument("--out", type=Path)
    reporting.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
