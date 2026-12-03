"""画质：糊不糊、太暗太亮没有、是不是灰蒙蒙一片。只看画面本身，不需要参考图，也不认字。

四个数，都是 0 到 1：

- 清晰度（再模糊法，Crete 等 2007 年提出）：把画面再抹糊一次，看它变了多少。
  本来清楚的画面，一抹就丢掉很多细节，变化大；本来就糊的画面，再抹也没什么可丢的，变化小。
  这个办法比的是「自己和抹糊后的自己」，所以不太受画面内容影响，不同的图之间能直接比。
  1 最清楚，真实生成的图一般在 0.6 到 0.8，明显糊的掉到 0.5 以下。
- 亮度：所有像素明暗的平均。接近 0 是几乎全黑。
- 过曝面积：亮到快成纯白的像素占多少。
- 明暗反差：最亮的那 5% 和最暗的那 5% 差多少。很小就是灰蒙蒙一片，或者干脆是张空白图。

另外报一个色彩丰富度（Hasler 和 Süsstrunk 2003 年的算法），只报数不设线：水墨画颜色少不是毛病。

本文件还留着拉普拉斯方差那个老量法（measure_sharpness），视频看「比第一帧掉了多少」时用。
这些都是「技术上有没有坏」的检查，管不了好不好看、手指画对没有，那要靠看图模型（见 adherence.py）。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.media import Clip, pick_evenly, resize_to_side, to_gray

ANALYSIS_SIDE = 512
FRAMES_TO_CHECK = 8
REBLUR_WINDOW = 9  # 再抹糊时用多宽的窗口
NEARLY_WHITE = 0.98  # 亮度到这个数以上算过曝
NEARLY_BLACK = 0.02


def sharpness_of(frame: np.ndarray) -> float:
    gray = to_gray(resize_to_side(frame, ANALYSIS_SIDE))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def measure_sharpness(clip: Clip) -> dict:
    values = [sharpness_of(frame) for frame in clip.frames]
    worst = int(np.argmin(values))
    first = values[0]
    return {
        "mean": round(float(np.mean(values)), 2),
        "min": round(values[worst], 2),
        "worst_frame_time": round(clip.time_of(worst), 2),
        # 最糊的一帧相当于第一帧的几成清楚。1 表示没变糊，0.5 表示清晰度掉了一半
        # 图片只有一帧，没有「前后」可比，记成 None
        "retention": round(values[worst] / first, 3) if first > 0 and len(values) > 1 else None,
    }


def reblur_sharpness(gray: np.ndarray) -> float:
    """再模糊法。横竖两个方向各算一次，取更糊的那个方向。返回 0 到 1，越大越清楚。"""
    image = gray.astype(np.float32)
    blur_scores = []
    for axis, window in ((0, (1, REBLUR_WINDOW)), (1, (REBLUR_WINDOW, 1))):
        blurred = cv2.blur(image, window)  # window 是（宽, 高）：沿这个方向抹
        change = np.abs(np.diff(image, axis=axis))  # 相邻像素差多少，差得多的地方就是边缘
        change_after = np.abs(np.diff(blurred, axis=axis))
        lost = np.maximum(0, change - change_after)  # 抹完以后丢掉了多少
        total = float(change.sum())
        blur_scores.append((total - float(lost.sum())) / total if total > 0 else 1.0)
    return 1.0 - max(blur_scores)


def colorfulness(frame: np.ndarray) -> float:
    blue, green, red = (frame[..., channel].astype(np.float32) for channel in range(3))
    red_green, yellow_blue = red - green, 0.5 * (red + green) - blue
    spread = np.sqrt(red_green.std() ** 2 + yellow_blue.std() ** 2)
    offset = np.sqrt(red_green.mean() ** 2 + yellow_blue.mean() ** 2)
    return float(spread + 0.3 * offset)


def picture_quality_of(frame: np.ndarray) -> dict:
    small = resize_to_side(frame, ANALYSIS_SIDE)
    gray = to_gray(small)
    light = gray.astype(np.float32) / 255
    return {
        "sharpness": reblur_sharpness(gray),
        "brightness": float(light.mean()),
        "overexposed_share": float((light >= NEARLY_WHITE).mean()),
        "underexposed_share": float((light <= NEARLY_BLACK).mean()),
        "contrast": float(np.percentile(light, 95) - np.percentile(light, 5)),
        "colorfulness": colorfulness(small),
    }


def measure_picture_quality(clip: Clip) -> dict:
    """图片就量这一张；视频抽几帧，清晰度看最糊的一帧，亮度和反差看中间水平（片子里偶尔暗一下不算毛病）。"""
    positions = pick_evenly(len(clip.frames), FRAMES_TO_CHECK)
    frames = [picture_quality_of(clip.frames[position]) for position in positions]
    blurriest = int(np.argmin([frame["sharpness"] for frame in frames]))

    def middle(name: str) -> float:
        return round(float(np.median([frame[name] for frame in frames])), 3)

    return {
        "frames_checked": len(frames),
        "sharpness_min": round(frames[blurriest]["sharpness"], 3),
        "blurriest_frame_time": round(clip.time_of(positions[blurriest]), 2),
        "brightness": middle("brightness"),
        "overexposed_share": middle("overexposed_share"),
        "underexposed_share": middle("underexposed_share"),
        "contrast": middle("contrast"),
        "colorfulness": round(float(np.median([frame["colorfulness"] for frame in frames])), 1),
    }
