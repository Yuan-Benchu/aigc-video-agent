"""视频（或图片）里的字对不对、稳不稳、样子坏没坏。

做法：隔几帧抽一帧，每帧交给认字程序（OCR），得到「读到了什么字、有几成把握、字在哪个框里」。
然后针对每一串「应该出现的字」（目标字）算几个数：

- 字符准确率 char_accuracy：每帧读到的字和目标字对了几成，再取平均；没读到的帧记 0 分，照样算进平均。
  回答「写对了没有」。（算法照 ViTeX-Bench 的 CharAcc；「没读到记 0」照 TextVBench 的 spatial fidelity）
- 全对率 exact_rate：一个字都不差的帧占多少。（ViTeX-Bench 的 SeqAcc，前后多读出来的字不算错）
- 数字写对率 number_rate：找到这串字的帧里，数字连标点一起一个不差的占多少。上面两个比字时不看标点，
  7.9 元写成 79 元看不出来，所以单独查。目标字里没有数字就不算。这一项是自己加的。
- 丢字率 missing_rate：根本找不到这串字的帧占多少。
- 稳定度 stability：相邻两帧都找到字时，读到的字像几成。回答「字有没有一会儿一个样」。
- 相邻帧一致率 tts：相邻两帧读到的字一模一样的占多少。（ViTeX-Bench 的 TTS）
- 时间保真 temporal_fidelity：和稳定度一样比相邻帧，但有一帧没找到字就记 0。（TextVBench 的 temporal fidelity）
- 文字总分 text_v_score：字符准确率和时间保真的调和平均乘 100，有一个是 0 就是 0。（TextVBench 的 TextVScore。
  它用看图模型帮忙认「哪个框是哪串目标字」，这里是自己按相似度找的，所以只是同一个公式，不能和它的榜单比）
- 字形保持 glyph_similarity：把字抠出来拉正，和参考的字比样子（见 glyph.py）。回答「字扭没扭」。
  这是这个项目自己的简化办法。公开评测里判字形的是专门的模型：VidScribe 用结构检查模型 TextPecker 找笔画畸形，
  另用光流对齐后相邻帧文字小块的 LPIPS 看外观稳不稳。
- 把握度 confidence：认字程序自己打的分。只是旁证：认字程序为了认得出各种字体，对笔画小错很宽容
  （TextVerifier 论文实测，拿把握度找错字的准头很差），所以另外有字形保持那一项。
- 抖动 jitter：字框中心的「加速度」。镜头平稳移动时字框匀速走，加速度接近 0；字在乱抖就大。
  这一项是自己加的，没找到公开评测里的同类指标。
- 多余字占比 extra_text_ratio：读到的字里有多少不属于任何目标字，用来抓模型乱加字。（TextVBench 的 ExtraTextRatio）

准确率和稳定度必须一起看：一直稳定地写成错字，稳定度是满分，准确率却很低。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from app.evaluation.glyph import crop_width_for, glyph_similarity, rectify
from app.evaluation.media import Clip, pick_evenly
from app.evaluation.text_matching import NUMBER, normalize, string_similarity, target_similarity, wrong_numbers

Corners = tuple[tuple[float, float], ...]  # 左上、右上、右下、左下
OcrEngine = Callable[[np.ndarray], list["OcrBox"]]

FRAMES_TO_READ = 16
MIN_CONFIDENCE = 0.5  # 把握低于这个数的框当作没读到
FOUND_SIMILARITY = 0.5  # 对了不到一半就算这一帧没找到这串字（ViTeX-Bench 用的线）
REFERENCE_MIN_CONFIDENCE = 0.8  # 从输入图里自动找目标字时，只收读得很有把握的
REFERENCE_MIN_LENGTH = 2
# 平台自己盖的水印不是模型写的字，不算进「多余字」，也不当成要检查的目标字
WATERMARK_TEXTS = ("ai生成",)
EDGE_PADDING_SHARE = 0.15  # 补边的宽度占画面短边的几成
EDGE_TOUCH_PIXELS = 2  # 字框离画面边缘不到这么多像素，就算被边缘切到了


@dataclass(frozen=True)
class OcrBox:
    text: str
    confidence: float
    corners: Corners

    @property
    def center(self) -> tuple[float, float]:
        xs, ys = zip(*self.corners)
        return sum(xs) / len(xs), sum(ys) / len(ys)


@dataclass(frozen=True)
class _Sighting:
    """某一帧里，某串目标字的读取结果。"""

    similarity: float
    observed: str
    confidence: float | None
    corners: Corners | None  # 目标字落在单独一个框里才有；几个框拼出来的没有
    used_boxes: tuple[int, ...]

    @property
    def found(self) -> bool:
        return self.similarity >= FOUND_SIMILARITY


def build_rapidocr_engine() -> OcrEngine:
    """RapidOCR：百度 PP-OCR 模型的 ONNX 版，只用 CPU，一帧零点几秒。用到时才加载。"""
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()

    def read(frame: np.ndarray) -> list[OcrBox]:
        found, _ = engine(frame)
        return [
            OcrBox(text, float(confidence), tuple((float(x), float(y)) for x, y in points))
            for points, text, confidence in found or []
        ]

    return with_edge_retry(read)


def with_edge_retry(read: OcrEngine) -> OcrEngine:
    """一帧什么都没读到时，四周补一圈边再读一次。

    字顶到画面边缘时（比如镜头推近，字越来越大），找字的模型常常整串漏掉；
    补一圈边、让字离开边缘就能读到。补边用的是把边上的像素往外拉，不会凭空多出字。
    读到的框的位置要减掉补上的边，换回原图里的位置。
    """

    def read_with_retry(frame: np.ndarray) -> list[OcrBox]:
        boxes = read(frame)
        if boxes:
            return boxes
        margin = int(min(frame.shape[:2]) * EDGE_PADDING_SHARE)
        padded = cv2.copyMakeBorder(frame, margin, margin, margin, margin, cv2.BORDER_REPLICATE)
        return [
            OcrBox(box.text, box.confidence, tuple((x - margin, y - margin) for x, y in box.corners))
            for box in read(padded)
        ]

    return read_with_retry


def read_reference_texts(engine: OcrEngine, image: np.ndarray) -> list[str]:
    """图生视频没说要检查什么字时，就看输入图里本来有哪些字，后面检查它们还在不在。"""
    return [
        box.text
        for box in engine(image)
        if box.confidence >= REFERENCE_MIN_CONFIDENCE
        and len(normalize(box.text)) >= REFERENCE_MIN_LENGTH
        and not is_watermark(box.text)
    ]


def measure_text(
    clip: Clip,
    targets: list[str],
    engine: OcrEngine,
    *,
    reference_image: np.ndarray | None = None,
    frames_to_read: int = FRAMES_TO_READ,
) -> dict:
    positions = pick_evenly(len(clip.frames), frames_to_read)
    frames = [clip.frames[position] for position in positions]
    frames_boxes = [_confident(engine(frame)) for frame in frames]
    times = [round(clip.time_of(position), 2) for position in positions]

    if not targets:
        seen = [normalize("".join(box.text for box in boxes)) for boxes in frames_boxes]
        return {"targets": [], "frames_read": len(positions), "text_seen": _dedupe(seen)}

    reference_boxes = _confident(engine(reference_image)) if reference_image is not None else []
    diagonal = float(np.hypot(*frames[0].shape[:2]))
    per_target = []
    used_per_frame: list[set[int]] = [set() for _ in positions]
    for target in targets:
        wanted = normalize(target)
        sightings = [_look_for(wanted, boxes) for boxes in frames_boxes]
        for used, sighting in zip(used_per_frame, sightings):
            if sighting.found:
                used.update(sighting.used_boxes)
        numbers_right = [not wrong_numbers(target, [box.text for box in boxes]) for boxes in frames_boxes]
        summary = _summarize(target, sightings, numbers_right, times, diagonal)
        summary.update(_glyph_scores(wanted, sightings, frames, reference_image, reference_boxes))
        per_target.append(summary)

    return {
        "targets": per_target,
        "frames_read": len(positions),
        "extra_text_ratio": _extra_text_ratio(frames_boxes, used_per_frame),
    }


def is_watermark(text: str) -> bool:
    """水印字小，常常只读出一部分（「生成」），所以读到水印的一段也算水印。"""
    seen = normalize(text)
    return len(seen) >= 2 and any(seen in mark for mark in WATERMARK_TEXTS)


def _confident(boxes: list[OcrBox]) -> list[OcrBox]:
    return [
        box
        for box in boxes
        if box.confidence >= MIN_CONFIDENCE and not is_watermark(box.text)
    ]


def _look_for(target: str, boxes: list[OcrBox]) -> _Sighting:
    best = _Sighting(0.0, "", None, None, ())
    for number, box in enumerate(boxes):
        observed = normalize(box.text)
        similarity = target_similarity(target, observed)
        if similarity > best.similarity:
            best = _Sighting(similarity, observed, box.confidence, box.corners, (number,))
    if best.similarity < 1.0 and len(boxes) > 1:
        # 一串字被拆成几个框时，按从上到下、从左到右接起来再比一次
        order = sorted(range(len(boxes)), key=lambda n: (round(boxes[n].center[1] / 20), boxes[n].center[0]))
        joined = normalize("".join(boxes[number].text for number in order))
        similarity = target_similarity(target, joined)
        if similarity > best.similarity:
            confidence = float(np.mean([box.confidence for box in boxes]))
            best = _Sighting(similarity, joined, confidence, None, tuple(order))
    return best


def _summarize(target: str, sightings: list[_Sighting], numbers_right: list[bool], times: list[float], diagonal: float) -> dict:
    similarities = [sighting.similarity for sighting in sightings]
    exact = [value == 1.0 and right for value, right in zip(similarities, numbers_right)]
    numbers = [right for sighting, right in zip(sightings, numbers_right) if sighting.found] if NUMBER.search(target) else []
    pair_scores, changes = [], 0
    for earlier, later in zip(sightings, sightings[1:]):
        if earlier.found and later.found:
            pair_scores.append(string_similarity(earlier.observed, later.observed))
            changes += earlier.observed != later.observed
    confidences = [s.confidence for s in sightings if s.found and s.confidence is not None]
    accuracy = float(np.mean(similarities))
    fidelity = _temporal_fidelity(sightings, accuracy)
    first_wrong = next((time for time, right in zip(times, exact) if not right), None)
    return {
        "target": target,
        "char_accuracy": round(accuracy, 3),
        "exact_rate": round(float(np.mean(exact)), 3),
        "number_rate": round(float(np.mean(numbers)), 3) if numbers else None,
        "missing_rate": round(float(np.mean([not sighting.found for sighting in sightings])), 3),
        # 只有一帧（图片）或相邻两帧没同时找到字时，稳定度没法算，记成 None
        "stability": round(float(np.mean(pair_scores)), 3) if pair_scores else None,
        "text_changes": changes,
        "tts": _identical_pair_rate(sightings),
        "temporal_fidelity": round(fidelity, 3),
        "text_v_score": round(200 * accuracy * fidelity / (accuracy + fidelity), 1) if accuracy and fidelity else 0.0,
        "confidence_mean": round(float(np.mean(confidences)), 3) if confidences else None,
        "confidence_min": round(min(confidences), 3) if confidences else None,
        "jitter": _jitter(sightings, diagonal),
        "first_wrong_time": first_wrong,
        "trace": [
            {"time": time, "observed": sighting.observed, "similarity": round(sighting.similarity, 3)}
            for time, sighting in zip(times, sightings)
        ],
    }


def _seen(sighting: _Sighting) -> str:
    return sighting.observed if sighting.found else ""


def _identical_pair_rate(sightings: list[_Sighting]) -> float | None:
    pairs = list(zip(sightings, sightings[1:]))
    if not pairs:
        return None
    return round(float(np.mean([_seen(earlier) == _seen(later) for earlier, later in pairs])), 3)


def _temporal_fidelity(sightings: list[_Sighting], accuracy: float) -> float:
    pairs = list(zip(sightings, sightings[1:]))
    if not pairs:
        return accuracy  # 只有一帧时没有前后可比，TextVBench 规定这时等于准确率
    return float(
        np.mean(
            [
                string_similarity(earlier.observed, later.observed) if earlier.found and later.found else 0.0
                for earlier, later in pairs
            ]
        )
    )


def _jitter(sightings: list[_Sighting], diagonal: float) -> float | None:
    accelerations = []
    for before, here, after in zip(sightings, sightings[1:], sightings[2:]):
        trio = (before, here, after)
        if all(s.found and s.corners is not None for s in trio):
            first, middle, last = (np.mean(np.asarray(s.corners), axis=0) for s in trio)
            accelerations.append(float(np.linalg.norm(last - 2 * middle + first)) / diagonal)
    return round(float(np.mean(accelerations)), 5) if accelerations else None


def _glyph_scores(
    target: str,
    sightings: list[_Sighting],
    frames: list[np.ndarray],
    reference_image: np.ndarray | None,
    reference_boxes: list[OcrBox],
) -> dict:
    located = [(frame, s) for frame, s in zip(frames, sightings) if s.found and s.corners is not None]
    # 字被画面边缘切掉一块的帧不比字形：字本身不完整，比出来的低分不是字坏了
    usable = [(frame, s) for frame, s in located if not _cut_by_frame_edge(s.corners, frame)]
    skipped = {"glyph_frames_cut_by_edge": len(located) - len(usable)}
    source = None
    if reference_image is not None:
        in_reference = _look_for(target, reference_boxes)
        if in_reference.found and in_reference.corners is not None:
            source, reference_frame, reference_corners = "input_image", reference_image, in_reference.corners
    if source is None and len(usable) >= 2:
        (reference_frame, first_sighting), usable = usable[0], usable[1:]
        source, reference_corners = "first_seen_frame", first_sighting.corners
    if source is None or not usable:
        return {
            "glyph_similarity_mean": None,
            "glyph_similarity_min": None,
            "glyph_reference": None,
            **skipped,
        }

    corners = np.asarray(reference_corners, dtype=np.float32)
    width = crop_width_for(corners)
    reference_crop = rectify(reference_frame, corners, width)
    scores = [
        glyph_similarity(reference_crop, rectify(frame, np.asarray(s.corners, dtype=np.float32), width))
        for frame, s in usable
    ]
    return {
        "glyph_similarity_mean": round(float(np.mean(scores)), 3),
        "glyph_similarity_min": round(min(scores), 3),
        "glyph_reference": source,
        **skipped,
    }


def _cut_by_frame_edge(corners: Corners, frame: np.ndarray) -> bool:
    height, width = frame.shape[:2]
    xs, ys = zip(*corners)
    return (
        min(xs) <= EDGE_TOUCH_PIXELS
        or min(ys) <= EDGE_TOUCH_PIXELS
        or max(xs) >= width - 1 - EDGE_TOUCH_PIXELS
        or max(ys) >= height - 1 - EDGE_TOUCH_PIXELS
    )


def _extra_text_ratio(frames_boxes: list[list[OcrBox]], used_per_frame: list[set[int]]) -> float:
    extra = matched = 0
    for boxes, used in zip(frames_boxes, used_per_frame):
        for number, box in enumerate(boxes):
            length = len(normalize(box.text))
            if number in used:
                matched += length
            else:
                extra += length
    total = extra + matched
    return round(extra / total, 3) if total else 0.0


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))
