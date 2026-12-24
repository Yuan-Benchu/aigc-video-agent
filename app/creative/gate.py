"""第三步，先过及格线：字写错了、画坏了、商品前后变样的先淘汰，写明为什么。

不另造一套，用的都是平台现成的评测：
- 字：认字程序逐帧读（evaluation/text.py 的 check_part），它说不对，再请看图模型把那一格照抄一遍，看是不是冤枉（agent/second_look.py）。
- 画坏、变样：规矩和场景评测里看图模型的那一条一样。便宜的先看，它说坏了，再请贵的看一眼，两位都说坏才淘汰。
- 和给模型的那张图对不上：本机量的「和输入图」那几条线（evaluation/thresholds.json）。
画质、前后稳定那几条线只提醒，不淘汰：灯一亮、镜头一切、画面压暗，都会碰到线，广告里这些常常是故意的。
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

from app.agent.second_look import copy_texts
from app.benchmark.score import written
from app.creative.ask import SENIOR, Meter, ask_with_pictures
from app.creative.features import FLAW_FIELDS, FLAW_RULES, Reader, sheet_note
from app.evaluation.media import Clip, read_image
from app.evaluation.runner import evaluate_media
from app.evaluation.summary import DIMENSION_LABELS, dimension_of
from app.evaluation.text import FOUND_SIMILARITY, OcrEngine, check_part, read_reference_texts
from app.evaluation.text_matching import normalize, target_similarity
from app.intent.brains import Brain

# 「写着“买一送一”」「大字写“汀未”」「标题“秋日上新”」：引号前面说了是要写在画面上的，才算该有的字
WRITTEN = re.compile(r"(?:写|印|字|标题|标语|文案|字幕|招牌)[^，。；！？“”「」\"\n]{0,12}[“「\"]([^”」\"\n]{1,40})[”」\"]")
DENIED = re.compile(r"(?:不要|不用|不能|不许|不得|别|禁止|没有|去掉|无)[^，。；！？\n]{0,6}$|(?:不要|别|不许|禁止)[^，。；！？“\n]*(?:写|印|出现)")
AND_MORE = re.compile(r"\s*(?:和|、|以及|与|，再写|，下面写|，下方写)\s*[“「\"]([^”」\"\n]{1,40})[”」\"]")
CHECK_INSTRUCTIONS = f"""你是素材审核员，判断一条广告能不能直接拿去用。只说看得见的，不替它找理由。角落里淡淡的「AI 生成」是平台盖的角标，当它不存在。
{FLAW_RULES}"""
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": list(FLAW_FIELDS), "properties": FLAW_FIELDS}


# ---- 字 ----


def asked_texts(prompt: str) -> list[str]:
    """提示词里点名要写在画面上的字。「写“甲乙”和“丙丁”」的后一句也算。

    几千字的长提示词会一个字一个字地讲笔画（「“机”字的木字旁」），那是同一行字里的一个，不另算一行：单个的字不要。
    """
    found = []
    for first in WRITTEN.finditer(prompt):
        if DENIED.search(prompt[max(0, first.start() - 6):first.start(1)]):  # 「不要写“买一送一”」说的是不许有
            continue
        found.append(first[1])
        end = first.end()
        while more := AND_MORE.match(prompt, end):
            found.append(more[1])
            end = more.end()
    return [text for text in dict.fromkeys(item.strip() for item in found) if len(normalize(text)) > 1]


UNCHECKED = "没核成，放大看一眼"  # 看图模型没回来，不知道认字程序是不是冤枉


def _copied(brains: list[Brain], picture: np.ndarray, meter: Meter | None) -> list[str] | None:
    """第二双眼睛只收文件，先存成临时图片。没问成回 None。"""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "look.jpg"
        path.write_bytes(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        return copy_texts(brains, path, meter.add if meter else None)


def suspects(clip: Clip, expected: list[str], reader: Reader) -> list[tuple[str, str, np.ndarray | None]]:
    """认字程序觉得不对的：（那串字，怎么不对，该拿哪一帧去复核）。视频里从头到尾没读到的，没有哪一帧可指，回 None。"""
    if not expected:
        return []
    if not clip.is_video:
        lines = [box.text for box in reader(clip.frames[0])]
        return [(text, f"「{text}」没写对", clip.frames[0]) for text in expected if not written(text, lines)]
    seen = {found["target"]: found for found in check_part(clip, expected, reader)["texts"]}
    doubted = []
    for text in expected:
        if text not in seen:
            doubted.append((text, f"「{text}」没写出来", None))
        elif (at := seen[text]["wrong_from"]) is not None and not _next_caption(text, seen[text]["observed"], clip, reader):
            frame = min(range(len(clip.frames)), key=lambda position: abs(clip.time_of(position) - at))
            doubted.append((text, f"「{text}」第 {at:g} 秒写成了「{seen[text]['observed']}」", clip.frames[frame]))
    return doubted


def _next_caption(text: str, observed: str, clip: Clip, reader: Reader) -> bool:
    """字幕是一行换一行的，下一行正好出在老地方，会被当成上一行写错了。前面写对过、现在读到的又一点不像它，就是换了一行。"""
    alike = target_similarity(normalize(text), normalize(observed))
    return alike < FOUND_SIMILARITY and any(written(text, [box.text for box in reader(frame)]) for frame in clip.frames)


def _swapped(text: str, frame: np.ndarray | None, reader: Reader) -> str:
    """认字程序读到的，正好只有一个字换成了别的字，回一句话说是哪个。没有就回空的。"""
    wanted = normalize(text)
    for box in reader(frame) if frame is not None else []:
        seen = normalize(box.text)
        differ = [(right, wrong) for right, wrong in zip(wanted, seen) if right != wrong]
        if len(seen) == len(wanted) and len(differ) == 1:
            return f"「{text}」的「{differ[0][0]}」像写成了「{differ[0][1]}」"
    return ""


def wrong_texts(
    doubted: list[tuple[str, str, np.ndarray | None]], reader: Reader, sheet: bytes, brains: list[Brain], meter: Meter | None = None,
) -> tuple[list[str], list[str]]:
    """（真写错的，请人放大看的）。认字程序会冤枉人（漏读一行、把两行念串），所以每一处都请看图模型照抄一遍，抄出来还不对才算写错。

    看图模型有时顺着意思把错字抄成对的，所以两家读得不一样、又正好只差一个字的，不淘汰，提醒人看一眼。
    看图模型没回来的，也只提醒：没核过就淘汰，是冤枉它。
    """
    reasons, doubts = [], []
    for text, reason, frame in doubted:
        picture = frame if frame is not None else cv2.imdecode(np.frombuffer(sheet, np.uint8), cv2.IMREAD_COLOR)
        copied = _copied(brains, picture, meter)
        if copied is None:
            doubts.append(f"{reason}，{UNCHECKED}")
        elif not written(text, copied):
            reasons.append(reason)
        elif swapped := _swapped(text, frame, reader):
            doubts.append(swapped)
    return reasons, doubts


def expected_texts(prompt: str, given: list[str], input_image: Path | None, engine: OcrEngine) -> list[str]:
    """这一条该写对哪些字：评测时人填过的最准，没填过看提示词，再没有就看给模型的那张图上本来有什么字。"""
    if texts := given or asked_texts(prompt):
        return texts
    return read_reference_texts(engine, read_image(input_image)) if input_image else []


# ---- 画坏、变样 ----


def confirmed_flaws(flaws: dict, sheet: bytes, seconds: float | None, count: int, brains: list[Brain], meter: Meter) -> list[str]:
    """便宜的说坏了，再请贵的看一眼。便宜的没说坏就不问。"""
    if not (flaws["broken"] or flaws["changed"]):
        return []
    again = ask_with_pictures(brains, CHECK_INSTRUCTIONS, [sheet_note(seconds, count), sheet], CHECK_SCHEMA, meter, SENIOR)
    names = {"broken": "画坏了", "changed": "商品前后变了样"}
    return [f"{label}：{again[f'{key}_what'] or flaws[f'{key}_what']}" for key, label in names.items() if flaws[key] and again[key]]


# ---- 本机量的几条线 ----


def measured(path: Path, input_image: Path | None, cuts: list[float]) -> tuple[list[str], list[str]]:
    """（该淘汰的，只提醒的）。字已经另外查过了，这里不读。"""
    report = evaluate_media(path, input_image_path=input_image, one_shot=not cuts, read_text=False)
    failed = {dimension_of(check["metric"]) for check in report["checks"] if not check["passed"]}
    reasons = ["和给模型的那张图对不上"] if "input" in failed else []
    return reasons, [f"{DIMENSION_LABELS[key]}没过线" for key in ("quality", "stability") if key in failed]
