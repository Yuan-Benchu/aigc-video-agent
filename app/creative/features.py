"""第二步，拆素材：把一条片子（或一张图）拆成一张特征表，每一项都指到第几秒。

程序算得准的程序算：几秒长、在第几秒切、画面上写了什么字、第几秒出现。
要看懂画面才知道的请看图模型认：开头 3 秒是什么、有没有让人停下来的东西、商品第几秒看清、演出了哪几个卖点、有没有人、调子、结尾有没有叫人去做什么。

看图模型看不了视频，所以抽 12 格拼成一张图。它只说「在第几格」，第几秒由程序换算：让它自己报秒数，它会编。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.creative.ask import QUICK, Meter, ask_with_pictures
from app.evaluation.media import Clip, pick_evenly, read_image, resize_to_side
from app.evaluation.shots import _frames_at
from app.evaluation.text import OcrBox, OcrEngine, _confident
from app.evaluation.text_matching import normalize, string_similarity
from app.intent.brains import Brain
from app.storyboard.onetake import find_cut_times

CELLS = 12
OPENING_SECONDS = (0.0, 1.0, 2.0, 3.0)  # 开头 3 秒决定人划不划走，一秒看一格
SMALLEST_GAP = 0.5  # 两格至少隔这么久，再密就是同一个画面
SHEET_SIDE = 1280  # 再大，看图模型按面积收的钱翻倍，字已经看得清了
LABEL_HEIGHT = 30
READ_EVERY_SECONDS = 0.5
FEWEST_READ = 16  # 片子再短也读这么多帧，字晃一下才看得出
SURE_ENOUGH = 0.8  # 列给人看的字，要读得很有把握：布纹、砖缝常被读成一串 1
SAME_WORDS = 0.6  # 前后两帧读到的字像到这个份上，就是同一行字

FLAW_RULES = """- broken：有没有画坏的地方：商品断开或互相穿过；多出来或融在一起的手指，断掉的手臂，扭曲的脸。
  不算画坏的：小瑕疵；动得快带出来的虚影；被挡住、转过去、出了画面看不到；本来就这么安排的东西。
- broken_what：第几格、画坏在哪，没有就写空字符串。
- changed：要卖的那件商品，前后是不是换了样子（形状、颜色、包装对不上）。旁边的道具不算；换了角度、远近、光线不算；
  它自己在动也不算：盖子打开、屏幕亮了、指针走了、装进了东西。只有一张图就填 false。
- changed_what：第几格和第几格对不上，哪里变了，没有就写空字符串。"""
INSTRUCTIONS = f"""你在给广告素材做登记。只写看得见的，不评好坏，不替它找理由。
第几格只填在以 frame 结尾的那一栏，别的栏里不写格号；没有这一项就填 0，文字填空字符串。角落里淡淡的「AI 生成」是平台盖的角标，当它不存在。
- opening：开头 3 秒（一张图就是第一眼）看到的是什么，一句话，不超过 30 个字。
- hook、hook_frame：有没有让人停下来的东西：一个问题、一个反差、一个戳中人的场面、一个没见过的画面。只是把商品摆出来不算。不超过 20 个字。
- product_frame：第一次看得清商品是什么，在第几格。
- points：讲了哪几个卖点，最多 4 个，最要紧的排前面。point 用不超过 12 个字说这个卖点；shown 填 true 是画面演出来了，填 false 是只写了字；frame 是在第几格。
- person、person_frame：有没有人，是谁、在干什么，不超过 20 个字。
- tone：调子，不超过 8 个字。
- call、call_frame：有没有叫人去做什么（点、买、领、来店），抄原话。
{FLAW_RULES}"""

_WORDS, _CELL, _YES = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
FLAW_FIELDS = {"broken": _YES, "broken_what": _WORDS, "changed": _YES, "changed_what": _WORDS}
_FIELDS = {
    "opening": _WORDS, "hook": _WORDS, "hook_frame": _CELL, "product_frame": _CELL,
    "points": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["point", "shown", "frame"],
        "properties": {"point": _WORDS, "shown": _YES, "frame": _CELL},
    }},
    "person": _WORDS, "person_frame": _CELL, "tone": _WORDS, "call": _WORDS, "call_frame": _CELL, **FLAW_FIELDS,
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(_FIELDS), "properties": _FIELDS}


class Reader:
    """认字程序外面包一层：读过的帧记下来。查错字读过的那些，列「第几秒出现什么字」时不用再读一遍。"""

    def __init__(self, engine: OcrEngine) -> None:
        self.engine = engine
        self.seen: dict[int, list[OcrBox]] = {}

    def __call__(self, frame: np.ndarray) -> list[OcrBox]:
        if id(frame) not in self.seen:
            self.seen[id(frame)] = self.engine(frame)
        return self.seen[id(frame)]


# ---- 程序算的 ----


def thinned(clip: Clip) -> Clip:
    """认字用的那几帧，大约半秒一帧。认一帧要零点三秒，评测抽的 48 帧全读一遍，一条片子就要等十几秒。"""
    chosen = pick_evenly(len(clip.frames), max(FEWEST_READ, round(clip.duration_seconds / READ_EVERY_SECONDS) + 1))
    return replace(clip, frames=tuple(clip.frames[n] for n in chosen), frame_indexes=tuple(clip.frame_indexes[n] for n in chosen))


def words_on_screen(clip: Clip, reader: Reader) -> list[dict]:
    """画面上写了哪几行字，各在第几秒第一次出现：[{text, at}]，图片的 at 是 None。只晃过一帧的多半是读岔了，不列。"""
    lines: list[dict] = []
    for position, frame in enumerate(clip.frames):
        for box in _confident(reader(frame)):
            words = normalize(box.text)
            if len(words) < 2 or box.confidence < SURE_ENOUGH:
                continue
            same = next((line for line in lines if string_similarity(normalize(line["text"]), words) >= SAME_WORDS), None)
            if same is None:
                lines.append({"text": box.text.strip(), "at": round(clip.time_of(position), 1) if clip.is_video else None, "times": 1})
                continue
            same["times"] += 1
            if len(words) > len(normalize(same["text"])):  # 字是一个个打出来的，留最全的那一次
                same["text"] = box.text.strip()
    least = 2 if clip.is_video else 1
    return [{"text": line["text"], "at": line["at"]} for line in lines if line["times"] >= least]


def measure(path: Path, clip: Clip, reader: Reader) -> dict:
    cuts = find_cut_times(path) if clip.is_video else []
    seconds = round(clip.duration_seconds, 1)
    return {
        "kind": "video" if clip.is_video else "image", "seconds": seconds if clip.is_video else None,
        "cuts": cuts, "pace": round(seconds / (len(cuts) + 1), 1) if clip.is_video else None,
        "texts": words_on_screen(clip, reader),
    }


# ---- 拼成一张给看图模型看的图 ----


def look_times(seconds: float, cuts: list[float]) -> list[float]:
    """看哪几秒：开头 3 秒每秒一格，每个新镜头一格，最后一格，剩下的补在隔得最久的地方。"""
    last = max(0.0, round(seconds - 0.1, 2))
    times = {at for at in OPENING_SECONDS if at < last} | {last}
    for at in (round(cut + 0.2, 2) for cut in cuts):
        if len(times) < CELLS and at < last and min(abs(at - other) for other in times) >= SMALLEST_GAP:
            times.add(at)
    while len(times) < CELLS:
        ordered = sorted(times)
        gap, start = max(((later - earlier, earlier) for earlier, later in zip(ordered, ordered[1:])), default=(0.0, 0.0))
        if gap < 2 * SMALLEST_GAP:
            break
        times.add(round(start + gap / 2, 2))
    return sorted(times)


def _labelled(cell: np.ndarray, words: str) -> np.ndarray:
    """格号和秒数写在画面外面的一条白边上，不会被当成广告上的字。"""
    bar = np.full((LABEL_HEIGHT, cell.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, words, (6, LABEL_HEIGHT - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, cell]), 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _columns(width: int, height: int, count: int) -> int:
    """一排放几格，每一格才最大。"""
    return max(range(1, count + 1), key=lambda across: min(SHEET_SIDE / (across * width), SHEET_SIDE / (-(-count // across) * height)))


def draw_sheet(frames: list[np.ndarray], times: list[float]) -> np.ndarray:
    height, width = frames[0].shape[:2]
    across = _columns(width, height, len(frames))
    scale = min(1.0, SHEET_SIDE / (across * width), SHEET_SIDE / (-(-len(frames) // across) * height))
    size = (round(width * scale), round(height * scale))
    cells = [
        _labelled(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), f"{number}  {at:.1f}s")
        for number, (frame, at) in enumerate(zip(frames, times), start=1)
    ]
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % across)
    return np.vstack([np.hstack(cells[start:start + across]) for start in range(0, len(cells), across)])


def make_sheet(path: Path, clip: Clip, cuts: list[float]) -> tuple[bytes, list[float]]:
    """（给看图模型看的那张 JPEG，每一格是第几秒）。图片就是它自己，秒数是空的。"""
    if clip.is_video:
        times = look_times(clip.duration_seconds, cuts)
        frames = list(_frames_at(path, sorted({min(clip.total_frames - 1, round(at * clip.fps)) for at in times})))
        times = times[:len(frames)]
        picture = draw_sheet(frames, times)
    else:
        times, picture = [], read_image(path)
        picture = resize_to_side(picture, min(SHEET_SIDE, max(picture.shape[:2])))
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), times


# ---- 请看图模型认的 ----


def sheet_note(seconds: float | None, count: int) -> str:
    if not count:
        return "这是一张广告图，只有这一格。"
    return f"这是一条 {seconds:g} 秒的片子，抽了 {count} 格，从左到右、从上到下按时间先后排，每格上面写着格号和第几秒。"


def look(brains: list[Brain], sheet: bytes, times: list[float], seconds: float | None, meter: Meter) -> dict:
    """看图模型的登记，格号换成第几秒（图片都是 None）。"""
    said = ask_with_pictures(brains, INSTRUCTIONS, [sheet_note(seconds, len(times)), sheet], SCHEMA, meter, QUICK)

    def at(cell: int) -> float | None:
        return times[cell - 1] if 1 <= cell <= len(times) else None

    def item(name: str) -> dict | None:
        return {"what": said[name].strip(), "at": at(said[f"{name}_frame"])} if said[name].strip() else None

    return {
        "opening": said["opening"].strip(), "hook": item("hook"), "product": {"at": at(said["product_frame"])} if said["product_frame"] > 0 else None,
        "points": [{"point": one["point"].strip(), "shown": one["shown"], "at": at(one["frame"])} for one in said["points"][:4] if one["point"].strip()],
        "person": item("person"), "tone": said["tone"].strip(), "call": item("call"),
        "flaws": {name: said[name] for name in FLAW_FIELDS},
    }


def _when(at: float | None) -> str:
    return "" if at is None else f"（第 {at:g} 秒）"


def describe(features: dict) -> str:
    """特征表写成几行字，两两比的时候和画面一起给裁判。"""
    def said(item: dict | None) -> str:
        return f"{item['what']}{_when(item['at'])}" if item else "没有"

    points = "；".join(f"{one['point']}，{'画面演出来了' if one['shown'] else '只写了字'}{_when(one['at'])}" for one in features["points"])
    lines = [
        f"长度：{features['seconds']:g} 秒，平均 {features['pace']:g} 秒一切" if features["kind"] == "video" else "一张图",
        f"开头：{features['opening']}", f"让人停下来的：{said(features['hook'])}",
        f"商品看清：{'一直没看清' if features['product'] is None else _when(features['product']['at']).strip('（）') or '看得清'}",
        f"卖点：{points or '没讲'}", f"人：{said(features['person'])}", f"调子：{features['tone']}",
        f"画面上的字：{'；'.join(line['text'] + _when(line['at']) for line in features['texts']) or '没有'}", f"叫人做什么：{said(features['call'])}",
    ]
    return "\n".join(f"- {line}" for line in lines)
