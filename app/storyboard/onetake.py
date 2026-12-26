"""一次出完：拆好镜头以后只出第一镜的图，整条片子交给一个型号，后面几镜让它自己切。

为什么行得通：可灵 4.5、HappyWan 一次能出几十秒，一段提示词里写清「镜头一（0–3 秒）……镜头二（3–6 秒）……」，它会照着自己切镜头。
代价是它只看得到一张首帧，后面几镜长什么样全靠文字，所以这段文字要写得又长又死。

这里放的是规矩，不调大模型，也不碰页面：
- 几秒几镜，至少写多少字。
- 哪个型号一次出得了这么多秒、收得下这么多字（misfit）。
- 查提示词：字数够不够，秒数和切点对不对得上，有没有让它出字、配乐（check_prompt）。大模型写的、人改过的，都用它查。
- 片子出来以后数它切了几刀、在第几秒，和计划的比（compare_cuts）。

怎么写出来的在 onetake_writer.py，接口在 onetake_routes.py。
"""

from __future__ import annotations

import re
from itertools import count, pairwise
from pathlib import Path

import cv2
import numpy as np

from app.evaluation.alignment import ANALYSIS_SIDE
from app.evaluation.media import open_video, resize_to_side
from app.evaluation.shots import CUT_CORRELATION, _alike, _frames_at, _same_picture_moved, _thumbnail
from app.intent.outline import MENTION_LINE, mentioned

SHOT_SECONDS = range(1, 16)  # 一镜能选几秒。只给整数：型号的时长都是整数，几镜加起来才对得上
USUAL_SHOT_SECONDS = 3
SHORT_SECONDS = 15
SHORT_CHARACTERS, LONG_CHARACTERS = 10_000, 20_000  # 15 秒以内（含 15 秒）至少写这么多字，再长的至少写这么多，空白不算
CUT_SLACK_SECONDS = 0.5  # 切得比计划早晚不超过半秒，算切在计划的地方。手头切得最准的一条 30 秒片子，到结尾也晚了 0.4 秒
CUT_SPIKE = 3.0  # 切镜头那一下，变化是前后各两帧平均的几倍以上。公开的 PySceneDetect（AdaptiveDetector）默认就是 3 倍、各两帧
STILL = 0.01  # 前后几乎不动时，平均变化按这么多算，免得除出一个天大的倍数
FLASH_SECONDS = 0.3  # 这么快又回到原来的画面，是闪了一下，不是切
NUMBERS = "一二三四五六七八九十"


# ---- 几秒几镜，至少多少字 ----


def spread(total: int, count: int) -> list[int]:
    """总长平摊到每一镜，除不尽的，多出来的一秒给前面几镜。"""
    return [total // count + (index < total % count) for index in range(count)]


def usual_seconds(project: dict, longest: int) -> list[int]:
    """还没人定过时每一镜几秒：分镜稿里写了就照稿子；没写的，用户说过整条要多长就平摊，没说就每镜 3 秒。longest 是现有的型号一次最多出几秒。"""
    planned = [min(max(round(shot.get("seconds") or 0), SHOT_SECONDS[0]), SHOT_SECONDS[-1]) for shot in project["shots"]]
    if all(shot.get("seconds") for shot in project["shots"]) and sum(planned) <= longest:
        return planned
    count = len(project["shots"])
    wanted = (project.get("film_params") or {}).get("duration_seconds") or count * USUAL_SHOT_SECONDS
    return spread(max(count, min(int(wanted), longest, count * SHOT_SECONDS[-1])), count)


def cut_times(seconds: list[int]) -> list[int]:
    """计划在第几秒切：每一镜的开头，第一镜不算。"""
    return [sum(seconds[:index]) for index in range(1, len(seconds))]


def spans_of(seconds: list[int]) -> list[tuple[int, int]]:
    """每一镜从第几秒到第几秒。"""
    ends = [*cut_times(seconds), sum(seconds)]
    return list(zip([0, *ends], ends))


def shot_title(index: int, span: tuple[int, int]) -> str:
    """第 index 镜（从 0 数）的标题，照可灵官方教的写法：「镜头一（0–3 秒）」。时间首尾相接，它才照着切。"""
    return f"镜头{NUMBERS[index]}（{span[0]}–{span[1]} 秒）"


def moments(times: list[float]) -> str:
    return "、".join(f"第 {at:.1f} 秒" for at in times)


def characters(text: str) -> int:
    """正文多少字，空白不算。"""
    return len(re.sub(r"\s", "", text))


def needed_characters(total: float) -> int:
    return SHORT_CHARACTERS if total <= SHORT_SECONDS else LONG_CHARACTERS


# ---- 哪个型号接得了 ----


def misfit(model: dict, total: int, length: int) -> str:
    """这个型号为什么接不了，接得了就回空的。model 是给页面的那份型号说明（tasks/routes.py 的 model_to_json）。

    length 是提示词连空白一共多少字，型号都是这么数的。没写明收多少字的也不行：收不下的话，对方会悄悄截短。
    """
    durations = next((field["options"] for item in model["capabilities"] if item["value"] == "i2v"
                      for field in item["params"] if field["name"] == "duration"), ())
    reasons = []
    if not durations:
        reasons.append("没写明一次出几秒")
    elif total not in durations:
        shortest, longest = min(durations), max(durations)
        reasons.append(f"一次最多 {longest} 秒" if total > longest else f"最少要 {shortest} 秒" if total < shortest else f"没有 {total} 秒这一档")
    if not model["prompt_limit"]:
        reasons.append("没写明收多少字")
    elif length > model["prompt_limit"]:
        reasons.append(f"最多收 {model['prompt_limit']:,} 字")
    return "，".join(reasons)


# ---- 镜头文字里要写在画面上的字 ----

ON_SCREEN = re.compile(r"(?:字幕|写着|写有|印着|印有|显示|打出|弹出|浮现|标语|大字|文字|标题)[^，。；“”「」\"]{0,10}[“「\"]([^”」\"]+)[”」\"]")


def texts_on_screen(project: dict) -> list[str]:
    """生视频的模型写不准字，所以不让它画，告诉人剪辑时再加。"""
    said = [text.strip() for shot in project["shots"] for text in ON_SCREEN.findall(f"{shot['scene']}。{shot['motion']}")]
    return list(dict.fromkeys(said))


def named_to_film(project: dict) -> list[str]:
    """用户点名要看到的，去掉要上屏的那几句字。"""
    texts = texts_on_screen(project)
    return [item for item in project.get("named", []) if not any(item in text or text in item for text in texts)]


# ---- 查提示词 ----

TOTAL_LINE = re.compile(r"全片\s*(\d+(?:\.\d+)?)\s*秒\D{0,6}?(\d+)\s*镜")
SHOT_TITLE = re.compile(rf"^镜头([{NUMBERS}]|\d+)\s*[（(]\s*(\d+(?:\.\d+)?)\s*[–—~到至-]\s*(\d+(?:\.\d+)?)\s*秒\s*[）)]", re.MULTILINE)
TABLE_ROW = re.compile(r"^(\d+(?:\.\d+)?)[–—~-](\d+(?:\.\d+)?) 秒，", re.MULTILINE)
SLOT_ROW = re.compile(r"^(\d+(?:\.\d+)?) 到 (\d+(?:\.\d+)?) 秒，", re.MULTILINE)
CUT_LINES = re.compile(r"切镜只有[^。；\n]*|除了[^。；\n]*秒，别的时刻不切")
MOMENT = re.compile(r"\d+(?:\.\d+)?(?=(?:、\d+(?:\.\d+)?)* 秒)")
FORBIDDEN_PART = re.compile(r"^【[^】\n]*[不勿禁][^】\n]*】[^【]*", re.MULTILINE)  # 「不许出现」那一节本来就在说不要
NOT_WANTED = re.compile(r"[没不无别未勿禁]|去掉|\b[Nn]o\b")  # 这半句是在说不要，不算让它出字、让它配乐
MAKES_WORDS = re.compile(r"字幕|水印|标语|文字|大字|(?:写着|印着|写有|印有|显示|打出|弹出|浮现)[^，。]{0,6}[“「『\"]")
MAKES_MUSIC = re.compile(r"配乐|音乐|BGM|伴奏|旋律|环境[音声]|风声|雨声|人群声|鸟[叫鸣]|蝉鸣|海浪声|车流声|\bmusic\b|ambient")
MAKES_CUTS = re.compile(r"切到|切至|切换|切回|转场|镜头一转|画面一转|下一个镜头|闪白|白闪|叠化|黑场")
MOST_QUOTES = 3  # 同一种毛病最多抄几句原文给人看


def asking_for(pattern: re.Pattern, text: str) -> list[str]:
    """哪几个半句里提到了它，又不是在说不要。"""
    clauses = (clause.strip() for clause in re.split(r"[，。；！？：\n]", text))
    return [clause for clause in clauses if pattern.search(clause) and not NOT_WANTED.search(clause)]


def quoted(clauses: list[str]) -> str:
    return f"「{'」「'.join(clauses[:MOST_QUOTES])}」"


def wording_faults(text: str) -> list[str]:
    """让它出字、配乐的话。比的是字面，难免冤枉，所以只提醒。"""
    kinds = ((MAKES_WORDS, "像是要让画面里出字"), (MAKES_MUSIC, "像是要配乐或者环境音"))
    return [f"这几句{what}：{quoted(found)}。" for pattern, what in kinds if (found := asking_for(pattern, text))]


def shot_blocks(prompt: str) -> list[str]:
    """每一镜自己的正文，不带标题和「切至中景，视角切换……」那一行。"""
    titles = list(SHOT_TITLE.finditer(prompt))
    ends = [title.start() for title in titles[1:]] + [len(prompt)]
    bodies = (re.split(r"^【", prompt[title.end():end], maxsplit=1, flags=re.MULTILINE)[0] for title, end in zip(titles, ends))
    return ["\n".join(line for line in body.split("\n")[1:] if not line.startswith("切至")) for body in bodies]


def _pairs(pattern: re.Pattern, prompt: str) -> list[tuple[float, float]]:
    return [(float(found[found.re.groups - 1]), float(found[found.re.groups])) for found in pattern.finditer(prompt)]


def _listed(pairs: list[tuple[float, float]]) -> str:
    return "、".join(f"{start:g}–{end:g} 秒" for start, end in pairs)


def _seconds_faults(prompt: str, seconds: list[int]) -> list[str]:
    """写着的秒数和定下来的对不对得上。总长、每一镜、切的时刻，一处对不上，它就会切错地方。"""
    total, count, spans, faults = sum(seconds), len(seconds), spans_of(seconds), []
    said = TOTAL_LINE.search(prompt)
    if not said:
        faults.append(f"没写明全片几秒、共几镜。开头要有一句「全片 {total} 秒，共 {count} 镜」。")
    elif (float(said[1]), int(said[2])) != (total, count):
        faults.append(f"开头写的是全片 {said[1]} 秒、共 {said[2]} 镜，现在定的是 {total} 秒、{count} 镜。")
    if (titles := _pairs(SHOT_TITLE, prompt)) != spans:
        planned = "、".join(shot_title(index, span) for index, span in enumerate(spans))
        faults.append(f"每一镜的标题对不上：现在定的是{planned}，" + (f"写着的是 {_listed(titles)}。" if titles else "提示词里一个这样的标题都没有。"))
    if (rows := _pairs(TABLE_ROW, prompt)) and rows != spans:
        faults.append(f"时间表对不上：写着的是 {_listed(rows)}。")
    for line in CUT_LINES.findall(prompt):
        if [float(at) for at in MOMENT.findall(line)] != cut_times(seconds):
            faults.append(f"切镜的时刻对不上：该在{moments(cut_times(seconds)) or '哪一秒都不'}切，写着的是「{line}」。")
    if slots := _pairs(SLOT_ROW, prompt):
        broken = next((end for (_, end), (start, _) in zip(slots, [*slots[1:], (total, total)]) if end != start), None)
        if broken is not None or slots[0][0] != 0:
            faults.append(f"一段一段写的秒数接不上：写到第 {broken if slots[0][0] == 0 else 0:g} 秒断了。")
    return faults


def check_prompt(prompt: str, seconds: list[int], named: list[str] | None = None) -> dict:
    """回：多少字、至少要多少字、有哪些毛病。stops 是 True 的没改好不让交：这几样一错，出来的片子一定不对。"""
    length, needed = characters(prompt), needed_characters(sum(seconds))
    stops = _seconds_faults(prompt, seconds)
    if length < needed:
        stops.insert(0, f"只有 {length:,} 字，{sum(seconds)} 秒的片子至少要写 {needed:,} 字。")
    warns = wording_faults(FORBIDDEN_PART.sub("", prompt))
    if cuts := [clause for block in shot_blocks(prompt) for clause in asking_for(MAKES_CUTS, block)]:
        warns.append(f"镜头中间写了换画面的话，它可能在这里多切一刀：{quoted(cuts)}。")
    if missing := [item for item in named or [] if mentioned(item, prompt) < MENTION_LINE]:
        warns.append(f"你点名的「{'」「'.join(missing)}」没写到。")
    return {
        "characters": length, "needed": needed, "length": len(prompt),
        "faults": [{"words": words, "stops": True} for words in stops] + [{"words": words, "stops": False} for words in warns],
        "passed": not stops and not warns,
    }


# ---- 片子切在哪几秒 ----


def find_cut_times(path: Path) -> list[float]:
    """数一条片子切了几刀，回每一刀后面那个新镜头是从第几秒开始的。

    两帧像不像、是不是同一个画面挪了位置，用的都是评测里认切镜头的那套（evaluation/shots.py）。那套是给几秒一条、不该切的片子用的，
    动作一快，猛推、急甩也会算成切。所以这里先多看一样：镜头在动，前后几帧都在变；切镜头，只有那一下变得多。
    """
    capture = open_video(path)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if fps <= 0:
        return []
    pictures = [_thumbnail(frame) for frame in _frames_at(path, count())]
    cuts: list[int] = []  # 每一刀后面那个新镜头的第一帧
    for cut in _sudden_changes(pictures):
        if cuts and cut - cuts[-1] <= FLASH_SECONDS * fps and _alike(pictures[cuts[-1] - 1], pictures[cut]):
            cuts.pop()  # 闪进去、闪出来各算了一下，两下都不算
        else:
            cuts.append(cut)
    wanted = sorted({index for cut in cuts for index in (cut - 1, cut)})
    frames = {index: resize_to_side(frame, ANALYSIS_SIDE) for index, frame in zip(wanted, _frames_at(path, wanted))}
    return [round(cut / fps, 2) for cut in cuts if not _same_picture_moved(frames[cut - 1], frames[cut])]


def _sudden_changes(pictures: list[np.ndarray]) -> list[int]:
    """哪几帧和上一帧一下子就不一样了，而且这一下比前后各两帧的平均变化大得多。"""
    blank = [not picture.any() for picture in pictures]  # 一片纯色的小图全是 0，两张黑场要算一样
    changes = [
        0.0 if blank[index] and blank[index + 1] else 1 - float(first @ second) for index, (first, second) in enumerate(pairwise(pictures))
    ]
    found = []
    for index, change in enumerate(changes):
        around = changes[max(0, index - 2):index] + changes[index + 1:index + 3]
        if change >= 1 - CUT_CORRELATION and change >= CUT_SPIKE * max(sum(around) / max(1, len(around)), STILL):
            found.append(index + 1)
    return found


def compare_cuts(planned: list[float], actual: list[float]) -> dict:
    """计划的和实际的一刀一刀对，差半秒以内算对上。"""
    extra, missed, gaps = list(actual), [], []
    for at in planned:
        nearest = min(extra, key=lambda found: abs(found - at), default=None)
        if nearest is None or abs(nearest - at) > CUT_SLACK_SECONDS:
            missed.append(at)
            continue
        extra.remove(nearest)
        gaps.append(abs(nearest - at))

    def listed(times: list[float]) -> str:
        return "、".join(f"{at:.1f}" for at in times)

    words = f"计划切 {len(planned)} 刀：{listed(planned)} 秒；" if planned else "计划不切；"
    words += f"实际切了 {len(actual)} 刀：{listed(actual)} 秒。" if actual else "实际没看到切。"
    if missed:
        words += f"{listed(missed)} 秒那{'几' if len(missed) > 1 else '一'}刀没看到。"
    if extra:
        words += f"多切了 {len(extra)} 刀，在 {listed(extra)} 秒。"
    if planned and not missed and not extra:
        words += f"每一刀都在计划的地方，最多差 {max(gaps):.1f} 秒。"
    return {
        "planned": planned, "actual": actual, "missed": missed, "extra": extra,
        "worst_gap": round(max(gaps, default=0.0), 2), "passed": not missed and not extra, "words": words,
    }
