"""最早的那张关键词表（2026-12-05 第一次考试用的版本），原样冻结在这里，只当对照组用。

为什么单独留一份：offline.py 里的本机规则后来对着考卷上的错题改过很多轮，在那两份卷子上已经全对，
它在老卷子上的分数不再能回答「不用大模型能做到几分」。这一份从没照着任何考卷改过，以后也不改：
要比「规则改了以后到底好了多少」「大模型比规则强多少」，拿它和别的做法考同一份没见过的卷子。

页面不用它，只有 scripts/evaluate_intent.py --method keywords 会调。
"""

from __future__ import annotations

import re

from app.intent.catalog import BY_ID, CLARIFY_FALLBACK
from app.intent.tags import EMPTY_TAGS, NEEDS, read_tags

# 先看是不是办不了的事，再从「最具体」往「最笼统」查：
# 「把这条视频中间那段换掉」里也有「视频」两个字，所以改片要排在视频前面。
OUT_OF_SCOPE_WORDS = ("代码", "python", "天气", "下雨", "翻译", "配音", "旁白", "字幕", "配乐", "机票", "股票", "论文")
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("recut", ("片子", "换掉", "替换", "切开", "接回去", "重新剪", "剪掉", "中间那段")),
    ("evaluate", ("评测", "打分", "评分", "成绩", "对比", "比一比", "比较", "哪个模型", "哪个型号", "质量怎么样")),
    ("ad_video", ("广告", "带货", "宣传片", "tvc", "分镜", "镜头", "短片", "成片", "种草视频", "预告片")),
    ("video_clip", ("视频", "动起来", "动一下", "动态", "动图")),
    ("poster_image", ("海报", "banner", "横幅", "封面", "主图", "写上", "写着", "上面写", "标题", "文案")),
    ("image", ("图", "画", "照片", "头像", "壁纸", "插画", "logo")),
)
REFERENCE_WORDS = ("这张图", "这张照片", "这张自拍", "我的图", "我的照片", "我传的图", "参考图", "这幅画", "这张", "照着")
VAGUE_WORDS = ("做", "弄", "搞", "来个", "来一", "生成", "设计", "宣传")
POLITE_PREFIX = re.compile(r"^(请|麻烦|帮我|帮忙|给我|我想要?|我要|能不能|可以)+")

DURATION = re.compile(r"(\d+)\s*(秒|s\b|分钟|min)", re.IGNORECASE)
RATIO = re.compile(r"(16[:：比]9|9[:：比]16|1[:：比]1|4[:：比]3|3[:：比]4)")
SPOKEN_DURATIONS = (("半分钟", 30), ("一分钟", 60), ("两分钟", 120))
RATIO_WORDS = (("竖屏", "9:16"), ("竖版", "9:16"), ("横屏", "16:9"), ("横版", "16:9"), ("方图", "1:1"), ("正方形", "1:1"))
NEED_ORDER = tuple(tag.id for tag in NEEDS)


def _mentions(text: str, words: tuple[str, ...]) -> str | None:
    lowered = text.lower()
    return next((word for word in words if word in lowered), None)


def _brief(text: str) -> str:
    return POLITE_PREFIX.sub("", text.strip()).strip(" ，,。")


def _slots(text: str) -> dict:
    found = DURATION.search(text)
    if found:
        duration = int(found.group(1)) * (60 if found.group(2).lower() in ("分钟", "min") else 1)
    else:
        duration = next((seconds for words, seconds in SPOKEN_DURATIONS if words in text), 0)
    explicit = RATIO.search(text)
    if explicit:
        ratio = re.sub(r"[：比]", ":", explicit.group(1))
    else:
        ratio = next((value for word, value in RATIO_WORDS if word in text), "")
    return {"duration_seconds": duration, "aspect_ratio": ratio}


def _result(intent: str, reason: str, text: str) -> dict:
    generates = intent in ("ad_video", "poster_image", "image", "video_clip")
    slots = _slots(text) if generates else {"duration_seconds": 0, "aspect_ratio": ""}
    tags = read_tags(text, slots["duration_seconds"]) if generates else dict(EMPTY_TAGS)
    if generates:
        forced = {"poster_image": {"text"}, "ad_video": {"multi_shot", "long"}}.get(intent, set())
        wanted = set(tags["needs"]) | forced
        if _mentions(text, REFERENCE_WORDS):
            wanted.add("identity")
        tags["needs"] = [need for need in NEED_ORDER if need in wanted]
    return {
        "intent": intent,
        "reason": reason,
        "brief": _brief(text) if generates else "",
        "prompt": _brief(text) if generates else "",
        **slots,
        **tags,
        "uses_reference_image": bool(generates and _mentions(text, REFERENCE_WORDS)),
        "question": CLARIFY_FALLBACK if intent == "clarify" else "",
    }


def join_turns(history: list[dict], text: str) -> str:
    """多轮时把用户之前说过的话直接接在前面，不做任何取舍。"""
    return "；".join([turn["text"] for turn in history if turn.get("role") == "user"] + [text])


def classify_by_keywords(text: str) -> dict:
    """句子里有哪个词就判成哪一类。"""
    blocked = _mentions(text, OUT_OF_SCOPE_WORDS)
    if blocked:
        return _result("out_of_scope", f"句子里有「{blocked}」，这类事平台办不了。", text)
    for intent, words in RULES:
        hit = _mentions(text, words)
        if hit:
            return _result(intent, f"句子里有「{hit}」，按「{BY_ID[intent].label}」办。", text)
    if _mentions(text, VAGUE_WORDS):
        return _result("clarify", "听得出想做点什么，但没说要图还是要视频。", text)
    return _result("out_of_scope", "没找到和生图、生视频有关的词。", text)
