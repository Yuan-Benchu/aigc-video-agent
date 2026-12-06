"""两种不联网的识别做法。它们是对照组：用来回答「不用大模型能做到几分」。

- 关键词规则：句子里有哪个词就判成哪一类。快、不要钱、每一步都说得清，但只认得写进表里的词。
- 例句最近邻：和一小批标好答案的例句比「字面像不像」，最像的那句是哪一类就判成哪一类。
  这里比的是相邻两个字的组合重合多少，没有用向量模型，所以换个说法就可能认不出来。

两种都返回和 Claude 那边一样的字段：intent、reason、brief、prompt、uses_reference_image、question、
duration_seconds、aspect_ratio，以及分类标签 style、style_stated、use、needs（标签是按 tags.py 里的词找的）。
它们不会润色提示词：prompt 就是去掉客套话的原话。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from app.intent.catalog import BY_ID, CLARIFY_FALLBACK
from app.intent.tags import EMPTY_TAGS, NEEDS, read_tags

EXAMPLES_PATH = Path(__file__).resolve().parent / "examples.json"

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
NEAREST_FLOOR = 0.1  # 和最像的例句都只有这么点像，就当办不了。这个数是拍的，没在考卷上调过


def _mentions(text: str, words: tuple[str, ...]) -> str | None:
    lowered = text.lower()
    return next((word for word in words if word in lowered), None)


def _brief(text: str) -> str:
    return POLITE_PREFIX.sub("", text.strip()).strip(" ，,。")


def read_slots(text: str) -> dict:
    """从句子里抠出时长和比例。没说就是 0 和空字符串。"""
    duration = 0
    found = DURATION.search(text)
    if found:
        duration = int(found.group(1)) * (60 if found.group(2).lower() in ("分钟", "min") else 1)
    else:
        duration = next((seconds for words, seconds in SPOKEN_DURATIONS if words in text), 0)
    ratio = ""
    explicit = RATIO.search(text)
    if explicit:
        ratio = re.sub(r"[：比]", ":", explicit.group(1))
    else:
        ratio = next((value for word, value in RATIO_WORDS if word in text), "")
    return {"duration_seconds": duration, "aspect_ratio": ratio}


def join_turns(history: list[dict], text: str) -> str:
    """把这句话之前用户说过的话接在前面。被反问以后补的那一句，要和前面的连起来看才完整。"""
    return "；".join([turn["text"] for turn in history if turn.get("role") == "user"] + [text])


def _result(intent: str, reason: str, text: str) -> dict:
    generates = intent in ("ad_video", "poster_image", "image", "video_clip")
    slots = read_slots(text) if generates else {"duration_seconds": 0, "aspect_ratio": ""}
    tags = read_tags(text, slots["duration_seconds"]) if generates else dict(EMPTY_TAGS)
    if generates:
        # 和 Claude 那边同一套硬规矩：海报一定要字准，用了自己的图一定要一致，成片一定是多镜头而且长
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


def classify_by_rules(text: str) -> dict:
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


def _pairs(text: str) -> Counter:
    """相邻两个字的组合各出现几次。空格和标点先去掉。"""
    cleaned = re.sub(r"[\s，。、！？,.!?：:；;「」《》“”\"']", "", text.lower())
    return Counter(cleaned[index : index + 2] for index in range(len(cleaned) - 1))


def _likeness(left: Counter, right: Counter) -> float:
    """两句话的字面相似度（余弦），0 是完全不沾边，1 是一模一样。"""
    shared = sum(left[pair] * right[pair] for pair in left.keys() & right.keys())
    size = math.sqrt(sum(count * count for count in left.values())) * math.sqrt(sum(count * count for count in right.values()))
    return shared / size if size else 0.0


@lru_cache(maxsize=1)
def load_examples() -> tuple[dict, ...]:
    return tuple(json.loads(EXAMPLES_PATH.read_text(encoding="utf-8")))


def classify_by_nearest(text: str) -> dict:
    target = _pairs(text)
    score, example = max(((_likeness(target, _pairs(item["text"])), item) for item in load_examples()), key=lambda pair: pair[0])
    if score < NEAREST_FLOOR:
        return _result("out_of_scope", f"和哪句例句都不像（最像的只有 {score:.2f}）。", text)
    return _result(example["intent"], f"最像的例句是「{example['text']}」（相似度 {score:.2f}）。", text)
