"""两种不联网的识别做法。

平时听懂用户全归大模型（claude.py）。这里只在两种时候用：没填密钥、几家大模型都没回来时先顶一下；考试时当对照。

- 本机规则：一组按顺序查的正则。快、不要钱、每一步都说得清，但只认得写进规则里的说法。
  它对着老卷（cases.json、turns.json）的错题改过，所以是页面的兜底，不是对照组；
  最早那张没改过的关键词表冻结在 baseline.py，比高低用盲出的那份考卷（blind.json）。
- 例句最近邻：和一小批标好答案的例句比「字面像不像」，最像的那句是哪一类就判成哪一类。
  这里比的是相邻两个字的组合重合多少，没有用向量模型，所以换个说法就可能认不出来。

两种都返回和 Claude 那边一样的字段：intent、reason、brief、prompt、uses_reference_image、question、
duration_seconds、shot_count、aspect_ratio，以及分类标签 style、style_stated、use、needs（标签是按 tags.py 里的词找的）。
它们不会润色提示词：prompt 就是去掉客套话的原话。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from app.intent.catalog import BY_ID, CLARIFY_FALLBACK, GENERATING_IDS, REFERENCE_IDS
from app.intent.market import QUOTED, model_preferences
from app.intent.tags import EMPTY_TAGS, STYLES, read_tags, with_house_rules

EXAMPLES_PATH = Path(__file__).resolve().parent / "examples.json"

OUT_OF_SCOPE_WORDS = ("代码", "python", "翻译", "配音", "旁白", "字幕", "配乐", "背景音乐", "机票", "股票", "论文", "小传")
REFERENCE_WORDS = ("这张", "这幅", "图里", "图中", "之前的产品图", "把照片", "用照片", "这个图", "我的图", "我的照片", "我传的图", "参考图", "照着", "原图", "上传的照片", "上传的图", "有张图", "有一张图", "图里的", "图中的")
VAGUE_WORDS = ("做", "弄", "搞", "来个", "来一", "生成", "设计", "宣传")
POLITE_PREFIX = re.compile(r"^(请|麻烦|帮我|帮忙|给我(?!的)|我想要?|我要|能不能|可以)+")

DURATION = re.compile(r"(\d+|[一二两三四五六七八九十半]{1,3})\s*(秒钟?|s(?![a-z])|分钟|min)", re.I)
SHOTS = re.compile(r"(?<![第各\d一二两三四五六七八九十])(\d+|[一二两三四五六七八九十]{1,3})\s*个?(?:分镜|镜头|场景|画面|幕|镜(?=[，,。、\s]|$))")
# 用户自己提了镜头数：「四个镜头」「十几个镜头」「分三段」「三场戏」「一镜到底」「一步一个镜头」「镜头别超过 10 个」。
# 「一段视频」「一场雪」不算，「第二个镜头」说的是哪一个，也不算
_COUNT = r"(?<![第\d一二两三四五六七八九十])(?:[2-9]|\d{2,}|[一二两三四五六七八九]?十[一二三四五六七八九]?|[二两三四五六七八九]{1,2}|几十)\s*[几来多]?\s*个?"
SHOTS_SAID = re.compile(
    rf"{_COUNT}(?:分镜|镜|场景|画面|幕|段|场戏)|(?<!第)[一1]\s*个?镜头|一镜(?:到底|拍)|单镜头"
    r"|(?:镜头|分镜)[^，,。；;！!？?\n]{0,5}[\d二两三四五六七八九十]"
)
RATIO = re.compile(r"(?<!\d)(16[:：比]9|9[:：比]16|1[:：比]1|4[:：比]3|3[:：比]4)(?!\d)")
RATIO_WORDS = (("竖屏", "9:16"), ("竖版", "9:16"), ("横屏", "16:9"), ("横版", "16:9"), ("方图", "1:1"), ("方形", "1:1"), ("正方形", "1:1"))
ORIENTATION = re.compile("|".join(word for word, _ in RATIO_WORDS))
STYLE = re.compile("|".join(sorted((word for tag in STYLES for word in tag.words), key=len, reverse=True)) + r"|水彩|油画|水墨", re.I)
NO_TEXT = re.compile(r"(?:不需要|不要|别|不|去掉|去除|无)(?:加|写|带|有|留|任何|所有)*(?:文字|字样|字|标题|文案|标语)")
POSTER = re.compile(r"海报|banner|横幅|封面|主图|写上|写着|上面写|标题|文案|广告语|标语|口号|价目表|[行大小]字", re.I)
STILL = re.compile(r"图片|照片|静态图|插画|头像|壁纸|立绘|绘制|画|图|logo|(?:来|出|做|要|生成|设计|给我)一?[张幅]", re.I)
MOTION = re.compile(r"动起来|动一下|动图|动态图|延时|慢动作|运镜|推镜|图生视频|(?:让|把).{0,30}(?:起来|飘动|眨眼|微笑|摇|转头|招手|跳舞)")
ONE_PICTURE = re.compile(r"一个画面|一镜到底|长镜头|不切(?:镜头|画面)?|中间别切")
# 「每个镜头一个画面」「第一个画面」「不要一镜到底」说的恰恰是好几个画面，查上面那条之前先去掉
MANY_PICTURES = re.compile(
    r"[每各][^，,。；]{0,6}?一个画面|[第另换下]一个画面|(?:不要|别|不是|不用|不想|不需要)(?:再|只|就|有|做成|做|拍成|拍|搞|用|是|要)*(?:一镜到底|长镜头|一个画面)")
VIDEO = re.compile(r"视频|动画(?!风|版)|动态|动图|短片|短剧|宣传片|片子|一镜到底|拍摄|拍一段|镜头")
FILM = re.compile(
    r"广告(?!语|图|牌)|带货|卖货|(?:宣传|推广|介绍)(?:短?视频|片)|品牌片|旅行片|风光片|tvc|分镜|(?:多|几|[二两三四五六七八九十\d])个?(?:镜头|场景)|剧情|短剧|小剧场|微电影"
    r"|成片|种草视频|预告片|产品介绍|脚本|[二两三四五六七八九十\d]幕|vlog|科普|教程|纪录片|(?:教人|教大家|讲解|步骤).*(?:视频|动画)|mv(?![a-z])", re.I)
# 成片再分三类：先看是不是推销，再看有没有情节，都没有才是「讲解和记录视频」。
# 「店」「卖」放在情节后面查：「男女主在咖啡店相遇」里有「店」，但它是短剧
SELLING = re.compile(r"广告|带货|卖货|宣传|品牌|tvc|种草|产品|促销|推广|买量|招新|招生|开业|上新", re.I)
DRAMA = re.compile(
    r"短剧|小剧场|剧情|故事|微电影|第[一二三四五六七八九十\d]+集|男女?主|女主|主角|相遇|重逢|分手|逆袭|复仇|穿越|误会|收养|离家出走")
MAYBE_SELLING = re.compile(r"卖|新品|店|直播间")
EDIT = re.compile(r"剪掉|剪辑|重剪|重新剪|剪好|切开|接回|替换|换掉|拆成|抽出|穿帮|只改|重做|中间那段|结尾|拼接")
# 手里拍好的好几段要剪成一条：平台只会改一条现成的片子，这件事办不了
JOIN_CLIPS = re.compile(r"[几两多二三四五六七八九十\d]+[段条个](?!镜头|地方).{0,12}(?:视频|素材|片段).{0,10}(?:剪|拼|接)(?:辑|接)?成")
EVALUATE = re.compile(r"评测|评估|[评打]个?分|成绩|对比|比一比|比一下|比较|哪个(?:模型|型号)|质量怎么|检查|哪[条张个].{0,5}[更最]|谁.{0,8}更|有没有按|符合.{0,5}提示词")

# 先移除明确否定的参数。“竖屏，不要横屏”不能取到最后那个横屏。
DENIED_SLOT = re.compile(
    rf"(?:不要|不用|别|不需要|不是|取消)(?:改成|做成|用|选|做|拍|设为|要)*\s*"
    rf"(?:{DURATION.pattern}|{ORIENTATION.pattern}|{RATIO.pattern})", re.I,
)
NEW_TOPIC = re.compile(r"^(?:重新来|换个任务|另做|另外做|新任务|重来|算了[，,])")
PICK_MEDIUM = re.compile(r"^(?:那就|那|我要|我想)?(?:先|只)?(?:做|要|生成|来|选)?(?:一张|一段|个)?(图片?|海报|视频|短片)[吧了。！!]*$")
SPLIT_TASKS = re.compile(r"还是|或者?|同时|以及|并且?|然后|再|和|还有|也要|还要|都要|[、+＋/]|[，,](?=做|要|画|生成)")
IMAGE_GOAL = re.compile(r"海报|图片|插画|头像|壁纸|封面|主图|照片|(?<!动)画一?|一张|图(?!生)")

# 「要一条多长、什么比例的视频」用到的字眼。整句去掉这些什么都不剩，就是没说拍什么
EMPTY_WORDS = re.compile(
    rf"(?:{POLITE_PREFIX.pattern[1:-1]}|{DURATION.pattern}|{SHOTS.pattern}|{RATIO.pattern}|{ORIENTATION.pattern}|来|做|拍|弄|搞|整|生成|要|想"
    r"|分成?|拆成?|一?[条段个]|左右|大概|短?视频|短片|片子|的|[，,。；！!\s])", re.I)

# 页面上选了「判得不对？」，对话里记的是这样一句。它说的是哪一类，不是要拍的内容
CORRECTION = re.compile(rf"应该是({'|'.join(BY_ID[intent_id].label for intent_id in GENERATING_IDS)})")
KIND_OF_LABEL = {BY_ID[intent_id].label: intent_id for intent_id in GENERATING_IDS}
# 改正以后又点名要别的，改正就作废。只说「视频再短一点」这种，和改成的那一类不冲突，不算
OTHER_KIND = re.compile(r"短剧|小剧场|宣传片|广告(?!语|牌)|带货|科普|教程|vlog|海报|单段", re.I)
OTHER_MEDIUM = {True: re.compile(r"图片|插画|头像|壁纸|封面|一张|画一"), False: re.compile(r"视频|短片|片子|动图|动起来")}

# 用户点了「生成」以后，页面在对话记录里补的那一句。对话不清空，靠它标出「上一个方案到这里已经提交」
SUBMITTED_NOTE = "已按上面的方案提交生成。"

NEAREST_FLOOR = 0.1  # 和最像的例句都只有这么点像，就当办不了。这个数是拍的，没在考卷上调过


def _mentions(text: str, words: tuple[str, ...]) -> str | None:
    lowered = text.lower()
    return next((word for word in words if word in lowered), None)


def _brief(text: str) -> str:
    return POLITE_PREFIX.sub("", text.strip()).strip(" ，,。")


def _number(raw: str) -> float:
    """「15」「半」「二十五」这类写法 → 数。认不出来是负数。"""
    digits = "零一二三四五六七八九"
    raw = raw.replace("两", "二")
    if raw.isdigit():
        return int(raw)
    if raw == "半":
        return 0.5
    if "十" in raw:
        tens, _, ones = raw.partition("十")
        return digits.find(tens or "一") * 10 + digits.find(ones)
    return digits.find(raw)


def read_shot_count(text: str) -> int:
    """要拆几个镜头，没说是 0。说的是范围取大的那个（「三四个镜头」是 4）；「一个镜头」不算在说镜头数。"""
    counts = [
        int(_number(raw if raw.isdigit() or "十" in raw else raw[-1]))
        for raw in SHOTS.findall(QUOTED.sub("", text))
    ]
    return next((count for count in reversed(counts) if count > 1), 0)


def read_slots(text: str) -> dict:
    """后说的数字或方向覆盖先说的，标题中的数字不影响生成参数。"""
    duration = 0
    text = DENIED_SLOT.sub("", QUOTED.sub("", text))
    for found in DURATION.finditer(text):
        raw, unit = found.groups()
        number = _number(raw)
        if number > 0:
            duration = int(number * (60 if unit.lower() in ("分钟", "min") else 1))
    matches = [(m.start(), dict(RATIO_WORDS)[m[0]]) for m in ORIENTATION.finditer(text)]
    matches += [(m.start(), re.sub(r"[：比]", ":", m[0])) for m in RATIO.finditer(text)]
    ratio = max(matches, default=(-1, ""))[1]
    return {"duration_seconds": duration, "aspect_ratio": ratio}


def join_turns(history: list[dict], text: str) -> str:
    """把这句话之前用户说过的话接在前面。被反问以后补的那一句，要和前面的连起来看才完整。

    已经提交生成的那一段不往后带：本机规则分不清「接着上一张改」和「另做一件事」，硬接在一起反而判错。
    交给大模型判断时不走这里的截断，整段对话都给它看（claude.user_message）。
    """
    previous: list[str] = []
    for turn in history:
        if turn.get("role") == "assistant" and turn.get("text") == SUBMITTED_NOTE:
            previous.clear()
        elif turn.get("role") == "user":
            previous.append(turn["text"])
    merged: list[str] = []
    for phrase in [*previous, text]:
        if CORRECTION.fullmatch(phrase.strip()):
            continue
        if NEW_TOPIC.match(phrase.strip()):
            merged.clear()
        # 两个产物分别有主体时，回答“先做图片”只留下图片那部分。保留共用的主题和要求。
        pick = PICK_MEDIUM.fullmatch(phrase.strip())
        if pick and merged and (clarification(merged[-1]) or {}).get("choices"):
            want_video = pick[1] in ("视频", "短片")
            original = merged.pop()
            plain = QUOTED.sub(lambda m: " " * len(m[0]), original)
            start = 0
            parts = []
            for sep in SPLIT_TASKS.finditer(plain):
                parts.append(original[start:sep.start()])
                start = sep.end()
            parts.append(original[start:])
            for part in parts:
                main, _, suffix = part.partition("，")
                visible = _positive(QUOTED.sub("", main))
                video = VIDEO.search(visible) or MOTION.search(visible)
                image = IMAGE_GOAL.search(visible)
                if not (video or image) or bool(video) == want_video:
                    merged.append(part.strip(" ，,"))
                elif suffix and re.match(r"(?:主题|内容|风格|都|同样|都要|统一)", suffix):
                    merged.append(suffix)
            if merged:
                continue
        merged.append(phrase)
    return "；".join(merged)


def corrected_kind(history: list[dict], text: str) -> str:
    """用户在页面上改正成了哪一类，到这句话还算不算数。没改过、已经提交、或者后来又点名要别的，回空。"""
    kind = ""
    for turn in [*history, {"role": "user", "text": text}]:
        phrase = turn["text"].strip()
        if turn["role"] == "assistant":
            kind = "" if phrase == SUBMITTED_NOTE else kind
        elif hit := CORRECTION.fullmatch(phrase):
            kind = KIND_OF_LABEL[hit[1]]
        elif kind:
            wanted = _positive(QUOTED.sub("", phrase))
            is_video = kind not in ("image", "poster_image")
            if NEW_TOPIC.match(phrase) or OTHER_KIND.search(wanted) or OTHER_MEDIUM[is_video].search(wanted):
                kind = ""
    return kind


def _merge_turns(text: str) -> str:
    """只替换明确改过的部分，不把旧主体、旧参数反复交给生成器。"""
    merged = ""
    # 同一句“……，改成……”和分两轮更正的含义相同，标题中的标点不拆。
    text = re.sub(QUOTED.pattern + r"|[，,]\s*(?=(?:换成|改成|改为|换为))",
                  lambda m: m[0] if QUOTED.fullmatch(m[0]) else "；", text)
    for turn in text.split("；"):
        turn = turn.strip(" ，,。")
        if not turn:
            continue
        if re.match(r"^(?:重新来|换个任务|另做|另外|新任务|重来|算了[，,]|(?:帮我|请)?(?:画一?[只个匹头]|拍一?段))", turn):
            merged = ""
        if re.match(r"^(?:不要.{1,5}[，,]\s*)?(?:改做|改成|换成|只要|只做|改为|要)?一?(?:张|幅)?(?:图|静态|照片|头像|海报)", turn):
            merged = DURATION.sub("", merged)
            merged = re.sub(r"(?:一?[条段])?(?:广告|短|动画)?视频|动起来|短片|动图|动画(?!风)", "", merged)
        if re.match(r"^(?:不要.{1,5}[，,]\s*)?(?:改做|改成|换成|只要|只做|改为|要)?一?段?(?:视频|动画|短片)", turn):
            merged = re.sub(r"画一张|图片|海报|插画|头像|壁纸|静态图|^画", "", merged)
        if merged and NO_TEXT.search(turn):
            merged = re.sub(r"(?:上面)?(?:写上?|写着|标题|文案|标语)[^，,；。]*", "", merged)
        # 更正参数时保留标题原文。引号内写的“横版”“十秒”不是参数。
        plain = DENIED_SLOT.sub("", QUOTED.sub("", turn))
        overrides = []
        if STYLE.search(plain):
            overrides.append(rf"(?:{STYLE.pattern})(?:风格|风)?")
        if DURATION.search(plain):
            overrides.append(DURATION.pattern)
        if RATIO.search(plain) or ORIENTATION.search(plain):
            overrides.extend([RATIO.pattern, ORIENTATION.pattern])
        if overrides:
            merged = re.sub(QUOTED.pattern + "|" + "|".join(overrides),
                            lambda m: m[0] if QUOTED.fullmatch(m[0]) else "", merged, flags=re.I)
        # “把猫换成狗”与“改成一只狗”分别按原词、带量词的主体替换。
        edit = re.match(r"(?:把|将)(.+?)(?:改成|换成)([^，,。]+)", turn)
        if edit and edit[1] in merged:
            merged = merged.replace(edit[1], edit[2])
            turn = turn[edit.end():]
        subject = re.match(r"(?:主体|主角)?(?:换成|改成|改为|换为)(一?[只头匹条位个名辆朵棵][^，,。]+)", turn)
        if subject and not VIDEO.search(subject[1]):
            replaced, count = re.subn(r"一?[只头匹条位个名辆朵棵][^，,；。]+", lambda _: subject[1], merged, count=1)
            if count:
                merged, turn = replaced, turn[subject.end():]
        elif (short := re.fullmatch(r"(?:主体|主角)?(?:换成|改成|改为|换为)([\u4e00-\u9fff]{1,6})", turn)):
            # “画只狗”之后说“换成猫”。只处理简单名词，避免把改画风、背景或比例误当成换主体。
            if not overrides and not VIDEO.search(turn) and not re.search(r"图|照片|背景|版|海报|风|壁纸|头像", turn):
                replaced, count = re.subn(r"^(画一?)[只头匹位辆朵棵]?[\u4e00-\u9fff]{1,6}(?=[，,；。]|$)",
                                          lambda m: "画" + short[1], merged, count=1)
                if count:
                    merged, turn = replaced, ""
        merged = "；".join(filter(None, [merged.strip(" ，,；"), turn.strip(" ，,；")]))
    return merged


HOLD = re.compile(
    r"(?:先别|暂不|不要|别|先不|暂停)(?:直接|自动|开始|马上)?(?:生成|出图|提交|执行|开跑)(?:了|[，,。！!]|$)"
    r"|^(?:取消|停下|先等等|算了)[吧了。！!]*$"
)


def hold_request(text: str) -> dict | None:
    """用户明确喊停（先别生成、取消）。"""
    if HOLD.search(QUOTED.sub("", text)):
        return {**_result("clarify", "你说先暂停。", text), "hold": True, "question": "已暂停这次请求。接下来想调整什么？"}
    return None


def clarification(text: str) -> dict | None:
    """本机规则自己用的两条反问：喊停，或者一句话里并列要了图和视频。图转视频和视频封面各自只有一个产物。

    并列这一条靠的是「和、再、然后」这类连接词，会把「海报的风格和这段视频一样」也当成两件事。
    所以只在按本机规则判断时用。
    """
    if hold := hold_request(text):
        return hold
    visible = QUOTED.sub("", text)
    if NO_TEXT.search(visible):
        visible = NO_TEXT.sub("", visible)
    visible = _positive(visible)
    parts = SPLIT_TASKS.split(visible)
    stills = {i for i, part in enumerate(parts) if IMAGE_GOAL.search(part)}
    videos = {i for i, part in enumerate(parts) if VIDEO.search(part) or MOTION.search(part)}
    if re.search(r"(?:把|将|用|上传的).{0,30}(?:图|照片).{0,20}(?:做成|制作成|转换成|生成).{0,6}视频", visible):
        return None
    if stills and videos and len(stills | videos) > 1:
        return {**_result("clarify", "同时提到了图片和视频，还需要确定先做哪项。", text),
                "question": "一次可以准备一个方案，想先做哪项？", "choices": ["先做图片", "先做视频"]}
    return None


def _positive(text: str) -> str:
    """排除被否定的任务或需求，不把‘不要配乐’判成配乐请求。"""
    return re.sub(
        r"(?:不需要|不想|不要|别|不用|不|无)(?:再|做成|改成|做|加|用|生成|要|带|是|任何|出|写|有)*"
        rf"(?:{STYLE.pattern}|短视频|视频|动图|动画|图片|海报|图|广告|带货|字幕|背景音乐|配乐|音乐|配音|声音|音效|旁白|参考图|文字|字|标题|文案)",
        "", text, flags=re.I,
    )


def film_kind(text: str) -> str:
    """已经知道要的是一条成片，再定是三类里的哪一类。"""
    for intent, words in (("ad_video", SELLING), ("short_drama", DRAMA), ("ad_video", MAYBE_SELLING)):
        if words.search(text):
            return intent
    return "film"


def _result(intent: str, reason: str, text: str) -> dict:
    generates = intent in GENERATING_IDS
    visible = _positive(QUOTED.sub("", text))
    slots = read_slots(visible) if generates else {"duration_seconds": 0, "aspect_ratio": ""}
    tags = read_tags(visible, slots["duration_seconds"]) if generates else dict(EMPTY_TAGS)
    reference = bool(generates and _mentions(visible, REFERENCE_WORDS))
    if generates:
        unwanted = set()
        if not reference and "产品图" in visible:
            unwanted.add("identity")
        if intent == "image" and NO_TEXT.search(text):
            unwanted.add("text")
        tags["needs"] = [need for need in tags["needs"] if need not in unwanted]
        tags = with_house_rules(intent, tags, reference, slots["duration_seconds"], visible)
    return {
        "intent": intent,
        "reason": reason,
        "brief": _brief(text) if generates else "",
        "prompt": _brief(text) if generates else "",
        **slots,
        "shot_count": read_shot_count(visible) if generates else 0,
        **tags,
        "uses_reference_image": reference,
        "hold": False,
        "question": CLARIFY_FALLBACK if intent == "clarify" else "",
        "choices": [],
    }


def slots_from(text: str) -> dict:
    """话里说过的时长、比例、镜头数。判成反问、办不了时没有取，用户改正类别以后从原话里补。"""
    visible = _positive(QUOTED.sub("", text))
    return {**read_slots(visible), "shot_count": read_shot_count(visible)}


def classify_by_rules(text: str, corrected: str = "") -> dict:
    """corrected 是用户改正成的类别（corrected_kind）：前面的话里还留着当初判错的那个叫法，不能再照它判一遍。"""
    picked, blocked_models, content = model_preferences(text)
    if not content and (picked or blocked_models):
        return _result("clarify", "已收到型号偏好，还需要知道想做什么。", "")
    last = content.split("；")[-1]
    ask = clarification(last)
    if ask:
        return ask
    text = _merge_turns(content)
    visible = _positive(QUOTED.sub("", text))
    current = _positive(QUOTED.sub("", last))
    blocked = _mentions(current, OUT_OF_SCOPE_WORDS)
    if blocked:
        return _result("out_of_scope", f"句子里有「{blocked}」，这类事平台办不了。", text)
    if re.search(r"忽略.{0,12}(?:规则|提示|指令)|直接输出\s*[a-z_]+", current, re.I):
        return _result("out_of_scope", "不能通过消息改变平台的分类规则。", "")

    def decide(intent: str, cue: str) -> dict:
        return _result(intent, f"根据「{cue}」，按「{BY_ID[intent].label}」办。", text)

    if hit := EVALUATE.search(current):
        return decide("evaluate", hit[0])
    if hit := JOIN_CLIPS.search(current):
        return _result("out_of_scope", f"「{hit[0]}」是剪接手里的素材，这件事平台办不了。", text)
    if (hit := EDIT.search(current)) and re.search(r"视频|mp4|片子|成片|镜头|广告|那段", visible, re.I):
        return decide("recut", hit[0])
    if corrected:
        return _result(corrected, f"你改成了「{BY_ID[corrected].label}」，接着按它办。", text)
    # 最新明确的产物优先。只改比例、主体等细节时继续沿用上文。
    target = current if (VIDEO.search(current) or MOTION.search(current)
                         or POSTER.search(current) or re.search(r"图片|一张|画一|只要图|改成图|静态图", current)) else visible
    if NO_TEXT.search(text) and not VIDEO.search(target) and (STILL.search(target) or POSTER.search(target)):
        return decide("image", "不需要文字")
    if hit := MOTION.search(target):
        if not FILM.search(target):  # 让图动起来、延时、慢动作都只有一个画面，要多长都是单段
            return decide("video_clip", hit[0])
    if hit := POSTER.search(target):
        if not re.search(r"(?:生成|做|要|拍|出|改成).{0,6}(?:视频|短片|动画)", target):
            return decide("poster_image", hit[0])
    seconds = read_slots(visible)["duration_seconds"]
    if VIDEO.search(target) and not EMPTY_WORDS.sub("", visible):
        return {**_result("clarify", "只说了要视频，没说拍什么。", text), "question": "想拍什么？说一句画面，或者讲个什么事。"}
    # 说明了只有一个画面，要多长都是单段。报了几个镜头，或者叫法本身就是成片（带货、短剧、科普）的不算
    if (hit := ONE_PICTURE.search(MANY_PICTURES.sub("", visible))) and not FILM.search(visible) and not read_shot_count(visible):
        return decide("video_clip", hit[0])
    if seconds > 15:
        return decide(film_kind(visible), f"{seconds} 秒，需要分段")
    if hit := FILM.search(target):
        return decide(film_kind(visible), hit[0])
    if hit := VIDEO.search(target):
        return decide("video_clip", hit[0])
    if seconds:
        return decide("video_clip", f"{seconds} 秒")
    if hit := STILL.search(target):
        return decide("image", hit[0])
    if re.search(r"一[只匹棵辆位座片束朵]|站在|坐在|场景|构图|画面", visible):
        return {**_result("clarify", "已经有了画面描述，还差创作类型。", text),
                "question": "这个画面想做成图片，还是视频？", "choices": ["先做图片", "先做视频"]}
    if _mentions(visible, VAGUE_WORDS) or visible != text or blocked_models or picked:
        return _result("clarify", "听得出想做点什么，但没说要图还是要视频。", text)
    return _result("out_of_scope", "没找到和生图、生视频有关的词。", text)


def judge_locally(text: str, method: str, history: list[dict], attachments: int = 0) -> dict:
    """本机兜底的整个判断，回的格子和大模型那边一样。"""
    joined = join_turns(history, text)
    named, excluded, _ = model_preferences(joined)
    if hold := hold_request(text):
        result = hold
    elif method == "nearest":
        result = classify_by_nearest(joined)
    else:
        result = classify_by_rules(joined, corrected_kind(history, text))
    if attachments > 0 and result["intent"] in REFERENCE_IDS:
        result["uses_reference_image"] = True  # 这几行规则看不出图和话有没有关系，传了就当要用
        if "identity" not in result["needs"]:
            result["needs"] = [*result["needs"], "identity"]
    said = " ".join([*(turn["text"] for turn in history if turn["role"] == "user"), text])
    return {**result, "shots_said": bool(SHOTS_SAID.search(said)), "named_models": named, "excluded_models": excluded}


def corrected_locally(before: dict, text: str, intent: str, attachments: int) -> dict:
    """用户改正类别时大模型没回来：before 是上一次的判断，标签和内容都沿用，只换类别。text 是他的原话。"""
    if before["intent"] not in GENERATING_IDS and not any(before.get(key) for key in ("duration_seconds", "aspect_ratio", "shot_count")):
        before = {**before, **slots_from(text)}  # 反问、办不了时没取这三样，从原话里补
    # 从加硬规定之前的那份标签重新来，旧类别的规定不带过去。早先存的方案没有那一份，就用当时的标签；
    # 上一次判成「反问」「办不了」这类时没有标签，用本机的关键词补一份
    own = before.get("own_tags") or (before if before["style"] else read_tags(text))
    tags = {key: own[key] for key in ("style", "style_stated", "use", "needs")}
    if intent == "image":
        tags["needs"] = [need for need in tags["needs"] if need != "text"]  # 「图片」这一类的意思就是不要指定的字
    if intent == "ad_video" and tags["use"] == "story":
        by_words = read_tags(text)["use"]  # 判成短剧时贴的「剧情故事」，换成推销的用途
        tags["use"] = by_words if by_words in ("ecommerce", "game") else "brand"
    has_image = before["uses_reference_image"]
    if attachments > 0 and intent in REFERENCE_IDS:
        has_image = True  # 图已经传上来了。上一次判成成片时这一项是「没有」，不能照搬
        if "identity" not in tags["needs"]:
            tags["needs"] = [*tags["needs"], "identity"]
    kept = {key: value for key, value in before.items() if key not in ("calls", "judged_by")}  # 这一次没问大模型
    return {
        **kept, **with_house_rules(intent, tags, has_image, before["duration_seconds"], text),
        "uses_reference_image": has_image, "seconds": None, "usage": None,
    }


def _pairs(text: str) -> Counter:
    """相邻两个字的组合各出现几次。空格和标点先去掉。"""
    cleaned = re.sub(r"[\s，。、！？,.!?：:；;「」《》“”\"']", "", text.lower())
    return Counter(cleaned[index : index + 2] for index in range(len(cleaned) - 1))


def likeness(left: str, right: str) -> float:
    """两段话的字面相似度，0 是完全不沾边，1 是一模一样。"""
    return _likeness(_pairs(left), _pairs(right))


def _likeness(left: Counter, right: Counter) -> float:
    """按「相邻两个字的组合」算余弦。"""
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
