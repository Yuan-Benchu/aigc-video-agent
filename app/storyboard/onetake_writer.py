"""「一次出完」的长提示词是怎么写出来的（为什么要写、查什么，在 onetake.py）。

凡是错不得的都由程序写：总共几秒几镜、第几秒切、每一小段从几秒到几秒、一直要守的、不许出现的。大模型只管填格子，分两步：
1. 一张「定稿单」：看着首帧图，定下每样东西固定叫什么、长什么样，每一镜从哪里拍、第几秒发生什么，第一帧和最后一帧各样东西在哪。
2. 几镜同时写：一人一镜，各自拿到整张定稿单、前一镜的结尾和后一镜的开头。这样快，又不会各写各的接不上。

写完程序查一遍，不合格的格子带着毛病只补要一次。哪家大模型来写、断了换谁，由外面给（Writer）。
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import httpx

from app.evaluation.media import read_image, resize_to_side
from app.intent.claude import IntentError, ask as ask_claude, usage_of
from app.intent.gpt import answer_of, read_payload, usage_of as gpt_usage_of
from app.intent.outline import MENTION_LINE, mentioned
from app.storyboard.onetake import (
    MAKES_CUTS, NUMBERS, asking_for, characters, cut_times, moments, named_to_film, needed_characters, shot_title, spans_of,
    texts_on_screen, wording_faults,
)

DEEPSEEK_WRITER, GPT_WRITER, CLAUDE_WRITER = "deepseek-flash", "gpt-6-luna", "claude-haiku-5-5"  # 每家用哪个型号写。先问谁、为什么：docs/onetake/README.md
PICTURE_SIDE = 1024  # 首帧图长边缩到这么多像素再给大模型看，看得清、又省钱
MAX_TOKENS = 16_000  # 想的那部分也算在里面。两镜分两万字时，一镜要写八千多字
DEEPSEEK_EFFORT = "none"  # 不先想：规矩已经写得很细，它一想就是三万多个 token、两分半钟，照样写成这些
WAIT_SECONDS = 150.0


# ---- 谁来写 ----


@dataclass(frozen=True)
class Writer:
    """一家能写提示词的大模型。ask 收（规矩，一来一回的话，首帧图，回话格式），回（填好的格子，用量）；没成抛 IntentError。"""

    model: str
    ask: Callable[[str, list[str], Path | None, dict], tuple[dict, dict]]


def _picture(path: Path) -> str:
    image = read_image(path)
    small = resize_to_side(image, min(PICTURE_SIDE, max(image.shape[:2])))
    return base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode("ascii")


def _read(answer: str, who: str) -> dict:
    try:
        return json.loads(answer or "")
    except json.JSONDecodeError as error:
        raise IntentError(f"{who} 回的不是约定的格式。") from error


def _messages(turns: list[str], opening: list[dict]) -> list[dict]:
    """第一句带着图，后面一句你一句我一句。"""
    rest = [{"role": "assistant" if index % 2 else "user", "content": text} for index, text in enumerate(turns) if index]
    return [{"role": "user", "content": opening}, *rest]


def gpt_writer(client, model: str, effort: str = "low") -> Writer:
    """接口像 GPT 的两家都用它。effort 是动笔前想多深。"""
    def ask(rules: str, turns: list[str], picture: Path | None, schema: dict) -> tuple[dict, dict]:
        opening: list[dict] = [{"type": "input_text", "text": turns[0]}]
        if picture:
            opening.insert(0, {"type": "input_image", "image_url": f"data:image/jpeg;base64,{_picture(picture)}"})
        try:
            payload = read_payload(client.create({
                "model": model, "instructions": rules, "input": _messages(turns, opening), "max_output_tokens": MAX_TOKENS,
                "store": False, "reasoning": {"effort": effort},
                "text": {"format": {"type": "json_schema", "name": "sheet", "strict": True, "schema": schema}},
            }), model, client.house)
        except httpx.TransportError as error:
            raise IntentError(f"没等到 {client.house.company} 的回音。") from error
        answer, refused = answer_of(payload, "写提示词", client.house.name)
        if refused:
            raise IntentError(f"{client.house.name} 因为安全规则没有写。")
        return _read(answer, client.house.name), gpt_usage_of(payload.get("usage"))

    return Writer(model, ask)


def claude_writer(client, model: str) -> Writer:
    def ask(rules: str, turns: list[str], picture: Path | None, schema: dict) -> tuple[dict, dict]:
        opening: list[dict] = [{"type": "text", "text": turns[0]}]
        if picture:
            opening.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _picture(picture)}})
        response, _ = ask_claude(client, model, {
            "model": model, "max_tokens": MAX_TOKENS, "system": rules, "messages": _messages(turns, opening),
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        })
        if response.stop_reason in ("refusal", "max_tokens"):
            why = "因为安全规则没有写" if response.stop_reason == "refusal" else "写到一半被字数上限截断了"
            raise IntentError(f"Claude {why}。")
        return _read(next((block.text for block in response.content if block.type == "text"), ""), "Claude"), usage_of(response.usage)

    return Writer(model, ask)


# ---- 第一步：定稿单 ----

MOST_IDLE_SECONDS = 2.0  # 一镜里最多隔这么久没有新的事，再久就是在拖
WORDS_PER_SECOND = 5  # 人说话大约一秒这么多字

SHEET_RULES = """你是分镜导演。一条 {total} 秒的短片要一次交给生视频的模型出完，共 {count} 镜，镜头之间硬切。那个模型只看得到一张首帧图（附的这张，第一镜从它开始）和一份文字。你先写一张定稿单：每样东西固定叫什么、长什么样，每一镜从哪里拍、第几秒发生什么，第一帧和最后一帧各样东西在哪。后面几个人照着它分头写，一人一镜，互相看不到，所以每一处都要写死，不留两可的说法。

规矩：
1. 首帧图上看得到的照图写：长相、颜色、衣着，东西在画面哪一边、占多大，光从哪边来。图上没有的，照 <outline> 和 <shots> 写；那里也没有的，定一个普通的。
2. 只用 <outline> 和 <shots> 里有的人、物、事。每一镜要拍的一件都不能少，不加新的人物、情节、台词。<named> 里的每一样，都在 beats 或者 details 里用原来的说法写到一次。
3. 每样东西一个固定称呼，不超过八个字，全文只用这一个，不写「它」「他」「她」。称呼里带颜色的，后面写长相时要是同一个颜色。
4. 会变的只写在 shots 里：在哪只手里、放在哪、开着还是关着、第几镜做什么。别的格子只写从头到尾不变的样子，不提第几镜、第几秒。
5. 机位都在同一侧：谁在左、谁在右，几镜都不反。左右一律按画面的左右。
6. 后一镜的 first 要等于前面几步已经变成的样子：人在哪、手里拿着什么、东西在哪、是好是坏都一样，只是换了角度看。中间隔了时间、换了地方的，写明现在是什么样。写完从头对一遍。
7. 动作做得到：几秒里做得完，先有因、后有果，手够得着，脚踩得实，重的东西不轻飘。
8. 画面里不出现字：<shots> 里要上屏的字（字幕、价格、标语、屏幕上的字，<texts> 里找出来的都是）一个都不写进格子，该有字的地方画成没有字的样子，也不写「画面里没有字」。首帧图上本来就有的字照原样留着，写在长相里。
9. 有人说出口的话抄进 lines，一个字不改；<shots> 里没有就空着，不要编。一秒说四五个字：哪一秒开口写进 beats，留够说完的时间，说完了才切到下一镜。
10. 只写看得见的，不打比方，不写「仿佛」「氛围」「电影感」「充满」这类词。全部用中文写。

每一格写什么：
- picture：先把首帧图从左到右数一遍：每样东西的左右两边各在画面宽度的几成，上下两边在高度的几成，脸和身子朝哪边；亮面在东西的哪一边，影子往哪边倒，看图上已经有的影子，不要推算。后面写位置和光，都照这一格。80 到 160 字。没有附图就空着。
- story：一句话，谁想做什么、碰上什么、最后怎样。40 字左右。
- look：画面的质感，照首帧图写：实拍还是画的，颜色冷暖，布料、毛发、皮肤看不看得清，背景虚不虚。<style> 里说过的不重复。40 到 80 字。
- subjects：主要的人或东西，一到三个。name 是固定称呼。features 是哪一镜都认得出的三个大特征，每个 15 到 30 字。details 是细处：身量和头身比例，脸，头发或毛，衣着，手脚，各有几只，120 到 180 字。feelings 是高兴、着急、发愣的时候脸和身子哪里在动，40 到 60 字；东西没有神情，就写它被碰到时怎样。
- props：反复出现的东西，最多四样。name 是固定称呼。look 是多大（和身边的东西比）、什么颜色、什么做的、有几个，40 到 70 字。behaves 是轻还是重、碰了会怎样，30 到 50 字。
- place：这个地方有什么，各在哪边、远还是近，地面和墙是什么做的。换过地方就一处一处写。120 到 200 字。
- light：光从哪边来、多高、什么颜色，哪里亮哪里暗，影子往哪边倒。80 到 140 字。
- axis：几镜的机位都在哪一侧、多高，画面左边是什么、右边是什么。60 到 100 字。
- shots：一镜一格。
  size 从远景、全景、中景、近景、特写里选一个，相邻两镜不一样。
  angle 是从哪一面拍、多高，十二个字以内（「正面平视」「身后斜侧，低机位」「正侧面，贴地」「斜上方往下看」），几镜都不一样。
  trick 是这一镜的镜头手法，15 到 30 个字：镜头跟着谁、怎么走、什么时候让人看见什么，几镜不重样。比如「机位钉住，晚半拍跟着人转」「先等半拍，再陪着东西一起走，让脸自己进到画面里」「从手里的东西慢慢退出来，退到一张脸」「顺着手的动作摇过去，停在手碰到的东西上」。照这条片子另想，不照抄。
  first 是第一帧：各样东西在画面哪里、什么姿势、朝哪边、占多大，70 到 110 字。
  beats 是依次发生的事，一秒左右一步，中间不空。at 是整条片子的第几秒，只写整秒和半秒，在这一镜的起止之间。what 写谁做什么、碰到什么、结果怎样，20 到 45 字。stays 只写整条片子里真的回不去的三四件大事（「蓝色水杯碎在桌脚边」），别的步子空着。
  last 是最后一帧：各样东西在哪，手脚在哪，动作停在哪一步，70 到 110 字。
- pitfalls：生视频的模型最容易画错的几处，照这条片子写，说清该是什么样。三到六条，每条 30 到 60 字。
- lines：shot 是第几镜，who 是谁说的，words 是原话。"""
SHEET_AGAIN = "这一张有这几处毛病：\n{faults}\n改好这几处，别处照留，把整个 JSON 重新给一遍。"
STRAY = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\uac00-\ud7af\ufffd]+")  # 便宜的型号偶尔会漏出一两个俄文、日文、韩文字母


def _object(**fields: dict) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _list(item: dict) -> dict:
    return {"type": "array", "items": item}


def _shape(name: str) -> dict:
    """重复用的小格子只定义一次，别处引用它。一镜一份地展开写，Claude 会嫌格式太大不收。"""
    return {"$ref": f"#/$defs/{name}"}


WORDS, NUMBER = {"type": "string"}, {"type": "number"}


def _sheet_schema(count: int) -> dict:
    """每一镜一个单独的格子，不用数组：数组会多写一镜、少写一镜。"""
    sheet = _object(
        picture=WORDS, story=WORDS, look=WORDS, subjects=_list(_shape("subject")), props=_list(_shape("prop")), place=WORDS, light=WORDS, axis=WORDS,
        shots=_object(**{f"shot{number}": _shape("shot") for number in range(1, count + 1)}),
        pitfalls=_list(WORDS), lines=_list(_shape("line")),
    )
    return sheet | {"$defs": {
        "subject": _object(name=WORDS, features=_list(WORDS), details=WORDS, feelings=WORDS),
        "prop": _object(name=WORDS, look=WORDS, behaves=WORDS),
        "shot": _object(size=WORDS, angle=WORDS, trick=WORDS, first=WORDS, beats=_list(_shape("beat")), last=WORDS),
        "beat": _object(at=NUMBER, what=WORDS, stays=WORDS),
        "line": _object(shot={"type": "integer"}, who=WORDS, words=WORDS),
    }}


def _shots_of(sheet: dict) -> list[dict]:
    return [sheet["shots"][f"shot{number}"] for number in range(1, len(sheet["shots"]) + 1)]


def _lines_of(sheet: dict, index: int) -> list[str]:
    """第 index 镜（从 0 数）里要说出口的原话。"""
    return [line["words"] for line in sheet["lines"] if line["shot"] == index + 1]


def _end(text: str) -> str:
    """补上句号，几句话才连得起来。"""
    text = text.strip()
    return text if not text or text[-1] in "。！？」”" else f"{text.rstrip('，,；;：:、.')}。"


def _material(project: dict, seconds: list[int]) -> str:
    shots = "\n".join(
        f"{shot_title(index, span)}，{shot.get('shot_size') or '景别没定'}。画面：{shot['scene']}。怎么动：{shot['motion']}"
        for index, (shot, span) in enumerate(zip(project["shots"], spans_of(seconds)))
    )
    named, texts = "、".join(named_to_film(project)), "、".join(texts_on_screen(project))
    return (
        f"<outline>\n{project['brief']}\n</outline>\n<subject>{project['subject']}</subject>\n<style>{project['style']}</style>\n"
        f"<shots>\n{shots}\n</shots>" + (f"\n<named>用户点名要看到的：{named}</named>" if named else "")
        + (f"\n<texts>不画的字：{texts}</texts>" if texts else "")
    )


def _strings(value) -> list[str]:
    """一张单子里写了哪些话。"""
    if isinstance(value, str):
        return [value]
    inside = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [text for item in inside for text in _strings(item)]


def _wording(text: str) -> list[str]:
    """让它出字、配乐的话，和漏进来的外国字母。"""
    stray = STRAY.findall(text)
    return wording_faults(text) + ([f"混进了外国字母「{'」「'.join(stray[:3])}」，换成中文。"] if stray else [])


def _shot_sheet_faults(sheet: dict, index: int, span: tuple[int, int]) -> list[str]:
    """定稿单里一镜的步子：秒数写到别的镜头里，几个人就写乱了；隔太久没有新的事，就是在拖；话要说得完。"""
    beats, (start, end), name, faults = _shots_of(sheet)[index]["beats"], span, f"shot{index + 1}", []
    times = [beat["at"] for beat in beats]
    if not times or times != sorted(times) or not all(start <= at < end for at in times):
        faults.append(f"{name} 的 beats 要从第 {start} 秒写起，按先后排，都在第 {end} 秒之前。")
    elif max(after - before for before, after in zip([start, *times], [*times, end])) > MOST_IDLE_SECONDS:
        faults.append(f"{name} 的 beats 太稀，隔了 {MOST_IDLE_SECONDS:g} 秒以上没有新的事，中间补上这件事的下一步。")
    for words in _lines_of(sheet, index):
        said_at, takes = next((beat["at"] for beat in beats if words[:6] in beat["what"]), None), len(words) / WORDS_PER_SECOND
        if said_at is None or said_at + takes > end:
            faults.append(f"「{words}」要说 {takes:.1f} 秒，在 {name} 的 beats 里写明第几秒开口，第 {end} 秒之前说得完。")
    return faults


def _sheet_faults(sheet: dict, seconds: list[int], named: list[str]) -> list[str]:
    """定稿单上程序看得出来的毛病。角度、景别重了，切过去像没切。"""
    shots, everything = _shots_of(sheet), "\n".join(_strings(sheet))
    faults = _wording(everything)
    if missing := [item for item in named if mentioned(item, everything) < MENTION_LINE]:
        faults.append(f"用户点名的「{'」「'.join(missing)}」没写到，用原来的说法写进去。")
    for index, (left, right) in enumerate(zip(shots, shots[1:]), start=1):
        faults += [
            f"shot{index} 和 shot{index + 1} 的{what}都是「{left[name]}」，换一个。"
            for name, what in (("size", "景别"), ("angle", "机位")) if left[name].strip("。") == right[name].strip("。")
        ]
    return faults + [fault for index, span in enumerate(spans_of(seconds)) for fault in _shot_sheet_faults(sheet, index, span)]


def _sheet_text(sheet: dict, seconds: list[int]) -> dict[str, str]:
    """定稿单 → 提示词里的几节文字，也是发给写每一镜的人看的那一份。键是小标题。"""
    count, shots = len(seconds), _shots_of(sheet)
    subjects = "\n".join(
        f"固定称呼：{one['name']}。{count} 镜都是同一个。\n哪一镜都认得出："
        + "".join(f"{NUMBERS[number]}，{_end(feature)}" for number, feature in enumerate(one["features"][:5]))
        + f"\n细处。{_end(one['details'])}\n神情。{_end(one['feelings'])}"
        for one in sheet["subjects"]
    )
    props = "\n".join(f"固定称呼：{one['name']}。{_end(one['look'])}{_end(one['behaves'])}" for one in sheet["props"])
    rows = "\n".join(
        f"{start:.1f}–{end:.1f} 秒，{shot['size']}，{_end(shot['angle'])}"
        + "".join(f"{beat['at']:.1f} 秒，{_end(beat['what'])}" for beat in shot["beats"]) + f"手法：{_end(shot['trick'])}"
        for shot, (start, end) in zip(shots, spans_of(seconds))
    )
    stays = "".join(f"从第 {beat['at']:.1f} 秒起，{_end(beat['stays'])}" for shot in shots for beat in shot["beats"] if beat["stays"].strip())
    return {
        "主角": subjects, "道具": props, "场景": _end(sheet["place"]), "光": _end(sheet["light"]), "机位轴线": _end(sheet["axis"]),
        f"{count} 镜时间表": f"（总览，后面逐镜细写）\n{rows}\n后面一小段一小段写的秒数，只说明动作走到了哪一步，画面一路连着。"
        + (f"\n有几样东西变了就不变回去。{stays}" if stays else ""),
    }


# ---- 第二步：一人一镜，同时写 ----

SHOT_RULES = """你是分镜导演，和别人分头写同一条片子的提示词，一人一镜。你写的字原样交给生视频的模型：它没看过大纲，只认写出来的字，没写的它会自己编。

<sheet> 是大家共用的定稿单：称呼、长相、位置、光、第几秒发生什么都照它，不改口。<you> 是你写的这一镜。<before> 是前一镜停在哪，<after> 是后一镜从哪开始，你只管接得上，那两镜的事不写，也不提前做。

每一格写什么：
- first：这一镜的第一帧。各样东西在画面哪里、多大、什么姿势、朝哪边，手脚各在哪，哪里亮哪里暗。
- trick：镜头手法。开头一句说清跟着谁、怎么走，再写起点、路径、终点、快慢，焦点先在哪、后在哪。
- slot1、slot2……：每{step}一格，各是第几秒写在 <you> 里。一格往前走一小步，一格接一格，中间不跳，也不回头。每格又分几小格，连起来读是一段话，格子里不写第几秒：
{parts}
- last：这一镜的最后一帧，各样东西、每只手脚各在哪，动作停在哪一步。和 <you> 里说的是同一个样子，写得更细。
- sounds：看得见的动作弄出来的声音，一条一个。at 是第几秒，what 写谁碰着什么、什么声音，十来个字。

一格写成这样（别的片子里的，学它写得多细，不抄它的事）：
{example}

规矩：
1. 从头到尾一个机位连着拍，中间不切镜，不写「切到」「镜头一转」「画面变成」。
2. 定稿单里写明第几秒的事，就在那一格里发生，不早也不晚。用户点名的每一样都要在字里看得到。没有的人、物、事一样都不加。
3. 只写这一格里正在变的。没发生的事、没动的东西一句都不写：「没有碰到」「没有移动」「仍在原处」「保持不变」「不晃」这种半句全删掉，把字用在正在动的地方。
4. 动作做得到：这一格里做得完，手够得着，脚踩得实。东西被碰了才动，动了要有去处。说过在左手的，后面还在左手。
5. 用真人、真动物平常的快慢，不写慢动作、快进、定格、闪白、叠化。
6. 只写看得见的，不写心里想什么，不打比方，不写「仿佛」「好像」「氛围」「电影感」「充满」。神情写成眼皮、眉毛、嘴角、肩膀怎么动。
7. 称呼用定稿单里的那一个，不写「它」「他」「她」。左右都按画面的左右。全部用中文写。
8. 不写会让画面里出字的话，不写配乐，也不写风声、雨声、人群声这种一直响着的声音。{lines_rule}
9. 每一格都是新的，不重复前面说过的话，不拿形容词凑字数。字数不够，就把接触、重量、影子、画面边上的变化写细。"""
LINES_RULE = "\n   有人说话的：从哪一格张嘴，就在那一格写清楚是谁，把整句原话放进引号，一个字不改，全镜只写这一次；一秒说四五个字，后面几格只写嘴唇还在动，不再抄原话，说完了才合上。"
FIRST_SHOT = "没有。你写的是第一镜，第一帧就是附的首帧图，画面里有什么、在哪里，照图写，一处都不能不一样。照图数过一遍："
LAST_SHOT = "没有。你写的是最后一镜，动作做完，停在 <you> 里写的最后一帧。"
REDO = "这几格不合格，只重写这几格，前后照样接得上：\n{faults}\nslots 里 number 填是第几格。first、trick、last 没点到的填空字符串。"

FRAME_WORDS = {"first": 130, "trick": 110, "last": 120}  # 一小段一小段以外的三格各写多少字
SPARE = 1.05  # 往下限上面多写一点：写出来的字数有多有少，正好照下限要，一半的时候会不够
ENOUGH = 1.03  # 写完不到下限的这么多倍，就挑短的格子补。补回来的不一定都够长，所以也留一点
ASK_FOR_MORE = 1.1  # 大模型数不清自己写了多少字，练习时便宜的那家只写到要的九成，所以往多里要一点
STEPS = ((0.5, "半秒"), (0.25, "四分之一秒"))  # 一格多长。片子短、字数又要够的时候，半秒一格写不下，改成四分之一秒
FEWEST_WORDS, MOST_WORDS = 120, 440  # 一格最少、最多写多少字。太少只剩动作，没有接触和光；太多就全是重复
CLOCK_WORDS = 11  # 每格开头的「3.0 到 3.5 秒，」占这么多字
# 大模型在一小格里自然写五六十个字，报多少字数都差不多，所以要写得长，就多分几小格。练习时量的：分成几小格，一格平均写出多少字
WRITES = {2: 140, 3: 184, 4: 229, 5: 300, 6: 345, 7: 385}
# 一格里能写的几样：（写什么，写成什么样）
ASPECTS = {
    "move": ("身子的哪个部位从哪里动到哪里，怎么动的", "右手的拇指和食指捏住锅盖的黑色提钮，手腕先往下压了一点，再往上提，锅盖左沿先离开锅口，右沿还搭着。"),
    "touch": ("碰到了什么，那样东西压扁、弹起、滑开还是绷紧", "提钮烫，中指往回蜷了一下又按回去，指腹在黑漆上压出一小块白。"),
    "weight": ("重量压在哪只脚、哪只手上，哪里在使劲，哪里松下来", "左手按着灶台边，上身的重量压在左手掌根，左肩比右肩低了半寸，右脚跟离了地。"),
    "face": ("眼睛看着哪里，眼皮、眉毛、嘴角、呼吸怎么变；没有脸的，写朝着镜头的那一面怎么变", "眼睛眯起来躲着热气，眉心往中间挤，嘴抿成一条线，下巴往里收。"),
    "around": ("衣服、头发、毛、旁边的东西被带得怎样", "一股白汽从左边的缝里钻出来，贴着锅盖的弧面往上爬，碰到手背散开，围裙的带子跟着晃到腰侧。"),
    "light": ("光扫过哪里，影子往哪边挪，哪里亮起来、哪里暗下去", "窗光照着白汽的边，亮出一圈，锅盖的影子从灶台滑到墙根，围裙胸口暗了一层。"),
    "camera": ("摄影机这一下怎么走，画面边上多出来什么、少了什么；机位钉住的时候，写焦点从哪移到哪", "摄影机贴着灶台往前推了一拳远，焦点从提钮落到锅口，锅口升到画面正中，右边的酱油瓶滑出去一半。"),
}
LEAST_NEEDED = ("light", "around", "face", "camera", "weight")  # 整份写得太长时，先拿掉哪一小格。动作和接触不拿
# 分成几小格时，哪几样并在一格里写
LAYOUTS = {
    2: (("move", "touch", "weight"), ("around", "light", "camera")),
    3: (("move", "touch"), ("weight", "around", "light"), ("camera",)),
    4: (("move",), ("touch", "weight"), ("around", "light"), ("camera",)),
    5: (("move",), ("touch", "weight"), ("face",), ("around", "light"), ("camera",)),
    6: (("move",), ("touch",), ("weight",), ("face",), ("around", "light"), ("camera",)),
    7: tuple((name,) for name in ASPECTS),
}


@dataclass(frozen=True)
class Pace:
    """写多细：一格几秒，一格写多少字，一格里分哪几小格。"""

    step: float
    name: str
    each: int
    layout: tuple[tuple[str, ...], ...]

    @property
    def parts(self) -> list[str]:
        return [part[0] for part in self.layout]

    def slots(self, span: tuple[int, int]) -> dict[str, tuple[float, float]]:
        """这一镜的格子：{"slot1": (3.0, 3.5), "slot2": (3.5, 4.0)……}"""
        count = round((span[1] - span[0]) / self.step)
        return {f"slot{number + 1}": (span[0] + number * self.step, span[0] + (number + 1) * self.step) for number in range(count)}


def _pace(words: int, total: int) -> Pace:
    """words 是留给这些格子的总字数。分几小格宁可多一点：写多了程序拿得掉，写少了要再问一次大模型。"""
    step, name = next(((step, name) for step, name in STEPS if words * step / total <= MOST_WORDS), STEPS[-1])
    each = max(FEWEST_WORDS, round(words * step / total) - CLOCK_WORDS)
    number = min(WRITES, key=lambda number: WRITES[number] - each if WRITES[number] >= each else 2 * (each - WRITES[number]))
    return Pace(step, name, each, LAYOUTS[number])


def _clock(at: float) -> str:
    return f"{at:.1f}" if round(at * 10) == at * 10 else f"{at:.2f}"


def _shot_rules(sheet: dict, pace: Pace) -> str:
    def listed(which: int, joint: str) -> str:
        return "\n".join(f"  {part[0]}：{joint.join(ASPECTS[name][which] for name in part)}" for part in pace.layout)

    return SHOT_RULES.format(step=pace.name, parts=listed(0, "；"), example=listed(1, ""), lines_rule=LINES_RULE if sheet["lines"] else "")


def _shot_schema(slots: list[str], parts: list[str]) -> dict:
    """格子按顺序编号，不写秒数：一样长的镜头用的是同一张格式，Claude 认过一次就记得，不用每镜都等它重新认。"""
    shot = _object(first=WORDS, trick=WORDS, **dict.fromkeys(slots, _shape("slot")), last=WORDS, sounds=_list(_shape("sound")))
    return shot | {"$defs": {"slot": _object(**dict.fromkeys(parts, WORDS)), "sound": _object(at=NUMBER, what=WORDS)}}


def _redo_schema(parts: list[str]) -> dict:
    """补要的时候用。要哪几格就回哪几格，用不到的留空。"""
    return _object(slots=_list(_object(number={"type": "integer"}, **dict.fromkeys(parts, WORDS))), first=WORDS, trick=WORDS, last=WORDS)


def _shot_task(project: dict, seconds: list[int], sheet: dict, index: int, pace: Pace) -> str:
    """交给写第 index 镜（从 0 数）的人的全部材料。"""
    span, shots, original = spans_of(seconds)[index], _shots_of(sheet), project["shots"][index]
    mine = shots[index]
    sections = "\n".join(f"【{title}】\n{text}" for title, text in _sheet_text(sheet, seconds).items() if text)
    steps = "\n".join(
        f"{slot}（第 {_clock(start)} 到 {_clock(end)} 秒）："
        + ("".join(_end(beat["what"]) for beat in mine["beats"] if start <= beat["at"] < end) or "上一件事接着往下做，别停。")
        for slot, (start, end) in pace.slots(span).items()
    )
    texts = texts_on_screen(project)
    asked = [
        *([f"用户点名要看到：{'、'.join(original['named'])}"] if original.get("named") else []),
        *(f"要说出口的：{line['who']}说「{line['words']}」" for line in sheet["lines"] if line["shot"] == index + 1),
        *([f"不画的字（剪辑时再加，原来的镜头文字里提到也不写）：{'、'.join(texts)}"] if texts else []),
    ]
    before = f"前一镜停在：{shots[index - 1]['last']}" if index else FIRST_SHOT + sheet["picture"]
    after = f"后一镜开头：{shots[index + 1]['first']}" if index + 1 < len(shots) else LAST_SHOT
    frames = "，".join(f"{name} {words} 字" for name, words in FRAME_WORDS.items())
    words = round(pace.each * ASK_FOR_MORE / len(pace.layout) / 5) * 5
    return "\n".join([
        f"<sheet>\n故事：{sheet['story']}\n画面：{sheet['look']}\n{sections}\n【最容易画错的几处】\n{''.join(map(_end, sheet['pitfalls']))}\n</sheet>",
        f"<you>\n{shot_title(index, span)}，{mine['size']}，{mine['angle']}\n手法：{mine['trick']}\n第一帧：{mine['first']}\n每一格里发生的事：\n{steps}",
        f"最后一帧：{mine['last']}\n原来的镜头文字：{original['scene']}。{original['motion']}", *asked, "</you>",
        f"<before>{before}</before>\n<after>{after}</after>",
        f"每格至少写这么多字：{frames}；每个 slot 里的 {'、'.join(pace.parts)} 各 {words} 字。写不够会退回来重写。",
    ])


# ---- 写回来的格子 ----


def _text_of(cell: str | dict) -> str:
    """一格的字，几小格连成一段话。开头又报一遍第几秒、又写一遍「手法：」的去掉，标题里已经有了。"""
    text = cell if isinstance(cell, str) else "".join(_end(cell[name]) for name in ASPECTS if name in cell)
    return _end(re.sub(r"^\s*(?:[到第]?\s*\d+(?:\.\d+)?\s*秒(?:时|起)?[，,、：:]|手法名?[：:])\s*", "", text))


def _cells(written: dict) -> dict[str, str]:
    """一镜里除了声音，每一格的字。"""
    return {name: _text_of(cell) for name, cell in written.items() if name != "sounds"}


def _slot_names(written: dict) -> list[str]:
    return [name for name, cell in written.items() if isinstance(cell, dict)]


def _cell_faults(written: dict, each: int, lines: list[str]) -> dict[str, str]:
    """一镜里哪几格单看就不合格：{格子: 怎么改}。lines 是这一镜里要说出口的原话。"""
    faults = {}
    for name, text in _cells(written).items():
        wrong = [f"中间不能换画面，去掉「{clause}」。" for clause in asking_for(MAKES_CUTS, text)] + _wording(text)
        wanted = FRAME_WORDS.get(name) or each
        if characters(text) < wanted * 0.6:
            wrong.append(f"只写了 {characters(text)} 字，要 {wanted} 字以上。")
        if wrong:
            faults[name] = "".join(wrong)
    slots = _slot_names(written)
    for words in lines:
        said = [name for name in slots if words in _text_of(written[name])]
        if not said:
            faults[slots[len(slots) // 2]] = f"要说出口的「{words}」没写进去，原话一个字不改。"
        for name in said[1:]:
            faults[name] = f"「{words}」前面那格已经写了，这一格只写嘴唇还在动，不再抄原话。"  # 抄几遍，它就让人说几遍
    return faults


def _length_faults(counts: dict[tuple[int, str], int], missing: float, each: int) -> dict[tuple[int, str], str]:
    """整份还差 missing 个字，就从最短的格子点起，要它们写长，点到够为止。"""
    faults, step = {}, max(30, each // 5)
    for cell, count in sorted(counts.items(), key=lambda item: item[1]):
        if missing <= 0:
            break
        goal = max(each, count) + step
        faults[cell] = f"只写了 {count} 字，要 {round(goal * ASK_FOR_MORE)} 字以上：把接触、重量、影子、画面边上的变化写细，不重复别的格。"
        missing -= goal - count
    return faults


def _slim(written: list[dict], excess: int) -> list[dict]:
    """整份比型号收得下的多 excess 个字：从最长的几格里各拿掉一小格最不要紧的，拿到够为止。

    不叫大模型收短：练习时叫它收，有时一句没删，有时删掉一半。整句拿掉，剩下的话还是完整的。
    """
    slim = [dict(shot) for shot in written]
    for part in LEAST_NEEDED:
        cells = [(index, slot) for index, shot in enumerate(slim) for slot in _slot_names(shot) if len(shot[slot]) > 2 and part in shot[slot]]
        for index, slot in sorted(cells, key=lambda cell: -characters(_text_of(slim[cell[0]][cell[1]]))):
            if excess <= 0:
                return slim
            excess -= len(_end(slim[index][slot][part]))
            slim[index][slot] = {name: text for name, text in slim[index][slot].items() if name != part}
    return slim


# ---- 拼成一份 ----


def _opening(project: dict, sheet: dict, seconds: list[int]) -> str:
    """总说明。第一句写死几秒、几镜、第几秒切：官方提醒，光写时间段不等于要它切镜。"""
    cuts = cut_times(seconds)
    how = (
        f"共 {len(seconds)} 镜，镜头之间硬切。切镜只有 {len(cuts)} 次，在{moments(cuts)}；每切一次换一个角度，别的时刻不切。"
        if cuts else "共 1 镜，从第一帧到最后一帧是同一个连续镜头，中间不切镜。"
    )
    return "\n".join([
        f"全片 {sum(seconds)} 秒，{how}",
        "从首帧开始，长相、衣着、道具、场景、画风全照首帧，从首帧的姿势直接动起来。",
        f"{_end(project['style'])}{_end(sheet['look'])}焦点在哪里，哪里最清楚；动得快的地方带一点拖影，脸和主要的东西始终认得出。",
        f"故事：{_end(sheet['story'])}",
        "下面说左右，都按画面的左右；说近处、远处，是离摄影机近的、远的。",
    ])


def _shot_text(sheet: dict, written: dict, index: int, span: tuple[int, int], pace: Pace) -> str:
    shot, cells = _shots_of(sheet)[index], _cells(written)
    name, size, angle = f"镜头{NUMBERS[index]}", shot["size"], shot["angle"].strip("。")
    arrive = ["从首帧直接开始。"]
    if index:
        # 换了角度最容易换脸、串衣服，所以露面的主角每一镜都把大特征再说一遍
        seen = [one for one in sheet["subjects"] if one["name"] in "".join(cells.values())]
        arrive = [
            f"切至{size}，视角切换：机位换到{angle}。切过来的第一帧就是{size}，后面 {span[1] - span[0]} 秒一直是这一个镜头，中间不断。",
            *(f"还是同一个{one['name']}：{'；'.join(feature.rstrip('。；，') for feature in one['features'][:3])}。" for one in seen),
        ]
    slots = "\n\n".join(f"{_clock(start)} 到 {_clock(end)} 秒，{cells[slot]}" for slot, (start, end) in pace.slots(span).items())
    return "\n".join([
        f"{shot_title(index, span)}{size}，{angle}", *arrive, f"{size}第一帧，各在哪。{cells['first']}", f"手法：{cells['trick']}",
        f"\n{slots}\n", f"{name}最后一帧，各在哪。{cells['last']}",
    ])


def _sound_text(sheet: dict, written: list[dict], seconds: list[int]) -> str:
    """声音归到一处写：第几秒、什么声音。写到别的镜头那几秒里的不要。"""
    heard = sorted(
        (float(sound["at"]), _end(sound["what"]))
        for one, (start, end) in zip(written, spans_of(seconds)) for sound in one["sounds"] if start <= sound["at"] <= end
    )
    talk, voice, english = (
        ("人说的话和", "没有旁白，没有人说别的话", "") if sheet["lines"] else ("", "没有人声，没有旁白", ", no voice")
    )
    return (
        f"只有{talk}看得见的动作弄出来的声音，和动作对得上。{''.join(f'{_clock(at)} 秒，{what}' for at, what in heard)}别的时候是安静的。"
        f"没有配乐，没有环境音，{voice}。No music, no ambient sound{english}."
    )


def _rules_text(sheet: dict, seconds: list[int]) -> dict[str, str]:
    """一直要守的、不许出现的、锁定。每条片子都一样，所以由程序写，大模型漏不掉。"""
    names, props = ("、".join(one["name"] for one in sheet[part]) for part in ("subjects", "props"))
    cuts = cut_times(seconds)
    return {
        "一直要守的": (
            f"身体。{names}的高矮胖瘦、头和身子的比例从头到尾不变，后面看着变大，只因为摄影机离得近。头、手脚、手指、耳朵、尾巴，原来几个就是几个；"
            "被挡住的就是被挡住了，别处不会另长一个。\n"
            + (f"道具。{props}的颜色、样子、大小、数目从头到尾不变，不凭空多出来，不自己消失，不从手和身体里穿过去。\n" if props else "")
            + "动作。照平常的快慢走，先碰到才会动；站着的时候脚踩实地面，不滑，不飘。\n"
            "字。画面里不出现字幕、文字、数字、水印、标志。首帧里本来就有的字照原样留在原处，一笔不改，别处不再多出字来。\n"
            "声音。只留看得见的动作弄出来的声音，没有配乐，没有环境音。"
        ),
        "不许出现": (
            (f"除了第 {'、'.join(f'{at:.1f}' for at in cuts)} 秒，别的时刻不切镜。" if cuts else "全片不切镜。")
            + "不闪白，不黑场，不叠化，不变速，没有慢动作。\n"
            "没有多出来的人、动物、手和影子。不换脸，不换发型，不换衣服，不换花纹，不忽大忽小。\n"
            "身体、衣服、道具、家具互相不穿过去。场景里的东西不换位置，不多出来。光不换方向，不忽明忽暗。\n"
            "画面里不出现字幕、文字、水印、标志、边框。"
        ),
        "锁定": f"全片同一个{'，同一个'.join(one['name'] for one in sheet['subjects'])}，同一个光的方向，同一种画风。",
    }


def _assemble(project: dict, seconds: list[int], sheet: dict, written: list[dict], pace: Pace) -> str:
    """总说明 → 主角、道具、场景的固定说法 → 每一镜一小段一小段 → 一直要守的 → 不许出现的。"""
    head = {title: text for title, text in _sheet_text(sheet, seconds).items() if text}
    shots = [_shot_text(sheet, one, index, span, pace) for index, (one, span) in enumerate(zip(written, spans_of(seconds)))]
    tail = {
        **({"最容易画错的几处": "\n".join(map(_end, sheet["pitfalls"]))} if sheet["pitfalls"] else {}),
        "声音": _sound_text(sheet, written, seconds), **_rules_text(sheet, seconds),
    }

    def sections(parts: dict[str, str]) -> str:
        return "\n\n".join(f"【{title}】\n{text}" for title, text in parts.items())

    return "\n\n".join([_opening(project, sheet, seconds), sections(head), *shots, sections(tail)])


# ---- 从头写到尾 ----

Ask = Callable[[str, list[str], Path | None, dict], Awaitable[dict]]


def _asker(writers: list[Writer], calls: list[dict]) -> Ask:
    """问一次大模型：先问排第一的那家，没成就换下一家。哪家断过，后面几镜先问别家，不用每镜都再等它一回。"""
    down: set[str] = set()

    def ask_in_turn(rules: str, turns: list[str], picture: Path | None, schema: dict) -> dict:
        problems = []
        for writer in sorted(writers, key=lambda writer: writer.model in down):
            try:
                answer, usage = writer.ask(rules, turns, picture, schema)
            except IntentError as error:
                down.add(writer.model)
                problems.append(str(error))
            else:
                calls.append({"model": writer.model, "usage": usage})
                return answer
        raise IntentError("".join(dict.fromkeys(problems)))

    async def ask(*question) -> dict:
        return await asyncio.to_thread(ask_in_turn, *question)

    return ask


async def _write_sheet(ask: Ask, project: dict, seconds: list[int], frame: Path | None) -> dict:
    rules = SHEET_RULES.format(total=sum(seconds), count=len(seconds))
    turns, schema, named = [_material(project, seconds)], _sheet_schema(len(seconds)), named_to_film(project)
    sheet = await ask(rules, turns, frame, schema)
    if found := _sheet_faults(sheet, seconds, named):
        better = await ask(rules, [*turns, _packed(sheet), SHEET_AGAIN.format(faults="\n".join(found))], frame, schema)
        sheet = min(better, sheet, key=lambda one: len(_sheet_faults(one, seconds, named)))
    return sheet


def _packed(answer: dict) -> str:
    return json.dumps(answer, ensure_ascii=False)


async def write_prompt(
    project: dict, seconds: list[int], frame: Path | None, writers: list[Writer], *, roof: int, note: Callable[[str], None] = lambda words: None
) -> dict:
    """写一份。frame 是第一镜挑中的图，roof 是型号最多收多少字（连空白），note 是走到哪一步了，给页面看的一句话。

    回 {prompt, calls}：calls 是每一次问的谁、用了多少。都没问成抛 IntentError。
    """
    count, spans, needed, calls = len(seconds), spans_of(seconds), needed_characters(sum(seconds)), []
    ask = _asker(writers, calls)
    note(f"第 1 步，照首帧图定下主角和道具的说法，{count} 镜各从哪里拍、第几秒发生什么…")
    sheet = await _write_sheet(ask, project, seconds, frame)

    empty = [{"first": "", "trick": "", "last": "", "sounds": []} for _ in spans]
    bare = _assemble(project, seconds, sheet, empty, Pace(100, "", 0, ()))  # 一格都不写的时候已经有多少字
    pace = _pace(round(needed * SPARE) - characters(bare) - sum(FRAME_WORDS.values()) * count, sum(seconds))
    rules, tasks, done = _shot_rules(sheet, pace), [_shot_task(project, seconds, sheet, index, pace) for index in range(count)], []

    async def write(index: int) -> dict:
        answer = await ask(rules, [tasks[index]], None if index else frame, _shot_schema(list(pace.slots(spans[index])), pace.parts))
        done.append(index)
        note(f"第 2 步，{count} 镜同时在写，写好 {len(done)} 镜…")
        return answer

    note(f"第 2 步，{count} 镜同时在写…")
    written = list(await asyncio.gather(*(write(index) for index in range(count))))

    def whole() -> str:
        return _assemble(project, seconds, sheet, written, pace)

    if faults := _faults_of(written, sheet, pace, round(needed * ENOUGH) - characters(whole())):
        note(f"第 3 步，有 {len(faults)} 处写得不合格，正在补…")
        written = await _redo(ask, rules, tasks, written, faults, pace)
    written = _slim(written, len(whole()) - roof)
    return {"prompt": whole(), "calls": calls}


def _faults_of(written: list[dict], sheet: dict, pace: Pace, missing: int) -> dict[tuple[int, str], str]:
    """要补的格子：{(第几镜, 格子): 怎么改}。单看就不合格的都在里面；整份还差 missing 个字的话，再挑几格短的。"""
    faults = {(index, name): words for index, one in enumerate(written) for name, words in _cell_faults(one, pace.each, _lines_of(sheet, index)).items()}
    counts = {(index, slot): characters(_text_of(one[slot])) for index, one in enumerate(written) for slot in _slot_names(one)}
    coming = sum(max(0, pace.each - counts[cell]) for cell in faults if cell in counts)  # 已经点了名的那几格，补回来大概多出这么多
    return _length_faults({cell: size for cell, size in counts.items() if cell not in faults}, missing - coming, pace.each) | faults


async def _redo(ask: Ask, rules: str, tasks: list[str], written: list[dict], faults: dict[tuple[int, str], str], pace: Pace) -> list[dict]:
    """哪几格不合格就只要哪几格，只补这一次。没补成的、补回来更差的，留原来那一格；还不合格的，页面上写明白，让人改。"""
    shots = sorted({index for index, _ in faults})

    def one(index: int) -> Awaitable[dict]:
        listed = "\n".join(f"{name}：{words}" for (shot, name), words in faults.items() if shot == index)
        return ask(rules, [tasks[index], _packed(written[index]), REDO.format(faults=listed)], None, _redo_schema(pace.parts))

    better = [dict(shot) for shot in written]
    for index, answer in zip(shots, await asyncio.gather(*map(one, shots), return_exceptions=True)):
        if isinstance(answer, IntentError):
            continue  # 第一版还能用
        if isinstance(answer, BaseException):
            raise answer
        slots = {f"slot{cell['number']}": {part: cell[part] for part in pace.parts} for cell in answer["slots"]}
        for name, cell in {**slots, **{name: answer[name] for name in FRAME_WORDS}}.items():
            if (index, name) in faults and _improved(_text_of(written[index][name]), _text_of(cell)):
                better[index][name] = cell
    return better


def _improved(old: str, new: str) -> bool:
    """补回来的比原来的好：没再写不该写的，也没有越补越短。"""
    return characters(new) > characters(old) * 0.8 and not asking_for(MAKES_CUTS, new) and not _wording(new)
