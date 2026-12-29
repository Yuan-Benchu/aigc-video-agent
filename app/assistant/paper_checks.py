"""稿子写完，先查不用人看也算得清的几件事：台词念不念得完、时长对不对、点名的在不在、剧本里的每一格每一句有没有镜头接住。

查得准比查得多要紧。冤枉一次，大模型就会把好好的稿子改坏，人也不再看这些话。所以拿不准的一律不说：
英文按词算，画外音不要求在人物表里，同一句台词拆到两镜接着说也算数。
故事好不好看，这里判不了。
"""

from __future__ import annotations

import difflib
import math
import re
from itertools import groupby

from app.assistant.paper_shape import NOT_SPOKEN, ROWS, UNIT
from app.intent.offline import likeness
from app.intent.outline import words_of
from app.storyboard.script import REPEAT_LINE

SPEED = 4.5  # 一秒念几个字
TURN_SECONDS = 0.8  # 换一个人接话，中间要喘的那口气
SPARE_SECONDS = 0.5  # 只超这么一点不说，念快些就过去了
LONG_SENTENCE = 25
OPENING_SECONDS = 5
SHORTEST_SHOT, LONGEST_SHOT = 1, 15
SAME_SIZE_RUN = 3
MISQUOTED = 0.6  # 两句话像到这个程度，就当成是同一句抄错了，不当成漏了

QUOTED = re.compile(r"[“「『\"]([^”」』\"]+)[”」』\"]")
# 不用在人物表里有名字的
NOBODY = (*NOT_SPOKEN, "旁白", "画外", "解说", "众人", "大家", "所有人", "全体", "群众", "人群", "路人", "系统", "广播", "电话", "手机", "语音", "提示音", "男声", "女声", "童声", "声音", "播报", "齐声")
ENGLISH_WORD = re.compile(r"[A-Za-z]+")


def check(paper_type: str, content: dict, script: dict | None = None) -> list[str]:
    """一句一条毛病，空的就是没毛病。script 是分镜照着的那份剧本，给了才对得上格子和台词。"""
    if paper_type == "script":
        return [*_rows_alone(paper_type, content), *_opening(content), *_total(paper_type, content), *_speakers(content), *_named(paper_type, content)]
    if paper_type == "storyboard":
        return [
            *_rows_alone(paper_type, content), *_total(paper_type, content), *(_against_script(content["shots"], script["beats"]) if script else []),
            *_neighbours(content["shots"]), *_strangers(content), *_named(paper_type, content),
        ]
    return []


def facts(paper_type: str, content: dict) -> dict:
    rows = content.get(ROWS.get(paper_type, ""), [])
    return {
        "rows": len(rows),
        "seconds": round(float(sum(row["seconds"] for row in rows)), 2),
        "spoken": sum(_length(line["text"]) for row in rows for line in _spoken(row)),
    }


# ---- 台词 ----

def _spoken(row: dict) -> list[dict]:
    return [line for line in row["lines"] if not any(mark in line["who"] for mark in NOT_SPOKEN)]


def _length(text: str) -> int:
    """要念几个字。标点不算；英文一个词当两个字，按字母数会多算出一倍多。"""
    return len(words_of(ENGLISH_WORD.sub("", text))) + sum(min(len(word), 2) for word in ENGLISH_WORD.findall(text))


def _reading_seconds(lines: list[dict]) -> float:
    turns = sum(before["who"] != after["who"] for before, after in zip(lines, lines[1:]))
    return sum(_length(line["text"]) for line in lines) / SPEED + TURN_SECONDS * turns


def _short(text: str, limit: int = 24) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _at(numbers: list[int], unit: str) -> str:
    return f"第 {'、'.join(map(str, numbers))} {unit}"


# ---- 一格一格地查 ----

def _rows_alone(paper_type: str, content: dict) -> list[str]:
    unit, words = UNIT[paper_type], []
    cells = {"picture": "画面（picture）"} if paper_type == "script" else {"scene": "画面（scene）", "motion": "怎么动（motion）"}
    for number, row in enumerate(content[ROWS[paper_type]], start=1):
        where, seconds, lines = f"第 {number} {unit}", row["seconds"], _spoken(row)
        words += [f"{where}的{label}空着，写上看得见的东西。" for name, label in cells.items() if not row[name]]
        if not seconds:
            words.append(f"{where}没写几秒。")
        elif paper_type == "storyboard" and not SHORTEST_SHOT <= seconds <= LONGEST_SHOT:
            words.append(f"{where} {seconds} 秒，多数生视频型号一次出 2 到 15 秒，{'拉长或者并到旁边一镜' if seconds < SHORTEST_SHOT else '拆成两镜'}。")
        need = _reading_seconds(lines)
        if seconds and need > seconds + SPARE_SECONDS + 1e-6:
            count = sum(_length(line["text"]) for line in lines)
            cut = math.ceil((need - seconds - SPARE_SECONDS) * SPEED)
            fix = f"删掉约 {cut} 个字，或者加到 {math.ceil(need - SPARE_SECONDS)} 秒" if cut < count else f"加到 {math.ceil(need - SPARE_SECONDS)} 秒，或者少几个人说话"
            words.append(f"{where}台词念不完：{count} 个字，念完约 {need:.1f} 秒，只有 {seconds} 秒，{fix}。")
        if paper_type == "script":
            words += [f"{where}{line['who']}这句太长，一口气 {count} 个字，拆成 {LONG_SENTENCE} 个字以内的短句：「{_short(sentence)}」。"
                      for line in lines for sentence in re.split(r"[。！？!?…；;\n]+", line["text"]) if (count := _length(sentence)) > LONG_SENTENCE]
    return words


def _opening(content: dict) -> list[str]:
    seconds = content["beats"][0]["seconds"]
    if content["kind"] not in ("short_drama", "ad_video") or seconds <= OPENING_SECONDS:
        return []
    return [f"开头第 1 格有 {seconds} 秒，超过 {OPENING_SECONDS} 秒：人划走就在头几秒，把最抓人的那一下单独拆成第 1 格。"]


def _total(paper_type: str, content: dict) -> list[str]:
    wanted, total, unit = content["seconds"], facts(paper_type, content)["seconds"], UNIT[paper_type]
    gap = total - wanted
    if not wanted or abs(gap) < max(3, wanted * 0.1):
        return []
    return [f"各{unit}加起来 {total:g} 秒，要的是 {wanted:g} 秒，{'多' if gap > 0 else '少'}了 {abs(gap):g} 秒。"]


# ---- 名字 ----

def _bare(name: str) -> str:
    """「小周（画外音）」说的还是小周。"""
    return re.sub(r"[（(].*?[）)]", "", name).strip() or name


def _known(name: str, people: list[dict]) -> bool:
    """「奶奶」和「罗奶奶」、「小周OS」和「小周」都当成对得上。"""
    names = [_bare(person["name"]) for person in people]
    return any(mark in name for mark in NOBODY) or any(one in name or _bare(name) in one for one in names)


def _speakers(content: dict) -> list[str]:
    strangers: dict[str, list[int]] = {}
    for number, row in enumerate(content["beats"], start=1):
        for line in row["lines"]:
            # 「小周、罗奶奶」一起说的，一个个看
            for who in re.split(r"[、，,&＆+/]", line["who"]):
                if not who.strip() or not _known(who.strip(), content["characters"]):
                    strangers.setdefault(who.strip(), []).append(number)
    return [
        f"{_at(sorted(set(rows)), '格')}说话的「{who}」不在人物表里：加进人物表，或者改成表里的名字。" if who
        else f"{_at(sorted(set(rows)), '格')}有台词没写是谁说的。"
        for who, rows in strangers.items()
    ]


def _strangers(content: dict) -> list[str]:
    """这里名字要一字不差：出图时照着名字去角色表里取长相，写成「奶奶」就取不到「罗奶奶」的。路人、人群不用有长相。"""
    strangers: dict[str, list[int]] = {}
    names = {person["name"] for person in content["characters"]}
    for number, shot in enumerate(content["shots"], start=1):
        for name in shot["in_frame"]:
            if name not in names and not any(mark in name for mark in NOBODY):
                strangers.setdefault(name, []).append(number)
    return [f"{_at(rows, '镜')}画面里的「{name}」不在角色表里：加进角色表写上长相，或者改成表里的名字。" for name, rows in strangers.items()]


# ---- 用户点名的 ----

def _named(paper_type: str, content: dict) -> list[str]:
    unit, rows, words = UNIT[paper_type], content[ROWS[paper_type]], []
    for item in content["must_have"]:
        said, at = f"用户点名的「{_short(item['said'])}」", item["rows"]
        if not at:
            words.append(f"{said}没写放在哪一{unit}：在合适的那一{unit}里写上，再把行号填进 must_have。")
        elif outside := [number for number in at if number > len(rows)]:
            words.append(f"{said}写着放在{_at(outside, unit)}，可一共只有 {len(rows)} {unit}。")
        else:
            # 「编织」写成一压一挑也算拍到了，比字面只会冤枉人。只有放进引号的，是要一字不差写上、说出来的，才逐字对
            written = words_of(_everything(content, [rows[number - 1] for number in at]))
            words += [f"用户要的「{exact}」写着放在{_at(at, unit)}，那里没有这几个字：一字不差地补上。" for exact in QUOTED.findall(item["said"]) if words_of(exact) not in written]
    return words


def _everything(content: dict, rows: list[dict]) -> str:
    """这几行里写到的全部文字。点名「穿红裙子的女孩」时，红裙子写在人物表里，也算写到了。"""
    cells = [value for row in rows for value in row.values() if isinstance(value, str)]
    cells += [text for row in rows for line in row["lines"] for text in line.values()]
    cells += [name for row in rows for name in row.get("in_frame", [])]
    written = "".join(cells)
    return written + content["style"] + "".join(person["look"] for person in content["characters"] if _bare(person["name"]) in written)


# ---- 分镜对着剧本 ----

def _against_script(shots: list[dict], beats: list[dict]) -> list[str]:
    filmed = {number for shot in shots for number in shot["beats"]}
    words = [f"剧本第 {number} 格没有镜头拍，补一镜，或者在拍它的那一镜的 beats 里写上 {number}。"
             for number in range(1, len(beats) + 1) if number not in filmed]
    words += [f"第 {number} 镜说拍的是剧本{_at(outside, '格')}，剧本只有 {len(beats)} 格。"
              for number, shot in enumerate(shots, start=1) if (outside := [beat for beat in shot["beats"] if beat > len(beats)])]
    return words + _lines_lost(shots, beats)


def not_his_words(shots: list[dict], beats: list[dict]) -> list[str]:
    """剧本是用户亲手改过的：少了哪句、改了哪句、多出哪句。空的就是全照他的原文。"""
    his = "".join(_plain(line["text"]) for beat in beats for line in beat["lines"])
    added = [f"第 {number} 镜多了一句剧本里没有的「{_short(line['text'], 40)}」，删掉。"
             for number, shot in enumerate(shots, start=1) for line in shot["lines"] if _plain(line["text"]) not in his]
    return _lines_lost(shots, beats) + added


def _lines_lost(shots: list[dict], beats: list[dict]) -> list[str]:
    """剧本里的每一句，有没有哪一镜照着说。"""
    words = []
    said = [(number, line) for number, shot in enumerate(shots, start=1) for line in shot["lines"]]
    all_said = "".join(_plain(line["text"]) for _, line in said)
    on_screen = _plain("".join(shot["scene"] + shot["motion"] + shot["sound"] for shot in shots))
    for number, beat in enumerate(beats, start=1):
        for line in beat["lines"]:
            wanted, one_voice = _plain(line["text"]), "".join(_plain(other["text"]) for _, other in said if other["who"] == line["who"])
            # 一句话拆到前后两镜接着说，中间还可能插着别人的话，所以连起来看，也单看他一个人的
            if wanted in all_said or wanted in one_voice or (line not in _spoken(beat) and wanted in on_screen):
                continue
            likeliest = max(said, key=lambda one: _alike(wanted, _plain(one[1]["text"])), default=None)
            whose = f"剧本第 {number} 格{line['who']}的「{_short(line['text'], 40)}」"
            if likeliest and _alike(wanted, _plain(likeliest[1]["text"])) >= MISQUOTED:
                words.append(f"{whose}，第 {likeliest[0]} 镜写成了「{_short(likeliest[1]['text'], 40)}」，要一字不差。")
            else:
                words.append(f"{whose}没有一镜说到，放进拍这一格的那一镜。")
    return words


def _plain(text: str) -> str:
    return words_of(text).lower()


def _alike(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


# ---- 挨着的镜头 ----

def _neighbours(shots: list[dict]) -> list[str]:
    words = [f"第 {number} 镜和第 {number + 1} 镜的画面差不多：换个角度或远近，或者拍别的东西，不然接起来像没切。"
             for number, (left, right) in enumerate(zip(shots, shots[1:]), start=1) if likeness(left["scene"], right["scene"]) >= REPEAT_LINE]
    for size, run in groupby(enumerate(shots, start=1), key=lambda one: one[1]["size"]):
        numbers = [number for number, _ in run]
        if size and len(numbers) >= SAME_SIZE_RUN:
            words.append(f"第 {numbers[0]} 到 {numbers[-1]} 镜连着都是{size}，中间换一镜别的远近。")
    return words
