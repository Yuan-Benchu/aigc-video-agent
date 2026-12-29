"""稿子转成文字：给大模型看的（紧凑，一行一格）、下载用的 Markdown、「用户手改了哪儿」，和交给分镜工坊的那一份。"""

from __future__ import annotations

import difflib
import re

from app.assistant.paper_shape import HEAD, KINDS, NOT_SPOKEN, PERSON, ROW, ROWS, UNIT
from app.intent.offline import likeness

SHOWN_CHARACTERS = 80  # 说改动时，改动前后各写最多这么多字
LEAD_IN = 12  # 长文字只改了中间一小处时，从改的地方往前带这么几个字，看得出是哪儿
SHOWN_CHANGES = 12
NAMES = {"script": "剧本", "storyboard": "分镜", "note": "文字稿"}


# ---- 给大模型看 ----

def to_text(paper_type: str, content: dict) -> str:
    if paper_type == "note":
        return f"文字稿《{content['title']}》\n{content['text']}"
    unit = UNIT[paper_type]
    about = [f"{NAMES[paper_type]}《{content['title']}》", KINDS.get(content["kind"], ""), f"{content['seconds']} 秒", content["aspect_ratio"]]
    if content.get("script_id"):
        about.append(f"照着 {content['script_id']}")
    lines = [" ".join(filter(None, about))]
    lines += [f"{label}：{_one_line(content[name])}" for name, label in (("logline", "一句话"), ("audience", "给谁看"), ("style", "画风")) if content.get(name)]
    lines += [f"人物 {_one_line(_person(person))}" for person in content["characters"]]
    lines += [f"{number}. {_one_line(_row_text(paper_type, row))}" for number, row in enumerate(content[ROWS[paper_type]], start=1)]
    lines += [f"点名要有 {_one_line(_named(item, unit))}" for item in content["must_have"]]
    return "\n".join(lines)


def _one_line(text: str) -> str:
    return re.sub(r"\s*\n\s*", " ", text)


def _person(person: dict) -> str:
    parts = [person["look"], *(f"{label}：{person[name]}" for name, label in (("want", "想要"), ("voice", "说话")) if person.get(name))]
    return f"{person['name']}：{'｜'.join(filter(None, parts))}"


def _named(item: dict, unit: str) -> str:
    return f"「{item['said']}」" + (f"在第 {'、'.join(map(str, item['rows']))} {unit}" if item["rows"] else "没写放在哪")


def _said(line: dict) -> str:
    who = line["who"] or "没写是谁"
    return f"{who}（{line['manner']}）：「{line['text']}」" if line["manner"] else f"{who}：「{line['text']}」"


def _row_text(paper_type: str, row: dict) -> str:
    said = " ".join(map(_said, row["lines"]))
    if paper_type == "script":
        head, cells = [f"{row['seconds']} 秒", row["place"]], [("画面", row["picture"]), ("台词", said), ("声音", row["sound"])]
    else:
        head = [f"{row['seconds']} 秒", row["size"], f"剧本第 {'、'.join(map(str, row['beats']))} 格" if row["beats"] else ""]
        cells = [
            ("镜头", row["camera"]), ("画面", row["scene"]), ("怎么动", row["motion"]), ("画面里有", "、".join(row["in_frame"])),
            ("台词", said), ("声音", row["sound"]), ("接法", row["link"]),
        ]
    return "｜".join([f"[{' '.join(filter(None, head))}]", *(f"{label}：{text}" for label, text in cells if text)])


# ---- 下载 ----

def to_markdown(paper: dict) -> str:
    content, paper_type = paper["content"], paper["type"]
    title = content["title"] or NAMES[paper_type]
    if paper_type == "note":
        return content["text"] + "\n" if content["text"].startswith("# ") else f"# {title}\n\n{content['text']}\n"
    unit = UNIT[paper_type]
    about = [KINDS.get(content["kind"], ""), f"{content['seconds']} 秒" if content["seconds"] else "", content["aspect_ratio"], content["style"]]
    blocks = [f"# {title}", " · ".join(filter(None, about))]
    blocks += [f"**{label}**：{content[name]}" for name, label in (("logline", "一句话"), ("audience", "给谁看")) if content.get(name)]
    if content["characters"]:
        columns = PERSON[paper_type]
        blocks += ["## 人物", _table([label for label, _ in columns.values()], [[person[name] for name in columns] for person in content["characters"]])]
    rows = list(enumerate(content[ROWS[paper_type]], start=1))
    if paper_type == "script":
        table = _table(["格", "秒", "地点", "画面", "台词", "声音"], [
            [number, row["seconds"], row["place"], row["picture"], "\n".join(map(_said, row["lines"])), row["sound"]] for number, row in rows])
    else:
        table = _table(["镜", "秒", "景别", "镜头", "画面", "怎么动", "台词", "声音", "和上一镜怎么接", "剧本第几格"], [
            [number, row["seconds"], row["size"], row["camera"], row["scene"], row["motion"], "\n".join(map(_said, row["lines"])),
             row["sound"], row["link"], "、".join(map(str, row["beats"]))] for number, row in rows])
    blocks += [f"## {NAMES[paper_type]}", table]
    if content["must_have"]:
        blocks += ["## 点名要有的", "\n".join(f"- {_one_line(_named(item, unit))}" for item in content["must_have"])]
    return "\n\n".join(filter(None, blocks)) + "\n"


def _table(heads: list[str], rows: list[list]) -> str:
    def line(cells: list) -> str:  # 格子里的竖线和换行会把表格撑散
        return "| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", "<br>") for cell in cells) + " |"

    return "\n".join([line(heads), line(["---"] * len(heads)), *map(line, rows)])


# ---- 用户手改了哪儿 ----

def what_changed(paper_type: str, before: dict, after: dict) -> str:
    return "；".join(changes_between(paper_type, before, after))


def changes_between(paper_type: str, before: dict, after: dict) -> list[str]:
    """一格一句。行号是改过以后的；删掉的那几行已经没有了，说的是原来的行号。没变回空的。"""
    changes = _text_changes(before["text"], after["text"]) if paper_type == "note" else []
    rows = ROWS.get(paper_type, "")
    for name, (label, _) in HEAD[paper_type].items():
        if name == "characters":
            changes += _people_changes(paper_type, before[name], after[name])
        elif name not in (rows, "text"):
            changes += _cell_change(label, _cell(before[name], paper_type), _cell(after[name], paper_type))
    if rows:
        changes += _row_changes(paper_type, before[rows], after[rows])
    if len(changes) > SHOWN_CHANGES:
        changes = [*changes[:SHOWN_CHANGES], f"另有 {len(changes) - SHOWN_CHANGES} 处"]
    return changes


def _cell(value, paper_type: str) -> str:
    """任何一格写成一段字，两边好比。"""
    if not isinstance(value, list):
        return KINDS.get(value, str(value))
    if value and isinstance(value[0], dict):
        return " ".join(_said(item) if "who" in item else _named(item, UNIT[paper_type]) for item in value)
    return "、".join(map(str, value))


def _cell_change(where: str, before: str, after: str) -> list[str]:
    if before == after:
        return []
    old, new = _around_the_change(before, after)
    return [f"{where}：『{old}』改成『{new}』"]


def _around_the_change(before: str, after: str) -> tuple[str, str]:
    """长文字从改动的地方截起。只截开头的话，改在后半段时两边看着一模一样。"""
    same = next((at for at, (old, new) in enumerate(zip(before, after)) if old != new), min(len(before), len(after)))
    start = max(0, same - LEAD_IN) if max(len(before), len(after)) > SHOWN_CHARACTERS else 0
    return _clip(before, start), _clip(after, start)


def _clip(text: str, start: int = 0) -> str:
    if not text:
        return "（空）"
    shown = ("…" if start else "") + _one_line(text[start:])
    return shown if len(shown) <= SHOWN_CHARACTERS else shown[: SHOWN_CHARACTERS - 1] + "…"


def _text_changes(before: str, after: str) -> list[str]:
    old, new = before.split("\n"), after.split("\n")
    blocks = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
    return [change for kind, a, b, c, d in blocks if kind != "equal"
            for change in _cell_change(f"正文第 {c + 1} 行", "\n".join(old[a:b]), "\n".join(new[c:d]))]


def _people_changes(paper_type: str, before: list[dict], after: list[dict]) -> list[str]:
    old, new = ({person["name"]: person for person in people} for people in (before, after))
    changes = [f"删了人物「{name}」" for name in old if name not in new]
    for name, person in new.items():
        if name not in old:
            changes.append(f"加了人物『{_clip(_person(person))}』")
            continue
        for key, (label, _) in PERSON[paper_type].items():
            changes += _cell_change(f"{name}的{label}", old[name][key], person[key])
    return changes


def _row_changes(paper_type: str, before: list[dict], after: list[dict]) -> list[str]:
    unit, changes = UNIT[paper_type], []
    pairs = _same_rows(paper_type, before, after)
    for number, row in enumerate(after, start=1):
        if (was := pairs.get(number)) is None:
            changes.append(f"加了第 {number} {unit}『{_clip(_row_text(paper_type, row))}』")
            continue
        for name, (label, _) in ROW[paper_type].items():
            changes += _cell_change(f"第 {number} {unit}{label}", _cell(before[was - 1][name], paper_type), _cell(row[name], paper_type))
    return changes + [f"删了原来的第 {number} {unit}" for number in range(1, len(before) + 1) if number not in pairs.values()]


def _same_rows(paper_type: str, before: list[dict], after: list[dict]) -> dict[int, int]:
    """改完的第几行是原来的第几行：{现在的行号: 原来的行号}。

    按行号硬对的话，前面插一格，后面每一格都像是改过。所以先把两头没动的对上，中间的按像不像、先后不乱地配，配得越多越像越好。
    """
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    end = 0
    while end < min(len(before), len(after)) - start and before[-1 - end] == after[-1 - end]:
        end += 1
    old = [_row_text(paper_type, row) for row in before[start : len(before) - end]]
    new = [_row_text(paper_type, row) for row in after[start : len(after) - end]]
    # best[i][j]：原来的从第 i 行起、现在的从第 j 行起，最多能配出多少分。加 0.01 是让整格重写的也配成一对，不说成删一格又加一格
    best = [[0.0] * (len(new) + 1) for _ in range(len(old) + 1)]
    score = [[likeness(left, right) + 0.01 for right in new] for left in old]
    for i in reversed(range(len(old))):
        for j in reversed(range(len(new))):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + score[i][j])
    pairs = {number: number for number in range(1, start + 1)}
    i = j = 0
    while i < len(old) and j < len(new):
        if best[i][j] == best[i + 1][j + 1] + score[i][j]:
            pairs[start + j + 1] = start + i + 1
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return pairs | {len(after) - back: len(before) - back for back in range(end)}


# ---- 交给分镜工坊 ----

def to_project_plan(storyboard: dict) -> dict:
    """分镜稿 → StoryboardWorkflow.create_project 要的 plan。出图拿 scene、出视频拿 motion，所以镜头怎么动要拼进 motion。"""
    return {
        # 一个角色只占一行：分镜工坊按行认人，只把在场的那几个写进出图的提示词
        "subject": "\n".join(_one_line(f"{person['name']}：{person['look']}" if person["look"] else person["name"]) for person in storyboard["characters"]),
        "style": storyboard["style"],
        "named": list(dict.fromkeys(item["said"] for item in storyboard["must_have"])),
        "checked": False,
        "model": "创作助手",
        "shots": [
            {
                "shot_size": shot["size"], "scene": shot["scene"], "motion": _motion(shot), "in_frame": shot["in_frame"], "seconds": float(shot["seconds"]),
                "speech": _speech_of(shot),
                "named": list(dict.fromkeys(item["said"] for item in storyboard["must_have"] if number in item["rows"])),
            }
            for number, shot in enumerate(storyboard["shots"], start=1)
        ],
    }


def _motion(shot: dict) -> str:
    motion, camera = shot["motion"], shot["camera"].rstrip("。，, ")
    if not camera:
        return motion
    if motion and motion[-1] not in "。！？!?…":
        motion = motion.rstrip("，,；; ") + "。"
    return f"{motion}镜头：{camera}。"


def _speech_of(shot: dict) -> str:
    """这一镜要念出来的、听得到的。写在画面上的字不算：那是后期加的，写进来会被人念出来。"""
    spoken = [_speech(line) for line in shot["lines"] if not line["who"].startswith(NOT_SPOKEN)]
    return "\n".join([*spoken, *([f"声音：{shot['sound']}"] if shot["sound"] else [])])


def _speech(line: dict) -> str:
    who = f"{line['who']}（{line['manner']}）" if line["manner"] else line["who"]
    return f"{who}：{line['text']}" if who else line["text"]
