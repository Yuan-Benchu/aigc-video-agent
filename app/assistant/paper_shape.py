"""稿子长什么样：剧本、分镜、文字稿各有哪些格子，大模型或页面交来的怎么理成这个样子，只改几处怎么改。

clean 是交稿的关口。大模型偶尔会把数字写成「7秒」、把台词写成一整个字符串、把人物写成 {名字: 长相}。
看得出意思的当场转好，不让它为这点事重写一遍，重写要花几十秒；看不出的，说清是哪一格、要写成什么样，它照着就能改对。
内容写得好不好不归这里管，看 paper_checks.py。
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable

from app.intent.catalog import FILM_IDS

ROWS = {"script": "beats", "storyboard": "shots"}  # 一格一格的内容放在哪个键里。文字稿没有格子
NOT_SPOKEN = ("字幕", "花字", "屏幕", "画面文字", "弹幕", "标题")  # 写在画面上的，不用念
UNIT = {"script": "格", "storyboard": "镜"}
SIZES = ("远景", "全景", "中景", "近景", "特写")
KINDS = {"ad_video": "广告", "short_drama": "短剧", "film": "讲解和记录"}
assert set(KINDS) == set(FILM_IDS)

MAX_ROWS = {"beats": 80, "shots": 60}
MAX_CELL, MAX_NOTE = 1200, 20000  # 单格文字、文字稿正文最多多少字
MAX_ITEMS = 80  # 人物、台词、点名这些小清单，一份最多这么多项
MAX_SECONDS = 36000

NUMBER = r"\d+(?:\.\d+)?"
CLOCK = re.compile(rf"(?:大约|大概|约)?\s*(?:({NUMBER})\s*(?:分钟|分|min|[:：]))?\s*(?:({NUMBER})\s*(?:秒钟|秒|s|sec|seconds)?)?\s*(?:左右)?", re.IGNORECASE)
RATIO = re.compile(r"(?<!\d)(\d{1,2}(?:\.\d+)?)\s*[:：xX×比/]\s*(\d{1,2})(?!\d)")
SPOKEN = re.compile(r"\s*([^：:「“\"]{1,30}?)\s*(?:[（(]([^）)]*)[）)])?\s*[：:]\s*(.+)", re.DOTALL)  # 小周（喘着气）：「生日快乐！」
NO_LINES = {"无", "没有", "无台词", "没有台词", "无对白"}


class PaperError(ValueError):
    """稿子交得不对。给大模型看，也给人看：哪一格、什么毛病、该怎么写。"""


# ---- 一格一格地理。每个函数收（交来的值，这是哪儿），回理好的；空着的回空的 ----

def _opened(value):
    """大模型偶尔把整个列表写成了一段 JSON 文字，拆开再看。"""
    if isinstance(value, str) and value.strip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _words(value, where: str, limit: int = MAX_CELL) -> str:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        value = "；".join(item.strip() for item in value if item.strip())
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise PaperError(f"{where}要写成一段文字")
    text = str(value).encode("utf-8", "ignore").decode("utf-8").strip()  # 表情符号被截成半个的，存不进文件，去掉
    if len(text) > limit:
        raise PaperError(f"{where}有 {len(text)} 个字，最多 {limit} 个，删短或者拆开")
    return text


def _long_words(value, where: str) -> str:
    return _words(value, where, MAX_NOTE)


def _seconds(value, where: str) -> int | float:
    """「7秒」「约 7 秒」「1分30秒」「1:30」都认。「3-5秒」不认：分不清是第 3 到第 5 秒，还是三五秒。"""
    if value is None or value == "":
        return 0
    if isinstance(value, str):
        found = CLOCK.fullmatch(value.strip())
        if found and any(found.groups()):
            value = float(found[1] or 0) * 60 + float(found[2] or 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= MAX_SECONDS:
        raise PaperError(f"{where}要写成一个数字，单位是秒，比如 7。现在是「{str(value)[:30]}」")
    return int(value) if value == int(value) else round(value, 2)


def _kind(value, where: str) -> str:
    text = _words(value, where)
    for kind, label in KINDS.items():
        if text == kind or label in text:
            return kind
    if text:
        raise PaperError(f"{where}只能写 {'、'.join(f'{kind}（{label}）' for kind, label in KINDS.items())}，现在是「{text[:30]}」")
    return ""


def _ratio(value, where: str) -> str:
    text = _words(value, where)
    if found := RATIO.search(text):
        return f"{found[1]}:{found[2]}"
    if text:
        raise PaperError(f"{where}要写成 9:16 这样，现在是「{text[:30]}」")
    return ""


def _size(value, where: str) -> str:
    """「大特写」「中近景」归到最靠近的那一档；「全景推到近景」取开头那一档，分镜图画的是开头。"""
    text = _words(value, where)
    found = min((size for size in SIZES if size in text), key=text.index, default="")
    if text and not found:
        raise PaperError(f"{where}只能写 {'、'.join(SIZES)} 里的一个，现在是「{text[:30]}」")
    return found


def _script_id(value, where: str) -> str:
    text = _words(value, where)
    if text and not re.fullmatch(r"script-[1-9]\d{0,4}", text):
        raise PaperError(f"{where}要写成 script-1 这样，没有剧本就留空，现在是「{text[:30]}」")
    return text


def _numbers(value, where: str) -> list[int]:
    """第几格、第几镜。[1, 3]、"1、3"、"第 2-4 格" 都认。"""
    found: set[int] = set()
    for item in value if isinstance(value, list) else [value]:
        if item is None:
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float, str)) or (isinstance(item, float) and not item.is_integer()):
            raise PaperError(f"{where}要写成行号的列表，比如 [1, 3]")
        text = str(int(item)) if isinstance(item, float) else str(item)
        spans = re.findall(r"(\d+)(?:\s*[-–~到至]\s*第?\s*(\d+))?", text)
        if text.strip() and not spans:
            raise PaperError(f"{where}要写成行号的列表，比如 [1, 3]，现在是「{text[:30]}」")
        for first, last in spans:
            if max(int(first), int(last or 0)) > 999:
                raise PaperError(f"{where}里的「{text[:30]}」不像行号，要写成 [1, 3] 这样")
            found |= set(range(int(first), int(last or first) + 1))
    return sorted(found - {0})


def _names(value, where: str) -> list[str]:
    value = _opened(value)
    if isinstance(value, str):
        value = re.split(r"[、，,；;\n]", value)
    if not isinstance(value, (list, type(None))):
        raise PaperError(f'{where}要写成名字的列表，比如 ["小周", "罗奶奶"]')
    names = [_words(item.get("name") if isinstance(item, dict) else item, where) for item in value or []]
    return list(dict.fromkeys(name for name in names if name))


def _items(value, where: str, example: str, from_text: Callable[[str], list], from_pair: Callable, key: str) -> list[dict]:
    """小清单（人物、台词、点名）：正经是一列对象。写成一段文字、写成 {名字: 内容}、只写了一个没套列表的，都转过来。"""
    value = _opened(value)
    if isinstance(value, str):
        value = from_text(value)
    elif isinstance(value, dict):
        value = [value] if key in value else [from_pair(name, inner) for name, inner in value.items()]
    if not isinstance(value, (list, type(None))):
        raise PaperError(f"{where}要写成列表，比如 {example}")
    items = [one for item in value or [] for one in (from_text(item) if isinstance(item, str) else [item])]
    if len(items) > MAX_ITEMS:
        raise PaperError(f"{where}有 {len(items)} 项，最多 {MAX_ITEMS} 项")
    for number, item in enumerate(items, start=1):
        # 键写错了不能当成空的丢掉，那是把他写的东西弄没了
        if not isinstance(item, dict) or (key not in item and any(item.values())):
            raise PaperError(f"{where}第 {number} 项没有 {key}，要写成列表，比如 {example}")
    return items


def _characters(fields: dict) -> Callable:
    def from_text(text: str) -> list[dict]:
        found = []
        text = text.replace(":", "：")
        pieces = re.split(r"[\n；;]", text.strip())
        for line in filter(str.strip, pieces if all("：" in piece for piece in pieces) else text.split("\n")):  # 「短发；蓝衣服」是一个人的长相
            name, _, look = line.partition("：")
            found += [{"name": name, "look": look}] if look.strip() else [{"name": one} for one in re.split(r"[、，,]", line)]
        return found

    def from_pair(name: str, inner) -> dict:
        return {**inner, "name": name} if isinstance(inner, dict) else {"name": name, "look": inner}

    def tidy(value, where: str) -> list[dict]:
        example = '[{"name": "小周", "look": "二十五岁，蓝色工装"}]'
        found = []
        for number, item in enumerate(_items(value, where, example, from_text, from_pair, "name"), start=1):
            person = _cells(fields, item, f"{where}第 {number} 个的")
            if not person["name"] and any(person.values()):
                raise PaperError(f"{where}第 {number} 个没写名字（name）")
            found += [person] if person["name"] else []
        return found

    return tidy


def _said_in(text: str) -> list[dict]:
    """一段文字里的几句台词，一行一句。没写是谁说的，名字空着，核对时会说。"""
    found = []
    for line in filter(None, map(str.strip, text.split("\n"))):
        if line.strip("。（）()") in NO_LINES:
            continue
        named = SPOKEN.fullmatch(line)
        who, manner, said = named.groups() if named else ("", "", line)
        found.append({"who": who, "text": re.sub(r"^[「“\"](.*)[」”\"]$", r"\1", said.strip(), flags=re.DOTALL), "manner": manner or ""})
    return found


def _lines(value, where: str) -> list[dict]:
    example = '[{"who": "小周", "text": "生日快乐！", "manner": "喘着气"}]'
    items = _items(value, where, example, _said_in, lambda who, text: {"who": who, "text": text}, "text")
    lines = [_cells(LINE, item, f"{where}第 {number} 句的") for number, item in enumerate(items, start=1)]
    return [line for line in lines if line["text"]]


def _must_have(value, where: str) -> list[dict]:
    example = '[{"said": "生日蛋糕", "rows": [1, 3]}]'
    items = _items(value, where, example, lambda text: [{"said": text}], lambda said, rows: {"said": said, "rows": rows}, "said")
    named = [_cells(MUST_HAVE, item, f"{where}第 {number} 样的") for number, item in enumerate(items, start=1)]
    return [item for item in named if item["said"]]


def _rows(paper_type: str) -> Callable:
    def tidy(value, where: str) -> list[dict]:
        value, unit = _opened(value), UNIT[paper_type]
        value = [value] if isinstance(value, dict) else value
        if not isinstance(value, list) or not value:
            raise PaperError(f"{where}是空的，至少要有一{unit}。写成列表，每{unit}里有 {'、'.join(ROW[paper_type])}")
        if len(value) > (most := MAX_ROWS[ROWS[paper_type]]):
            raise PaperError(f"{where}有 {len(value)} {unit}，最多 {most} {unit}，合并几{unit}再交")
        return [_row(paper_type, row, f"第 {number} {unit}") for number, row in enumerate(value, start=1)]

    return tidy


def _row(paper_type: str, raw, where: str) -> dict:
    raw, fields = _opened(raw), ROW[paper_type]
    if not isinstance(raw, dict) or not raw.keys() & fields.keys():
        raise PaperError(f"{where}要写成一个对象，里面有 {'、'.join(fields)}")
    return _cells(fields, raw, f"{where}的")


def _cells(fields: dict, raw: dict, where: str = "") -> dict:
    """照着格子表理一遍：缺的补空，多的丢掉。"""
    return {name: tidy(raw.get(name), f"{where}{label}（{name}）") for name, (label, tidy) in fields.items()}


# ---- 格子表：{键: (给人看的名字, 怎么理)}。what_changed 也照着它说「哪一格改了」 ----

LINE = {"who": ("说话的人", _words), "text": ("话", _words), "manner": ("语气", _words)}
MUST_HAVE = {"said": ("原话", _words), "rows": ("放在第几行", _numbers)}
PERSON = {
    "script": {"name": ("名字", _words), "look": ("长相", _words), "want": ("想要什么", _words), "voice": ("说话的样子", _words)},
    "storyboard": {"name": ("名字", _words), "look": ("长相", _words)},
}
ROW = {
    "script": {
        "seconds": ("秒数", _seconds), "place": ("地点", _words), "picture": ("画面", _words),
        "lines": ("台词", _lines), "sound": ("声音", _words),
    },
    "storyboard": {
        "seconds": ("秒数", _seconds), "size": ("景别", _size), "camera": ("镜头", _words), "scene": ("画面", _words),
        "motion": ("怎么动", _words), "in_frame": ("画面里有谁", _names), "lines": ("台词", _lines), "sound": ("声音", _words),
        "link": ("和上一镜怎么接", _words), "beats": ("拍的是剧本第几格", _numbers),
    },
}
HEAD = {
    "script": {
        "kind": ("哪一类片子", _kind), "title": ("片名", _words), "logline": ("一句话讲完", _words), "audience": ("给谁看", _words),
        "seconds": ("总长", _seconds), "aspect_ratio": ("比例", _ratio), "style": ("画风和调子", _words),
        "characters": ("人物", _characters(PERSON["script"])), "beats": ("剧本的格子", _rows("script")), "must_have": ("点名要有的", _must_have),
    },
    "storyboard": {
        "script_id": ("照着哪份剧本", _script_id), "kind": ("哪一类片子", _kind), "title": ("片名", _words),
        "seconds": ("总长", _seconds), "aspect_ratio": ("比例", _ratio), "style": ("画面风格", _words),
        "characters": ("角色", _characters(PERSON["storyboard"])), "shots": ("分镜的镜头", _rows("storyboard")), "must_have": ("点名要有的", _must_have),
    },
    "note": {"title": ("标题", _words), "text": ("正文", _long_words)},
}


def clean(paper_type: str, raw: dict) -> dict:
    """交来的 → 约定的格子。理过的再理一遍，还是那样。"""
    if paper_type not in HEAD:
        raise PaperError(f"没有「{paper_type}」这种稿子，只有 {'、'.join(HEAD)}")
    raw = _opened(raw)
    if not isinstance(raw, dict):
        raise PaperError(f"稿子要写成一个对象，里面有 {'、'.join(HEAD[paper_type])}")
    content = _cells(HEAD[paper_type], raw)
    if paper_type == "note" and not content["text"]:
        raise PaperError("正文（text）是空的，把要写的内容放进来")
    return content


# ---- 只改几处 ----

def apply_changes(paper_type: str, content: dict, changes: list[dict]) -> dict:
    """照着改完，回一份新的，原来那份不动。

    行号全按改之前的算：先认好每一处说的是原来的哪一格，最后一起动，前面删了一格，后面的不会错位。
    """
    changes = _opened(changes)
    changes = [changes] if isinstance(changes, dict) else changes
    if not isinstance(changes, list) or not changes:
        raise PaperError('一处改动都没有。写成列表，比如 [{"op": "replace", "row": 3, "value": {"seconds": 5}}]')
    result, unit = copy.deepcopy(content), UNIT.get(paper_type, "")
    rows = result.get(ROWS.get(paper_type), [])
    replaced: dict[int, dict] = {}
    deleted: set[int] = set()
    inserted: dict[int, list[dict]] = {}
    for number, change in enumerate(changes, start=1):
        where = f"第 {number} 处改动"
        op = change.get("op") if isinstance(change, dict) else None
        if op not in ("replace", "insert", "delete", "set"):
            raise PaperError(f"{where}的 op 只能是 replace、insert、delete、set")
        if op == "set":
            result |= _new_cells(HEAD[paper_type], change, where, whole=ROWS.get(paper_type, ""))
            continue
        if paper_type not in ROWS:
            raise PaperError(f'{where}：文字稿没有分格，改它用 {{"op": "set", "value": {{"text": "整篇新的正文"}}}}')
        if op == "insert":
            after = _row_number(change, "after", where, 0, len(rows), unit)
            value = _known(ROW[paper_type], change, where)
            inserted.setdefault(after, []).append(_row(paper_type, value, f"{where}要插的那一{unit}"))
            continue
        row = _row_number(change, "row", where, 1, len(rows), unit)
        if row in deleted or (op == "delete" and row in replaced):
            raise PaperError(f"{where}：第 {row} {unit}前面已经{'删' if row in deleted else '改'}过，同一{unit}不能又改又删、也不能删两次。行号都按改之前的算")
        if op == "delete":
            deleted.add(row)
            continue
        cells = _new_cells(ROW[paper_type], change, f"{where}（第 {row} {unit}）")
        if twice := cells.keys() & replaced.get(row, {}).keys():
            raise PaperError(f"{where}：第 {row} {unit}的 {'、'.join(sorted(twice))} 前面已经改过一次，合成一处。行号都按改之前的算")
        replaced.setdefault(row, {}).update(cells)
    if rows:
        arranged, now_at = list(inserted.get(0, [])), {}
        for row, cells in enumerate(rows, start=1):
            if row not in deleted:
                arranged.append({**cells, **replaced.get(row, {})})
                now_at[row] = len(arranged)
            arranged += inserted.get(row, [])
        result[ROWS[paper_type]] = arranged
        for item in result["must_have"]:  # 点名的跟着它那几格一起挪
            item["rows"] = [now_at[row] for row in item["rows"] if row in now_at]
    return clean(paper_type, result)


def _known(fields: dict, change: dict, where: str, whole: str = "") -> dict:
    """value 里只许有认得的键。写错一个字母就当没看见的话，它会以为改好了。whole 是整份格子的键，不能拿 set 换掉它。"""
    value = _opened(change.get("value"))
    if not isinstance(value, dict) or not value:
        raise PaperError(f"{where}的 value 要写成一个对象，放要改的格子：{'、'.join(fields)}")
    if whole in value:
        raise PaperError(f"{where}：set 只改表头，不能换掉整个 {whole}。改某一行用 replace，加一行用 insert，删一行用 delete")
    if strange := [str(name) for name in value if name not in fields]:
        raise PaperError(f"{where}的 value 里有不认识的 {'、'.join(strange)}，只能写 {'、'.join(fields)}")
    return value


def _new_cells(fields: dict, change: dict, where: str, whole: str = "") -> dict:
    """只理写到的那几格，没写到的不碰。"""
    value = _known({name: field for name, field in fields.items() if name != whole}, change, where, whole)
    return {name: fields[name][1](given, f"{where}的{fields[name][0]}（{name}）") for name, given in value.items()}


def _row_number(change: dict, key: str, where: str, least: int, most: int, unit: str) -> int:
    given = change.get(key)
    found = re.fullmatch(r"\s*第?\s*(\d{1,4})\s*[格镜]?\s*", str(given)) if isinstance(given, (int, str)) and not isinstance(given, bool) else None
    if not found or not least <= int(found[1]) <= most:
        raise PaperError(f"{where}的 {key} 要写 {least} 到 {most} 之间的整数（这份稿子现在有 {most} {unit}，按改之前的算），现在是「{str(given)[:30]}」")
    return int(found[1])
