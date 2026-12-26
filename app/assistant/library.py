"""技能库：把写剧本、写分镜的技能卡找出来、读出来，给大模型在动笔之前看。

技能卡是一个文件夹，里面的 SKILL.md 讲一件事怎么做好，常常还带着一叠参考卡（references/xxx.md）。
卡片放在别的仓库里，这里只读，不改，也不抄进来。

大模型怎么用它：
  pinned   自家提炼的那一库，全部摆在它面前，自己挑
  search   别的有一千多张，摆不下，给几个词来找
  read     挑中了读正文；正文里写着「再看 references/xxx.md」，它照着那个写法再读一次

第一次用到才扫，每张卡只读 SKILL.md 开头的一小段，名字、简介和标题都在那里；扫完记在内存里，平台重启才会再扫。
哪一张坏了，记进日志跳过去，别的照样能用。
"""

from __future__ import annotations

import codecs
import logging
import math
import os
import re
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, count
from pathlib import Path

logger = logging.getLogger("aigc")

CARD = "SKILL.md"
HEAD_BYTES = 8192  # 真库里开头那一段最长的不到 3000 字节，这些够连标题一起读到
PART_CHARS = 12000
MAX_FILES = 40
TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".yaml", ".yml"}
# 讲来历、版权、怎么考这张卡的，和写东西没关系，不列出来占地方
CHORES = re.compile(r"(readme|licen[sc]e|upstream|notice|changelog|contributing|import-source|test-prompts|evals?\b|openai\.yaml)", re.IGNORECASE)

# 搜索用的是 BM25：一个词越少见越值钱，在一张卡里反复出现的加分越来越少，简介越长越打折扣（不然话多的总排前面）
NAME_WEIGHT = 4  # 名字、标题里对上一次，顶简介里对上几次
REPEAT_LIMIT = 1.2
LENGTH_PENALTY = 0.75
# 简介里「什么时候别用我」的那半句：写着「不用于打戏」的卡，不能因为有「打戏」两个字被找出来
NOT_FOR = re.compile(r"(do not (use|apply)|don't use|not for\b|不用于|不适用|不要用于)[^.。;；]*", re.IGNORECASE)


@dataclass(frozen=True)
class Skill:
    id: str
    title: str
    about: str
    library: str
    folder: Path


class SkillLibrary:
    def __init__(self, folders: Sequence[Path], pinned: Sequence[str] = ()) -> None:
        """pinned 点名哪几张摆在明面上，写技能的编号；空着就是第一个文件夹里的全部。"""
        self._chosen = tuple(pinned)
        self._folders = [Path(folder).absolute() for folder in folders]
        self._lock = threading.Lock()
        self._shelves: list[list[Skill]] | None = None  # 每个文件夹一格，按给的先后
        self._skills: dict[str, Skill] = {}
        self._pairs: dict[str, Counter] = {}  # {技能: 它有哪些词，各算几次}
        self._usual_length = 1.0

    @property
    def libraries(self) -> list[dict]:
        return [{"name": _library_name(folder), "count": len(shelf)} for folder, shelf in zip(self._folders, self._loaded())]

    def pinned(self) -> list[Skill]:
        shelves = self._loaded()
        if self._chosen:
            return [self._skills[skill_id] for skill_id in self._chosen if skill_id in self._skills]
        return list(shelves[0]) if shelves else []

    def search(self, query: str, limit: int = 8) -> list[Skill]:
        self._loaded()
        asked = [{pair: self._rarity(pair) for pair in _pairs(word)} for word in dict.fromkeys(_split(query))]
        scores = {skill_id: sum(self._score(pairs, word) for word in asked) for skill_id, pairs in self._pairs.items()}
        found = [skill_id for skill_id, score in scores.items() if score > 0]
        found.sort(key=lambda skill_id: -scores[skill_id])  # 同分的不换位置，先给的那一库还在前面
        return [self._skills[skill_id] for skill_id in found[:limit]]

    def read(self, skill_id: str, file: str = "", part: int = 1) -> dict:
        self._loaded()
        skill = self._skills.get(skill_id)
        if skill is None:
            raise KeyError(f"没有叫「{skill_id}」的技能。名字要和列出来的一字不差，不确定就先搜一下。")
        inside = _files_inside(skill.folder)
        name = _find_file(inside, file or CARD, skill_id)
        text = _read_text(skill.folder / name)
        if name == CARD:
            text = _split_front(text)[1].strip() or text  # 开头那一段在挑的时候已经看过了
        title = skill.title if name == CARD else _title_and_opening(text)[0] or Path(name).stem  # 读的是哪一张，就写哪一张的名字
        parts = _parts(text)
        if not 1 <= part <= len(parts):
            raise ValueError(f"「{name}」一共 {len(parts)} 段，没有第 {part} 段。")
        return {
            "skill": skill.id, "title": title, "library": skill.library, "file": name,
            "text": parts[part - 1], "part": part, "parts": len(parts),
            "files": [other for other in _worth_reading(inside) if other != name][:MAX_FILES],
        }

    def _loaded(self) -> list[list[Skill]]:
        """锁着扫：几个人同时来问第一句，只扫一遍，后到的等一下。"""
        with self._lock:
            if self._shelves is None:
                shelves = [self._scan(folder) for folder in self._folders]
                self._pairs = {skill.id: _weigh(skill) for skill in self._skills.values()}
                self._usual_length = sum(map(Counter.total, self._pairs.values())) / max(len(self._pairs), 1)
                self._shelves = shelves
            return self._shelves

    def _scan(self, folder: Path) -> list[Skill]:
        library, shelf = _library_name(folder), []
        try:
            cards = _cards_in(folder)
        except OSError as error:
            logger.warning("技能库 %s 打不开，这一库先当成空的：%s", folder, error)
            return []
        for card in cards:
            try:
                skill = _read_card(card, library, self._skills)
            except (OSError, UnicodeDecodeError) as error:
                logger.warning("技能卡 %s 读不了，跳过：%s", card, error)
                continue
            self._skills[skill.id] = skill
            shelf.append(skill)
        return shelf

    def _rarity(self, pair: str) -> float:
        having = sum(pair in pairs for pairs in self._pairs.values())
        return math.log(1 + (len(self._pairs) - having + 0.5) / (having + 0.5))

    def _score(self, pairs: Counter, word: dict[str, float]) -> float:
        """这张卡和一个词有多对得上。只对上半截的打折扣：找「产品特写」，光有「特写」的卡多半在讲人脸。"""
        met = [pair for pair in word if pair in pairs]
        room = REPEAT_LIMIT * (1 - LENGTH_PENALTY + LENGTH_PENALTY * pairs.total() / self._usual_length)
        return len(met) / len(word) * sum(word[pair] * pairs[pair] * (REPEAT_LIMIT + 1) / (pairs[pair] + room) for pair in met)


# ---- 扫 ----

def _library_name(folder: Path) -> str:
    return folder.parent.name if folder.name == "skills" else folder.name


def _cards_in(folder: Path) -> list[Path]:
    """给的可能是一张卡、一个仓库、一个装满卡的文件夹。只认一层：卡里面套着的小卡，由大卡自己带着读。"""
    if (folder / CARD).is_file():
        return [folder / CARD]
    if (folder / "skills").is_dir():
        folder = folder / "skills"
    return [inner / CARD for inner in sorted(folder.iterdir()) if (inner / CARD).exists()]


def _read_card(card: Path, library: str, taken: dict[str, Skill]) -> Skill:
    with card.open("rb") as file:
        head = file.read(HEAD_BYTES)
    # 最后一个字可能正好切成两半，这种解码器会把半个字留着，不当成出错
    fields, body = _split_front(_tidy(codecs.getincrementaldecoder("utf-8-sig")().decode(head)))
    folder = card.parent
    name = fields.get("name") or folder.name
    # 先来的占着名字，后来的前面加上库名；同一库里又撞了，再往后编号
    choices = chain([name, f"{library}/{name}"], (f"{library}/{name}-{number}" for number in count(2)))
    skill_id = next(choice for choice in choices if choice not in taken)
    title, opening = _title_and_opening(body)
    return Skill(id=skill_id, title=title or name, about=fields.get("description") or opening, library=library, folder=folder)


def _tidy(text: str) -> str:
    return text.replace("\r\n", "\n")


def _split_front(text: str) -> tuple[dict[str, str], str]:
    """开头两行 --- 中间的那几样，和后面的正文。没有这一段的，全算正文。"""
    front = re.match(r"---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", text, re.DOTALL)
    if front is None:
        return {}, text
    written: dict[str, list[str]] = {}
    name = ""
    for line in front[1].split("\n"):
        field = re.match(r"([\w-]+):(?:\s+(.*))?$", line)
        if field:
            name = field[1]
            written[name] = [field[2] or ""]
        elif name and not line.startswith("#"):  # 顶格的 # 是写卡的人留的注释
            written[name].append(line)  # 缩进的、空的，都是上一样还没写完
    return {name: _one_line(lines) for name, lines in written.items()}, text[front.end():]


def _one_line(lines: list[str]) -> str:
    if re.fullmatch(r"[>|][-+\d]*", lines[0].strip()):  # 这个记号是说「内容在下面几行」，本身不是内容
        return " ".join(" ".join(lines[1:]).split())
    text = " ".join(" ".join(lines).split())
    if re.fullmatch(r'".*"', text):
        return re.sub(r"\\(.)", lambda escaped: " " if escaped[1] in "nt" else escaped[1], text[1:-1])
    if re.fullmatch(r"'.*'", text):
        return text[1:-1].replace("''", "'")
    return text


def _title_and_opening(body: str) -> tuple[str, str]:
    """第一个大标题，和第一段话（没写简介的卡，拿它当简介）。代码块里的 # 是注释，不是标题。"""
    plain = re.sub(r"^```.*?(^```|\Z)", "", body, flags=re.DOTALL | re.MULTILINE)
    title = re.search(r"^# +(.+?)[ #]*$", plain, re.MULTILINE)
    opening = next((line.strip("> ") for line in plain.split("\n") if re.match(r"(> *)?\w", line)), "")
    return title[1] if title else "", opening


# ---- 搜 ----

def _split(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower())


def _pairs(word: str) -> list[str]:
    """中文一句连着写，没法按词断开，就按挨着的两个字一组：「开头钩子」是 开头、头钩、钩子。英文整个词算一组。"""
    if word.isascii() or len(word) == 1:
        return [word]
    return [word[at:at + 2] for at in range(len(word) - 1)]


def _weigh(skill: Skill) -> Counter:
    pairs = Counter(pair for word in _split(NOT_FOR.sub(" ", skill.about)) for pair in _pairs(word))
    for pair in {pair for word in _split(f"{skill.id} {skill.title}") for pair in _pairs(word)}:
        pairs[pair] += NAME_WEIGHT
    return pairs


# ---- 读 ----

def _files_inside(folder: Path) -> list[str]:
    """这个技能文件夹里真有的文件，写成 references/xxx.md 这样。

    要读哪个，只在这张单子里对，不拿别人给的字去拼路径：写成 ..、绝对路径的，单子上根本没有。
    快捷方式指到外面去的也不上单子。藏起来的文件夹（.git）不看。
    """
    home, found = folder.resolve(), []
    for place, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(".")]
        found += [path.relative_to(folder).as_posix() for path in (Path(place, name) for name in files)
                  if path.resolve().is_relative_to(home)]
    return found


def _find_file(inside: list[str], asked: str, skill_id: str) -> str:
    """先找一字不差的；没有，再看是不是只写了文件名，或者少写了前面的文件夹。"""
    wanted = asked.strip().replace("\\", "/").removeprefix("./").casefold()
    found = [name for name in inside if name.casefold() == wanted] or [name for name in inside if name.casefold().endswith(f"/{wanted}")]
    if not found:
        raise KeyError(f"技能「{skill_id}」里没有「{asked}」这个文件，只能读它自己文件夹里有的。要读别的技能，技能那一栏写那个技能的名字。")
    if len(found) > 1:
        raise ValueError(f"技能「{skill_id}」里有几个「{asked}」，写全是哪一个：{'、'.join(sorted(found)[:MAX_FILES])}")
    if Path(found[0]).suffix.lower() not in TEXT_SUFFIXES:
        raise ValueError(f"「{found[0]}」不是能读的文字文件，只读得了 {'、'.join(sorted(TEXT_SUFFIXES))}。")
    return found[0]


def _worth_reading(inside: list[str]) -> list[str]:
    """文章在前，数据在后；浅的在前，深的在后：列不下的时候，先列用得上的。"""
    texts = [name for name in inside if Path(name).suffix.lower() in TEXT_SUFFIXES and not CHORES.match(Path(name).name)]
    return sorted(texts, key=lambda name: (not name.endswith((".md", ".txt")), name.count("/"), name))


def _read_text(path: Path) -> str:
    try:
        return _tidy(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as error:
        logger.warning("技能里的文件 %s 读不了：%s", path, error)
        raise ValueError(f"「{path.name}」坏了，读不出来，换一个文件或者换一个技能。") from error


def _parts(text: str) -> list[str]:
    """太长的切成几段，一字不丢。"""
    parts = []
    while len(text) > PART_CHARS:
        cut = _cut(text)
        parts.append(text[:cut])
        text = text[cut:]
    return [*parts, text]


def _cut(text: str) -> int:
    """这一段切到哪：尽量断在空行，其次断在换行。后半截里都没有就硬切，断得太靠前，一段没几个字。"""
    for gap in ("\n\n", "\n"):
        at = text.rfind(gap, PART_CHARS // 2, PART_CHARS)
        if at >= 0:
            return at + len(gap)
    return PART_CHARS
