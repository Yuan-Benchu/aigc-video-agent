"""比两串字差多少。只有纯字符串计算，不碰图片。

核心是「编辑距离」：把一串字改成另一串，最少要改几个字（改一个、删一个、加一个各算一步）。
「赤壁」和「赤碧」差 1 步，「赤壁」和「亦辟」差 2 步。
"""

from __future__ import annotations

import re
import unicodedata

# 标点、空白、控制符在比对前先去掉：模型多打一个空格不算写错字
_DROPPED_CATEGORIES = ("P", "Z", "C")
NUMBER = re.compile(r"\d+(?:[.:/~-]\d+)*%?")  # 价格、折扣、时间、日期：7.9、5%、10:00、12-24


def normalize(text: str) -> str:
    """全角转半角、大写转小写、去掉空白和标点（ViTeX-Bench 的做法）。"""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in folded if not unicodedata.category(char).startswith(_DROPPED_CATEGORIES))


def edit_distance(first: str, second: str) -> int:
    """整串对整串的编辑距离（Levenshtein）。"""
    previous = list(range(len(second) + 1))
    for row, first_char in enumerate(first, 1):
        current = [row] + [0] * len(second)
        for column, second_char in enumerate(second, 1):
            cost = 0 if first_char == second_char else 1
            current[column] = min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + cost)
        previous = current
    return previous[-1]


def substring_edit_distance(target: str, observed: str) -> int:
    """target 和 observed 里「最像它的一段」差几步。

    认字程序常把旁边的字一起读进来（要找「赤壁」，读到的是「火烧赤壁208」），
    前后多出来的字不该算错。做法是标准编辑距离改两处：第一行全填 0（从哪儿开始都不要钱），
    最后取最后一行的最小值（在哪儿结束都不要钱）。
    """
    if not target:
        return 0
    previous = [0] * (len(observed) + 1)
    for row, target_char in enumerate(target, 1):
        current = [row] + [0] * len(observed)
        for column, observed_char in enumerate(observed, 1):
            cost = 0 if target_char == observed_char else 1
            current[column] = min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + cost)
        previous = current
    return min(previous)


def target_similarity(target: str, observed: str) -> float:
    """要的字在读到的字里对了几成。1 是全对，0 是一个都没对上。两边都要先 normalize。"""
    if not target:
        return 1.0
    return max(0.0, 1 - substring_edit_distance(target, observed) / len(target))


def string_similarity(first: str, second: str) -> float:
    """两串字整体像几成，用来比「这一帧读到的」和「下一帧读到的」。"""
    longest = max(len(first), len(second))
    if longest == 0:
        return 1.0
    return 1 - edit_distance(first, second) / longest


def wrong_numbers(expected: str, heard: list[str]) -> list[str]:
    """要写的数字里，图上没有原样写出来的。

    上面几个数都不看标点，前后多出来的字也不算错。放在数字上就不行：7.9 元和 79 元、减 50 和减 500 不是一回事。
    """
    def plain(text: str) -> str:
        return re.sub("[‐-―−]", "-", unicodedata.normalize("NFKC", text))  # 全角换半角，各种横线当一样

    seen = re.sub(r"(?<=\d),(?=\d)", "", plain("\n".join(heard)))  # 1,299 就是 1299
    wrong = []
    for number in NUMBER.findall(plain(expected)):
        spread = r"\s*".join(map(re.escape, number))  # 价格常常大小字分开排，会读成几截
        if not re.search(rf"(?<!\d)(?<!\d\.){spread}(?!\.?\d|%)", seen):
            wrong.append(number)
    return wrong
