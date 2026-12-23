"""用户把草稿改了多少。"""

from __future__ import annotations

import re


def _tidy(text: str) -> str:
    """多一个空格、少一个换行不算改。"""
    return re.sub(r"\s+", "", text)


def _distance(left: str, right: str) -> int:
    """编辑距离：最少增、删、换几个字，能把一段变成另一段。"""
    previous = list(range(len(right) + 1))
    for row, letter in enumerate(left, start=1):
        current = [row]
        for column, other in enumerate(right, start=1):
            current.append(min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (letter != other)))
        previous = current
    return previous[-1]


def edit_ratio(draft: str, final: str) -> float:
    """改动幅度：编辑距离 ÷ 较长那段的字数。0 是一字没动，1 是全部重写。"""
    left, right = _tidy(draft), _tidy(final)
    if left == right:
        return 0.0
    # 很长的稿子只改一个字，四舍五入会变成 0，那就跟没改分不开了
    return max(0.001, round(_distance(left, right) / max(len(left), len(right)), 3))


def edited_lines(draft: str, final: str) -> list[str]:
    """大纲是「标签：内容」一行一格。回哪几格被改过、被删掉了，看得出用户最不满意哪一格。"""
    def cells(text: str) -> dict[str, str]:
        pairs = (line.partition("：") for line in text.splitlines())
        return {label.strip(): _tidy(content) for label, found, content in pairs if found}

    before, after = cells(draft), cells(final)
    return [label for label, content in before.items() if after.get(label) != content]
