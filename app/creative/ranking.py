"""第五步，排名次：像打淘汰赛。两条一对，赢的往上走，最后剩下的是第一名。

广告主要的是「用哪条」和「再拿哪条一起试」，不用把十条的先后全排清楚。所以不两两全比：
- 十条全比要 45 对。淘汰赛选出第一名只要 9 对。
- 第二名只可能是输给过第一名的那几条，在它们里面再比一轮，最多 3 对。加起来不超过 12 对。
  第二名是拿来一起试的，不用争得那么准：这一轮便宜的裁判拿不定，就不请贵的了。
平了的，看谁对上的「在乎的点」多；还一样，看谁本机量出来的提醒少；再一样就按编号，免得换个上场顺序结果就变。
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from math import ceil, log2

AT_ONCE = 4  # 同一轮里几对一起比


def most_matches(count: int) -> int:
    """最多要比几对：选第一名 n−1 对，第二名在输给它的那几条里再比一轮。"""
    return count - 1 + ceil(log2(count)) - 1 if count > 1 else 0


def advance(match: dict, warnings: dict[str, int]) -> str:
    """这一对谁往上走。分出了胜负就是赢的那条，平了照上面的规矩定。"""
    if match["winner"]:
        return match["winner"]

    def strength(side: str) -> tuple[int, int, str]:
        return -sum(len(ask["hits"].get(side, [])) for ask in match["asks"]), warnings.get(side, 0), side

    return min(match["sides"], key=strength)


def _knockout(ids: list[str], play: Callable[[str, str, bool], dict], careful: bool, warnings: dict[str, int], note: Callable[[dict], None]) -> str:
    """一轮一轮打到剩一条。同一轮的几对互不相干，一起比。落单的这一轮不用比，直接进下一轮。"""
    while len(ids) > 1:
        pairs = list(zip(ids[::2], ids[1::2]))
        with ThreadPoolExecutor(max_workers=AT_ONCE) as pool:
            matches = list(pool.map(lambda pair: play(*pair, careful), pairs))
        through = []
        for match in matches:
            match["advanced"] = advance(match, warnings)
            through.append(match["advanced"])
            note(match)
        ids = through + ids[len(pairs) * 2:]
    return ids[0]


def rank(
    ids: list[str], play: Callable[[str, str, bool], dict], warnings: dict[str, int] | None = None, note: Callable[[dict], None] = lambda match: None,
) -> dict:
    """回 {order, matches}。order 从第一名起，前两名是比出来的，后面的按走得多远排。play 的第三个参数是：拿不定时要不要请贵的裁判。"""
    warnings, matches = warnings or {}, []

    def keep(match: dict) -> None:
        matches.append(match)
        note(match)

    if len(ids) < 2:
        return {"order": list(ids), "matches": matches}
    first = _knockout(ids, play, True, warnings, keep)
    lost_to_first = [side for match in matches if match["advanced"] == first for side in match["sides"] if side != first]
    second = _knockout(lost_to_first, play, False, warnings, keep)
    wins = {side: sum(match["advanced"] == side for match in matches) for side in ids}
    rest = sorted((side for side in ids if side not in (first, second)), key=lambda side: -wins[side])
    return {"order": [first, second, *rest], "matches": matches}


def reasons(side: str, matches: list[dict], most: int = 2) -> list[dict]:
    """这一条凭什么赢：[{why, feature, care}]，最多两句。先拿它最后赢的那一对，那是最难赢的。"""
    found = []
    for match in reversed(matches):
        if match["advanced"] != side:
            continue
        for ask in match["asks"]:
            fresh = ask["better"] == side and ask["why"] and ask["care"] not in {one["care"] for one in found}
            if fresh:
                found.append({key: ask[key] for key in ("why", "feature", "care")})
    return found[:most]
