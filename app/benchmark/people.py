"""人标二十张，看裁判说的和人说的对得上几张。

裁判是大模型，放大复看的也是大模型，自己查自己不算数，得有人标过才知道它准不准。
抽法：裁判说能用的抽一半，说不能用的抽一半。整批随机抽的话，不能用的只占两成多，
二十张里没几张坏的，看不出它会不会把坏的放过去。标的人只看图和要求，不看裁判怎么说。
"""

from __future__ import annotations

import hashlib

PER_SIDE = 10


def _shuffled(keys) -> list[str]:
    """按编号的哈希排：看着是乱的，可每次都一样，谁也挑不了自己想要的那几张。"""
    return sorted(keys, key=lambda key: hashlib.sha256(key.encode()).hexdigest())


def pick(judge: dict[str, bool], per_side: int = PER_SIDE) -> list[str]:
    """judge：{样本号: 裁判说能不能用}。回要请人标的样本号，好的坏的混在一起。"""
    chosen = [key for side in (True, False) for key in _shuffled(key for key, usable in judge.items() if usable is side)[:per_side]]
    return _shuffled(chosen)


def agreement(machine: dict[str, bool], people: dict[str, bool]) -> dict[str, int]:
    """人标过的那几张里，两边说得一样的几张；说得不一样的，再分是放过去了，还是冤枉了。"""
    both = [key for key in people if key in machine]
    return {
        "marked": len(both),
        "same": sum(machine[key] == people[key] for key in both),
        "let_through": sum(machine[key] and not people[key] for key in both),  # 机器说能用，人说不能用
        "wronged": sum(people[key] and not machine[key] for key in both),  # 机器说不能用，人说能用
    }
