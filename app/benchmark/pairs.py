"""盲评：同一道题，两个型号各出的一张摆在一起，看不到是谁出的，选更好的那张。

没有线上流量做 AB 实验的时候，用它代替：题一样、左右随机、不露型号名，人只说左边好、右边好还是差不多。
每一对都是「挑战者对基准」，基准是这个场景现在默认会选的型号，这样每个型号只要比六次左右，不用两两都比。
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from app.benchmark.score import gsb, luck

LEFT, RIGHT, SAME = "left", "right", "same"
CHOICES = (LEFT, RIGHT, SAME)


def _challenger_on_left(pair_id: str) -> bool:
    """谁放左边由编号算出来：看着是随机的，但同一对每次打开都一样，不会一刷新就换边。"""
    return hashlib.sha256(pair_id.encode()).digest()[0] % 2 == 0


def make_pairs(samples: dict[str, dict], baselines: dict[str, str]) -> list[dict]:
    """baselines：{场景号: 基准型号}。两边都生成成功的才配对。"""
    by_prompt: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for sample in samples.values():
        if sample["status"] == "succeeded":
            by_prompt[sample["scene"], sample["prompt_id"]][sample["model"]] = sample
    pairs = []
    for (scene, prompt_id), by_model in sorted(by_prompt.items()):
        base = by_model.get(baselines.get(scene, ""))
        if base is None:
            continue
        for model, sample in sorted(by_model.items()):
            if model == base["model"]:
                continue
            pair_id = f"{scene}:{prompt_id}:{model}:{base['model']}"
            left, right = (sample, base) if _challenger_on_left(pair_id) else (base, sample)
            pairs.append({
                "id": pair_id, "scene": scene, "prompt_id": prompt_id, "challenger": model, "baseline": base["model"],
                "left": left["file"], "right": right["file"], "prompt": sample["prompt"],
            })
    # 按编号打散，不让同一道题连着出现
    return sorted(pairs, key=lambda pair: hashlib.sha256(pair["id"].encode()).hexdigest())


def result_of(pair: dict, choice: str) -> str:
    """把「左边好」翻成「挑战者更好 good / 差不多 same / 更差 bad」。"""
    if choice == SAME:
        return "same"
    return "good" if (choice == LEFT) == _challenger_on_left(pair["id"]) else "bad"


def tally_rows(results) -> list[dict]:
    """每个场景、每个挑战者对基准：几好几平几差、GSB、像不像运气。

    results 里每条有 scene、challenger、baseline 和 result（good、same、bad）。人的盲评和看图模型的盲比都用它汇总。"""
    counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: {"good": 0, "same": 0, "bad": 0})
    for item in results:
        counts[item["scene"], item["challenger"], item["baseline"]][item["result"]] += 1
    return [
        {"scene": scene, "model": model, "baseline": baseline, **count,
         "gsb": gsb(**count), "luck": luck(count["good"], count["bad"])}
        for (scene, model, baseline), count in sorted(counts.items())
    ]


def tally(pairs: list[dict], votes: dict[str, dict]) -> list[dict]:
    """人投过票的那些对，汇总成表。"""
    return tally_rows({**pair, "result": result_of(pair, votes[pair["id"]]["choice"])} for pair in pairs if pair["id"] in votes)
