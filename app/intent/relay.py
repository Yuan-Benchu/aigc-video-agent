"""两级接力：先让两家便宜的型号同时各判一遍，说的是同一类就用；说法不一样，才去问贵的那家。

凭什么信「两家说法一样」：两个型号出自两家公司，毛病不一样，很少一起错。考了多少句、错了几句在 docs/intent/README.md。

格子分着用。标签和参数用 GPT 便宜的那个：用途、画风它填得准一些。要写成话的（内容、反问那一句和它的按钮）用 Claude 便宜的那个。
两样宁可信其有：有一家听出「先别生成」，就先不生成；有一家听出「不要用某个型号」，就不用它。多等一下，比替他花了钱好。

这里只管便宜的这一级。凑不齐两家、有一家没回来、说法不一样，都由 routes.py 接着照老办法挨个问贵的。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from app.intent.brains import Brain, all_brains, wait_for
from app.intent.claude import IntentError

logger = logging.getLogger("aigc")
LABEL = "两级接力"
QUICK_MODELS = {"claude": "claude-haiku-5-5", "gpt": "gpt-6-luna"}
# 便宜的平时一两秒就回，量过的近 700 次里最慢 5.3 秒。等这么久还没回就不等了，也不重发，直接去问贵的
QUICK_WAIT_SECONDS = 8.0
# 两家便宜的都没回来，多半是断网了：贵的也只问一次、等这么久，别让人干等几分钟。量过的五百多次里，贵的最慢 10 秒
SENIOR_WAIT_SECONDS = 20.0
WRITTEN_CELLS = ("brief", "prompt")


def quick_brains(state) -> list[Brain]:
    """先判的两家。缺一家的密钥、在 INTENT_BRAIN 里点了名要谁先判，或者填了 DeepSeek 的密钥（它一家判就够便宜），就不接力，回空的。"""
    if state.intent_brain or state.deepseek_client is not None or state.intent_client is None or state.gpt_client is None:
        return []
    return [
        replace(wait_for(brain, QUICK_WAIT_SECONDS), model=QUICK_MODELS[brain.id])
        for brain in all_brains(state) if brain.id in QUICK_MODELS
    ]


def ask_together(ask: Callable[[Brain], dict], quick: list[Brain]) -> tuple[dict[str, dict], list[str]]:
    """两家同时问，等的是慢的那一家，不是两家加起来。回（{哪一家: 它的判断}，没判成的原因）。

    便宜的这一步只是想省钱，它出什么岔子都不能让这句话整个报错：说得清原因的写原因，说不清的记进日志，都接着去问贵的。
    """
    answers, problems = {}, []
    if not quick:
        return answers, problems
    with ThreadPoolExecutor(max_workers=len(quick)) as pool:
        for brain, job in [(brain, pool.submit(ask, brain)) for brain in quick]:
            try:
                answers[brain.id] = job.result()
            except IntentError as error:
                problems.append(f"{brain.model} 没判成：{error}")
            except Exception:
                logger.exception("%s 判断时出了没想到的错", brain.model)
                problems.append(f"{brain.model} 没判成：回的东西读不懂。")
    return answers, problems


def agreed(answers: dict[str, dict]) -> dict | None:
    """两家说的是同一类，就把两份合成一份。凑不齐两家、说法不一样，回 None。"""
    if len(answers) < len(QUICK_MODELS) or answers["claude"]["intent"] != answers["gpt"]["intent"]:
        return None
    claude, gpt = answers["claude"], answers["gpt"]
    refused = [*gpt["excluded_models"], *(model for model in claude["excluded_models"] if model not in gpt["excluded_models"])]
    asks = claude if claude["question"] else gpt  # Claude 便宜的那个偶尔会把问题空着，就用 GPT 的。问题和按钮要出自同一家
    return {
        **gpt, **{cell: claude[cell] or gpt[cell] for cell in WRITTEN_CELLS},
        "question": asks["question"], "choices": asks["choices"], "hold": claude["hold"] or gpt["hold"],
        "excluded_models": refused, "named_models": [model for model in gpt["named_models"] if model not in refused],
    }
