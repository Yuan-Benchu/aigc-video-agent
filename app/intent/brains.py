"""谁来做「判断」和「改写」这两步：DeepSeek、Claude、GPT 或 Gemini。

各家用同一份提示词和回话格式，只是接口不同，所以在别的代码看来它们是一样的东西：
一个名字、一个客户端、一个型号、一个判断的函数、一个改写的函数。

谁来判断，和后面用哪家的型号出图出视频，是两回事。型号是第 2 步按标签选的（choose.py），
所以「Claude 判断、GPT Image 出图」和「GPT 判断、万相出视频」都走得通。

自动模式下，判断先走两级接力（relay.py：两家便宜的先判，说法不一样再来问这里的），改写一直用这里的型号。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace

from app.intent.claude import IntentError, ask, classify_with_claude, usage_of as claude_usage
from app.intent.gemini import classify_with_gemini, rewrite_with_gemini
from app.intent.gpt import answer_of, ask_gpt, classify_with_gpt, rewrite_with_gpt, usage_of as gpt_usage
from app.intent.rewrite import rewrite_with_claude

RELAY = "relay"  # 接力判出来的，方案里的识别做法记成这个
WRITE_WAIT_SECONDS = 30.0  # 后面还有别家能顶的时候，写一份稿最多等这么久。量过的两百多份大纲，最慢 14 秒


@dataclass(frozen=True)
class Brain:
    id: str  # 识别做法的名字都以服务商 id 开头
    name: str  # 给人看的名字
    key_setting: str  # 缺密钥时，告诉人去 .env 里填哪一项
    client: object | None
    model: str
    classify: Callable[..., dict]
    rewrite: Callable[..., dict]


def all_brains(state) -> list[Brain]:
    """全部识别服务。DeepSeek 最便宜，填了密钥就由它先来；INTENT_BRAIN 点了名的排在最前。"""
    brains = [
        Brain("deepseek", "DeepSeek", "DEEPSEEK_API_KEY", state.deepseek_client, state.deepseek_model, classify_with_gpt, rewrite_with_gpt),
        Brain("claude", "Claude", "ANTHROPIC_API_KEY", state.intent_client, state.intent_model, classify_with_claude, rewrite_with_claude),
        Brain("gpt", "GPT", "OPENAI_API_KEY", state.gpt_client, state.gpt_model, classify_with_gpt, rewrite_with_gpt),
        Brain("gemini", "Gemini", "GEMINI_API_KEY", state.gemini_client, state.gemini_model, classify_with_gemini, rewrite_with_gemini),
    ]
    return sorted(brains, key=lambda brain: brain.id != state.intent_brain)


def usable_brains(state) -> list[Brain]:
    """填了密钥、现在能用的几家，排在前面的先用。"""
    return [brain for brain in all_brains(state) if brain.client is not None]


def auto_brains(state) -> list[Brain]:
    """仅配置密钥不代表允许自动调用 Gemini，即使其他客户端失败也不额外请求。"""
    return [brain for brain in usable_brains(state) if brain.id != "gemini" or state.intent_brain == "gemini"]


def brain_for(state, method: str) -> Brain | None:
    """一种识别做法（比如 gpt-zero）归哪一家，后面的改写也交给它。规则、比字面这些本机算的做法返回 None。
    接力是两家合着判的，改写归自动模式里排第一的那家。"""
    if method == RELAY:
        return next(iter(auto_brains(state)), None)
    return next((brain for brain in all_brains(state) if method.split("-")[0] == brain.id), None)


def wait_for(brain: Brain, seconds: float, retries: int = 0) -> Brain:
    """同一家，换一种等法：最多等几秒，没回来再发几次。后面还有别家能顶、或者多半断了网的时候用，免得让人干等。"""
    return replace(brain, client=brain.client.with_options(timeout=seconds, max_retries=retries))


def reasons_of(problems: list[str]) -> str:
    """几家没成的原因连成一段，一家一句。"""
    return "".join(problem if problem.endswith("。") else f"{problem}。" for problem in problems)


def write_draft(brains: list[Brain], brief: str, **material) -> dict:
    """改写或写大纲：交给排第一的那家，没写成就换下一家。都没成，抛出的 IntentError 里写着每一家是为什么。

    回的里面 note 是要提醒用户的话：谁没写成、换了谁来写。没换过就是空的。
    """
    problems: list[str] = []
    for number, brain in enumerate(brains, start=1):
        writer = wait_for(brain, WRITE_WAIT_SECONDS, retries=1) if number < len(brains) else brain
        try:
            answer = writer.rewrite(brief, client=writer.client, model=writer.model, **material)
        except IntentError as error:
            problems.append(str(error))
        else:
            return {**answer, "note": f"{reasons_of(problems)}这次改由 {brain.name} 来写。" if problems else ""}
    raise IntentError(reasons_of(problems))


def ask_json(brain: Brain, instructions: str, message: str | list, schema: dict) -> dict:
    """问一句，要一个固定格式的回话。哪一家都行。没成抛 IntentError。"""
    return ask_json_usage(brain, instructions, message, schema)[0]


def ask_json_usage(brain: Brain, instructions: str, message: str | list, schema: dict) -> tuple[dict, dict]:
    """和 ask_json 一样，另外带回这一次用了多少 token，要记账的地方用它。"""
    if brain.id == "claude":
        response, _ = ask(brain.client, brain.model, {
            "model": brain.model, "max_tokens": 2048, "system": instructions, "messages": [{"role": "user", "content": message}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        })
        answer, usage = next((block.text for block in response.content if block.type == "text"), ""), claude_usage(response.usage)
    elif brain.id in ("gpt", "deepseek"):  # 两家的接口一个样子
        payload, _ = ask_gpt(brain.client, brain.model, instructions, message, "answer", schema)
        answer, usage = answer_of(payload, "回答", brain.name)[0], gpt_usage(payload.get("usage"))
    else:
        answer, extra = brain.client.generate(brain.model, instructions, message, schema)
        usage = extra.get("usage", {})
    try:
        return json.loads(answer or ""), usage
    except json.JSONDecodeError as error:
        raise IntentError(f"{brain.name} 回的不是约定的格式。") from error
