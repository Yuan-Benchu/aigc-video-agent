"""对话框的接口。

  GET  /api/intent/meta   平台能办哪些事、识别做法、七个画风和可选的识别服务
  POST /api/intent/rewrite  单独做第 4 步。页面用它：先把方案摆出来，提示词随后补上，不让人干等
  POST /api/intent        一句话（加上之前的对话、传了几张图）进来，分四步回一个方案：
                          1 判断是哪件事、贴分类标签（画风、用途、需求）
                          2 按标签选型号、定参数，附上市面上几个型号的对比
                          3 按这件事、画风、需求、型号挑出 skill 卡片
                          4 照着卡片把原话改写成提示词

这几个接口都不生成任何东西。第 1、4 步可以交给 Claude、GPT 或 Gemini（brains.py），各调一次接口，
会花一点 token 钱（每句几分人民币）；用规则和例句时完全在本机算，也不改写提示词。
谁来判断和用哪家的型号生成是两回事：型号是第 2 步按标签选的。
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Form, HTTPException, Request

from app.evaluation.records import collect
from app.evaluation.summary import summarize
from app.intent.catalog import BY_ID, CAPABILITY_NAMES, INTENTS, REFERENCE_IDS, route_for
from app.intent.choose import choose_model, fit_params, parameter_adjustments
from app.intent.brains import Brain, all_brains, auto_brains, brain_for, usable_brains
from app.intent.claude import MAX_HISTORY_TURNS, IntentError, classify_with_claude
from app.intent.gpt import classify_with_gpt
from app.intent.gemini import classify_with_gemini
from app.intent.market import model_preferences
from app.intent.offline import (
    SUBMITTED_NOTE, clarification, classify_by_nearest, classify_by_rules, hold_request, join_turns,
)
from app.intent.skills import BY_ID as SKILL_BY_ID
from app.intent.skills import select_skills, to_json
from app.intent.tags import STYLE_BY_ID, STYLES, labels_of
from app.tasks.routes import model_to_json

MAX_TEXT_LENGTH = 500
MAX_BRIEF_LENGTH = 2000  # 连着聊几轮以后，合起来的内容会比一句话长
MAX_MEMO_LENGTH = 700  # 平台自己回的那句记录：走哪条流程、画风、合起来的内容。比用户的一句话长一点
MAX_ATTACHMENTS = 1  # 图生图、图生视频现在都只收一张图
METHOD_LABELS = {
    "claude": "Claude（清单加例句）",
    "claude-zero": "Claude（只给清单）",
    "gpt": "GPT（清单加例句）",
    "gpt-zero": "GPT（只给清单）",
    "gemini": "Gemini（清单加例句）",
    "gemini-zero": "Gemini（只给清单）",
    "nearest": "和例句比字面",
    "rules": "关键词规则",
}
# 广告视频走分镜工作流，型号在那一页里选。这里只按「拿分镜图当首帧出视频」给一个建议
ADVICE_CAPABILITY = {"ad_video": "i2v"}

router = APIRouter(prefix="/api/intent")


def recognize(
    text: str, method: str, client, model: str, history: list[dict] | None = None, attachments: int = 0
) -> dict:
    """第 1 步：按指定的做法识别。history 是这句话之前的对话，attachments 是传了几张图。

    client 和 model 属于所选的识别服务，接口失败时抛出 IntentError。
    """
    history = history or []
    joined = join_turns(history, text)
    named, excluded, _ = model_preferences(joined)
    # 只有「先别生成」这种明确喊停的话在本机先拦下，不花接口的钱。别的都交给选中的那种做法去判：
    # 本机规则比大模型粗，不能抢在它前面替它回答。
    if hold := hold_request(text):
        return {**hold, "method": "rules", "named_models": named, "excluded_models": excluded}
    if method == "rules":
        result = classify_by_rules(joined)  # 里面自己会查「并列要了图和视频」
    elif method == "nearest":
        result = classify_by_nearest(joined)
    else:
        classify = {"claude": classify_with_claude, "gpt": classify_with_gpt, "gemini": classify_with_gemini}[method.split("-")[0]]
        result = classify(
            text, client=client, model=model, few_shot="zero" not in method, history=history, attachments=attachments
        )
        if result["intent"] == "clarify" and not result.get("choices"):
            # 模型自己决定要反问时，本机也看出是「图和视频二选一」，就把两个选项按钮补上，省得用户打字
            local = clarification(text)
            if local and local.get("choices"):
                result = {**result, "choices": local["choices"]}
    if attachments > 0 and result["intent"] in REFERENCE_IDS:
        result["uses_reference_image"] = True  # 图已经传上来了，这是事实，不用猜
        if "identity" not in result["needs"]:
            result["needs"] = [*result["needs"], "identity"]
    return {**result, "method": method, "named_models": named, "excluded_models": excluded}


def _scoreboard(state) -> list[dict]:
    labels = {listing.provider.name: listing.provider.label for listing in state.model_listings}
    entries, _ = collect(state.evaluations_dir, state.verdicts_dir, state.task_store.get, labels)
    return summarize(entries)


def memo_of(result: dict, route: dict) -> str:
    """记进对话里的那一句。下一句话来的时候，做判断的那一家靠它想起上一个方案定了什么。

    内容用的是 brief（用户前后说过的话合起来），不是润色后的提示词：润色稿是平台写的，不能当成用户的要求往后带。
    """
    parts = [route["say"]]
    if result.get("style"):
        stated = "用户指定" if result.get("style_stated") else "平台推荐"
        parts.append(f"画风：{STYLE_BY_ID[result['style']].label}（{stated}）。")
    if result.get("brief"):
        parts.append(f"内容：{result['brief']}")
    return "".join(parts)[:MAX_MEMO_LENGTH]


def plan(
    state, result: dict, attachments: int, note: str = "", brain: Brain | None = None, rewrite_now: bool = True
) -> dict:
    """第 2、3、4 步：选型号、挑 skill、改写提示词，拼成给页面的方案。

    brain 是这次做判断的那一家，改写也交给它。是 None（没填密钥，或者这次是按规则判的）就不改写，提示词用原话。
    rewrite_now 是 False 时也不在这里改写：把改写要用的东西放进 rewrite_request，由页面接着调 /api/intent/rewrite。
    """
    intent = BY_ID[result["intent"]]
    route = route_for(
        result["intent"], result["brief"], result["uses_reference_image"], result["question"], attachments
    )
    capability = route.get("capability", "")
    style, needs, named = result["style"], result["needs"], result.get("named_models", [])
    excluded = result.get("excluded_models", [])
    models = [model_to_json(listing) for listing in state.model_listings]

    chosen = None
    if capability:
        # 认出了要办哪件事，接着把型号和参数定下来，用户不用自己挑
        chosen = choose_model(result["intent"], capability, models, _scoreboard(state), style, needs, named, excluded)
        if chosen:
            listing = next(item for item in models if item["id"] == chosen["id"])
            route["model"] = chosen
            route["params"] = fit_params(listing, capability, result["duration_seconds"], result["aspect_ratio"])
            if warnings := parameter_adjustments(route["params"], result["duration_seconds"], result["aspect_ratio"]):
                route["adjustments"] = warnings
                result = {**result, "needs_confirmation": True}
    elif result["intent"] in ADVICE_CAPABILITY:
        advice = choose_model("video_clip", ADVICE_CAPABILITY[result["intent"]], models, _scoreboard(state), style, needs, named, excluded)
        if advice:
            route["model_advice"] = advice

    if excluded and (capability or intent.id in ADVICE_CAPABILITY) and not (chosen or route.get("model_advice")):
        question = "排除你不想用的型号后，没有可用的型号了。想改用哪个型号？"
        result = {**result, "intent": "clarify", "question": question, "reason": question, "brief": "", "prompt": ""}
        intent = BY_ID["clarify"]
        route = route_for("clarify", question=question)
        capability = ""

    skills = select_skills(result["intent"], capability, style, needs, chosen["market_id"] if chosen else "")
    rewritten, steps = False, [{"step": "判断", "seconds": result.get("seconds"), "usage": result.get("usage")}]
    rewrite_request = None
    task = intent.label + (f"（{CAPABILITY_NAMES[capability]}）" if capability else "")
    if result["brief"] and skills and brain is not None and not rewrite_now:
        rewrite_request = {
            "brief": result["brief"], "task": task, "style": style, "style_stated": result["style_stated"],
            "model_label": chosen["label"] if chosen else "", "skills": [skill.id for skill in skills],
            "by": brain.id,  # 谁判断的，就让谁改写
        }
    elif result["brief"] and skills and brain is not None:
        try:
            answer = brain.rewrite(
                result["brief"], task=task,
                style_label=STYLE_BY_ID[style].label if style else "", style_stated=result["style_stated"],
                model_label=chosen["label"] if chosen else "", skills=skills, client=brain.client, model=brain.model,
            )
            rewritten = True
            steps.append({"step": "改写", "seconds": answer["seconds"], "usage": answer["usage"]})
            if route.get("tab") == "tasks":
                route["prompt"] = answer["prompt"]
            else:
                route["brief"] = answer["prompt"]
            result = {**result, "prompt": answer["prompt"]}
        except IntentError as error:
            note = f"{note}{error}提示词没有润色，用的是你的原话。"

    return {
        **result,
        "label": intent.label,
        "method_label": METHOD_LABELS[result["method"]],
        "tag_labels": labels_of(result),
        "skills": [to_json(skill) for skill in skills],
        "rewritten": rewritten,
        "rewrite_request": rewrite_request,
        "steps": steps,
        "note": note,
        "memo": memo_of(result, route),
        "route": route,
    }


def _read_history(raw: str) -> list[dict]:
    try:
        turns = json.loads(raw or "[]")
        cleaned = [
            {
                "role": turn["role"],
                "text": str(turn["text"])[: MAX_MEMO_LENGTH if turn["role"] == "assistant" else MAX_TEXT_LENGTH],
            }
            for turn in turns
            if turn["role"] in ("user", "assistant") and str(turn["text"]).strip()
        ]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise HTTPException(status_code=400, detail="之前的对话格式不对") from error
    return cleaned[-MAX_HISTORY_TURNS:]


@router.get("/meta")
def read_intent_meta(request: Request) -> dict:
    state = request.app.state
    return {
        "intents": [{"id": intent.id, "label": intent.label, "meaning": intent.meaning} for intent in INTENTS],
        "methods": [{"id": method, "label": label} for method, label in METHOD_LABELS.items()
                    if not method.startswith("gemini") or state.gemini_client is not None],
        "styles": [{"id": style.id, "label": style.label, "meaning": style.meaning} for style in STYLES],
        "claude_available": state.intent_client is not None,
        "model": state.intent_model,
        # 现在能做判断和改写的几家，排在前面的先用
        "brains": [{"id": brain.id, "name": brain.name, "model": brain.model} for brain in usable_brains(state)],
        "auto_brains": [brain.id for brain in auto_brains(state)],
        "max_attachments": MAX_ATTACHMENTS,
        # 用户点了「生成」以后，页面往对话记录里补的那一句（对话不清空，下一句还能接着上一个方案改）
        "submitted_note": SUBMITTED_NOTE,
    }


def _answer(state, text: str, method: str, turns: list[dict], attachments: int, rewrite_now: bool = True) -> dict:
    """四步连着做完。这里面要等接口、要读成绩表，所以整个放在线程里跑，不堵住别的请求。"""
    if method != "auto":
        brain = brain_for(state, method)
        if brain is None:  # 规则、比字面：本机算
            return plan(state, recognize(text, method, None, "", turns, attachments), attachments)
        if brain.client is None:
            raise HTTPException(status_code=400, detail=f"要用 {brain.name} 识别，得先在 .env 里填 {brain.key_setting}")
        try:
            result = recognize(text, method, brain.client, brain.model, turns, attachments)
        except IntentError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return plan(state, result, attachments, brain=brain, rewrite_now=rewrite_now)

    # 自动：能用的几家挨个试，都没成才退回规则。每一次没成的原因都写进 note，不装作没事
    brains, problems = auto_brains(state), []
    for brain in brains:
        try:
            result = recognize(text, brain.id, brain.client, brain.model, turns, attachments)
        except IntentError as error:
            problems.append(str(error))
            continue
        note = "".join(problems) + (f"这次改由 {brain.name} 来判。" if problems else "")
        return plan(state, result, attachments, note=note, brain=brain, rewrite_now=rewrite_now)
    by_rules = recognize(text, "rules", None, "", turns, attachments)
    if not brains:
        return plan(state, by_rules, attachments, note="还没填 Claude 或 GPT 的密钥，这次是按关键词规则判的，提示词没有润色。")
    return plan(state, by_rules, attachments, note=f"{''.join(problems)}这次改按关键词规则判的，提示词没有润色。")


@router.post("")
async def read_intent(
    request: Request,
    text: str = Form(...),
    method: str = Form("auto"),
    history: str = Form("[]"),
    attachments: int = Form(0),
    rewrite: str = Form("now"),
) -> dict:
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="先写一句想做什么")
    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(status_code=400, detail=f"这句话太长了，请控制在 {MAX_TEXT_LENGTH} 个字以内")
    if method != "auto" and method not in METHOD_LABELS:
        raise HTTPException(status_code=400, detail=f"没有「{method}」这种识别做法")
    turns = _read_history(history)
    attachments = max(0, min(attachments, MAX_ATTACHMENTS))
    return await asyncio.to_thread(_answer, request.app.state, text, method, turns, attachments, rewrite != "later")


@router.post("/rewrite")
async def rewrite_prompt(
    request: Request,
    brief: str = Form(...),
    task: str = Form(""),
    style: str = Form(""),
    style_stated: bool = Form(False),
    model_label: str = Form(""),
    skills: str = Form("[]"),
    by: str = Form(""),
) -> dict:
    """第 4 步单独做：照着选中的 skill 卡片改写。传进来的就是 POST /api/intent 回的 rewrite_request。

    by 指定做判断的服务，没写时按自动模式选择。
    """
    state = request.app.state
    brains = auto_brains(state)
    if by == "gemini":
        if state.gemini_client is None:
            raise HTTPException(status_code=400, detail="要用 Gemini 改写，得先在 .env 里填 GEMINI_API_KEY")
        brains = usable_brains(state)
    if not brains:
        if state.gemini_client is not None:
            raise HTTPException(status_code=400, detail="当前只有 Gemini 能用，改写时请明确选择 Gemini。")
        names = " 或 ".join(brain.key_setting for brain in all_brains(state))
        raise HTTPException(status_code=400, detail=f"要改写提示词，得先在 .env 里填 {names}")
    brain = next((item for item in brains if item.id == by), brains[0])
    brief = brief.strip()
    if not brief or len(brief) > MAX_BRIEF_LENGTH:
        raise HTTPException(status_code=400, detail=f"要改写的内容不能是空的，也不能超过 {MAX_BRIEF_LENGTH} 个字")
    try:
        cards = [SKILL_BY_ID[skill_id] for skill_id in json.loads(skills)]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise HTTPException(status_code=400, detail="skill 的名单不对") from error
    if not cards or (style and style not in STYLE_BY_ID):
        raise HTTPException(status_code=400, detail="没有可用的 skill，或者画风不在表里")
    try:
        return await asyncio.to_thread(
            brain.rewrite, brief, task=task[:60],
            style_label=STYLE_BY_ID[style].label if style else "", style_stated=style_stated,
            model_label=model_label[:80], skills=cards, client=brain.client, model=brain.model,
        )
    except IntentError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
