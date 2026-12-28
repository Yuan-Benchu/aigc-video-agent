"""对话框的四步，和一问一答的接口。

页面不直接调这里的 POST：它把话交给 conversations.py，那边存好、放到后台，一步步来调这里的 plan_for、write_for、corrected_plan。
下面这几个接口是不留对话的单问，命令行和测试用。

  GET  /api/intent/meta   平台能办哪些事、识别做法、七个画风和可选的识别服务
  POST /api/intent/rewrite  单独做第 4 步：先把方案摆出来，提示词随后补上，不让人干等
  POST /api/intent/correct  用户说「判得不对，应该是这一类」：记下来，让大模型按这一类把各格重想一遍，重出方案
  POST /api/intent        一句话（加上之前的对话、传了几张图）进来，分四步回一个方案：
                          1 大模型揣摩用户要什么：哪件事、画风用途需求、要不要先停下、点名哪个型号，定出业务场景
                          2 按场景评测和标签选型号、定参数，附上市面上几个型号的对比
                          3 按这件事、画风、需求、型号挑出 skill 卡片
                          4 照着卡片把原话改写成提示词；要的是一条成片时，写成大纲

每个方案都留底（feedback/store.py），用户最后用的和当初给的一比，就知道每一步有没有被采纳。
这几个接口都不生成任何东西。第 1、4 步要调大模型，会花一点 token 钱。第 1 步默认走两级接力（relay.py）：
两家便宜的先判，说法不一样再问贵的；也可以点名交给 Claude、GPT 或 Gemini（brains.py）。
第 4 步用贵的那家写，它没写成就换另一家；点名选了哪一家的，就只用那一家。
听懂用户只归大模型。本机的关键词规则是大模型都没回来时的兜底，写明不是大模型判的，也不改写提示词。
谁来判断和用哪家的型号生成是两回事：型号是第 2 步按标签选的。
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid

from fastapi import APIRouter, Form, HTTPException, Request

from app.benchmark.store import page_scoreboard, scene_scores
from app.evaluation.records import collect
from app.evaluation.summary import summarize
from app.intent.catalog import BY_ID, CAPABILITY_NAMES, FILM_IDS, GENERATING_IDS, INTENTS, film_say, route_for
from app.intent.choose import choose_model, fit_params, parameter_adjustments
from app.intent.brains import RELAY, Brain, all_brains, auto_brains, brain_for, reasons_of, usable_brains, wait_for, write_draft
from app.intent.claude import MAX_HISTORY_TURNS, IntentError, classify_with_claude
from app.intent.gpt import classify_with_gpt
from app.intent.gemini import classify_with_gemini
from app.intent.market import name_of
from app.intent.offline import SUBMITTED_NOTE, corrected_locally, judge_locally
from app.intent.relay import LABEL as RELAY_LABEL, SENIOR_WAIT_SECONDS, agreed, ask_together, quick_brains
from app.intent.skills import BY_ID as SKILL_BY_ID
from app.intent.outline import DEFAULT_SHOTS, MAX_FILM_SHOTS, MIN_FILM_SHOTS, has_outline
from app.intent.scenes import label_of, scene_of
from app.intent.skills import select_skills, to_json
from app.intent.tags import STYLE_BY_ID, STYLES, labels_of
from app.tasks.routes import model_to_json

MAX_TEXT_LENGTH = 500
MAX_BRIEF_LENGTH = 2000  # 连着聊几轮以后，合起来的内容会比一句话长
MAX_MEMO_LENGTH = 700  # 平台自己回的那句记录：走哪条流程、画风、合起来的内容。比用户的一句话长一点
MAX_ATTACHMENTS = 1  # 图生图、图生视频现在都只收一张图
METHOD_LABELS = {
    "deepseek": "DeepSeek（清单加例句）",
    "deepseek-zero": "DeepSeek（只给清单）",
    "claude": "Claude（清单加例句）",
    "claude-zero": "Claude（只给清单）",
    "gpt": "GPT（清单加例句）",
    "gpt-zero": "GPT（只给清单）",
    "gemini": "Gemini（清单加例句）",
    "gemini-zero": "Gemini（只给清单）",
    "nearest": "和例句比字面",
    "rules": "没用大模型，按关键词猜的",
}
LOCAL_METHODS = ("rules", "nearest")
GUESSED = "大模型都没回来，这次是按关键词猜的"

router = APIRouter(prefix="/api/intent")


def recognize(
    text: str, method: str, client, model: str, history: list[dict] | None = None, attachments: int = 0, corrected: str = ""
) -> dict:
    """第 1 步：按指定的做法识别。history 是这句话之前的对话，attachments 是传了几张图，corrected 是用户改正成的类别。

    交给大模型的，它回什么就是什么：本机不抢在前面拦，也不拿关键词改它的答案。
    client 和 model 属于所选的识别服务，接口失败时抛出 IntentError。
    """
    history = history or []
    if method in LOCAL_METHODS:
        return {**judge_locally(text, method, history, attachments), "method": method}
    classify = {"claude": classify_with_claude, "gpt": classify_with_gpt, "deepseek": classify_with_gpt, "gemini": classify_with_gemini}[method.split("-")[0]]
    result = classify(
        text, client=client, model=model, few_shot="zero" not in method, history=history, attachments=attachments, corrected=corrected
    )
    return {**result, "method": method}


def judge_automatically(
    state, text: str, turns: list[dict], attachments: int, ask=recognize, corrected: str = ""
) -> tuple[dict, Brain | None, str]:
    """自动模式的第 1 步。回（判断，改写归哪一家，要提醒用户的话）。

    先接力：两家便宜的同时判，说法一样就用。说法不一样、有一家没回来、或者凑不齐两家，就挨个问贵的。
    贵的也都没成，才由本机按关键词顶一下，写明不是大模型判的，要用户看过才能开始。
    每一次没成的原因都写进提醒，不装作没事。ask 平时就是 recognize，考试脚本会换成一个顺手把每家的答案记下来的。
    """
    started = time.perf_counter()

    def ask_one(brain: Brain) -> dict:
        return as_corrected(ask(text, brain.id, brain.client, brain.model, turns, attachments, corrected), corrected)

    brains, quick = auto_brains(state), quick_brains(state)
    answers, problems = ask_together(ask_one, quick)
    calls = [_call(answer) for answer in answers.values()]
    both = " 和 ".join(brain.model for brain in quick)
    result = agreed(answers)
    if not result and corrected and answers:  # 类别是人定的，不用两家对一对：有一家照着填好了就用它的
        result = next(iter(answers.values()))
    if result:
        waited = round(time.perf_counter() - started, 2)
        who = f"{both} 说法一样" if len(answers) == len(quick) else f"{result['model']} 填的"
        return {**result, "method": RELAY, "judged_by": who, "calls": calls, "seconds": waited}, brains[0], ""
    nobody_back = bool(quick) and not answers
    for brain in brains:
        try:
            result = ask_one(wait_for(brain, SENIOR_WAIT_SECONDS) if nobody_back else brain)
        except IntentError as error:
            problems.append(str(error))
            continue
        result = {**result, "calls": [*calls, _call(result)], "seconds": round(time.perf_counter() - started, 2)}
        if quick and len(answers) == len(quick):  # 两家都答了、说法不一样：这是接力正常的一步，不是谁没成
            result.update(method=RELAY, judged_by=f"{both} 说法不一样，{brain.model} 定的")
        return result, brain, reasons_of(problems) + (f"这次改由 {brain.name} 来判。" if problems else "")
    by_words = {**recognize(text, "rules", None, "", turns, attachments), "needs_confirmation": True}
    why = f"{reasons_of(problems)}{GUESSED}，先看看类别对不对。" if brains else "还没填 DeepSeek、Claude 或 GPT 的密钥，这次是按关键词猜的，先看看类别对不对。"
    return by_words, None, why + _not_written(by_words["intent"])


def as_corrected(answer: dict, corrected: str) -> dict:
    """人改正了类别，它却没照这一类填：画风、用途这些格子都是空的，不能拿来用，当它没答成。"""
    if corrected and answer["intent"] != corrected:
        raise IntentError(f"{answer['model']} 没照改正后的类别来填")
    return answer


def _call(answer: dict) -> dict:
    """问了哪一家、它说是哪一类、等了几秒、用了多少 token。跟着方案一起存下来，以后能数出两家说法不一样的有几成。"""
    return {key: answer[key] for key in ("model", "intent", "seconds", "usage")}


def judging_steps(result: dict) -> list[dict]:
    """页面上「判断 1.6 秒、…token」那几项。问了不止一家，就一家一项，写明是谁。"""
    calls = result.get("calls") or [result]
    return [
        {"step": f"判断（{call['model']}）" if len(calls) > 1 else "判断", "seconds": call.get("seconds"), "usage": call.get("usage")}
        for call in calls
    ]


def _scoreboard(state) -> list[dict]:
    labels = {listing.provider.name: listing.provider.label for listing in state.model_listings}
    entries, _ = collect(state.evaluations_dir, state.verdicts_dir, state.task_store.get, labels)
    return summarize(entries)


def memo_of(result: dict, route: dict) -> str:
    """记进对话里的那一句。下一句话来的时候，做判断的那一家靠它想起上一个方案定了什么。
    对话只带最近几轮，所以时长、比例、点名的型号这些不写在内容里的，也要跟着记，不然多聊几句就忘了。

    内容用的是 brief（用户前后说过的话合起来），不是润色后的提示词：润色稿是平台写的，不能当成用户的要求往后带。
    """
    parts = [route["say"]]
    if result.get("style"):
        stated = "用户指定" if result.get("style_stated") else "平台推荐"
        parts.append(f"画风：{STYLE_BY_ID[result['style']].label}（{stated}）。")
    asked = [
        f"{result['duration_seconds']} 秒" if result.get("duration_seconds") else "", result.get("aspect_ratio", ""),
        f"{result['shot_count']} 个镜头" if result.get("shots_said") and result.get("shot_count") else "",
        f"点名用 {name_of(result['named_models'])}" if result.get("named_models") else "",
        f"不要用 {name_of(result['excluded_models'])}" if result.get("excluded_models") else "",
    ]
    if any(asked):
        parts.append(f"用户说过：{'，'.join(filter(None, asked))}。")
    if result.get("brief"):
        parts.append(f"内容：{result['brief']}")
    return "".join(parts)[:MAX_MEMO_LENGTH]


def fit_film(result: dict, image: dict | None, image_ability: str, video: dict | None) -> tuple[dict, list[str]]:
    """成片一镜一镜出：镜头数照用户说的，总时长平摊到每一镜，比例落在分镜图上（出视频时跟着图走）。
    分镜页拿 film_params 去填每一镜的参数，这里先算一遍，凑不上的提前告诉用户。

    image、video 是推荐的两个型号在清单里的那一项。回（放进 route 的几样，要提醒用户的话）。
    """
    asked, seconds, aspect = result.get("shot_count", 0), result["duration_seconds"], result["aspect_ratio"]
    shots = min(max(asked or DEFAULT_SHOTS[result["intent"]], MIN_FILM_SHOTS), MAX_FILM_SHOTS)
    warnings = []
    if asked and asked != shots and result.get("shots_said", True):  # 照他点名的样数数出来的，不是他要求的，不用提醒
        warnings.append(f"要求 {asked} 个镜头，一条片子能拆 {MIN_FILM_SHOTS} 到 {MAX_FILM_SHOTS} 个，先按 {shots} 个来。")
    if image and video:
        each = fit_params(video, "i2v", math.ceil(seconds / shots) if seconds else 0).get("duration", 0)
        total = each * shots
        if seconds and not each:
            warnings.append(f"要求 {seconds} 秒，推荐的出视频型号不能指定时长。")
        elif total < seconds:
            more = "要更长就加镜头。" if shots < MAX_FILM_SHOTS else "再长就要分成几条来做。"
            warnings.append(f"要求 {seconds} 秒，按 {shots} 个镜头、每镜最长 {each} 秒，大约 {total} 秒，{more}")
        elif total - seconds >= shots:  # 差不到一镜一秒的是取整带来的，不用提醒
            warnings.append(f"要求 {seconds} 秒，按 {shots} 个镜头、每镜 {each} 秒，大约 {total} 秒，要更短就减镜头或缩短每一镜。")
        warnings += [f"分镜图：{warning}" for warning in parameter_adjustments(fit_params(image, image_ability, 0, aspect), 0, aspect)]
    return {"shot_count": shots, "film_params": {"aspect_ratio": aspect, "duration_seconds": seconds}}, warnings


def _not_written(intent_id: str) -> str:
    """没让大模型写第 4 步时，提醒里的那半句。"""
    return "大纲没写成，用的是你的原话。" if intent_id in FILM_IDS else "提示词没有润色，用的是你的原话。"


def writers(state, first: Brain, backup: bool) -> list[Brain]:
    """第 4 步交给谁写，按顺序。backup 是它没写成时能不能换别家：自动模式能，用户点名选了哪一家的不能。"""
    return [first, *(brain for brain in auto_brains(state) if backup and brain.id != first.id)]


def plan(
    state, text: str, result: dict, attachments: int, note: str = "", brain: Brain | None = None, rewrite_now: bool = True
) -> dict:
    """第 2、3、4 步：选型号、挑 skill、改写提示词，拼成给页面的方案，并留底。

    text 是用户的原话。brain 是先交给哪一家改写。是 None（没填密钥，或者这次是按规则判的）就不改写，提示词用原话。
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
    scene = scene_of(result["intent"], result["use"])
    board = page_scoreboard()
    is_film = result["intent"] in FILM_IDS
    if is_film:
        # 分镜图和视频都是一镜一镜单独出的，型号会不会多镜头、能不能出很长，用不上
        needs = [need for need in needs if need not in ("multi_shot", "long")]
    has_image = attachments > 0 or result["uses_reference_image"]

    def pick(as_intent: str, ability: str, seconds: int = 0) -> dict | None:
        return choose_model(
            as_intent, ability, models, _scoreboard(state), style, needs, named, excluded,
            scene_scores=scene_scores(board, scene, ability), scene_label=label_of(scene),
            duration_seconds=seconds,
        )

    chosen = None
    if capability:
        # 认出了要办哪件事，接着把型号和参数定下来，用户不用自己挑
        chosen = pick(result["intent"], capability, result["duration_seconds"] if result["intent"] == "video_clip" else 0)
        if chosen:
            listing = next(item for item in models if item["id"] == chosen["id"])
            route["model"] = chosen
            route["params"] = fit_params(listing, capability, result["duration_seconds"], result["aspect_ratio"])
            if warnings := parameter_adjustments(route["params"], result["duration_seconds"], result["aspect_ratio"]):
                route["adjustments"] = warnings
                result = {**result, "needs_confirmation": True}
    elif is_film:
        # 成片要两个型号：先出分镜图，再拿图当首帧出视频。推荐的两个会带进分镜工坊，不用再选一遍
        image_ability = "i2i" if attachments else "t2i"
        advice = {"image": pick("image", image_ability), "video": pick("video_clip", "i2v")}
        listed = {"image": None, "video": None}
        if all(advice.values()):
            route["model_advice"] = advice
            listed = {step: next(item for item in models if item["id"] == model["id"]) for step, model in advice.items()}
        settings, warnings = fit_film(result, listed["image"], image_ability, listed["video"])
        route.update(settings)
        if warnings:
            route["adjustments"] = warnings

    if excluded and (capability or is_film) and not (chosen or route.get("model_advice")):
        question = "排除你不想用的型号后，没有可用的型号了。想改用哪个型号？"
        result = {**result, "intent": "clarify", "question": question, "reason": question, "brief": "", "prompt": ""}
        intent = BY_ID["clarify"]
        route = route_for("clarify", question=question)
        capability, scene, is_film = "", "", False

    skills = select_skills(result["intent"], capability, style, needs, chosen["market_id"] if chosen else "")
    rewritten, steps = False, judging_steps(result)
    rewrite_request = None
    kind = result["intent"] if is_film else ""  # 成片写大纲，别的改写提示词
    backup = not result.get("picked", False)
    plan_id = uuid.uuid4().hex
    task = intent.label + (f"（{CAPABILITY_NAMES[capability]}）" if capability else "")
    if result["brief"] and skills and brain is not None and not rewrite_now:
        rewrite_request = {
            "brief": result["brief"], "task": task, "style": style, "style_stated": result["style_stated"],
            "model_label": chosen["label"] if chosen else "", "skills": [skill.id for skill in skills],
            "by": brain.id, "backup": backup,  # 先交给哪一家写，它没写成换不换别家
            "kind": kind, "plan_id": plan_id,
            "shots": route.get("shot_count", 0), "has_image": bool(kind) and has_image,
        }
    elif result["brief"] and skills and brain is not None:
        try:
            answer = write_draft(
                writers(state, brain, backup), result["brief"], task=task,
                style_label=STYLE_BY_ID[style].label if style else "", style_stated=result["style_stated"],
                model_label=chosen["label"] if chosen else "", skills=skills, kind=kind,
                shots=route.get("shot_count", 0), has_image=bool(kind) and has_image,
            )
            rewritten, note = True, note + answer["note"]
            steps.append({"step": "改写", "seconds": answer["seconds"], "usage": answer["usage"]})
            if route.get("tab") == "tasks":
                route["prompt"] = answer["prompt"]
            else:
                route["brief"] = answer["prompt"]
                route["ask"] = answer.get("ask", "")  # 缺了要紧的信息，要问用户的一句话。不进大纲正文
                route["named"] = answer["named"]  # 用户点名的，拆镜头时一样样对
                if not result.get("shot_count"):
                    settings, warnings = fit_film({**result, "shot_count": answer["shot_count"]}, listed["image"], image_ability, listed["video"])
                    route.update(settings, adjustments=warnings)
            result = {**result, "prompt": answer["prompt"]}
        except IntentError as error:
            note = f"{note}{error}{_not_written(result['intent'])}"

    if is_film:
        route.setdefault("ask", "")
        route["outline_ready"] = has_outline(kind, route["brief"])
        # 大纲留给页面接着写时，也按「有大纲」说：等人看到，它已经写好了
        route["say"] = film_say(route["outline_ready"] or rewrite_request is not None, has_image)

    if chosen:
        recommended = {"video" if capability in ("t2v", "i2v") else "image": chosen["id"]}
    else:
        recommended = {step: model["id"] for step, model in (route.get("model_advice") or {}).items()}
    state.feedback_store.add_plan(
        plan_id, at=time.time(), text=text, intent=result["intent"], scene=scene, recommended=recommended,
        draft_kind="outline" if is_film else "prompt" if capability else "",
        # 只记平台自己写的那一版。没改写时给用户看的就是他的原话，他用不用原话说明不了平台写得好不好
        draft=result["prompt"] if rewritten else "", result=result,
    )
    return {
        **result,
        "plan_id": plan_id,
        "scene": scene,
        "scene_label": label_of(scene),
        "label": intent.label,
        "method_label": result.get("judged_by") or METHOD_LABELS.get(result["method"], RELAY_LABEL),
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
        "generating": list(GENERATING_IDS),  # 判错了可以改成的那几类
        "methods": [{"id": method, "label": label} for method, label in METHOD_LABELS.items()
                    if not (method.startswith("gemini") and state.gemini_client is None)
                    and not (method.startswith("deepseek") and state.deepseek_client is None)],
        "styles": [{"id": style.id, "label": style.label, "meaning": style.meaning} for style in STYLES],
        "claude_available": state.intent_client is not None,
        "model": state.intent_model,
        # 现在能做判断和改写的几家，排在前面的先用
        "brains": [{"id": brain.id, "name": brain.name, "model": brain.model} for brain in usable_brains(state)],
        "auto_brains": [brain.id for brain in auto_brains(state)],
        "relay": [brain.model for brain in quick_brains(state)],  # 自动模式先判的两个便宜型号。凑不齐两家是空的，就由上面排第一的那家判
        "max_attachments": MAX_ATTACHMENTS,
        # 用户点了「生成」以后，之前的对话里补的那一句（对话不清空，下一句还能接着上一个方案改）。
        # 页面的对话由 conversations.py 补；自己带着 history 来问的，照这句补
        "submitted_note": SUBMITTED_NOTE,
    }


def checked_sentence(text: str, method: str) -> str:
    """这句话收不收得下、有没有这种识别做法。收得下就回去掉头尾空白的那一句。"""
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="先写一句想做什么")
    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(status_code=400, detail=f"这句话太长了，请控制在 {MAX_TEXT_LENGTH} 个字以内")
    if method != "auto" and method not in METHOD_LABELS:
        raise HTTPException(status_code=400, detail=f"没有「{method}」这种识别做法")
    return text


def plan_for(
    state, text: str, method: str, turns: list[dict], attachments: int, rewrite_now: bool = True, follows: str = ""
) -> dict:
    """四步连着做完。这里面要等接口、要读成绩表，所以整个放在线程里跑，不堵住别的请求。

    follows 是上一份方案的编号，跟着方案一起存下来：换个画风接着说，算指标时还是同一件事（feedback/metrics.py）。
    picked 是用户有没有点名交给哪一家。
    """
    extra = {"follows": follows, "picked": method != "auto"}
    if method != "auto":
        brain = brain_for(state, method)
        if brain is None:  # 规则、比字面：本机算
            return plan(state, text, {**recognize(text, method, None, "", turns, attachments), **extra}, attachments)
        if brain.client is None:
            raise HTTPException(status_code=400, detail=f"要用 {brain.name} 识别，得先在 .env 里填 {brain.key_setting}")
        try:
            result = recognize(text, method, brain.client, brain.model, turns, attachments)
        except IntentError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return plan(state, text, {**result, **extra}, attachments, brain=brain, rewrite_now=rewrite_now)

    result, brain, note = judge_automatically(state, text, turns, attachments)
    return plan(state, text, {**result, **extra}, attachments, note=note, brain=brain, rewrite_now=rewrite_now)


@router.post("")
async def read_intent(
    request: Request,
    text: str = Form(...),
    method: str = Form("auto"),
    history: str = Form("[]"),
    attachments: int = Form(0),
    rewrite: str = Form("now"),
    follows: str = Form(""),
) -> dict:
    text = checked_sentence(text, method)
    turns = _read_history(history)
    attachments = max(0, min(attachments, MAX_ATTACHMENTS))
    return await asyncio.to_thread(plan_for, request.app.state, text, method, turns, attachments, rewrite != "later", follows)


def write_for(
    state, *, brief: str, skills: list[str], task: str = "", style: str = "", style_stated: bool = False, model_label: str = "",
    by: str = "", backup: bool = False, kind: str = "", plan_id: str = "", shots: int = 0, has_image: bool = False,
) -> dict:
    """第 4 步：照着选中的 skill 卡片写提示词或大纲。要的几样就是方案里的 rewrite_request。没写成抛 HTTPException，原因在 detail 里。

    by 是先交给哪一家写，没写时用自动模式里排第一的那家；backup 是它没写成时换不换别家，换了谁来写在 note 里。
    kind 是三类成片之一时写大纲：shots 是要拆几镜，has_image 是用户有没有附参考图。
    """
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
        cards = [SKILL_BY_ID[skill_id] for skill_id in skills]
    except (KeyError, TypeError) as error:
        raise HTTPException(status_code=400, detail="skill 的名单不对") from error
    if not cards or (style and style not in STYLE_BY_ID) or (kind and kind not in FILM_IDS):
        raise HTTPException(status_code=400, detail="没有可用的 skill，或者画风不在表里")
    try:
        answer = write_draft(
            writers(state, brain, backup), brief, task=task[:60],
            style_label=STYLE_BY_ID[style].label if style else "", style_stated=style_stated,
            model_label=model_label[:80], skills=cards, kind=kind,
            shots=max(0, min(shots, MAX_FILM_SHOTS)), has_image=has_image,
        )
    except IntentError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    saved = state.feedback_store.get_plan(plan_id) if kind and plan_id else None
    if saved and not saved["result"].get("shot_count"):
        # 点名要拍的多，镜头数会加，总长平摊到每一镜，提醒的话跟着重算
        listed = {listing.provider.name: model_to_json(listing) for listing in state.model_listings}
        image, video = (listed.get(saved["recommended"].get(step)) for step in ("image", "video"))
        answer["adjustments"] = fit_film({**saved["result"], "shot_count": answer["shot_count"]}, image, "i2i" if has_image else "t2i", video)[1]
    return answer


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
    backup: bool = Form(False),
    kind: str = Form(""),
    plan_id: str = Form(""),
    shots: int = Form(0),
    has_image: bool = Form(False),
) -> dict:
    """第 4 步单独做。传进来的就是 POST /api/intent 回的 rewrite_request。"""
    try:
        cards = json.loads(skills)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=400, detail="skill 的名单不对") from error
    state = request.app.state
    answer = await asyncio.to_thread(
        write_for, state, brief=brief, task=task, style=style, style_stated=style_stated, model_label=model_label, skills=cards,
        by=by, backup=backup, kind=kind, plan_id=plan_id, shots=shots, has_image=has_image,
    )
    if plan_id and not await request.is_disconnected():  # 人已经自己动手改、不等了：这份没给他看过，不能算他改了草稿
        state.feedback_store.set_draft(plan_id, answer["prompt"])
    return answer


@router.post("/correct")
async def correct_intent(
    request: Request, plan_id: str = Form(...), intent: str = Form(...), attachments: int = Form(0), history: str = Form("[]")
) -> dict:
    return await asyncio.to_thread(corrected_plan, request.app.state, plan_id, intent, attachments, _read_history(history))


def corrected_plan(state, plan_id: str, intent: str, attachments: int, turns: list[dict] = ()) -> dict:
    """用户改正类别：把他说的这一类告诉大模型，画风、用途、镜头数这些由它按这一类重想，后面几步重走。

    turns 是判错的那句话之前的对话。大模型没回来时，才在本机沿用上一次的标签和内容。
    """
    wrong = state.feedback_store.get_plan(plan_id)
    if wrong is None:
        raise HTTPException(status_code=404, detail="没有这个方案")
    if intent not in GENERATING_IDS or intent == wrong["intent"]:
        raise HTTPException(status_code=400, detail="选一个和现在不一样的类别")
    state.feedback_store.add_correction(
        at=time.time(), plan_id=plan_id, text=wrong["text"], was=wrong["intent"], should_be=intent
    )
    before, attachments = wrong["result"], max(0, min(attachments, MAX_ATTACHMENTS))
    try:
        result, brain, note = _judge_again(state, wrong["text"], before, list(turns), attachments, intent)
    except IntentError as error:
        result, brain, note = None, None, reasons_of([str(error)])
    if result is None:
        note = f"{note}画风、用途这些沿用上一次的。" if note else ""
        result = corrected_locally(before, wrong["text"], intent, attachments)
        brain = brain_for(state, before["method"])
    result = {
        **result, "intent": intent, "reason": f"你改成了「{BY_ID[intent].label}」。", "question": "", "choices": [],
        "brief": result["brief"] or before["brief"] or wrong["text"], "follows": before.get("follows", ""), "picked": before.get("picked", False),
    }
    result["prompt"] = result["brief"]
    return plan(
        state, wrong["text"], result, attachments, note=note,
        brain=brain if brain and brain.client is not None else None, rewrite_now=False,
    )


def _judge_again(state, text: str, before: dict, turns: list[dict], attachments: int, intent: str) -> tuple[dict | None, Brain | None, str]:
    """按用户改正的类别再问一次。上一次点名问的哪一家，还问它；自动判的，还走自动。没有大模型可问，回的判断是 None。"""
    brain = brain_for(state, before["method"])
    if before.get("picked"):
        if brain is None or brain.client is None:
            return None, None, ""
        return as_corrected(recognize(text, before["method"], brain.client, brain.model, turns, attachments, intent), intent), brain, ""
    if not auto_brains(state):
        return None, None, ""
    result, brain, note = judge_automatically(state, text, turns, attachments, corrected=intent)
    if brain is None:  # 几家都没回来。那份按关键词猜的不要：类别人已经说了
        return None, None, note.partition(GUESSED)[0] + "大模型没能照这一类重填，"
    return result, brain, note
