"""把一段简介拆成几个镜头。两种拆法：自己写（一行一镜），或者让看图大模型拆。

每个镜头有两段话，分开写，因为它们给两个不同的模型用：
- 画面（scene）：这一镜定格时看得到什么。给生图模型，出分镜图。
- 运动（motion）：从这张图开始，什么东西怎么动、镜头怎么动。给图生视频模型。
  图生视频时画面已经由首帧定了，提示词再重复描述画面，模型反而容易把首帧改掉。

让模型拆的时候，还会让它写一句「主体外观」（subject）和一句「画面风格」（style）。
这两句之后原样拼进每一镜的生图提示词：同一段外观描述每镜都带上，是只调云端接口时
最便宜的保持人物一致的办法（公开的分镜工具普遍这么做，叫角色卡或资产锚点）。

模型只负责拆，拆完的文字人可以改，改完才去出图：不把决定权全交给模型。
"""

from __future__ import annotations

import base64
import json

import httpx

from app.evaluation.adherence import CHAT_URL, DEFAULT_JUDGE_MODEL

MIN_SHOTS, MAX_SHOTS = 1, 6
DEFAULT_MOTION = "镜头缓慢推近，画面里的主体有自然的小幅度动作"
PLAN_TIMEOUT_SECONDS = 120
PLAN_MAX_TOKENS = 1200

PLAN_INSTRUCTION = """你是分镜师。把下面的简介拆成 {count} 个镜头，只输出一个 JSON 对象，不要输出别的字。

JSON 的样子：
{{"subject": "主体外观，一句话：是谁、长相、发型、服装、颜色。之后每个镜头都会原样带上这句话",
  "style": "画面风格，一句话：写实摄影、水墨插画之类，加上光线和色调",
  "shots": [{{"shot_size": "远景/全景/中景/近景/特写 里选一个",
             "scene": "这一镜定格时的画面：主体在哪、什么姿势、背景有什么。不写会动的过程",
             "motion": "从这张画面开始的运动：一个主体动作，加一个镜头运动（推、拉、摇、移、固定）"}}]}}

规矩：
1. 只用简介里有的人、物、事，不加新人物、新情节、新台词。
2. 每个镜头只讲一件事，镜头之间按时间先后排。
3. 相邻两个镜头的景别要有变化。
4. {material_rule}

简介：{brief}"""
WITH_MATERIAL = "附的图是主体的参考图。subject 要照着图里看得到的样子写，不要编图里没有的特征。"
WITHOUT_MATERIAL = "没有参考图，subject 按简介写；简介没说的外观就写得普通一些，不要夸张。"


class PlanError(Exception):
    """没拆出能用的镜头。"""


def parse_manual(text: str) -> list[dict]:
    """一行一个镜头。可以用竖线把画面和运动隔开：「周瑜站在船头 | 披风被风吹起，镜头推近」。"""
    shots = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        scene, _, motion = line.replace("｜", "|").partition("|")
        shots.append({"shot_size": "", "scene": scene.strip(), "motion": motion.strip() or DEFAULT_MOTION})
    if not MIN_SHOTS <= len(shots) <= MAX_SHOTS:
        raise PlanError(f"镜头要写 {MIN_SHOTS} 到 {MAX_SHOTS} 行，现在是 {len(shots)} 行")
    if any(not shot["scene"] for shot in shots):
        raise PlanError("有一行的画面是空的")
    return shots


def plan_with_model(
    brief: str,
    shot_count: int,
    *,
    api_key: str,
    material_image: tuple[bytes, str] | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """返回 {"subject", "style", "shots": [...], "tokens_in", "tokens_out", "model"}。调一次接口。"""
    if not MIN_SHOTS <= shot_count <= MAX_SHOTS:
        raise PlanError(f"镜头数要在 {MIN_SHOTS} 到 {MAX_SHOTS} 之间")
    instruction = PLAN_INSTRUCTION.format(
        count=shot_count, brief=brief.strip(), material_rule=WITH_MATERIAL if material_image else WITHOUT_MATERIAL
    )
    content: list[dict] = []
    if material_image:
        image_bytes, extension = material_image
        mime = "jpeg" if extension == "jpg" else extension
        encoded = base64.b64encode(image_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{encoded}"}})
    content.append({"type": "text", "text": instruction})
    body = {
        "model": model,
        "temperature": 0.3,
        "max_tokens": PLAN_MAX_TOKENS,
        "messages": [{"role": "user", "content": content}],
    }
    try:
        with httpx.Client(transport=transport, timeout=PLAN_TIMEOUT_SECONDS) as client:
            response = client.post(CHAT_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body)
    except httpx.TransportError as error:
        raise PlanError(f"连不上拆镜头的模型：{type(error).__name__}") from error
    if response.status_code != 200:
        raise PlanError(f"拆镜头的模型返回 {response.status_code}：{response.text[:200]}")
    try:
        payload = response.json()
        answer = payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError) as error:
        raise PlanError("拆镜头的模型返回格式不对") from error

    plan = _read_plan(answer, shot_count)
    usage = payload.get("usage") or {}
    return {
        **plan,
        "model": model,
        "tokens_in": usage.get("prompt_tokens", 0),
        "tokens_out": usage.get("completion_tokens", 0),
    }


def _read_plan(answer: str, shot_count: int) -> dict:
    """模型有时会在 JSON 外面包一层 ```json，有时前后多说两句：只取第一个 { 到最后一个 }。"""
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end <= start:
        raise PlanError(f"模型没有给出 JSON，它说的是：{answer[:80]}")
    try:
        raw = json.loads(answer[start : end + 1])
    except json.JSONDecodeError as error:
        raise PlanError(f"模型给的 JSON 读不了：{error}") from error
    raw_shots = raw.get("shots") if isinstance(raw, dict) else None
    if not isinstance(raw_shots, list) or not raw_shots:
        raise PlanError("模型给的 JSON 里没有镜头")
    shots = []
    for item in raw_shots[:shot_count]:  # 多给了就只要前几个，不让它自己加戏
        scene = str(item.get("scene", "")).strip() if isinstance(item, dict) else ""
        if not scene:
            raise PlanError("模型给的镜头里有一个没写画面")
        shots.append({
            "shot_size": str(item.get("shot_size", "")).strip(),
            "scene": scene,
            "motion": str(item.get("motion", "")).strip() or DEFAULT_MOTION,
        })
    return {"subject": str(raw.get("subject", "")).strip(), "style": str(raw.get("style", "")).strip(), "shots": shots}


def image_prompt(project: dict, shot: dict) -> str:
    """出分镜图用的提示词：景别 + 这一镜的画面 + 每镜都一样的主体外观和风格。"""
    parts = [shot.get("shot_size", ""), shot["scene"], project.get("subject", ""), project.get("style", "")]
    return "，".join(part.rstrip("。，, ") for part in parts if part.strip())


def video_prompt(shot: dict) -> str:
    """图生视频用的提示词：只说怎么动。画面已经由选中的分镜图定了。"""
    return shot["motion"].strip() or DEFAULT_MOTION
