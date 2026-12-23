"""把一段大纲拆成几个镜头。两种拆法：自己写（一行一镜），或者让看图大模型拆。

每个镜头有两段话，分开写，因为它们给两个不同的模型用：
- 画面（scene）：这一镜定格时看得到什么。给生图模型，出分镜图。
- 运动（motion）：从这张图开始，什么东西怎么动、镜头怎么动。给图生视频模型。
  图生视频时画面已经由首帧定了，提示词再重复描述画面，模型反而容易把首帧改掉。

让模型拆的时候，还会让它写一句「主体外观」（subject）和一句「画面风格」（style）。
这两句之后原样拼进每一镜的生图提示词：同一段外观描述每镜都带上，是只调云端接口时
最便宜的保持人物一致的办法（公开的分镜工具普遍这么做，叫角色卡或资产锚点）。

三类成片（广告、短剧、别的）拆镜头的讲究不一样，差别写在 KIND_RULES 里，别的规矩共用。
交过来的不一定是大纲：大纲没写成、或者用户改用原话时，只有一句话。这时用 KIND_RULES_FOR_WORDS，
不提大纲的格子，还允许补几件小事把前后连起来，不然模型会同时拿到「不许加」和「按转折走」两条打架的规矩。

模型只负责拆，拆完的文字人可以改，改完才去出图：不把决定权全交给模型。
"""

from __future__ import annotations

import base64
import json

import httpx

from app.evaluation.adherence import CHAT_URL, DEFAULT_JUDGE_MODEL
from app.intent.claude import IntentError, ask, usage_of
from app.intent.outline import has_outline, labels_to_shoot

MIN_SHOTS, MAX_SHOTS = 1, 6
DEFAULT_MOTION = "镜头缓慢推近，画面里的主体有自然的小幅度动作"
WAIT_SECONDS = (45, 90)  # 平时十几秒就回。第一次等不到或者断了，自动再要一次：拆一次只要几厘钱，比让用户重点一遍强
PLAN_MAX_TOKENS = 2000
CLAUDE_MAX_TOKENS = 4000  # 想的那部分也算在里面

PLAN_INSTRUCTION = """你是分镜师。把下面的{material}拆成 {count} 个镜头，只输出一个 JSON 对象，不要输出别的字。

JSON 的样子：
{{"subject": "主体外观，一句话：是谁、长相、发型、服装、颜色。之后每个镜头都会原样带上这句话",
  "style": "画面风格，一句话：写实摄影、水墨插画之类，加上光线和色调",
  "shots": [{{"shot_size": "远景/全景/中景/近景/特写 里选一个",
             "scene": "这一镜定格时的画面：主体在哪、什么姿势、背景有什么。不写会动的过程",
             "motion": "从这张画面开始的运动：一个主体动作，加一个镜头运动（推、拉、摇、移、固定）"{covers}}}]}}

规矩：
1. {source_rule}
2. {material}里写到的事都要拍到，一件都不许丢。镜头够，就一镜讲一件；镜头不够，就把相邻的两件并进同一镜：先发生的写进 scene，接着发生的写进 motion。镜头之间按时间先后排，任意两个镜头的画面不能差不多。
3. 相邻两个镜头的景别要有变化。
4. {material_rule}
5. {kind_rule}
6. 每一镜的 scene 会单独交给生图模型，它看不到别的镜头。所以反复出现的道具和地方，每一镜都把颜色、样子写全，前后用同一个说法：第一镜写了「红毛线球」，后面也写「红毛线球」，不写「毛线球」「它」。

{material}：
{brief}"""
COVERS_FIELD = """,
             "covers": ["这一镜拍的是大纲哪几格。只能从这里面选，每一格至少要有一镜拍到：{labels}"]"""
FROM_OUTLINE = "只用大纲里有的人、物、事，不加新人物、新情节、新台词。"
FROM_WORDS = "用户说到的人、物、事都要用上。内容不够拆的时候，可以补一两件具体的小事把前后连起来，不加新人物、不加台词。"
KIND_RULES = {
    "ad_video": "这是广告。第一个镜头就用大纲里的开头，要让人停下来看；至少一半的镜头里商品是画面的主体；最后一个镜头落在大纲写的结尾上。",
    "short_drama": "这是短剧。镜头按大纲里「想要什么、遇到什么、转折、结尾」的顺序走，"
                   "漏了哪一步故事就断了，镜头不够时相邻两步并进一镜。主角每个镜头都在画面里，脸上的表情写进 scene。",
    "film": "按大纲的先后排。「中间」那一格里有几件事，就要看得到几件事。",
}
KIND_RULES_FOR_WORDS = {
    "ad_video": "这是广告。第一个镜头要让人停下来看；至少一半的镜头里商品是画面的主体；最后一个镜头落在商品上。用户没说的功效、价格和优惠不要编。",
    "short_drama": "这是短剧。几个镜头连起来要讲成一件事：主角想做成什么、被什么拦住、最后怎么样。主角每个镜头都在画面里，脸上的表情写进 scene。",
    "film": "按先后排，每个镜头的内容不一样，连起来看得出在讲什么。",
}
PLAIN_RULE = "镜头要能连成一件完整的事。"
WITH_MATERIAL = "附的图是主体的参考图。subject 要照着图里看得到的样子写，不要编图里没有的特征。"
WITHOUT_MATERIAL = "没有参考图，subject 按下面写的来；没说的外观就写得普通一些，不要夸张。"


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
    kind: str = "",
    waits: tuple[int, ...] = WAIT_SECONDS,
) -> dict:
    """返回 {"subject", "style", "shots": [...], "tokens_in", "tokens_out", "model"}。调一次接口。"""
    instruction, labels = _instruction(brief, shot_count, kind, bool(material_image))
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
    response = _ask(body, api_key, transport, waits)
    if response.status_code != 200:
        raise PlanError(f"拆镜头的模型返回 {response.status_code}：{response.text[:200]}")
    try:
        payload = response.json()
        answer = payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError) as error:
        raise PlanError("拆镜头的模型返回格式不对") from error

    plan = _read_plan(answer, shot_count, labels)
    usage = payload.get("usage") or {}
    return {
        **plan,
        "model": model,
        "tokens_in": usage.get("prompt_tokens", 0),
        "tokens_out": usage.get("completion_tokens", 0),
    }


def _instruction(brief: str, shot_count: int, kind: str, has_material: bool) -> tuple[str, list[str]]:
    """拆镜头的规矩，哪家模型都用这一份。另回大纲里要拍的那几格。"""
    if not MIN_SHOTS <= shot_count <= MAX_SHOTS:
        raise PlanError(f"镜头数要在 {MIN_SHOTS} 到 {MAX_SHOTS} 之间")
    labels = labels_to_shoot(kind, brief) if has_outline(kind, brief) else []
    return PLAN_INSTRUCTION.format(
        count=shot_count, brief=brief.strip(), material_rule=WITH_MATERIAL if has_material else WITHOUT_MATERIAL,
        material="大纲" if labels else "内容", source_rule=FROM_OUTLINE if labels else FROM_WORDS,
        kind_rule=(KIND_RULES if labels else KIND_RULES_FOR_WORDS).get(kind, PLAIN_RULE),
        covers=COVERS_FIELD.format(labels="、".join(labels)) if labels else "",
    ), labels


def plan(brief: str, shot_count: int, *, api_key: str, transport: httpx.BaseTransport | None = None, claude=None, claude_model: str = "",
         material_image: tuple[bytes, str] | None = None, kind: str = "") -> dict:
    """平时用便宜的千问拆；它断了、超时了，有 Claude 就换 Claude 顶上，不让人干等。

    为什么不直接用 Claude：同一份规矩、24 份大纲各拆一遍，Claude 当裁判说好了一倍，GPT 当裁判说没差别，
    拆的和判的是同一家，不能算数；价钱却从几厘涨到两毛多。
    """
    if not api_key and claude is None:
        raise PlanError("要让模型拆镜头，得先在 .env 里填 SILICONFLOW_API_KEY 或 ANTHROPIC_API_KEY")
    if api_key:
        try:
            return plan_with_model(brief, shot_count, api_key=api_key, material_image=material_image, transport=transport, kind=kind,
                                   waits=WAIT_SECONDS[:1] if claude else WAIT_SECONDS)
        except PlanError:
            if claude is None:
                raise
    return plan_with_claude(brief, shot_count, client=claude, model=claude_model, material_image=material_image, kind=kind)


def plan_with_claude(
    brief: str, shot_count: int, *, client, model: str, material_image: tuple[bytes, str] | None = None, kind: str = "",
) -> dict:
    """和 plan_with_model 一样的规矩、一样的返回，换成 Claude 来拆。"""
    instruction, labels = _instruction(brief, shot_count, kind, bool(material_image))
    content: list[dict] = [{"type": "text", "text": instruction}]
    if material_image:
        data, extension = material_image
        content.insert(0, {"type": "image", "source": {
            "type": "base64", "media_type": f"image/{'jpeg' if extension == 'jpg' else extension}", "data": base64.b64encode(data).decode("ascii"),
        }})
    try:
        response, _ = ask(client, model, {
            "model": model, "max_tokens": CLAUDE_MAX_TOKENS, "messages": [{"role": "user", "content": content}], "output_config": {"effort": "low"},
        })
    except IntentError as error:
        raise PlanError(str(error)) from error
    usage = usage_of(response.usage)
    answer = next((block.text for block in response.content if block.type == "text"), "")
    return {
        **_read_plan(answer, shot_count, labels), "model": model, "usage": usage,
        "tokens_in": usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"], "tokens_out": usage["output_tokens"],
    }


def _ask(body: dict, api_key: str, transport: httpx.BaseTransport | None, waits: tuple[int, ...]) -> httpx.Response:
    """发一次请求。断网、超时、对方忙，再试一次；别的错（密钥不对、参数不对）重来也没用，直接交回去。"""
    last = len(waits) - 1
    for attempt, seconds in enumerate(waits):
        try:
            with httpx.Client(transport=transport, timeout=seconds) as client:
                response = client.post(CHAT_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body)
        except httpx.TransportError as error:
            if attempt == last:
                raise PlanError(f"连不上拆镜头的模型：{type(error).__name__}，试了 {len(waits)} 次") from error
            continue
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == last:
            return response
    raise AssertionError("到不了这里")


def _read_plan(answer: str, shot_count: int, labels: list[str]) -> dict:
    """labels 是大纲里要拍的那几格，每一镜标的 covers 只认这里面的。
    模型有时会在 JSON 外面包一层 ```json，有时前后多说两句：只取第一个 { 到最后一个 }。"""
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
            **({"covers": _covers(item, labels)} if labels else {}),
        })
    return {"subject": str(raw.get("subject", "")).strip(), "style": str(raw.get("style", "")).strip(), "shots": shots}


def _covers(item: dict, labels: list[str]) -> list[str]:
    marked = item.get("covers")
    marked = [marked] if isinstance(marked, str) else marked if isinstance(marked, list) else []
    return [label for label in labels if label in marked]


def image_prompt(project: dict, shot: dict) -> str:
    """出分镜图用的提示词：景别 + 这一镜的画面 + 每镜都一样的主体外观和风格。"""
    parts = [shot.get("shot_size", ""), shot["scene"], project.get("subject", ""), project.get("style", "")]
    return "，".join(part.rstrip("。，, ") for part in parts if part.strip())


def video_prompt(shot: dict) -> str:
    """图生视频用的提示词：只说怎么动。画面已经由选中的分镜图定了。"""
    return shot["motion"].strip() or DEFAULT_MOTION
