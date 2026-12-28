"""把一段大纲拆成几个镜头。两种拆法：自己写（一行一镜），或者让看图大模型拆。

每个镜头有两段话，分开写，因为它们给两个不同的模型用：
- 画面（scene）：这一镜定格时看得到什么。给生图模型，出分镜图。
- 运动（motion）：从这张图开始，什么东西怎么动、镜头怎么动。给图生视频模型。
  图生视频时画面已经由首帧定了，提示词再重复描述画面，模型反而容易把首帧改掉。

让模型拆的时候，还会让它写一句「主体外观」（subject）和一句「画面风格」（style）。
这两句之后原样拼进每一镜的生图提示词：同一段外观描述每镜都带上，是只调云端接口时
最便宜的保持人物一致的办法（公开的分镜工具普遍这么做，叫角色卡或资产锚点）。

用户点名要拍的（「门头、锅底、毛肚下锅都得有」）写大纲时已经一样样抄成清单，这里编上号交给模型：先让它定好每一样放在第几镜，
再动笔。拆完另请一家照着原文核一遍（checker.py），漏了就带着漏的再要一次，只补一次；还漏的写在分镜页上（script.py）。

三类成片（广告、短剧、别的）拆镜头的讲究不一样，差别写在 KIND_RULES 里，别的规矩共用。
交过来的不一定是大纲：大纲没写成、或者用户改用原话时，只有一句话。这时用 KIND_RULES_FOR_WORDS，
不提大纲的格子，还允许补几件小事把前后连起来，不然模型会同时拿到「不许加」和「按转折走」两条打架的规矩。

模型只负责拆，拆完的文字人可以改，改完才去出图：不把决定权全交给模型。
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Callable
from functools import partial

import httpx

from app.evaluation.adherence import CHAT_URL, DEFAULT_JUDGE_MODEL
from app.intent.claude import IntentError, ask, usage_of
from app.intent.gpt import answer_of, read_payload, usage_of as gpt_usage_of
from app.intent.outline import has_outline, labels_to_shoot, named_to_shoot
from app.storyboard.checker import find_filmed
from app.storyboard.script import check_script

logger = logging.getLogger("aigc")
MIN_SHOTS, MAX_SHOTS = 1, 6
DEFAULT_MOTION = "镜头缓慢推近，画面里的主体有自然的小幅度动作"
# 拆 6 镜要写八九百个字，快的时候十几秒，慢的时候四五十秒。第一次等不到或者断了，自动再要一次：拆一次只要几厘钱，比让用户重点一遍强
WAIT_SECONDS = (75, 90)
PLAN_MAX_TOKENS = 2000
CLAUDE_MAX_TOKENS = 4000  # 想的那部分也算在里面
GPT_MODEL = "gpt-6-luna"
DEEPSEEK_MODEL = "deepseek-flash"
GPT_MAX_TOKENS = 6000  # 同上
DEEPSEEK_WAIT_SECONDS = 60.0
GPT_WAIT_SECONDS = 25.0  # 量过的几十次平均 6 秒，最慢 9 秒
CLAUDE_WAIT_SECONDS = 60.0  # 只在前两家都没成时顶上，也只问一次
NO_KEY = "要让模型拆镜头，得先在 .env 里填 DEEPSEEK_API_KEY、OPENAI_API_KEY、SILICONFLOW_API_KEY、ANTHROPIC_API_KEY 里的一个"

PLAN_INSTRUCTION = """你是分镜师。把下面的{material}拆成 {count} 个镜头，只输出一个 JSON 对象，不要输出别的字。

JSON 的样子：
{{"subject": "主体外观，一句话：是谁、长相、发型、服装、颜色；没写到人物，就写主要的东西长什么样，不要造一个人。之后每个镜头都会原样带上这句话",
  "style": "画面风格，一句话：写实摄影、水墨插画之类，加上光线和色调",{where}
  "shots": [{{"shot_size": "远景/全景/中景/近景/特写 里选一个",
             "scene": "这一镜定格时的画面：主体在哪、什么姿势、背景有什么。不写会动的过程",
             "motion": "从这张画面开始的运动：一个主体动作，加一个镜头运动（推、拉、摇、移、固定）"{covers}{shown}}}]}}

规矩：
1. {source_rule}
2. {material}里写到的事都要拍到，一件都不许丢。镜头够，就一镜讲一件；镜头不够，就把相邻的两件并进同一镜：先发生的写进 scene，接着发生的写进 motion；镜头多出来，就把一件事分成前后两镜，不另编一段。一镜是一段连着的画面，中间不切到别处。镜头之间按时间先后排，任意两个镜头的画面不能差不多。
3. 相邻两个镜头的景别要有变化。
4. {material_rule}
5. {kind_rule}
6. 每一镜的 scene 会单独交给生图模型，它看不到别的镜头。所以反复出现的道具和地方，先定一个带颜色、样子的叫法，不超过十个字，每一镜都照抄这个叫法，不只写个名字，也不写「它」。主体的长相、衣着 subject 里写过了，会自动带上，scene 里不再重复，只写是谁、在做什么。{named_rule}

{material}：
{brief}{named}"""
# 先定好每一样放在第几镜，再写镜头：放在 shots 前面，模型写到镜头时心里已经有数
WHERE_FIELD = """
  "where": {"1": 第几镜, "2": 第几镜},"""
SHOWN_FIELD = """,
             "named": [写完这一镜，用户点名的哪几样在它的 scene 或 motion 里看得到，填编号]"""
NAMED_RULE = """
7. 「用户点名」里的每一样，都至少有一镜看得到；镜头装不下时，先保这些，再拍大纲里别的。先在 where 里给每个编号定好放在第几镜，一个编号都不能少，一镜可以放好几样。再动笔：放在哪一镜，就用清单里的说法把它写进那一镜的 scene 或 motion，写完在那一镜的 named 里记下编号，没写出来的不许记。scene 和 motion 只写画面，不提「点名」和编号。"""
NAMED_LIST = """

用户点名：
{items}

交之前对一遍：点名的每一样都写进了镜头；镜头里没有大纲没写的人和事。"""
AGAIN = """这一版查出了毛病：{faults}还是拆成 {count} 个镜头，只改这几处：漏的写进最合适的那一镜，可以和别的事并在一起；差不多的两镜改成不一样的画面；已经拍到的都留着。照原来的规矩和格式，重新输出完整的 JSON。"""
COVERS_FIELD = """,
             "covers": ["这一镜拍的是大纲哪几格。只能从这里面选，每一格至少要有一镜拍到：{labels}"]"""
FROM_OUTLINE = "只用大纲里有的人、物、事，不加新人物、新情节、新台词。谁、在哪、做了什么、结果怎样，照抄大纲，不改；你只补姿势、表情、背景和怎么动。" \
               "大纲里引号里的话（谁说的、屏幕上的字、招牌），原样抄进那一镜，一个字不改。"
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
    named: list[str] | None = None,
    check: Callable | None = None,
) -> dict:
    """返回 {"subject", "style", "shots": [...], "named": [...], "rounds", "checked", "check_calls", "tokens_in", "tokens_out", "model"}。

    named 是用户点名的清单，写大纲时抄下来的；回来的 named 是其中要找镜头拍的。调一次接口，漏了再补一次，rounds 是一共要了几次。
    check 是另请来核点名的（checker.py 的 find_filmed）；checked 是核成了没有，check_calls 是核的时候问了谁、各用了多少。
    """
    instruction, labels, to_shoot = _instruction(brief, shot_count, kind, bool(material_image), named)
    content: list[dict] = [{"type": "text", "text": instruction}]
    if material_image:
        kind_of_image, encoded = _encoded(material_image)
        content.insert(0, {"type": "image_url", "image_url": {"url": f"data:{kind_of_image};base64,{encoded}"}})

    def say(turns: list[dict]) -> tuple[str, dict]:
        body = {
            "model": model,
            "temperature": 0.3,
            "max_tokens": PLAN_MAX_TOKENS,
            "messages": [{"role": "user", "content": content}, *turns],
        }
        response = _ask(body, api_key, transport, waits[:1] if turns else waits)  # 补要的那次等不到就算了，第一版已经能用
        if response.status_code != 200:
            raise PlanError(f"拆镜头的模型返回 {response.status_code}：{response.text[:200]}")
        try:
            payload = response.json()
            answer = payload["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise PlanError("拆镜头的模型返回格式不对") from error
        usage = payload.get("usage") or {}
        return answer, {"tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0)}

    plan, usage = _split(say, brief, shot_count, kind, labels, to_shoot, check)
    return {**plan, "model": model, **usage}


def _instruction(
    brief: str, shot_count: int, kind: str, has_material: bool, named: list[str] | None
) -> tuple[str, list[str], list[str]]:
    """拆镜头的规矩，哪家模型都用这一份。另回大纲里要拍的那几格，和点名清单里要找镜头拍的。"""
    if not MIN_SHOTS <= shot_count <= MAX_SHOTS:
        raise PlanError(f"镜头数要在 {MIN_SHOTS} 到 {MAX_SHOTS} 之间")
    labels = labels_to_shoot(kind, brief) if has_outline(kind, brief) else []
    to_shoot = named_to_shoot(kind, brief, named or []) if labels else []
    return PLAN_INSTRUCTION.format(
        count=shot_count, brief=brief.strip(), material_rule=WITH_MATERIAL if has_material else WITHOUT_MATERIAL,
        material="大纲" if labels else "内容", source_rule=FROM_OUTLINE if labels else FROM_WORDS,
        kind_rule=(KIND_RULES if labels else KIND_RULES_FOR_WORDS).get(kind, PLAIN_RULE),
        covers=COVERS_FIELD.format(labels="、".join(labels)) if labels else "",
        where=WHERE_FIELD if to_shoot else "", shown=SHOWN_FIELD if to_shoot else "", named_rule=NAMED_RULE if to_shoot else "",
        named=NAMED_LIST.format(items="\n".join(f"{number}. {item}" for number, item in enumerate(to_shoot, start=1))) if to_shoot else "",
    ), labels, to_shoot


def _split(
    say: Callable[[list[dict]], tuple[str, dict]], brief: str, shot_count: int, kind: str, labels: list[str], to_shoot: list[str],
    check: Callable | None = None,
) -> tuple[dict, dict]:
    """拆一版，照分镜页那一套查一遍；漏了、重了，就带着查出来的再要一次，只补一次，两版里留毛病少的。

    say 是问一次模型：交过去第一问后面接着说的话，回（回答，用量）。check 是另请来核点名的，没有就照拆的那家自己记的查。
    这里回（镜头，拆的那家两次加起来的用量）；核对时问了谁、各用了多少，单独记在 check_calls 里，几家价钱不一样。
    """
    def read(said: str, check: Callable | None) -> dict:
        return _checked(_read_plan(said, shot_count, labels, to_shoot), to_shoot, brief, check)

    def look(plan: dict) -> dict:
        return check_script([{**shot, "index": number} for number, shot in enumerate(plan["shots"], start=1)], kind, brief, to_shoot)

    def faults(plan: dict) -> int:
        found = look(plan)
        return sum(len(found[name]) for name in ("named_missing", "uncovered", "repeats", "same_size"))

    rounds = 1
    answer, usage = say([])
    plan = read(answer, check)
    calls = plan["check_calls"]
    if faults(plan):
        found = "".join(look(plan)["words"]).replace("你点名", "用户点名")
        question = {"role": "user", "content": AGAIN.format(faults=found, count=shot_count)}
        try:
            again, more = say([{"role": "assistant", "content": answer}, question])
            rounds, usage = 2, {name: amount + more[name] for name, amount in usage.items()}
            second = read(again, check if plan["checked"] else None)  # 第一版就没核成，别再等一回
            calls = [*calls, *second["check_calls"]]
            plan = min(plan, second, key=faults)
        except PlanError:
            pass  # 第一版已经能用。没补成就用它，还有什么毛病分镜页上会写
    return {**plan, "named": to_shoot, "rounds": rounds, "check_calls": calls}, usage


def _checked(plan: dict, to_shoot: list[str], outline: str, check: Callable | None) -> dict:
    """点名的请另一家核过再算数：哪一镜都找不到的，从每一镜记着的里面划掉；找到了的那一镜，补记上。
    不用拍的（给谁看、不要什么），核的人不发表意见，照拆镜头的模型自己记的来。

    没人能核、没核成（断线、超时），就原样交回去，也照它自己记的来。
    """
    if check is None or not to_shoot:
        return {**plan, "checked": False, "check_calls": []}
    try:
        filmed, calls = check(plan["shots"], to_shoot, outline)
    except IntentError as error:
        logger.warning("点名的没核成：%s", error)
        return {**plan, "checked": False, "check_calls": []}

    def shown(item: str, number: int, shot: dict) -> bool:
        return number in filmed.get(item, []) or (item in shot["named"] and filmed.get(item) != [])

    shots = [{**shot, "named": [item for item in to_shoot if shown(item, number, shot)]} for number, shot in enumerate(plan["shots"], start=1)]
    return {**plan, "shots": shots, "checked": True, "check_calls": calls}


def _encoded(material_image: tuple[bytes, str]) -> tuple[str, str]:
    """素材图（内容，后缀）→（image/png 这样的类型，base64）。"""
    data, extension = material_image
    return f"image/{'jpeg' if extension == 'jpg' else extension}", base64.b64encode(data).decode("ascii")


def plan(brief: str, shot_count: int, *, api_key: str = "", transport: httpx.BaseTransport | None = None, deepseek=None, gpt=None, claude=None,
         claude_model: str = "", material_image: tuple[bytes, str] | None = None, kind: str = "", named: list[str] | None = None) -> dict:
    """填了密钥的几家按 DeepSeek、便宜的 GPT、千问、Claude 排，用第一家；它断了、超时了，就换下一家顶上，不让人干等。
    填了不止一家，每家就只问一次：前面的都没回来多半是断网，最后一家再试几次也是白等。只填了一家才多试。

    为什么这么排：DeepSeek 填了密钥，到处都由它先来。后面几家，同一份规矩、同样的大纲，GPT 和千问各拆一遍，GPT 漏得少、回得快，价钱都是几厘（docs/outline/README.md「谁来拆」）。
    Claude 拆一份要两毛多，只留着顶班。别家拆的，点名的都请 Claude 核一遍；Claude 自己拆的没人核，不自己审自己。
    """
    options = {"material_image": material_image, "kind": kind, "named": named}
    check = partial(find_filmed, client=claude, senior=claude_model) if claude is not None else None
    makers: list[Callable[[bool], dict]] = []  # 传进去的是：要不要只问一次
    if deepseek is not None:
        makers.append(lambda once: plan_with_gpt(
            brief, shot_count, client=deepseek.with_options(timeout=DEEPSEEK_WAIT_SECONDS, max_retries=0 if once else 1), model=DEEPSEEK_MODEL,
            check=check, **options))
    if gpt is not None:
        makers.append(lambda once: plan_with_gpt(
            brief, shot_count, client=gpt.with_options(timeout=GPT_WAIT_SECONDS, max_retries=0 if once else 1), check=check, **options))
    if api_key:
        makers.append(lambda once: plan_with_model(
            brief, shot_count, api_key=api_key, transport=transport, waits=WAIT_SECONDS[:1] if once else WAIT_SECONDS, check=check, **options))
    if claude is not None:
        makers.append(lambda once: plan_with_claude(
            brief, shot_count, client=claude.with_options(timeout=CLAUDE_WAIT_SECONDS, max_retries=0) if once else claude, model=claude_model, **options))
    if not makers:
        raise PlanError(NO_KEY)
    for maker in makers[:-1]:
        try:
            return maker(True)
        except PlanError:
            continue
    return makers[-1](len(makers) > 1)


def plan_with_gpt(
    brief: str, shot_count: int, *, client, model: str = GPT_MODEL, material_image: tuple[bytes, str] | None = None, kind: str = "",
    named: list[str] | None = None, check: Callable | None = None,
) -> dict:
    """和 plan_with_model 一样的规矩、一样的返回，换成便宜的 GPT 或 DeepSeek 来拆：两家的接口一个样子。"""
    instruction, labels, to_shoot = _instruction(brief, shot_count, kind, bool(material_image), named)
    content: list[dict] = [{"type": "input_text", "text": instruction}]
    if material_image:
        kind_of_image, encoded = _encoded(material_image)
        content.insert(0, {"type": "input_image", "image_url": f"data:{kind_of_image};base64,{encoded}"})

    def say(turns: list[dict]) -> tuple[str, dict]:
        try:
            response = client.create({
                "model": model, "input": [{"role": "user", "content": content}, *turns],
                "max_output_tokens": GPT_MAX_TOKENS, "store": False, "reasoning": {"effort": "low"},
            })
            payload = read_payload(response, model, client.house)
            return answer_of(payload, "拆镜头", client.house.name)[0], gpt_usage_of(payload.get("usage"))
        except (httpx.TransportError, IntentError) as error:
            raise PlanError(f"{model} 没拆成：{str(error) or type(error).__name__}") from error

    plan, usage = _split(say, brief, shot_count, kind, labels, to_shoot, check)
    return {**plan, "model": model, "usage": usage, **_tokens(usage)}


def _tokens(usage: dict) -> dict:
    """Claude、GPT 记的那四个数 → 一共进了多少、出了多少。"""
    return {
        "tokens_in": usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"],
        "tokens_out": usage["output_tokens"],
    }


def plan_with_claude(
    brief: str, shot_count: int, *, client, model: str, material_image: tuple[bytes, str] | None = None, kind: str = "",
    named: list[str] | None = None,
) -> dict:
    """和 plan_with_model 一样的规矩、一样的返回，换成 Claude 来拆。"""
    instruction, labels, to_shoot = _instruction(brief, shot_count, kind, bool(material_image), named)
    content: list[dict] = [{"type": "text", "text": instruction}]
    if material_image:
        kind_of_image, encoded = _encoded(material_image)
        content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": kind_of_image, "data": encoded}})

    def say(turns: list[dict]) -> tuple[str, dict]:
        try:
            response, _ = ask(client, model, {
                "model": model, "max_tokens": CLAUDE_MAX_TOKENS, "messages": [{"role": "user", "content": content}, *turns],
                "output_config": {"effort": "low"},
            })
        except IntentError as error:
            raise PlanError(str(error)) from error
        return next((block.text for block in response.content if block.type == "text"), ""), usage_of(response.usage)

    plan, usage = _split(say, brief, shot_count, kind, labels, to_shoot)
    return {**plan, "model": model, "usage": usage, **_tokens(usage)}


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


def _read_plan(answer: str, shot_count: int, labels: list[str], to_shoot: list[str]) -> dict:
    """labels 是大纲里要拍的那几格，to_shoot 是用户点名要拍的，每一镜标的只认这里面的。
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
            **({"named": _shown(item, to_shoot)} if to_shoot else {}),
        })
    return {"subject": str(raw.get("subject", "")).strip(), "style": str(raw.get("style", "")).strip(), "shots": shots}


def _covers(item: dict, labels: list[str]) -> list[str]:
    marked = item.get("covers")
    marked = [marked] if isinstance(marked, str) else marked if isinstance(marked, list) else []
    return [label for label in labels if label in marked]


def _shown(item: dict, to_shoot: list[str]) -> list[str]:
    """这一镜记着拍到了点名的哪几样。"""
    marked = item.get("named")
    numbers = {str(number) for number in marked} if isinstance(marked, list) else set()
    return [name for number, name in enumerate(to_shoot, start=1) if str(number) in numbers]


PORTRAIT = """定妆照，给后面每一镜当参考用。先数一数下面这句话写了几个主角（人、动物、商品都算），写到的一个都不能少，没写到的一个都不要添：
{subject}。
写了不止一个，就并排分开，互相不挡；只写了一个，就它自己在正中间，两边空着。每个只出现一次。
从头到脚看得清：正面朝着镜头，脸露出来，盖头、面纱掀开；人自然站直，动物自然站着或坐着，物品正着摆。身上穿戴的照写的画，车和家具这样的大件不画。
背景是干净的浅灰色，没有场景，光线均匀。画面里没有字，没有边框，不拼成多角度的图。
画法：{style}。只照着它的画法和质感来，里面说的光线、天气和地方先不管。"""
LIKE_THE_PORTRAIT = """照参考图里的主角来画：长相、发型或毛色、衣服和花纹、身上戴的，都和参考图一样。
参考图只管主角长什么样。它的站姿、表情、正对镜头的角度和素净的底都不要照搬；姿势、神情、地方、景别、光线，照下面写的来。
参考图里不止一个的，这一镜的画面写到谁才画谁。
这一镜："""


def portrait_prompt(project: dict) -> str:
    """定妆照的提示词：只照主体外观画主角，不带哪一镜的画面。

    两个主角的戏，两个人并排站在同一张里：图生图的接口大多只收一张参考图，分成两张就只照得了一个。
    """
    return PORTRAIT.format(subject=project["subject"].rstrip("。，, "), style=project.get("style", "").rstrip("。，, ") or "写实摄影")


def image_prompt(project: dict, shot: dict, like_portrait: bool = False) -> str:
    """出分镜图用的提示词：景别 + 这一镜的画面 + 每镜都一样的主体外观和风格。

    like_portrait 是照着定妆照出：前面先说清参考图只管长相，不然每一镜都会站成定妆照的样子。
    """
    parts = [shot.get("shot_size", ""), shot["scene"], _who_is_in(project.get("subject", ""), shot.get("in_frame", [])), project.get("style", "")]
    return (LIKE_THE_PORTRAIT if like_portrait else "") + "，".join(part.rstrip("。，, ") for part in parts if part.strip())


def _who_is_in(subject: str, names: list[str]) -> str:
    """主体外观里，这一镜用得上的那几行。

    好几个角色的戏，外观是一行一个（「小周：黄色外卖服」）。整段都带上，画图的会把不在场的人也画进来，所以只留在场的。
    没写谁在场、一个都对不上的，照旧整段带上。
    """
    lines = [line for line in subject.splitlines() if line.partition("：")[0].strip() in names]
    return "；".join(lines) if lines else subject


def video_prompt(shot: dict) -> str:
    """图生视频用的提示词：怎么动，说什么话、有什么声音。画面已经由选中的分镜图定了。"""
    motion = shot["motion"].strip() or DEFAULT_MOTION
    return f"{motion.rstrip('。')}。\n{shot['speech']}\n只有人声和这些动作的声音，没有配乐。" if shot.get("speech") else motion
