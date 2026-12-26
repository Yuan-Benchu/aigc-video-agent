"""识别出要办哪件事以后，替用户把型号和参数定下来。

用户不用自己在十几个型号里挑；他要是在话里点了名（「用 GPT 画」「拿万相出」），就在点名的型号里挑。
挑的依据有三层，越贴近「这件事」的越算数：

1. 场景评测（benchmark/）。同一个业务场景的一套题，几个型号都跑过，看各自有几成能直接用。
   这个场景测过，就只在测过的里面选；没测过的不靠名声进来。第 3 层这时只用来定起点。
2. 本平台的成绩表。不分场景，每一类事只看它最在意的那一项（海报看文字，普通图片看有没有按提示词来，
   视频看画面稳不稳）。评够了条数、通过不到一半的，直接排除；评够了、通过过半的，加分。
3. 型号优缺点表（market.py，资料上的说法加公开盲测榜）。拿这句话的画风和需求标签去对每个型号的长处短处。
   「一次能出 30 秒」「多镜头是长处」这类说法，说明不了它做这个场景就好，所以排在最后。

三层都没话说时，才用一张写明「暂定」的默认顺序，它和型号登记在一起（providers/catalog.py）。
这个文件里不写任何型号编号：新接一个型号，只动 providers/ 和优缺点表。每一步凭什么都写进 reason，给用户看。
"""

from __future__ import annotations

from app.benchmark.score import estimate, own_weight, starting_points
from app.evaluation.summary import DIMENSION_LABELS
from app.intent.market import market_id_of, rank, why
from app.intent.tags import NEED_BY_ID
from app.providers.catalog import DEFAULT_ORDER, DEFAULT_ORDER_FOR_TEXT
from app.providers.fake import FakeProvider

FAKE_MODEL = FakeProvider.name
MIN_CHECKED = 3  # 一个型号在这一项上评过的条数少于这个数，就不拿它的成绩说事
PASS_LINE = 0.5  # 评够了条数、通过的比例还不到一半：排除
MEASURED_BONUS = 1.0  # 实测过关的型号，在优缺点表的分数上再加这么多：亲眼看过的比资料上写的可信
COMPARISON_ROWS = 6  # 页面上的对比表最多列这么多个型号
CLOSE_ENOUGH = 0.05  # 估计可用率相差不到 5 个百分点，就当一样好，选便宜的
RATIO_GAP = 0.03  # 比例差不到 3% 看不出来，不用提醒
VIDEO_CAPABILITIES = ("t2v", "i2v")

# 每一类事最在意成绩表里的哪一项。给人看的叫法在 evaluation/summary.py，几张表用同一套
KEY_DIMENSION: dict[str, str] = {"poster_image": "text", "image": "adherence", "video_clip": "stability"}


def _capability(model: dict, capability: str) -> dict | None:
    return next((item for item in model["capabilities"] if item["value"] == capability), None)


def _short(label: str) -> str:
    """「Kolors（硅基流动，免费）」→「Kolors」：并列写好几个型号时只留名字。"""
    return label.split("（")[0].strip() or label


def _record(scoreboard: list[dict], label: str, dimension: str) -> tuple[int, int]:
    """这个型号在这一项上：评过几条，过了几条。"""
    row = next((item for item in scoreboard if item["group"] == label), None)
    numbers = (row or {}).get("dimensions", {}).get(dimension, {})
    return numbers.get("checked", 0), numbers.get("passed", 0)


def _not_ready(models: list[dict]) -> str:
    """接进来了，差的不是密钥，是别的一步（LibTV 的型号要先在页面上连好账号）。不是这样就是空的。"""
    return next((model["not_ready"] for model in models if model.get("not_ready")), "")


def _comparison(rows: list[dict], models: list[dict], picked_id: str) -> list[dict]:
    """给页面的对比表：每个型号一行，写明平台里能不能用。

    取最对口的前几个；选中的那个排在后面没进前几名时，把它补在最后一行，表里一定看得到它。
    """
    by_id = {model["id"]: model for model in models}
    shown = rows[:COMPARISON_ROWS]
    picked_row = next((row for row in rows if picked_id in row["provider_ids"]), None)
    if picked_row and picked_row not in shown:
        shown = [*shown[: COMPARISON_ROWS - 1], picked_row]
    table = []
    for row in shown:
        connected = [by_id[provider_id] for provider_id in row["provider_ids"] if provider_id in by_id]
        if not connected:
            status = "平台还没接"
        elif any(model["available"] for model in connected):
            status = "能用"
        else:
            status = f"接了，{_not_ready(connected) or '密钥没填'}"
        table.append({
            "name": row["name"], "vendor": row["vendor"], "status": status,
            "picked": picked_id in row["provider_ids"],
            "why": why(row), "facts": row["facts"], "pros": row["pros"], "cons": row["cons"],
        })
    return table


def _price(model: dict, capability: str, unit: str = "yuan") -> float:
    """比贵贱用的单价：图按张（改图加上原图另收的钱），视频按秒。没写价钱的排在最后。

    unit 是 credits 时看它按积分怎么收（LibTV 的型号）。积分和元没法比，要比就各比各的。
    """
    if capability not in VIDEO_CAPABILITIES:
        price = model.get("yuan_per_image")
        extra = model.get("yuan_per_input_image") or 0.0 if capability == "i2i" else 0.0
        return float("inf") if price is None else price + extra
    # 视频按清晰度分档收费，拿页面默认的那一档比；没有默认的就比最便宜的一档
    prices = model.get(f"{unit}_per_second") or {}
    fields = _capability(model, capability)["params"]
    default = next((field["default"] for field in fields if field["name"] == "resolution"), None)
    return prices.get(default, min(prices.values(), default=float("inf")))


def _dearer(model: dict, picked: dict, capability: str) -> bool:
    """比选中的贵不贵。元和元比，积分和积分比。一个按积分、一个按元的没法比，不能说它贵。"""
    return any(_price(picked, capability, unit) < _price(model, capability, unit) < float("inf") for unit in ("yuan", "credits"))


def _longest(model: dict, capability: str) -> int:
    """这个型号在平台里一次最多能选几秒。没有时长可选的是 0。"""
    fields = (_capability(model, capability) or {}).get("params", [])
    return max((option for field in fields if field["name"] == "duration" for option in field["options"]), default=0)


def _all_longest(models: list[dict], capability: str) -> dict[str, int]:
    """每个型号一次最多能选几秒。

    同一个型号可能接了两条路（万相有百炼的，也有 LibTV 的）。有一条能用，就不看用不了的那条：
    不然 LibTV 还没连上，也会照它的 30 秒说万相「时长长是它的强项」。
    """
    usable = {market_id_of(model["id"]) for model in models if model["available"]}
    return {
        model["id"]: _longest(model, capability) for model in models
        if model["available"] or market_id_of(model["id"]) not in usable
    }


def _same_tags(one: dict | None, other: dict | None) -> bool:
    """两个型号对这句话的画风和需求，强弱是不是一模一样。一样的话，分数的差别只来自盲测榜的名次。"""
    return bool(one and other) and all(one[key] == other[key] for key in ("good", "fair", "bad"))


def _pick_by_scene(candidates: list[dict], fits: dict[str, float], scores: dict[str, dict], capability: str) -> tuple[dict, dict[str, float], set[str]]:
    """测过的几个里，按「估计可用率」选：公开资料定起点，场景里自己测出来的往上叠。差不多好的里面选最便宜的。

    差不多好有两种：估计可用率相差不到 5 个点；或者自己测的和最高的那个一模一样，不能只因为公开资料差一点就去选贵的。
    回（选中的，各自的估计可用率，差不多好的有哪些）。
    """
    starts = starting_points({model["id"]: fits.get(model["id"], 0.0) for model in candidates})
    rates = {model_id: estimate(start, scores[model_id]["usable"], scores[model_id]["samples"]) for model_id, start in starts.items()}
    top = max(rates, key=rates.get)
    record = {model_id: (scores[model_id]["usable"], scores[model_id]["samples"]) for model_id in rates}
    close = [model for model in candidates if rates[top] - rates[model["id"]] < CLOSE_ENOUGH or record[model["id"]] == record[top]]
    picked = min(close, key=lambda model: (_price(model, capability), _price(model, capability, "credits"), -rates[model["id"]]))
    return picked, rates, {model["id"] for model in close}


def _percent(value: float) -> str:
    return f"{round(value * 100)}%"


def _shares(samples: int) -> str:
    """估计可用率里，自己测的和公开资料各占几成。"""
    own = min(9, round(own_weight(samples) * 10))
    words = "零一两三四五六七八九"
    return f"{words[own]}成看自己测的，{words[10 - own]}成看公开资料"


def usual_model(capability: str, models: list[dict], rows: list[dict]) -> str:
    """人自己填表时，先替他选好哪个型号：场景评测里能用的占比最高的那个，一样高选便宜的；没考过的，照暂定的默认顺序。

    rows 是场景评测的成绩表。改图没单独考过，跟着文生图的成绩走。都用不了回空的。
    """
    usable = {model["id"]: model for model in models if model["available"] and model["id"] != FAKE_MODEL and _capability(model, capability)}
    tried: dict[str, list[int]] = {}
    for row in rows:
        if row["model"] in usable and row["capability"] in (capability, "t2i" if capability == "i2i" else capability):
            counted = tried.setdefault(row["model"], [0, 0])
            counted[0] += row["usable"]
            counted[1] += row["samples"]
    if tried:
        return max(tried, key=lambda one: (tried[one][0] / max(tried[one][1], 1), -(usable[one]["yuan_per_image"] or 0)))
    return next((one for one in (*DEFAULT_ORDER.get(capability, ()), *usable) if one in usable), "")


def choose_model(
    intent_id: str,
    capability: str,
    models: list[dict],
    scoreboard: list[dict],
    style: str = "",
    needs: list[str] | None = None,
    named: list[str] | None = None,
    excluded_models: list[str] | None = None,
    scene_scores: dict[str, dict] | None = None,
    scene_label: str = "",
    duration_seconds: int = 0,
) -> dict | None:
    """返回 {id, label, basis, headline, reason, why_not, market_id, comparison, market_best}。

    headline 是一句话的结论，reason 是选它的细节（页面把两段接着显示），why_not 是别的型号各自为什么没选（一类一句）。

    named 是用户在话里点了名的型号（优缺点表里的 id，market.named_in 找出来的）。点了名、平台里又能用的，
    就只在点名的里面挑；点了名但用不了的，照常挑，并在 reason 里说明为什么没用他点的。

    scene_scores 是这个业务场景的评测成绩（benchmark/store.py），{型号: {samples, usable, ...}}，没测过就是空的。

    duration_seconds 是要一次出多长的一段，没说是 0。一次出不了这么长的先排除，都不够长就都留着。

    basis 是 named（用户点名的）、scene（按这个场景的评测选的）、scoreboard（实测过关的）、market（按优缺点表选的）、
    default（暂定顺序）或 only（没得挑）。
    comparison 是市面上几个型号的对比，market_best 是按资料更对口、但这次没选的那个（没有就是 None），
    里面写明为什么没选它：平台没接、密钥没填，或者它还没有够数的实测。
    """
    # 禁用是硬约束，不能在按成绩筛选失败后又把这些型号补回来。
    longest = _all_longest(models, capability)
    rows = rank(capability, style, needs, longest)
    banned = {pid for row in rows if row["id"] in (excluded_models or []) for pid in row["provider_ids"]}
    rows = [row for row in rows if row["id"] not in (excluded_models or [])]
    usable = [model for model in models if model["available"] and _capability(model, capability)]
    real = [model for model in usable if model["id"] != FAKE_MODEL]
    if real:
        real = [model for model in real if model["id"] not in banned]
        if not real:
            return None
    row_of = {provider_id: row for row in rows for provider_id in row["provider_ids"]}
    if not real:
        fake = next((model for model in usable if model["id"] == FAKE_MODEL), None)
        if fake is None:
            return None
        return {
            "id": fake["id"], "label": fake["label"], "basis": "only", "market_id": "",
            "headline": "", "reason": "当前没有可用的真实模型，这次仅模拟生成。", "why_not": [],
            "comparison": _comparison(rows, models, ""), "market_best": None,
        }

    # 用户点了名：只在点名的里面挑，成绩不好也听他的（下面会提醒）。点的型号做不了这件事的不算
    wanted = [row for row in rows if row["id"] in (named or [])]
    by_name = [model for model in real if any(model["id"] in row["provider_ids"] for row in wanted)]
    long_enough = [model for model in real if longest[model["id"]] >= duration_seconds]
    too_short = [model for model in real if model not in long_enough] if long_enough and not by_name else []
    real = [model for model in real if model not in too_short]

    dimension = KEY_DIMENSION[intent_id]
    dimension_label = DIMENSION_LABELS[dimension]
    unit = "条" if capability in VIDEO_CAPABILITIES else "张"
    passed_marks, ruled_out = {}, []
    for model in real:
        checked, passed = _record(scoreboard, model["label"], dimension)
        if checked < MIN_CHECKED:
            continue
        if passed / checked >= PASS_LINE:
            passed_marks[model["id"]] = (checked, passed)
        else:
            ruled_out.append((checked, passed, model))

    excluded = {item[2]["id"] for item in ruled_out}
    candidates = [model for model in real if model["id"] not in excluded] or real  # 全被排除了也得给一个
    if by_name:
        candidates = by_name
    order = (DEFAULT_ORDER_FOR_TEXT if dimension == "text" else DEFAULT_ORDER).get(capability, ())

    def standing(model: dict) -> tuple:
        # 先比总分（对标签的分加实测过关的分）；打平了看谁更对这句话的标签：
        # 成绩表那一项（比如画面稳不稳）和用户点名要的东西（比如声音）不是一回事，不该靠它压过去；
        # 还打平才用暂定的默认顺序
        row = row_of.get(model["id"])
        fit = row["score"] if row else 0.0
        place = order.index(model["id"]) if model["id"] in order else len(order)
        return (-(fit + (MEASURED_BONUS if model["id"] in passed_marks else 0.0)), -fit, place)

    tested = {model["id"]: scene_scores[model["id"]] for model in real if model["id"] in (scene_scores or {})}
    rates: dict[str, float] = {}
    close: set[str] = set()
    if tested and not by_name:
        # 这个场景自己测过：只在测过的里面选。没测过的起点再高也只是名声，不能拿来赢过真成绩
        candidates = [model for model in real if model["id"] in tested]
        fits = {provider_id: item["score"] for provider_id, item in row_of.items()}
        picked, rates, close = _pick_by_scene(candidates, fits, tested, capability)
    else:
        picked = min(candidates, key=standing)
    row = row_of.get(picked["id"])
    told_apart = len({standing(model)[:2] for model in candidates}) > 1  # 分数有没有把候选的型号分出先后

    parts = []
    if by_name:
        parts.append(f"你点名要用{row['name']}。")
        parts += [
            f"提醒：成绩表里它的「{dimension_label}」这一项 {item[0]} 条只过了 {item[1]} 条。"
            for item in ruled_out if item[2]["id"] == picked["id"]
        ]
    else:
        # 点了名但用不了的：说清是没接还是没填密钥，再照常挑
        for wanted_row in wanted:
            connected = [model for model in models if model["id"] in wanted_row["provider_ids"]]
            step = _not_ready(connected)
            missing = f"要{step}" if step else "密钥还没填" if connected else "平台还没接"
            parts.append(f"你点名的{wanted_row['name']}{missing}，这次换一个。")
        if not rates:
            parts += [f"{item[2]['label']}的「{dimension_label}」这一项 {item[0]} 条只过了 {item[1]} 条，排除。" for item in ruled_out]
    if by_name:
        basis = "named"
    elif rates:
        basis = "scene"
    elif too_short and len(candidates) == 1:
        basis = "only"
    elif picked["id"] in passed_marks:
        basis = "scoreboard"
    elif told_apart and row:
        basis = "market"
    else:
        basis = "default"
    # 一句话的结论放在最前面，细节跟在后面
    headline = {
        "only": f"平台里能用的型号中，只有它一次能出 {duration_seconds} 秒。",
        "scoreboard": "平台里能用的型号中，它实测过关，综合下来排在最前面。",
        "market": "平台里能用的型号中，它对这句话的画风和需求最对口。",
    }.get(basis, "")
    if basis == "market" and not row["good"] and not row["fair"] and row["arena"]:
        headline = "画风和需求没有资料能比，按公开盲测榜的名次选的。"
    elif basis == "market" and any(
        _same_tags(row, row_of.get(model["id"])) and row_of[model["id"]]["score"] < row["score"] for model in candidates
    ):
        headline = "画风和需求上不止它一个对得上，再按公开盲测榜的名次选的。"
    if basis == "scene":
        score = tested[picked["id"]]
        result = f"同一套 {score['samples']} 道题它有 {score['usable']} {unit}能直接用，"
        if all(item["usable"] * 2 < item["samples"] for item in tested.values()):
            headline = f"「{scene_label}」这个场景，测过的几个都不理想，先用里面最好的。"
            parts.append(result)
        else:
            headline = f"在「{scene_label}」这个场景，{result}"
        parts.append(f"估计可用率 {_percent(rates[picked['id']])}（{_shares(score['samples'])}）。")
        level = [
            _short(model["label"]) for model in candidates
            if model["id"] != picked["id"] and model["id"] in close and _dearer(model, picked, capability)
        ]
        if level:
            parts.append(f"{'、'.join(level)}也差不多，但更贵。")
    elif picked["id"] in passed_marks:
        checked, passed = passed_marks[picked["id"]]
        parts.append(f"成绩表里它的「{dimension_label}」这一项 {checked} 条过了 {passed} 条。")
    if row and why(row) and basis != "scene":
        parts.append(f"对着这句话的标签看：{why(row)}")
    if basis == "default":
        parts.append("平台里能用的几个型号在这几项上分不出先后，先按暂定的默认顺序用这一个。")
    if row and basis != "scene":
        # 「时长长」是照平台能选到的秒数说的，不是资料上的说法
        from_docs = [label for label in row["good"] + row["fair"] + row["bad"] if label not in (*row["measured"], NEED_BY_ID["long"].label)]
        if row["measured"]:
            parts.append(f"{'、'.join(row['measured'])}是本平台自己试出来的。")
        if from_docs:
            parts.append(f"{'、'.join(from_docs)}是资料上的说法，不是本平台实测的。")

    best = rows[0] if rows else None
    market_best = None
    if best and picked["id"] not in best["provider_ids"] and (not row or best["score"] > row["score"]):
        ours = [model for model in real if model["id"] in best["provider_ids"]]
        even = [model for model in ours if model["id"] in close]
        if ours and by_name:
            status = "平台里能用，这次听你点名的"
        elif even:
            dearer = all(_dearer(model, picked, capability) for model in even)
            status = f"平台里能用，成绩差不多，{'这次选了更便宜的' if dearer else '排在它后面'}"
        elif ours:
            status = (
                "平台里能用，但同一套题的成绩排在后面" if any(model["id"] in tested for model in ours)
                else "平台里能用，但实测还不够，这次先用有实测的"
            )
        elif any(model["id"] in best["provider_ids"] for model in too_short):
            status = "平台里能用，但一次出不了这么长"
        elif connected := [model for model in models if model["id"] in best["provider_ids"]]:
            status = f"接了，{_not_ready(connected) or '密钥没填'}"
        else:
            status = "平台还没接"
        market_best = {"name": best["name"], "status": status, "why": why(best)}

    # 没选的那些，一类一句说明白为什么。说法相同的型号并成一行，页面上不会拉得很长
    passed_over: dict[str, list[str]] = {}

    def skip(model: dict, sentence: str) -> None:
        passed_over.setdefault(sentence, []).append(_short(model["label"]))

    for model in usable:
        if model["id"] in banned and model["id"] != FAKE_MODEL:
            skip(model, "你说了不用。")
    for model in too_short:
        skip(model, f"一次最多出 {longest[model['id']]} 秒，不够你要的 {duration_seconds} 秒。")
    mine = standing(picked)
    for model in real:
        if model["id"] == picked["id"]:
            continue
        if model not in candidates:
            if by_name:
                skip(model, "你点了名，这次只在点名的型号里挑。")
            elif basis == "scene" and model["id"] not in excluded:
                skip(model, "这个场景还没测过它，先用测过的。")
            else:
                checked, passed = next(item[:2] for item in ruled_out if item[2]["id"] == model["id"])
                skip(model, f"「{dimension_label}」这一项实测 {checked} 条只过了 {passed} 条，没过关。")
            continue
        if basis == "scene":
            score = tested[model["id"]]
            record = f"同一套题 {score['samples']} {unit}里 {score['usable']} {unit}能用"
            mine_score = tested[picked["id"]]
            if model["id"] in close:
                skip(model, f"{record}，和它差不多{'，但更贵' if _dearer(model, picked, capability) else ''}。")
            elif score["usable"] * mine_score["samples"] >= mine_score["usable"] * score["samples"]:
                skip(model, f"{record}，不比它差，但公开资料上不如它，估计可用率 {_percent(rates[model['id']])}。")
            else:
                skip(model, f"{record}，估计可用率 {_percent(rates[model['id']])}。")
            continue
        theirs, their_row = standing(model), row_of.get(model["id"])
        if theirs[0] > mine[0]:  # standing 里的分数取了负号：数大的是分低的
            if picked["id"] in passed_marks and model["id"] not in passed_marks and theirs[1] <= mine[1]:
                skip(model, f"「{dimension_label}」这一项评过的还不到 {MIN_CHECKED} 条，没法拿成绩说话，这次先用实测过关的。")
            elif _same_tags(row, their_row):
                skip(model, f"画风和需求上和它分不出高低，{their_row['arena'] or '没有盲测榜名次'}，排在它后面。")
            elif their_row and not (their_row["good"] or their_row["fair"] or their_row["bad"]):
                skip(model, "这句话的画风和需求，没查到有依据的说法，排在后面。")
            elif their_row and why(their_row):
                skip(model, f"对这句话不如它对口：{why(their_row)}")
            else:
                skip(model, "优缺点表里没有它对这句话的依据，排在后面。")
        elif theirs[1] > mine[1]:
            skip(model, "总分和它打平，但它更对这句话的标签。")
        else:
            skip(model, "和它分不出先后，按暂定的默认顺序排在后面。")
    no_key = [
        model for model in models
        if not model["available"] and _capability(model, capability) and model["id"] not in (FAKE_MODEL, *banned)
    ]
    for model in no_key:
        step = _not_ready([model])
        skip(model, f"接进平台了，但{f'要{step}' if step else '密钥还没填'}，用不了。")
    why_not = [f"{'、'.join(names)}：{sentence}" for sentence, names in passed_over.items()]
    if market_best and market_best["status"] == "平台还没接":
        why_not.append(f"{market_best['name']}：资料上比它更对口（{market_best['why'].rstrip('。')}），但平台还没接。")

    return {
        "id": picked["id"], "label": picked["label"], "basis": basis, "market_id": row["id"] if row else "",
        "headline": headline, "reason": "".join(parts), "why_not": why_not,
        "comparison": _comparison(rows, models, picked["id"]), "market_best": market_best,
    }


def _ratio_of(option: str) -> float | None:
    """「1280x720」「1024*1024」「16:9」这类写法 → 宽除以高。认不出来返回 None。"""
    for separator in ("x", "*", ":"):
        left, found, right = str(option).lower().partition(separator)
        if found and left.strip().isdigit() and right.strip().isdigit() and int(right):
            return int(left) / int(right)
    return None


def fit_params(model: dict, capability: str, duration_seconds: int = 0, aspect_ratio: str = "") -> dict:
    """把用户说的时长和比例，对到这个型号能选的档位上。用户没说的不动，页面上保持型号的默认值。

    时长取「不短于用户要的」里最短的一档；都不够长就取最长的一档。
    比例取宽高比最接近的一档。
    """
    chosen: dict = {}
    wanted_ratio = _ratio_of(aspect_ratio)
    for field in (_capability(model, capability) or {}).get("params", []):
        options = field["options"]
        if field["name"] == "duration" and duration_seconds > 0:
            enough = [option for option in options if option >= duration_seconds]
            chosen["duration"] = min(enough) if enough else max(options)
        elif field["name"] in ("ratio", "image_size", "size") and wanted_ratio:
            sized = [(abs(ratio - wanted_ratio), option) for option in options if (ratio := _ratio_of(option))]
            if sized:
                chosen[field["name"]] = min(sized, key=lambda item: item[0])[1]
    return chosen


def parameter_adjustments(params: dict, seconds: int, aspect: str) -> list[str]:
    """把近似匹配明示给用户，避免用默认参数静默提交。"""
    warnings = []
    if seconds and seconds != params.get("duration"):
        actual = f'将使用 {params["duration"]} 秒' if "duration" in params else "该模型不能指定时长"
        warnings.append(f"要求 {seconds} 秒，{actual}。")
    if aspect and (wanted := _ratio_of(aspect)):
        size = next((params[k] for k in ("ratio", "image_size", "size") if k in params), "")
        actual_ratio = _ratio_of(size)
        if not actual_ratio:
            warnings.append(f"要求 {aspect}，该模型不能指定这个比例。")
        elif abs(actual_ratio / wanted - 1) >= RATIO_GAP:
            warnings.append(f"要求 {aspect}，最接近的可选尺寸为 {size}。")
    return warnings
