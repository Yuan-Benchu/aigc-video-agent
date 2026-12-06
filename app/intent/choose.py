"""识别出要办哪件事以后，替用户把型号和参数定下来。

用户不用自己在十几个型号里挑。挑的依据有两层，硬的压软的：

1. 本平台的成绩表（实测）。每一类事只看它最在意的那一项（海报看文字，普通图片看有没有按提示词来，
   视频看画面稳不稳）。评够了条数、通过不到一半的，直接排除；评够了、通过过半的，加分。
2. 型号优缺点表（market.py，资料上的说法加公开盲测榜）。拿这句话的画风和需求标签去对每个型号的长处短处，
   排出谁更对口。

两层都没话说时，才用一张写明「暂定」的默认顺序。每一步凭什么都写进 reason，给用户看。
"""

from __future__ import annotations

from app.intent.market import rank, why

FAKE_MODEL = "fake"
MIN_CHECKED = 3  # 一个型号在这一项上评过的条数少于这个数，就不拿它的成绩说事
PASS_LINE = 0.5  # 评够了条数、通过的比例还不到一半：排除
MEASURED_BONUS = 1.0  # 实测过关的型号，在优缺点表的分数上再加这么多：亲眼看过的比资料上写的可信
COMPARISON_ROWS = 6  # 页面上的对比表最多列这么多个型号

# 每一类事最在意成绩表里的哪一项：（项的名字，给人看的说法）
KEY_DIMENSION: dict[str, tuple[str, str]] = {
    "poster_image": ("text", "文字"),
    "image": ("adherence", "按提示词来"),
    "video_clip": ("stability", "画面稳定"),
}

# 两层依据都分不出先后时的默认顺序。这是暂定的：等「同一句提示词、不同型号」的对比表做出来，要按结果重排
DEFAULT_ORDER: dict[tuple[str, str], tuple[str, ...]] = {
    ("poster_image", "t2i"): ("bailian-qwen-image-2", "siliconflow-qwen-image", "bailian-wan27-image", "siliconflow-kolors"),
    ("poster_image", "i2i"): ("bailian-wan27-image", "siliconflow-qwen-image-edit", "siliconflow-kolors"),
    ("image", "t2i"): ("siliconflow-kolors", "siliconflow-z-image-turbo", "bailian-wan27-image"),
    ("image", "i2i"): ("siliconflow-kolors", "siliconflow-qwen-image-edit", "bailian-wan27-image"),
    ("video_clip", "t2v"): ("bailian-wan3-video", "siliconflow-minimax-h3"),
    ("video_clip", "i2v"): ("bailian-wan3-video", "siliconflow-minimax-h3"),
}


def _capability(model: dict, capability: str) -> dict | None:
    return next((item for item in model["capabilities"] if item["value"] == capability), None)


def _record(scoreboard: list[dict], label: str, dimension: str) -> tuple[int, int]:
    """这个型号在这一项上：评过几条，过了几条。"""
    row = next((item for item in scoreboard if item["group"] == label), None)
    numbers = (row or {}).get("dimensions", {}).get(dimension, {})
    return numbers.get("checked", 0), numbers.get("passed", 0)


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
            status = "接了，密钥没填"
        table.append({
            "name": row["name"], "vendor": row["vendor"], "status": status,
            "picked": picked_id in row["provider_ids"],
            "why": why(row), "facts": row["facts"], "pros": row["pros"], "cons": row["cons"],
        })
    return table


def choose_model(
    intent_id: str,
    capability: str,
    models: list[dict],
    scoreboard: list[dict],
    style: str = "",
    needs: list[str] | None = None,
) -> dict | None:
    """返回 {id, label, basis, reason, market_id, comparison, market_best}。

    basis 是 scoreboard（实测过关的）、market（按优缺点表选的）、default（暂定顺序）或 only（没得挑）。
    comparison 是市面上几个型号的对比，market_best 是按资料更对口、但这次没选的那个（没有就是 None），
    里面写明为什么没选它：平台没接、密钥没填，或者它还没有够数的实测。
    """
    usable = [model for model in models if model["available"] and _capability(model, capability)]
    real = [model for model in usable if model["id"] != FAKE_MODEL]
    rows = rank(capability, style, needs)
    row_of = {provider_id: row for row in rows for provider_id in row["provider_ids"]}
    if not real:
        fake = next((model for model in usable if model["id"] == FAKE_MODEL), None)
        if fake is None:
            return None
        return {
            "id": fake["id"], "label": fake["label"], "basis": "only", "market_id": "",
            "reason": "真型号的密钥都还没填，先用假接口走一遍流程。",
            "comparison": _comparison(rows, models, ""), "market_best": None,
        }

    dimension, dimension_label = KEY_DIMENSION[intent_id]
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
    order = DEFAULT_ORDER.get((intent_id, capability), ())

    def standing(model: dict) -> tuple:
        # 先比总分（对标签的分加实测过关的分）；打平了看谁更对这句话的标签：
        # 成绩表那一项（比如画面稳不稳）和用户点名要的东西（比如声音）不是一回事，不该靠它压过去；
        # 还打平才用暂定的默认顺序
        row = row_of.get(model["id"])
        fit = row["score"] if row else 0.0
        place = order.index(model["id"]) if model["id"] in order else len(order)
        return (-(fit + (MEASURED_BONUS if model["id"] in passed_marks else 0.0)), -fit, place)

    picked = min(candidates, key=standing)
    row = row_of.get(picked["id"])
    told_apart = len({standing(model)[:2] for model in candidates}) > 1  # 分数有没有把候选的型号分出先后

    parts = [f"{item[2]['label']}的「{dimension_label}」这一项 {item[0]} 条只过了 {item[1]} 条，排除。" for item in ruled_out]
    if picked["id"] in passed_marks:
        checked, passed = passed_marks[picked["id"]]
        basis = "scoreboard"
        parts.append(f"成绩表里它的「{dimension_label}」这一项 {checked} 条过了 {passed} 条。")
    elif told_apart and row:
        basis = "market"
    else:
        basis = "default"
    if row and why(row):
        parts.append(f"对着这句话的标签看：{why(row)}")
    if basis == "default":
        parts.append("平台里能用的几个型号在这几项上分不出先后，先按暂定的默认顺序用这一个。")
    if row:
        from_docs = [label for label in row["good"] + row["fair"] + row["bad"] if label not in row["measured"]]
        if row["measured"]:
            parts.append(f"{'、'.join(row['measured'])}是本平台自己试出来的，样本很少。")
        if from_docs:
            parts.append(f"{'、'.join(from_docs)}是资料上的说法，不是本平台实测的。")

    best = rows[0] if rows else None
    market_best = None
    if best and picked["id"] not in best["provider_ids"] and (not row or best["score"] > row["score"]):
        if any(model["id"] in best["provider_ids"] for model in real):
            status = "平台里能用，但实测还不够，这次先用有实测的"
        elif any(model["id"] in best["provider_ids"] for model in models):
            status = "接了，密钥没填"
        else:
            status = "平台还没接"
        market_best = {"name": best["name"], "status": status, "why": why(best)}
    return {
        "id": picked["id"], "label": picked["label"], "basis": basis, "market_id": row["id"] if row else "",
        "reason": "".join(parts), "comparison": _comparison(rows, models, picked["id"]), "market_best": market_best,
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
