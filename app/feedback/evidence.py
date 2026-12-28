"""只读仓库里已经公开的答卷，不读取用户聊天、任务或素材。"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import PROJECT_ROOT
from app.intent.catalog import INTENTS
from app.intent.scenes import BY_ID

DOCS = PROJECT_ROOT / "docs"
METHODS = ("ours", "told", "blind", "quality")


def _read(name: str):
    return (DOCS / name).read_text(encoding="utf-8")


def _intent() -> dict:
    """用逐句答卷复算，漏题或重复时不能用剩下的题算满分。"""
    cases = json.loads(_read("intent/blind.json"))
    bank = {row["id"]: row for row in cases}
    results = [json.loads(line) for line in _read("intent/results/deepseek@deepseek-flash+blind.jsonl").splitlines() if line.strip()]
    if not bank or len(bank) != len(cases) or len(results) != len(bank) or {row["id"] for row in results} != set(bank):
        raise ValueError("意图答卷与题库不一致")
    labels = {i.id: i.label for i in INTENTS}
    misses = []
    for row in results:
        case = bank[row["id"]]
        if row["model"] != "deepseek-flash" or row["expected"] != case["expected"] or row["text"] != case["text"]:
            raise ValueError("答卷来源不一致")
        if row["expected"] != row["predicted"]:
            misses.append({"text": case["text"], "expected": labels[case["expected"]], "predicted": labels[row["predicted"]]})
    return {
        "total": len(bank), "right": len(bank) - len(misses), "misses": misses,
        "classes": [
            {"label": labels[key], "expected": sum(row["expected"] == key for row in results),
             "predicted": sum(row["predicted"] == key for row in results),
             "correct": sum(row["expected"] == row["predicted"] == key for row in results)}
            for key in ("clarify", "ad_video")
        ],
    }


def _videos() -> dict:
    """同题两种写法的可用性和相对胜负分开看。"""
    paper = json.loads(_read("benchmark/video_writing.json"))
    questions = json.loads(_read("benchmark/video_prompts.json"))["scenes"]["ecommerce_ad"]
    bank = {q["id"]: q for q in questions}
    if not bank or len(paper["rows"]) != len(bank) or {r["id"] for r in paper["rows"]} != set(bank):
        raise ValueError("视频对照题不齐")
    rows = []
    for row in paper["rows"]:
        question = bank[row["id"]]
        if row["winner"] not in ("line", "detail", ""):
            raise ValueError("胜负不明")
        result = {"id": row["id"], "topic": question["topic"], "winner": row["winner"]}
        for key in ("line", "detail"):
            arm = row["arms"][key]
            dims = arm["dimensions"]
            required = [d for d in BY_ID["ecommerce_ad"].must_pass if d != "text" or question["expected_texts"]]
            if any(type(dims[d]) is not bool for d in required):
                raise ValueError("缺少视频评分")
            failures = [d for d in required if not dims[d]]
            if arm["usable"] is not (not failures):
                raise ValueError("逐项判定与可用标记不同")
            result[key] = failures
        rows.append(result)
    return {"model": paper["model"], "rows": rows}


def _picks() -> dict:
    """按商品和人群计数，剔除练习题。只返回选项编号，不带提示词、费用和调用记录。"""
    records = json.loads(_read("creative/answers.json"))["answers"]
    items = [item for item in records if item["set"] == "exam"]
    seen, rows = set(), []
    for item in items:
        key = (item["kind"], item["product"])
        if key in seen or key[0] not in ("video", "image") or len(item["answers"]) != 2:
            raise ValueError("题目类型或数量异常")
        seen.add(key)
        choices = set(item["roles"].values())
        if choices != {"a", "b", "off", "weak", "typo"} or {r["expected"] for r in item["answers"]} != {"a", "b"}:
            raise ValueError("候选项或答案异常")
        for answer in item["answers"]:
            if any(answer[m] not in choices for m in METHODS):
                raise ValueError("缺少选择结果")
            rows.append({"kind": key[0], "product": key[1], "who": answer["who"], "expected": answer["expected"],
                         **{m: answer[m] for m in METHODS}})
    summary = json.loads(_read("creative/summary.json"))["sets"]["exam"]
    if not rows or len(rows) != summary["questions"] or any(
        sum(row[m] == row["expected"] for row in rows) != summary["methods"][m]["right"] for m in METHODS
    ):
        raise ValueError("逐题结果与汇总不符")
    return {"rows": rows}


def evidence() -> dict:
    data = {}
    for key, read in (("intent", _intent), ("videos", _videos), ("picks", _picks)):
        try:
            data[key] = read()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            data[key] = None  # 一份档案不完整时不影响其他两项
    return data
