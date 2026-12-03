"""提示词对比：同一个场景写两版提示词（简短版、结构化版），各用同样的几个 seed 生成，再用评测打分，出一张记录表。

它不直接调模型，而是调正在运行的平台（和页面走的是同一套接口），所以每张图都是平台里的一条任务，
输入、参数、seed、耗时、失败原因都由平台记下来，这里只是汇总成表。

用法（先把平台启动起来）：
    python scripts/compare_prompts.py docs/prompt_comparison/scenes.json docs/prompt_comparison/README.md
    加 --ask-model：每张图再让看图模型回答 scenes.json 里那几道是非题（调收费接口，一张图几厘钱）

中途断了可以重跑：每张图的请求编号是由「型号、提示词、seed」算出来的，平台认得出是同一个请求，不会重复生成；
评过的图也直接用上次的评测结果，不会再调一遍收费接口。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

VERSIONS = (("short", "简短版"), ("structured", "结构化版"))
DONE = ("succeeded", "failed", "timeout", "submit_unknown")
POLL_SECONDS = 3


def generate(client: httpx.Client, spec: dict, scene: dict, version: str, seed: int) -> dict:
    """提交一张，等它走完，返回任务。一张一张来：免费型号有每分钟张数的限制。"""
    request_id = "compare-" + hashlib.sha1(f"{spec['model']}|{scene[version]}|{seed}".encode()).hexdigest()[:24]
    response = client.post("/api/tasks", data={
        "model": spec["model"], "capability": spec["capability"], "prompt": scene[version],
        "seed": str(seed), "request_id": request_id,
    })
    response.raise_for_status()
    task = response.json()["task"]
    while task["status"] not in DONE:
        time.sleep(POLL_SECONDS)
        task = client.get(f"/api/tasks/{task['id']}").json()["task"]
    return task


def evaluate(client: httpx.Client, task: dict, scene: dict, ask_model: bool, stored: dict) -> dict | None:
    if task["status"] != "succeeded":
        return None
    earlier = stored.get(task["id"])
    if earlier and (not ask_model or "adherence" in earlier["metrics"]):
        return earlier  # 上次评过了：重跑只是重新出表，不再评一遍、不再调收费接口
    response = client.post(f"/api/tasks/{task['id']}/evaluation", data={
        "expected_text": scene.get("expected_text", ""),
        "ask_model": str(ask_model).lower(),
        "checklist": "\n".join(scene.get("questions", [])) if ask_model else "",
    })
    response.raise_for_status()
    return response.json()["evaluation"]


def row_of(task: dict, report: dict | None, question_count: int) -> dict:
    row = {"seed": task["seed"], "status": task["status"], "seconds": task["elapsed_seconds"],
           "error": task["error_message"] or "", "url": task["result_url"], "task": task["id"][:8], "task_id": task["id"]}
    if report is None:
        return row
    metrics = report["metrics"]
    row["sharpness"] = metrics["quality"]["sharpness_min"]
    row["problems"] = report["problems"]
    text = metrics.get("text") or {}
    row["text_ok"] = [target["target"] for target in text.get("targets", []) if target.get("char_accuracy", 0) >= 0.9]
    adherence = metrics.get("adherence")
    if adherence:
        answers = [item["yes_rate"] >= 0.5 for item in adherence["questions"]]
        row["overall_yes"] = answers[0]
        row["details_yes"] = sum(answers[1 : 1 + question_count])
        row["defect"] = bool(metrics["defects"]["defect_rate"])
        row["text_read"] = adherence.get("text_read")
        row["tokens"] = sum(metrics[group]["tokens_in"] + metrics[group]["tokens_out"] for group in ("adherence", "defects"))
    return row


def spread_of(client: httpx.Client, rows: list[dict]) -> dict | None:
    """同一版提示词的几张图互相差多少（本机算，不花钱）。出几张是为了挑，所以按「挑」的标准问。"""
    done = [row["task_id"] for row in rows if row["status"] == "succeeded"]
    if len(done) < 2:
        return None
    response = client.post("/api/evaluations/diversity", data={"task_ids": ",".join(done), "purpose": "explore"})
    response.raise_for_status()
    return response.json()["diversity"]


def overview(results: list[dict], ask_model: bool) -> list[str]:
    """最前面的一张总表：每个场景两版各一行。"""
    header = ["场景", "哪一版", "生成成功"]
    if ask_model:
        header += ["整体符合提示词", "平均做到几条细节"]
    header += ["字写对", "几张图互相的差别程度（0 到 1）"]
    lines = ["## 总表", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for result in results:
        scene, question_count = result["scene"], len(result["scene"].get("questions", []))
        for version, label in VERSIONS:
            rows = result[version]
            judged = [row for row in rows if "overall_yes" in row]
            cells = [scene["name"], label, f"{sum(row['status'] == 'succeeded' for row in rows)}/{len(rows)}"]
            if ask_model:
                cells += [f"{sum(row['overall_yes'] for row in judged)}/{len(judged)}" if judged else "—",
                          f"{sum(row['details_yes'] for row in judged) / len(judged):.1f} / {question_count}" if judged else "—"]
            cells.append(f"{sum(bool(row.get('text_ok')) for row in rows)}/{len(rows)}" if scene.get("expected_text") else "不查")
            spread = result.get(f"{version}_spread")
            cells.append(f"{spread['spread']}（相当于 {spread['vendi_score']:.1f} 种）" if spread else "—")
            lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def write_record(spec: dict, results: list[dict], ask_model: bool, path: Path) -> None:
    lines = [
        "# 提示词对比：简短版和结构化版",
        "",
        f"型号 `{spec['model']}`，能力 `{spec['capability']}`，每版提示词用同样的 seed：{spec['seeds']}。",
        "这张表由 `scripts/compare_prompts.py` 生成，数字都来自平台的任务记录和评测结果，没有手改。",
        "每张图没过的是哪几项，在平台的「任务」页里按任务号展开看。",
        "「差别程度」量的是同一版提示词的几张图彼此像不像：0 是全都一个样，1 是个个不同（缩略图比的，只看得出构图和明暗）。",
        "",
        *overview(results, ask_model),
    ]
    for result in results:
        scene, question_count = result["scene"], len(result["scene"].get("questions", []))
        lines += [f"## {scene['name']}", ""]
        for version, label in VERSIONS:
            lines += [f"**{label}**：{scene[version]}", ""]
        if ask_model and question_count:
            lines += ["想要的细节（两版都拿这几道题去问看图模型）：" + "；".join(scene["questions"]), ""]
        header = ["哪一版", "seed", "状态", "耗时（秒）", "清晰度"]
        if scene.get("expected_text"):
            header.append(f"字「{scene['expected_text']}」写对了吗")
        if ask_model:
            header += ["整体符合提示词", f"细节做到几条（共 {question_count}）", "画坏", "看图模型读到的字"]
        header += ["评测没过几项", "任务号"]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for version, label in VERSIONS:
            for row in result[version]:
                cells = [label, row["seed"], row["status"] if not row["error"] else f"{row['status']}：{row['error']}",
                         row["seconds"], row.get("sharpness", "—")]
                if scene.get("expected_text"):
                    cells.append("对" if row.get("text_ok") else "不对")
                if ask_model:
                    judged = "overall_yes" in row
                    cells += ["是" if row.get("overall_yes") else "否" if judged else "—",
                              row.get("details_yes", "—"), "有" if row.get("defect") else "没有" if judged else "—",
                              row.get("text_read") or "—"]
                cells += [f"{len(row['problems'])} 项" if row.get("problems") else "无", row["task"]]
                lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
        lines.append("")
        if ask_model and question_count:
            for version, label in VERSIONS:
                done = [row["details_yes"] for row in result[version] if "details_yes" in row]
                if done:
                    lines.append(f"- {label}：{len(done)} 张图平均做到 {sum(done) / len(done):.1f} / {question_count} 条细节")
            lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="简短版和结构化版提示词对比")
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--ask-model", action="store_true", help="让看图模型回答清单问题（收费）")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))

    results, tokens = [], 0
    with httpx.Client(base_url=args.base, timeout=600) as client:
        stored = client.get("/api/evaluations").json()["evaluations"]
        for scene in spec["scenes"]:
            result = {"scene": scene}
            for version, label in VERSIONS:
                result[version] = []
                for seed in spec["seeds"]:
                    task = generate(client, spec, scene, version, seed)
                    report = evaluate(client, task, scene, args.ask_model, stored)
                    row = row_of(task, report, len(scene.get("questions", [])))
                    tokens += row.get("tokens", 0)
                    result[version].append(row)
                    print(scene["name"], label, "seed", seed, row["status"], row.get("details_yes", ""), flush=True)
                result[f"{version}_spread"] = spread_of(client, result[version])
            results.append(result)
            write_record(spec, results, args.ask_model, args.out)  # 每做完一个场景就写一次，断了也留得下
    print(f"写好了：{args.out}。看图模型一共用了 {tokens} 个 token。")


if __name__ == "__main__":
    main()
