"""存在磁盘上的评测结果和人工判定：读、写、整批重评、整理成成绩表要的样子。

一个任务一个 JSON 文件，文件名就是任务号。接口（routes.py）和命令行（scripts/evaluate.py）都从这里读写。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from app.evaluation.runner import ModelJudge, evaluate_media
from app.evaluation.summary import Entry
from app.evaluation.text import OcrEngine
from app.tasks.models import Task


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")


JUDGED_GROUPS = ("adherence", "defects")  # 看图模型给的那几块结果


def evaluate_task_result(
    task: Task,
    *,
    expected_texts: list[str],
    rigid_subject: bool,
    ocr_engine: OcrEngine | None,
    model_judge: ModelJudge | None = None,
    checklist: list[str] | None = None,
) -> dict:
    report = evaluate_media(
        Path(task.result_path),
        input_image_path=Path(task.input_image_path) if task.input_image_path else None,
        expected_texts=expected_texts,
        rigid_subject=rigid_subject,
        ocr_engine=ocr_engine,
        model_judge=model_judge,
    )
    report["task_id"] = task.id
    # 记下这次是按什么条件评的，以后改了指标或及格线，能照原样重评一遍
    report["inputs"] = {
        "expected_texts": expected_texts,
        "rigid_subject": rigid_subject,
        "checklist": list(checklist or []),
    }
    return report


def judged_before(report: dict) -> ModelJudge | None:
    """整批重评时，看图模型上次给的回答原样带过来，不再调一次接口（那要再花一次钱）。"""
    kept = {group: report["metrics"][group] for group in JUDGED_GROUPS if report.get("metrics", {}).get(group)}
    return (lambda clip: kept) if kept else None


def inputs_of(report: dict) -> dict:
    """这份评测当初是按什么条件评的。早先存的结果没记，就从结果里反推。"""
    if "inputs" in report:
        return {"checklist": [], **report["inputs"]}
    text = report.get("metrics", {}).get("text") or {}
    given = report.get("text_targets_from") == "given"
    return {
        "expected_texts": [target["target"] for target in text.get("targets", [])] if given else [],
        "rigid_subject": any(check["metric"].startswith("consistency.rigid") for check in report.get("checks", [])),
        "checklist": [],
    }


def collect(
    evaluations_dir: Path,
    verdicts_dir: Path,
    get_task: Callable[[str], Task | None],
    model_labels: dict[str, str],
) -> tuple[list[Entry], list[tuple[dict, dict]]]:
    """返回（成绩表要的每条结果，同时有评测和人工判定的那些配对）。"""
    entries, pairs = [], []
    for path in sorted(evaluations_dir.glob("*.json")):
        task = get_task(path.stem)
        if task is None:
            continue  # 任务已经不在数据库里了，不知道是哪个型号的
        report = read_json(path)
        entries.append(Entry(task.id, model_labels.get(task.provider, task.provider), report))
        verdict_path = verdicts_dir / path.name
        if verdict_path.is_file():
            pairs.append((report, read_json(verdict_path)))
    return entries, pairs
