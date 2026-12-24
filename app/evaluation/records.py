"""存在磁盘上的评测结果和人工判定：读、写、整批重评、整理成成绩表要的样子。

一个任务一个 JSON 文件，文件名就是任务号。接口（routes.py）和命令行（scripts/evaluate.py）都从这里读写。
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from app.evaluation.runner import ModelJudge, evaluate_media
from app.evaluation.summary import Entry
from app.evaluation.text import OcrEngine
from app.tasks.models import Task

logger = logging.getLogger("aigc")
FILE_BUSY_TRIES = 200
FILE_BUSY_WAIT_SECONDS = 0.01


def _when_free(action: Callable):
    """Windows 上别人正开着这个文件时，换不掉也打不开，等几毫秒就好。"""
    for _ in range(FILE_BUSY_TRIES - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(FILE_BUSY_WAIT_SECONDS)
    return action()


def read_json(path: Path) -> dict:
    return json.loads(_when_free(lambda: path.read_text(encoding="utf-8")))


def read_folder(directory: Path) -> dict[str, dict]:
    """一个文件夹里的全部 JSON：{文件名: 内容}。坏了的那个跳过并记进日志，不能让一个文件拖垮整个页面。"""
    found = {}
    for path in sorted(directory.glob("*.json")):
        try:
            found[path.stem] = read_json(path)
        except ValueError:  # 老版本直接往文件里写，写到一半断电会留下半截
            logger.warning("这个文件坏了，跳过：%s", path)
    return found


def write_json(path: Path, content: dict) -> None:
    """先写临时文件再改名：写到一半断电，或者别处正好在读，都不会碰到半截文件。"""
    text = json.dumps(content, ensure_ascii=False, indent=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")  # 两处同时写，各写各的临时文件
    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())  # 真的落到硬盘上再改名，不然断电后可能是个空文件
        _when_free(lambda: os.replace(temporary_path, path))
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


JUDGED_GROUPS = ("adherence", "defects")  # 看图模型给的那几块结果
SHOT_TITLE = re.compile(r"^镜头[一二三四五六七八九十\d]+\s*[（(]\s*\d", re.MULTILINE)  # 「镜头二（3–6 秒）」。写了两个以上，就是让型号自己切的片子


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
        one_shot=len(SHOT_TITLE.findall(task.prompt)) < 2,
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
    entries, pairs, verdicts = [], [], read_folder(verdicts_dir)
    for task_id, report in read_folder(evaluations_dir).items():
        task = get_task(task_id)
        if task is None:
            continue  # 任务已经不在数据库里了，不知道是哪个型号的
        entries.append(Entry(task.id, model_labels.get(task.provider, task.provider), report))
        if task_id in verdicts:
            pairs.append((report, verdicts[task_id]))
    return entries, pairs
