"""评测的接口：给一个已经生成完的任务打分，分数存成文件，下次直接读。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request

from app.evaluation.media import MediaReadError
from app.evaluation.runner import evaluate_media
from app.evaluation.text import build_rapidocr_engine
from app.evaluation.thresholds import ThresholdsError

router = APIRouter(prefix="/api")

TEXT_SEPARATORS = ",，\n"


def split_expected_texts(raw: str) -> list[str]:
    """页面上填的「应该出现的字」，用逗号或换行隔开多串。"""
    for separator in TEXT_SEPARATORS:
        raw = raw.replace(separator, "\n")
    return [part.strip() for part in raw.split("\n") if part.strip()]


def _report_path(request: Request, task_id: str) -> Path:
    return request.app.state.evaluations_dir / f"{task_id}.json"


@router.post("/tasks/{task_id}/evaluation")
async def evaluate_task(
    task_id: str,
    request: Request,
    expected_text: str = Form(""),
    rigid_subject: bool = Form(False),
) -> dict:
    task = request.app.state.task_store.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="没有这个任务")
    if not task.result_path:
        raise HTTPException(status_code=409, detail="这个任务还没有生成结果，评测不了")

    state = request.app.state
    # 评测很吃 CPU：一次只跑一个，并且放到线程里跑，不堵住别的请求
    async with state.evaluation_lock:
        if state.ocr_engine is None:
            state.ocr_engine = await asyncio.to_thread(build_rapidocr_engine)
        try:
            report = await asyncio.to_thread(
                evaluate_media,
                Path(task.result_path),
                input_image_path=Path(task.input_image_path) if task.input_image_path else None,
                expected_texts=split_expected_texts(expected_text),
                rigid_subject=rigid_subject,
                ocr_engine=state.ocr_engine,
            )
        except MediaReadError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ThresholdsError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error

    report["task_id"] = task_id
    path = _report_path(request, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"evaluation": report}


@router.get("/tasks/{task_id}/evaluation")
def read_evaluation(task_id: str, request: Request) -> dict:
    path = _report_path(request, task_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="这个任务还没评测过")
    return {"evaluation": json.loads(path.read_text(encoding="utf-8"))}
