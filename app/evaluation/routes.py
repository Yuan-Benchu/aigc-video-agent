"""评测的接口：给生成完的任务打分、记人工判定、把所有结果汇总成成绩表。

分数和人工判定都存成文件（一个任务一个 JSON），下次直接读。
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request

from app.evaluation.adherence import DEFAULT_JUDGE_MODEL, AdherenceError, calls_needed, look_with_model
from app.evaluation.diversity import PURPOSES, judge_diversity, measure_diversity
from app.evaluation.human import InvalidVerdict, make_verdict, measure_agreement, suggest_lines
from app.evaluation.media import MediaReadError, read_clip
from app.evaluation.records import collect, evaluate_task_result, read_json, write_json
from app.evaluation.summary import DIMENSIONS, summarize, with_dimensions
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


def _verdict_path(request: Request, task_id: str) -> Path:
    return request.app.state.verdicts_dir / f"{task_id}.json"


def _require_task(request: Request, task_id: str):
    task = request.app.state.task_store.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="没有这个任务")
    return task


@router.post("/tasks/{task_id}/evaluation")
async def evaluate_task(
    task_id: str,
    request: Request,
    expected_text: str = Form(""),
    rigid_subject: bool = Form(False),
    ask_model: bool = Form(False),
    checklist: str = Form(""),
) -> dict:
    """ask_model：要不要让看图模型判「照没照提示词做、有没有画坏」。这一步调接口、要花钱，所以默认不做。"""
    task = _require_task(request, task_id)
    if not task.result_path:
        raise HTTPException(status_code=409, detail="这个任务还没有生成结果，评测不了")

    state = request.app.state
    expected_texts = split_expected_texts(expected_text)
    questions = [line.strip() for line in checklist.splitlines() if line.strip()]
    judge = None
    if ask_model:
        if not state.judge_api_key:
            raise HTTPException(status_code=400, detail="要让看图模型来判，得先在 .env 里填 SILICONFLOW_API_KEY")

        def judge(clip):
            return look_with_model(
                clip,
                task.prompt,
                api_key=state.judge_api_key,
                checklist=questions,
                read_text=bool(expected_texts),  # 指定了要查的字，就顺便让它也读一遍，给人对照
                transport=state.judge_transport,
            )

    # 评测很吃 CPU：一次只跑一个，并且放到线程里跑，不堵住别的请求
    async with state.evaluation_lock:
        if state.ocr_engine is None:
            state.ocr_engine = await asyncio.to_thread(build_rapidocr_engine)
        try:
            report = await asyncio.to_thread(
                evaluate_task_result,
                task,
                expected_texts=expected_texts,
                rigid_subject=rigid_subject,
                ocr_engine=state.ocr_engine,
                model_judge=judge,
                checklist=questions,
            )
        except AdherenceError as error:
            raise HTTPException(status_code=502, detail=f"看图模型没判成：{error}") from error
        except MediaReadError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ThresholdsError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error

    write_json(_report_path(request, task_id), report)
    return {"evaluation": with_dimensions(report)}


@router.get("/tasks/{task_id}/evaluation")
def read_evaluation(task_id: str, request: Request) -> dict:
    path = _report_path(request, task_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="这个任务还没评测过")
    return {"evaluation": with_dimensions(read_json(path))}


@router.post("/tasks/{task_id}/verdict")
def save_verdict(
    task_id: str,
    request: Request,
    good: bool = Form(...),
    problems: str = Form(""),
    note: str = Form(""),
) -> dict:
    """人工判定：这条结果好不好，不好是哪方面不好。同一个任务再判一次会盖掉上一次。"""
    task = _require_task(request, task_id)
    if not task.result_path:
        raise HTTPException(status_code=409, detail="这个任务还没有生成结果，判不了")
    try:
        verdict = make_verdict(
            task_id, good=good, problems=split_expected_texts(problems), note=note, at=time.time()
        )
    except InvalidVerdict as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    write_json(_verdict_path(request, task_id), verdict)
    return {"verdict": verdict}


def _dimension_list() -> list[dict]:
    return [{"key": key, "label": label} for key, label, _ in DIMENSIONS]


@router.get("/evaluations")
def list_evaluations(request: Request) -> dict:
    """以前评过的全部结果。页面一打开就读它，刷新以后评测结果还在。"""
    directory: Path = request.app.state.evaluations_dir
    reports = {path.stem: with_dimensions(read_json(path)) for path in sorted(directory.glob("*.json"))}
    return {"evaluations": reports, "dimensions": _dimension_list()}


@router.post("/evaluations/diversity")
def compare_results(request: Request, task_ids: str = Form(...), purpose: str = Form("explore")) -> dict:
    """一批结果互相差多少。purpose 说这批结果拿来干什么：explore 是出几张来挑，keep 是要接在一起。"""
    if purpose not in PURPOSES:
        raise HTTPException(status_code=400, detail=f"用途只能是 {' 或 '.join(PURPOSES)}")
    tasks = [_require_task(request, task_id) for task_id in dict.fromkeys(split_expected_texts(task_ids))]
    done = [task for task in tasks if task.result_path]
    if len(done) < 2:
        raise HTTPException(status_code=400, detail="至少要两个已经生成完的任务，才谈得上互相差多少")
    try:
        report = measure_diversity({task.id: read_clip(Path(task.result_path)) for task in done})
    except MediaReadError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"diversity": report, "judgement": judge_diversity(report, purpose)}


@router.get("/evaluations/model-judge")
def describe_model_judge(request: Request) -> dict:
    """页面上要先告诉人：看图模型能不能用、问一次要调几回。"""
    return {
        "available": bool(request.app.state.judge_api_key),
        "model": DEFAULT_JUDGE_MODEL,
        "calls": calls_needed(0),  # 图和视频一样；每多一条清单问题加 1 次，要查字再加 1 次
    }


@router.get("/verdicts")
def list_verdicts(request: Request) -> dict:
    directory: Path = request.app.state.verdicts_dir
    verdicts = {path.stem: read_json(path) for path in sorted(directory.glob("*.json"))}
    return {"verdicts": verdicts, "dimensions": _dimension_list()}


@router.get("/evaluations/summary")
def read_summary(request: Request) -> dict:
    """成绩表：按型号汇总所有评过的任务；有人工判定的，再给出评测和人工对不对得上。"""
    state = request.app.state
    labels = {listing.provider.name: listing.provider.label for listing in state.model_listings}
    entries, pairs = collect(state.evaluations_dir, state.verdicts_dir, state.task_store.get, labels)
    return {
        "dimensions": _dimension_list(),
        "models": summarize(entries),
        "agreement": measure_agreement(pairs) if pairs else None,
        "line_suggestions": suggest_lines(pairs),
    }
