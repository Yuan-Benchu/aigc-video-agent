"""「挑最好的一条」的接口。

  POST /api/creative/people         选中的几条是卖给谁的：大模型先推一到两群人，回来给人改
  POST /api/creative                开始挑：拆素材、过及格线、两两比、排名次，在后台跑
  GET  /api/creative                以前挑过的每一次，和「第一名说中了几次」
  GET  /api/creative/{id}/looks/{task_id}.jpg   给看图模型看的那张拼图，核对特征表时用
  POST /api/creative/{id}/numbers   投出去以后，填一群人里每一条的展示、点击、下单

一次挑片存一个文件（data/creative/<编号>.json）。拆好的素材另存在 looks 文件夹，下次直接用。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import FileResponse

from app.creative.ask import QUICK, Meter
from app.creative.people import clean_people, think_of_people
from app.creative.pick import FEWEST, MOST, Bench, Creative, pick
from app.creative.ranking import most_matches
from app.creative.results import InvalidNumbers, clean_numbers, reconcile, track_record
from app.evaluation.records import inputs_of, read_folder, read_json, write_json
from app.evaluation.text import build_rapidocr_engine
from app.intent.brains import Brain, auto_brains
from app.intent.claude import IntentError
from app.tasks.models import Task

router = APIRouter(prefix="/api/creative")
logger = logging.getLogger("aigc")
SHOWN_BEFORE = 12  # 页面上翻得到最近几次
INTERRUPTED = "比到一半平台重启了，再点一次。拆好的、比过的都存着，不用重来。"


def _brains(state) -> list[Brain]:
    return [brain for brain in auto_brains(state) if brain.id in QUICK]


def _tasks(state, task_ids: str) -> list[Task]:
    """选中的几条。没出成的、文件不在了的，当场说是哪一条。"""
    wanted = list(dict.fromkeys(part for part in task_ids.replace(",", " ").split() if part))
    if not FEWEST <= len(wanted) <= MOST:
        raise HTTPException(status_code=400, detail=f"选 {FEWEST} 到 {MOST} 条，才好比出高下")
    tasks = [state.task_store.get(task_id) for task_id in wanted]
    if missing := sum(task is None or not task.result_path or not Path(task.result_path).is_file() for task in tasks):
        raise HTTPException(status_code=404, detail=f"有 {missing} 条找不到成品，去掉它再选")
    return tasks


def _creative(state, task: Task) -> Creative:
    report = state.evaluations_dir / f"{task.id}.json"
    given = inputs_of(read_json(report))["expected_texts"] if report.is_file() else []
    image = Path(task.input_image_path) if task.input_image_path and Path(task.input_image_path).is_file() else None
    return Creative(task.id, Path(task.result_path), task.prompt, tuple(given), image)


def _file(state, pick_id: str) -> Path:
    path = state.creative_dir / f"{pick_id}.json"
    if not pick_id.isalnum() or not path.is_file():
        raise HTTPException(status_code=404, detail="没有这一次挑片")
    return path


def _job_name(pick_id: str) -> str:
    return f"creative:{pick_id}"


def _is_running(state, pick_id: str) -> bool:
    """看内存里的活儿，不看文件：跑到一半平台重启的话，文件上还写着「在跑」，活儿已经没了。"""
    return any(job.get_name() == _job_name(pick_id) and not job.done() for job in state.background_jobs)


def _same_pick(state, record: dict) -> dict | None:
    """同一批素材、同一群人、同样的「不淘汰」，最近一次挑到哪了。"""
    same = [
        old for old in read_folder(state.creative_dir).values()
        if all(old.get(key) == record[key] for key in ("task_ids", "people", "keep"))
    ]
    return max(same, key=lambda old: old["at"], default=None)


def _for_page(state, record: dict) -> dict:
    """现算的两样：对账的结果；断在半路的改成没跑完。比过的那几对是接着挑时用的，不给页面。"""
    record = {key: value for key, value in record.items() if key != "compared"}
    if record["status"] == "running" and not _is_running(state, record["id"]):
        record = {**record, "status": "failed", "error": INTERRUPTED}
    checks = [
        reconcile(ranking["order"], ranking["matches"], record["numbers"].get(str(index), {}))
        for index, ranking in enumerate(record.get("rankings", []))
    ]
    return {**record, "checks": checks}


async def _run(state, record: dict, tasks: list[Task]) -> None:
    meter, compared, writing = Meter(), dict(record["compared"]), threading.Lock()

    def save(**changes) -> None:
        with writing:  # 几条线程都会来报进度，一个一个写
            record.update(calls=meter.calls, usd=round(meter.usd, 4), compared=dict(compared), **changes)
            write_json(state.creative_dir / f"{record['id']}.json", record)

    try:
        if state.ocr_engine is None:
            async with state.evaluation_lock:
                state.ocr_engine = state.ocr_engine or await asyncio.to_thread(build_rapidocr_engine)
        bench = Bench(_brains(state), state.ocr_engine, state.creative_dir / "looks", meter, state.evaluation_lock, lambda progress: save(progress=progress), compared)
        result = await pick([_creative(state, task) for task in tasks], record["people"], bench, tuple(record["keep"]))
        compared.clear()  # 挑完了，每一对都在名次里，不用再留一份
        save(**result, status="done", finished_at=time.time())
    except IntentError as error:  # 大模型没答成：原因是写给人看的，再点一次接着来
        logger.warning("挑片停下了：%s", error)
        save(status="failed", error=str(error))
    except Exception as error:  # 后台跑的，出错要让页面看得到，不能一直停在「正在比」
        logger.exception("挑片出错")
        save(status="failed", error=str(error) or type(error).__name__)


@router.post("/people")
async def suggest_people(request: Request, task_ids: str = Form(...), product: str = Form("")) -> dict:
    state = request.app.state
    tasks = _tasks(state, task_ids)
    meter = Meter()
    try:
        thought = await asyncio.to_thread(think_of_people, _brains(state), product, [task.prompt for task in tasks], meter)
    except IntentError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {**thought, "usd": round(meter.usd, 4), "most_matches": most_matches(len(tasks))}


@router.post("")
async def start_pick(request: Request, task_ids: str = Form(...), product: str = Form(""), people: str = Form(...), keep: str = Form("")) -> dict:
    """people 是 [{who, cares, fears, when}] 的 JSON。keep 是人说了「不淘汰」的任务号。"""
    state = request.app.state
    tasks = _tasks(state, task_ids)
    try:
        groups = clean_people(json.loads(people))
    except (ValueError, AttributeError, TypeError) as error:
        raise HTTPException(status_code=400, detail="人群的格式不对") from error
    if not groups:
        raise HTTPException(status_code=400, detail="先写清楚给谁看、他在乎什么")
    record = {
        "id": uuid.uuid4().hex, "at": time.time(), "status": "running", "error": "", "product": product.strip(), "people": groups,
        "task_ids": [task.id for task in tasks], "files": {task.id: f"/files/{Path(task.result_path).name}" for task in tasks}, "keep": keep.replace(",", " ").split(), "progress": {"step": "look", "done": 0, "total": len(tasks)},
        "creatives": {}, "rankings": [], "numbers": {}, "most_matches": most_matches(len(tasks)), "calls": 0, "usd": 0.0, "compared": {},
    }
    if before := _same_pick(state, record):
        if _is_running(state, before["id"]):  # 连点了两下，或者两个标签页都点了：还是那一次，不再花一份钱
            return {"pick": _for_page(state, before)}
        if before["status"] != "done":
            record["compared"] = before.get("compared", {})
    write_json(state.creative_dir / f"{record['id']}.json", record)
    job = asyncio.create_task(_run(state, record, tasks), name=_job_name(record["id"]))
    state.background_jobs.add(job)
    job.add_done_callback(state.background_jobs.discard)
    return {"pick": _for_page(state, record)}


@router.get("")
async def list_picks(request: Request) -> dict:
    state = request.app.state
    records = [_for_page(state, record) for record in read_folder(state.creative_dir).values()]
    checks = [check for record in records for check in record["checks"] if check]
    newest = sorted(records, key=lambda record: -record["at"])[:SHOWN_BEFORE]
    return {"picks": newest, "track_record": track_record(checks),
            "order_track_record": track_record([check["orders"] for check in checks]),
            "compared_groups": len(checks), "fewest": FEWEST, "most": MOST}


@router.get("/{pick_id}/looks/{task_id}.jpg")
async def read_sheet(pick_id: str, task_id: str, request: Request) -> FileResponse:
    record = read_json(_file(request.app.state, pick_id))
    path = request.app.state.creative_dir / "looks" / f"{task_id}.jpg"
    if task_id not in record["task_ids"] or not path.is_file():
        raise HTTPException(status_code=404, detail="没有这张拼图")
    return FileResponse(path)


@router.post("/{pick_id}/numbers")
async def save_numbers(pick_id: str, request: Request, group: int = Form(0), numbers: str = Form(...)) -> dict:
    """group 是第几群人（从 0 数）。numbers 是 {任务号: {shown, clicks, orders}} 的 JSON。"""
    state = request.app.state
    path = _file(state, pick_id)
    record = read_json(path)
    if not 0 <= group < len(record["rankings"]):
        raise HTTPException(status_code=400, detail="没有这群人")
    try:
        given = clean_numbers({side: row for side, row in json.loads(numbers).items() if side in record["task_ids"]})
    except InvalidNumbers as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (ValueError, AttributeError) as error:
        raise HTTPException(status_code=400, detail="数据的格式不对") from error
    record["numbers"][str(group)] = given
    write_json(path, record)
    return {"pick": _for_page(state, record)}
