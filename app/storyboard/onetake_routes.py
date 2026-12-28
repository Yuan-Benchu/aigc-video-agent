"""「一次出完」的接口。规矩在 onetake.py，提示词怎么写在 onetake_writer.py，这里只管收话、存、把活儿放到后台。

  GET  /api/storyboards/{id}/onetake          现在的样子：每镜几秒、提示词和查出来的毛病、哪几个型号接得了、片子和切镜头核对
  PUT  /api/storyboards/{id}/onetake          改每镜几秒，改提示词。提示词要带上是照哪一版改的，那一版已经换掉了就不存
  POST /api/storyboards/{id}/onetake/prompt   让大模型写一份。马上返回，在后台写：刷新页面、断线回来都接着看得到，不用重写
  POST /api/storyboards/{id}/onetake/video    拿第一镜挑中的图当首帧，整条交给一个型号。和页面上看到的那一份对不上就不交

东西都存在项目的 onetake 这一格里。每次存都先把项目重读一遍，只改这一格：写提示词要几十秒，这期间别的镜头可能改过。
片子是任务系统里的一条普通任务，排队、下载、重启恢复、防重复扣，都用任务系统原有的。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request

from app.evaluation.media import MediaReadError
from app.intent.choose import FAKE_MODEL
from app.intent.claude import IntentError
from app.storyboard.onetake import (
    LONG_CHARACTERS, SHOT_SECONDS, check_prompt, compare_cuts, cut_times, find_cut_times, misfit, named_to_film, needed_characters,
    texts_on_screen, usual_seconds,
)
from app.storyboard.onetake_writer import CLAUDE_WRITER, DEEPSEEK_EFFORT, DEEPSEEK_WRITER, GPT_WRITER, SPARE, WAIT_SECONDS, Writer, claude_writer, gpt_writer, write_prompt
from app.storyboard.routes import _parse_generation, _run, _workflow
from app.storyboard.workflow import WorkflowError
from app.tasks.models import Capability, TaskStatus
from app.tasks.routes import model_to_json, submit_in_background, task_to_json

router = APIRouter(prefix="/api/storyboards")
logger = logging.getLogger("aigc")
CELL = "onetake"  # 项目里存这件事的那一格
NO_WRITER = "要让大模型写，得先在 .env 里填 DEEPSEEK_API_KEY、OPENAI_API_KEY 或 ANTHROPIC_API_KEY。也可以自己写好贴进来"
CUT_OFF = "写到一半平台重启了，再点一次就好。"
REPLACED = "这份提示词在别的页面换过了，没有存，免得盖掉那一份。"
MOVED = "秒数、提示词或者首帧在别的页面改过了，没有交，也没有扣。卡片已经换成最新的，看一眼再点。"


# ---- 读和存 ----


def _keep(state, project_id: str, **changes) -> dict:
    """先重读再存，只改自己这一格。"""
    workflow = state.storyboard_workflow
    project = workflow.require(project_id)
    project[CELL] = {**project.get(CELL, {}), **changes}
    workflow._store.save(project)
    return project


def _models(state) -> list[dict]:
    """能从一张图出视频的型号。"""
    listed = map(model_to_json, state.model_listings)
    return [model for model in listed if any(item["value"] == Capability.IMAGE_TO_VIDEO.value for item in model["capabilities"])]


def _why_not(model: dict, total: int, length: int) -> str:
    """这个型号为什么接不了。本机演示不看秒数和字数，留着它，没连账号也能把流程走一遍。"""
    return "" if model["id"] == FAKE_MODEL else misfit(model, total, length)


def _longest(models: list[dict]) -> int:
    """现有的型号里，收得下长提示词的一次最多出几秒。"""
    return max((total for total in range(1, 61) if any(not misfit(model, total, needed_characters(total)) for model in models)), default=15)


def _seconds(state, project: dict) -> list[int]:
    """每一镜几秒：人定过就用他的，镜头数变了就不算数。"""
    kept = project.get(CELL, {}).get("seconds") or []
    return kept if len(kept) == len(project["shots"]) else usual_seconds(project, _longest(_models(state)))


def _basis(project: dict) -> dict:
    """提示词是照着什么写的。后来这几样改过，页面上要提醒。"""
    return {
        "frame": project["shots"][0]["selected"], "look": [project["subject"], project["style"]],
        "shots": [[shot["scene"], shot["motion"]] for shot in project["shots"]],
    }


def _mark(thing) -> str:
    """一份东西的指纹。同一个项目可以开两个标签页：页面把它看到的那份的指纹带回来，一比就知道后来换过没有。"""
    return hashlib.sha256(json.dumps(thing, ensure_ascii=False).encode()).hexdigest()[:16] if thing else ""


def _order_mark(project: dict, seconds: list[int]) -> str:
    """这一单交的是什么：每镜几秒、提示词、首帧。少一样对不上，人点头的就不是真交出去的那一条，扣的积分也不一样。"""
    return _mark([seconds, project.get(CELL, {}).get("prompt", ""), project["shots"][0]["selected"]])


def _out_of_date(project: dict, cell: dict) -> str:
    before, now = cell.get("basis"), _basis(project)
    if not before or before == now:
        return ""
    if before["frame"] != now["frame"]:
        return "首帧换过了，这份提示词是照上一张写的，再写一遍才对得上。"
    return "镜头或者外观的文字改过了，这份提示词还是照改之前的写的。"


def _view(state, project: dict) -> dict:
    cell, seconds, models = project.get(CELL, {}), _seconds(state, project), _models(state)
    prompt, total, frame = cell.get("prompt", ""), sum(seconds), project["shots"][0]["selected"]
    length = len(prompt) or round(needed_characters(total) * SPARE)  # 还没写的时候，照要写的长度估
    writing = cell.get("writing")
    if writing and writing["status"] == "running" and not _running(state, _writing_name(project["id"])):
        writing = {**writing, "status": "failed", "error": CUT_OFF}
    videos = [(video, state.task_store.get(video["task_id"])) for video in cell.get("videos", [])]
    return {
        "seconds": seconds, "total": total, "cuts": cut_times(seconds), "seconds_options": list(SHOT_SECONDS), "longest": _longest(models),
        "first_frame": task_to_json(task) if frame and (task := state.task_store.get(frame)) else None,
        "prompt": prompt, "needed": needed_characters(total), "prompt_mark": _mark(prompt), "order_mark": _order_mark(project, seconds),
        "changed": bool(prompt) and prompt != cell.get("draft"),  # 和大模型写的那一版不一样。它没写成过、人自己贴的，也算
        "check": check_prompt(prompt, seconds, named_to_film(project)) if prompt else None,
        "out_of_date": _out_of_date(project, cell) if prompt else "", "texts": texts_on_screen(project),
        "writing": writing, "can_write": bool(_writers(state)), "no_writer": NO_WRITER,
        "models": [{"id": model["id"], "why_not": _why_not(model, total, length)} for model in models],
        "videos": [{**video, "task": task_to_json(task)} for video, task in videos if task],
    }


# ---- 放到后台的活儿 ----


def _running(state, name: str) -> bool:
    """看的是内存里的活儿，不是文件：写到一半平台重启的话，文件上还写着「正在写」，活儿已经没了。"""
    return any(job.get_name() == name and not job.done() for job in state.background_jobs)


def _in_background(state, name: str, job) -> None:
    task = asyncio.create_task(job, name=name)
    state.background_jobs.add(task)
    task.add_done_callback(state.background_jobs.discard)


def _writing_name(project_id: str) -> str:
    return f"onetake:{project_id}"


def _writers(state) -> list[Writer]:
    """填了密钥的几家。便宜又过关的排前面，它没写成就换下一家（docs/onetake）。填了不止一家，每家就只问一次，不让人干等。"""
    filled = [client for client in (state.deepseek_client, state.gpt_client, state.intent_client) if client is not None]
    retries = 0 if len(filled) > 1 else 1
    writers = []
    if state.deepseek_client is not None:
        writers.append(gpt_writer(state.deepseek_client.with_options(timeout=WAIT_SECONDS, max_retries=retries), DEEPSEEK_WRITER, DEEPSEEK_EFFORT))
    if state.gpt_client is not None:
        writers.append(gpt_writer(state.gpt_client.with_options(timeout=WAIT_SECONDS, max_retries=retries), GPT_WRITER))
    if state.intent_client is not None:
        writers.append(claude_writer(state.intent_client.with_options(timeout=WAIT_SECONDS, max_retries=retries), CLAUDE_WRITER))
    return writers


def _roof(models: list[dict], total: int) -> int:
    """最多写多少字：接得了的型号里，上限最小的那个也收得下。上限比要写的还少的不算，反正交不给它。"""
    limits = [model["prompt_limit"] for model in models if not misfit(model, total, round(needed_characters(total) * SPARE))]
    return min(limits, default=LONG_CHARACTERS * 2)


async def _write(state, project: dict, seconds: list[int], frame: Path, started: dict) -> None:
    def note(words: str) -> None:
        _keep(state, project["id"], writing={**started, "words": words})

    try:
        written = await write_prompt(project, seconds, frame, _writers(state), roof=_roof(_models(state), sum(seconds)), note=note)
    except Exception as error:  # 后台跑的，出错要让页面看得到，不能一直停在「正在写」
        if not isinstance(error, IntentError):
            logger.exception("写提示词出错")
        _keep(state, project["id"], writing={**started, "status": "failed", "error": str(error) or type(error).__name__})
        return
    done = {
        "status": "done", "took": round(time.time() - started["at"], 1), "calls": len(written["calls"]),
        "models": list(dict.fromkeys(call["model"] for call in written["calls"])),
        "tokens": sum(sum(call["usage"].values()) for call in written["calls"]),
    }
    _keep(state, project["id"], seconds=seconds, prompt=written["prompt"], draft=written["prompt"], basis=_basis(project), writing={**started, **done})


async def _count_cuts(state, project_id: str, task_id: str) -> None:
    """片子出来了，数它切了几刀，和交的时候的计划比。在本机数，不调模型。"""
    videos = state.storyboard_workflow.require(project_id)[CELL]["videos"]
    planned = cut_times(next(video["seconds"] for video in videos if video["task_id"] == task_id))
    try:
        async with state.evaluation_lock:  # 解视频很吃 CPU，和评测排同一条队
            found = compare_cuts(planned, await asyncio.to_thread(find_cut_times, Path(state.task_store.get(task_id).result_path)))
    except Exception as error:  # 不接住的话，页面会一直停在「正在数」，每看一次还重数一遍
        if not isinstance(error, (MediaReadError, OSError)):
            logger.exception("数切镜头出错")
        found = {"words": f"切镜头没数成：{error}", "passed": None}
    videos = state.storyboard_workflow.require(project_id)[CELL]["videos"]  # 数的那几秒里可能又交了一条，重读一遍再改
    _keep(state, project_id, videos=[{**video, "cut_check": found} if video["task_id"] == task_id else video for video in videos])


def _count_new_clips(state, project: dict) -> None:
    for video in project.get(CELL, {}).get("videos", []):
        name, task = f"onetake-cuts:{video['task_id']}", state.task_store.get(video["task_id"])
        if "cut_check" not in video and task and task.status is TaskStatus.SUCCEEDED and not _running(state, name):
            _in_background(state, name, _count_cuts(state, project["id"], task.id))


# ---- 接口 ----


def _answer(request: Request, project: dict, **more) -> dict:
    return {"onetake": _view(request.app.state, project), **more}


def _require(request: Request, project_id: str) -> dict:
    return _run(request, lambda: _workflow(request).require(project_id))


@router.get("/{project_id}/onetake")
async def read_onetake(project_id: str, request: Request) -> dict:
    project = _require(request, project_id)
    _count_new_clips(request.app.state, project)
    return _answer(request, project)


def _parse_seconds(raw: str, project: dict, longest: int) -> list[int]:
    try:
        seconds = json.loads(raw)
    except json.JSONDecodeError:
        seconds = None
    if not isinstance(seconds, list) or len(seconds) != len(project["shots"]) or any(one not in SHOT_SECONDS for one in seconds):
        raise WorkflowError(f"每一镜都要写几秒，{SHOT_SECONDS[0]} 到 {SHOT_SECONDS[-1]} 的整数")
    if sum(seconds) > longest:
        raise WorkflowError(f"加起来 {sum(seconds)} 秒，现有的型号一次最多出 {longest} 秒")
    return seconds


@router.put("/{project_id}/onetake")
async def edit_onetake(
    project_id: str, request: Request, seconds: str | None = Form(None), prompt: str = Form(""),
    replaces: str = Form(""),  # 提示词是照哪一版改的，那一版的 prompt_mark。原来没有提示词的不用带
) -> dict:
    """每镜几秒、提示词，给哪样改哪样。"""
    state, project = request.app.state, _require(request, project_id)
    if _running(state, _writing_name(project_id)):
        raise HTTPException(status_code=409, detail="提示词正在写，写完再改")
    changes = {}
    if seconds is not None:
        changes["seconds"] = _run(request, lambda: _parse_seconds(seconds, project, _longest(_models(state))))
    if "prompt" in await request.form():  # 清空了也是改。只看参数分不出来：空的和没给，到这里都是空字符串
        changes["prompt"] = prompt.replace("\r\n", "\n").strip()  # 网页的表单会把换行变成两个字符，一万字的稿子能凭空多出两三百字
        kept = project.get(CELL, {}).get("prompt", "")
        if replaces != _mark(kept) and changes["prompt"] != kept:  # 已经存成这样的，是回音丢了又点了一次
            raise HTTPException(status_code=409, detail=REPLACED)
    return _answer(request, _keep(state, project_id, **changes))


@router.post("/{project_id}/onetake/prompt")
async def write_onetake(project_id: str, request: Request, request_id: str = Form(...)) -> dict:
    """写要几十秒，所以放到后台，这里马上返回。正在写的时候再点、同一次点击因为断网又发一遍，都不会再问一次大模型。"""
    state, project = request.app.state, _require(request, project_id)
    before = project.get(CELL, {}).get("writing") or {}
    if _running(state, _writing_name(project_id)) or before.get("request_id") == request_id:
        return _answer(request, project)
    if not _writers(state):
        raise HTTPException(status_code=400, detail=NO_WRITER)
    chosen = project["shots"][0]["selected"]
    if not chosen:
        raise HTTPException(status_code=400, detail="先给镜头 1 挑一张图。它是首帧，提示词要照着它写")
    _run(request, lambda: _workflow(request)._first_frame_of(chosen))  # 图文件不见了的，现在就说
    frame = Path(state.task_store.get(chosen).result_path)
    started = {"request_id": request_id, "status": "running", "at": time.time(), "words": "正在开始…"}
    project = _keep(state, project_id, writing=started)
    _in_background(state, _writing_name(project_id), _write(state, project, _seconds(state, project), frame, started))
    return _answer(request, project)


def _start_video(request: Request, project: dict, model: str, params: dict, request_id: str, order_mark: str) -> tuple[dict, str | None]:
    """返回（项目，新建的任务号；重复请求时是 None）。"""
    state, cell, seconds = request.app.state, project.get(CELL, {}), _seconds(request.app.state, project)
    prompt, total = cell.get("prompt", ""), sum(seconds)
    if order_mark != _order_mark(project, seconds):
        raise HTTPException(status_code=409, detail=MOVED)
    if not prompt:
        raise WorkflowError("还没有提示词，先写一份")
    if stops := [fault["words"] for fault in check_prompt(prompt, seconds)["faults"] if fault["stops"]]:
        raise WorkflowError(f"提示词还不能交：{''.join(stops)}")
    if not project["shots"][0]["selected"]:
        raise WorkflowError("先给镜头 1 挑一张图，它是首帧")
    chosen = next((one for one in _models(state) if one["id"] == model), None)
    if chosen and (reason := _why_not(chosen, total, len(prompt))):
        others = "、".join(one["label"].split("（")[0] for one in _models(state) if one["id"] != FAKE_MODEL and not _why_not(one, total, len(prompt)))
        raise WorkflowError(
            f"{chosen['label'].split('（')[0]}接不了这一条：{reason}，这一条是 {total} 秒、{len(prompt):,} 字。没有交，也没动你的字。"
            + (f"接得了的有：{others}。" if others else "")
        )
    timed = bool(chosen) and any(field["name"] == "duration" for item in chosen["capabilities"] if item["value"] == "i2v" for field in item["params"])
    task, created = state.task_service.create_task(
        model=model, capability=Capability.IMAGE_TO_VIDEO, prompt=prompt, seed=None,
        params={**params, **({"duration": total} if timed else {})},  # 几秒由每一镜加起来定，不听页面另外传的
        input_image=_workflow(request)._first_frame_of(project["shots"][0]["selected"]), request_id=request_id, scene=project.get("scene", ""),
    )
    videos = cell.get("videos", [])
    if task.id not in [video["task_id"] for video in videos]:
        videos = [*videos, {"task_id": task.id, "seconds": seconds}]  # 记下交的时候每镜几秒：后来改了秒数，核对还照当时的
    return _keep(state, project["id"], videos=videos), task.id if created else None


@router.post("/{project_id}/onetake/video")
async def start_onetake_video(
    project_id: str, request: Request, model: str = Form(...), request_id: str = Form(...), params: str = Form("{}"),
    order_mark: str = Form(...),  # 人点头时看到的那一份的指纹。要扣积分，所以必须带
) -> dict:
    _, parsed = _parse_generation("", params)
    project, new_task_id = _run(request, lambda: _start_video(request, _workflow(request).require(project_id), model, parsed, request_id, order_mark))
    if new_task_id:
        submit_in_background(request.app, new_task_id)
    return _answer(request, project, created=bool(new_task_id))
