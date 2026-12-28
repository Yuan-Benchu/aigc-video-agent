"""分镜工作流的接口。页面按顺序调：建项目 → 改文字 →（可选）先定主角 → 出候选图 → 挑图 → 出视频。

  GET  /api/storyboards                              所有分镜项目
  POST /api/storyboards                              新建：大纲 +（可选）素材图，拆成镜头。让模型拆的放在后台，这里等它拆完
  GET  /api/storyboards/splits/{编号}                接着等：拆到一半刷新了页面，回来从这里拿
  DELETE /api/storyboards/splits/{编号}              人点了「停下来」：拆完也不建项目
  GET  /api/storyboards/{id}                         一个项目，连同每个镜头用到的任务现在的状态
  PUT  /api/storyboards/{id}                         改每镜都带的主体外观、画面风格
  PUT  /api/storyboards/{id}/shots/{n}               改一个镜头的画面、运动
  POST /api/storyboards/{id}/portraits               先定主角：照主体外观出几张定妆照（可选）
  POST /api/storyboards/{id}/portrait                挑一张定妆照，后面每一镜都照着它出；不带任务号就是不用了
  POST /api/storyboards/{id}/shots/{n}/candidates    给这个镜头出几张候选分镜图
  POST /api/storyboards/{id}/shots/{n}/advice        让看图模型给候选图提参考意见（可选）
  POST /api/storyboards/{id}/shots/{n}/select        挑一张
  POST /api/storyboards/{id}/shots/{n}/video         拿挑中的那张当首帧出视频
  POST /api/storyboards/{id}/film                    把每一镜最新的视频按顺序接成一条（在本机做，不调模型）
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile

from app.evaluation.adherence import AdherenceError, advise_on_candidate
from app.evaluation.diversity import judge_diversity, measure_diversity
from app.evaluation.media import MediaReadError, read_clip, read_image
from app.storyboard.planner import (
    NO_KEY, PlanError, image_prompt, parse_manual, plan as split_into_shots, portrait_prompt, video_prompt,
)
from app.intent.catalog import FILM_IDS
from app.intent.outline import tidy_named, title_of
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of
from app.storyboard.film import check_joins, read_ends
from app.storyboard.lossless import NO_FFMPEG, FilmError, NeedsRewrite
from app.storyboard.script import check_script, filmed_in
from app.storyboard.workflow import TITLE_LENGTH, StoryboardWorkflow, WorkflowError, latest_videos
from app.tasks.routes import _file_url, _read_upload, submit_in_background, task_to_json
from app.tasks.service import InvalidTaskInput, RequestIdConflict

router = APIRouter(prefix="/api/storyboards")


def _workflow(request: Request) -> StoryboardWorkflow:
    return request.app.state.storyboard_workflow


_SPREAD_MEMORY: dict[tuple[str, ...], dict | None] = {}  # 同一组候选图只量一次，页面每两秒来问一回


def _candidate_spread(tasks: list) -> dict | None:
    """这一镜出好的候选图互相差多少。出几张是为了挑，所以按「挑」的标准说话：差不多一个样就提醒。"""
    done = [task for task in tasks if task.result_path]
    key = tuple(task.id for task in done)
    if len(done) < 2:
        return None
    if key not in _SPREAD_MEMORY:
        try:
            report = measure_diversity({task.id: read_clip(Path(task.result_path)) for task in done})
            _SPREAD_MEMORY[key] = {**report, **judge_diversity(report, "explore")}
        except MediaReadError:
            _SPREAD_MEMORY[key] = None
    return _SPREAD_MEMORY[key]


_JOIN_MEMORY: dict[tuple[str, ...], list[dict]] = {}  # 同一组视频只量一次


def _joins(clips: list) -> list[dict]:
    """相邻两镜的视频接不接得上。clips 是（镜头号，视频任务），按镜头顺序。"""
    key = tuple(task.id for _, task in clips)
    if len(clips) < 2:
        return []
    if key not in _JOIN_MEMORY:
        try:
            _JOIN_MEMORY[key] = check_joins([(index, read_ends(Path(task.result_path))) for index, task in clips])
        except FilmError:
            _JOIN_MEMORY[key] = []
    return _JOIN_MEMORY[key]


def _film_view(project: dict, clips: list) -> dict | None:
    film = project.get("film")
    if not film:
        return None
    return {
        **{key: value for key, value in film.items() if key != "path"},
        "url": f"{_file_url(film['path'])}?v={int(film['made_at'])}",  # 重接以后文件名不变，带个版本号免得浏览器放旧的
        "stale": film["from_videos"] != [task.id for _, task in clips],  # 接完以后有镜头重出过、或者又多出了一镜
    }


def _portrait_note(project: dict, tasks: dict) -> str:
    """定妆照定了以后，又改过外观，或者有几镜挑中的图不是照它出的：对不上的地方说出来，重不重出由人定。"""
    chosen = tasks.get(project.get("portrait") or "")
    if chosen is None:
        return ""
    words = ""
    if project["subject"] and chosen.prompt != portrait_prompt(project).strip():
        words = "出这张以后，主体外观或画面风格又改过。要是和照片对不上了，再出一张换上。"
    others = [str(shot["index"]) for shot in project["shots"]
              if shot["selected"] and shot.get("drawn_from", {}).get(shot["selected"]) != chosen.id]
    return words + (f"镜头 {'、'.join(others)} 挑中的图不是照这张出的，主角会不一样，要重出一次。" if others else "")


def _view(request: Request, project: dict) -> dict:
    """给页面的样子：任务号换成任务现在的状态，再把两段真正发给模型的提示词也带上。"""
    tasks = _workflow(request).tasks_of(project)
    clips = latest_videos(project, tasks)

    def expand(task_ids: list[str]) -> list[dict]:
        return [task_to_json(tasks[task_id]) for task_id in task_ids if task_id in tasks]

    return {
        **{key: value for key, value in project.items() if key not in ("material_image_path", "film")},
        "material_image_url": _file_url(project["material_image_path"]),
        "portraits": expand(project.get("portraits", [])),
        "portrait_note": _portrait_note(project, tasks),
        "scene_label": label_of(project.get("scene", "")),
        "script_check": check_script(project["shots"], project.get("kind", ""), project["brief"], project.get("named"), project.get("checked", False)),
        "joins": _joins(clips),
        "join_note": "" if request.app.state.ffmpeg else NO_FFMPEG,
        "film": _film_view(project, clips),
        "shots": [
            {
                **shot,
                "named": filmed_in(shot, project.get("named", [])),
                "candidates": expand(shot["candidates"]),
                "videos": expand(shot["videos"]),
                "image_prompt": image_prompt(project, shot, like_portrait=bool(project.get("portrait"))),
                "video_prompt": video_prompt(shot),
                "candidate_spread": _candidate_spread([tasks[task_id] for task_id in shot["candidates"] if task_id in tasks]),
            }
            for shot in project["shots"]
        ],
    }


def _run(request: Request, action):
    """规则不允许的操作统一变成页面看得懂的出错说明。"""
    try:
        return action()
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这个分镜项目") from error
    except (WorkflowError, InvalidTaskInput) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RequestIdConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _parse_generation(seed: str, params: str) -> tuple[int | None, dict]:
    try:
        parsed_seed = int(seed) if seed.strip() else None
        parsed_params = json.loads(params)
    except (ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"输入格式不对：{error}") from error
    if not isinstance(parsed_params, dict):
        raise HTTPException(status_code=400, detail="params 必须是一个 JSON 对象")
    return parsed_seed, parsed_params


def _parse_named(raw: str) -> list[str]:
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        items = None
    if not isinstance(items, list):
        raise HTTPException(status_code=400, detail="点名清单必须是一个 JSON 数组")
    return tidy_named(items)


def _can_plan(state) -> bool:
    """会拆镜头的几家里，有没有哪一家填了密钥。"""
    return bool(state.judge_api_key) or state.deepseek_client is not None or state.gpt_client is not None or state.intent_client is not None


@router.get("")
async def list_storyboards(request: Request) -> dict:
    projects = _workflow(request).list_projects()
    return {
        "storyboards": [
            {"id": project["id"], "title": project["title"], "shots": len(project["shots"]), "created_at": project["created_at"]}
            for project in projects
        ],
        "splitting": list({  # 同一次活可能有两个编号（点了又点），只说一遍
            split["key"]: {"id": split_id, "title": split["title"]}
            for split_id, split in request.app.state.splits.items() if not split["job"].done()
        }.values()),
        "planner_available": _can_plan(request.app.state),
        "advice_available": bool(request.app.state.judge_api_key),
    }


# ---- 让模型拆镜头，放在后台 ----
# 拆一次要问几遍大模型，几秒到两三分钟，每一遍都收钱。所以页面关了、刷新了也照样拆完、照样建项目，回来就在；只有人点了「停下来」才不建。


def _split_key(plan_id: str, brief: str, shot_count: int, material: tuple[bytes, str] | None) -> str:
    """同一份东西拆成同样几镜，指纹就一样。"""
    picture = hashlib.sha256(material[0]).hexdigest() if material else ""
    return hashlib.sha256(json.dumps([plan_id, brief.strip(), shot_count, picture]).encode()).hexdigest()


def _splitting(state, key: str) -> dict | None:
    """正在拆的里面，有没有同一份。刷新以后又点、另一个标签页也点，都接着等这一次，不再问一遍大模型。"""
    return next((split for split in state.splits.values() if split["key"] == key and not split["job"].done()), None)


async def _wait_for_split(request: Request, split: dict) -> dict:
    job = split["job"]
    await asyncio.wait([job])  # 只是等：等的这个页面走了，活儿照样往下办
    if job.cancelled():
        raise HTTPException(status_code=400, detail="已经停下，没有建项目")
    return {"storyboard": _view(request, _run(request, lambda: _workflow(request).require(job.result())))}


@router.get("/splits/{split_id}")
async def wait_for_split(split_id: str, request: Request) -> dict:
    split = request.app.state.splits.get(split_id)
    if split is None:
        raise HTTPException(status_code=404, detail="没有这一次拆镜头，多半是拆到一半平台重启了，再点一次就好")
    return await _wait_for_split(request, split)


@router.delete("/splits/{split_id}")
async def stop_split(split_id: str, request: Request) -> dict:
    split = request.app.state.splits.get(split_id)
    return {"stopped": bool(split) and split["job"].cancel()}  # 已经问出去的那一遍收不回来，回来了也不用


@router.post("")
async def create_storyboard(
    request: Request,
    brief: str = Form(...),
    mode: str = Form("manual"),  # manual：自己写，一行一镜；model：让看图大模型拆
    shots_text: str = Form(""),
    shot_count: int = Form(3),
    image: UploadFile | None = None,
    kind: str = Form(""),  # 从对话框来的：哪一类成片、哪个业务场景、哪个方案、推荐的型号
    scene: str = Form(""),
    plan_id: str = Form(""),
    models: str = Form("{}"),
    film_params: str = Form("{}"),  # 整条片子要的比例和总长：{aspect_ratio, duration_seconds}
    named: str = Form("[]"),  # 写大纲时从用户的话里抄下来的点名清单，拆镜头时一样样对
    request_id: str = Form(""),  # 这一次点击的编号，页面起的。要停下来、要接着等，都拿它来认
) -> dict:
    if (kind and kind not in FILM_IDS) or (scene and scene not in SCENE_BY_ID):
        raise HTTPException(status_code=400, detail="没有这一类成片或这个业务场景")
    _, recommended = _parse_generation("", models)
    _, wanted = _parse_generation("", film_params)
    listed = _parse_named(named)
    material = await _read_upload(image) if image is not None else None
    state, key = request.app.state, _split_key(plan_id, brief, shot_count, material)

    def create(plan: dict) -> dict:
        return _run(request, lambda: _workflow(request).create_project(
            brief=brief, plan=plan, material_image=material, kind=kind, scene=scene, plan_id=plan_id, models=recommended,
            film_params={key: wanted[key] for key in ("aspect_ratio", "duration_seconds") if wanted.get(key)},
        ))

    async def split_and_create() -> str:
        try:  # 调接口要等几秒，放到线程里，不堵住别的请求
            plan = await asyncio.to_thread(
                split_into_shots, brief, shot_count, api_key=state.judge_api_key, transport=state.judge_transport,
                deepseek=state.deepseek_client, gpt=state.gpt_client, claude=state.intent_client, claude_model=state.intent_model,
                material_image=material, kind=kind, named=listed,
            )
        except PlanError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return create({**plan, "split_key": key})["id"]

    if mode != "model":
        try:
            return {"storyboard": _view(request, create({"shots": parse_manual(shots_text)}))}
        except PlanError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    if not _can_plan(state):
        raise HTTPException(status_code=400, detail=NO_KEY)
    # 从对话框来的方案，拆过的就不再拆：另一个标签页上那份大纲还摆着。自己写的不拦，再点就是想重拆
    if plan_id and (made := next((one for one in _workflow(request).list_projects() if one.get("split_key") == key), None)):
        return {"storyboard": _view(request, made), "made_before": True}
    split = _splitting(state, key)
    if split is None:
        job = asyncio.create_task(split_and_create())
        state.background_jobs.add(job)
        job.add_done_callback(state.background_jobs.discard)
        split = {"key": key, "title": title_of(brief) or brief.strip()[:TITLE_LENGTH], "job": job}
    state.splits[request_id or uuid.uuid4().hex] = split  # 拆完了也留着：刷新的那一页来拿的时候，可能刚好拆完
    return await _wait_for_split(request, split)


@router.get("/{project_id}")
async def read_storyboard(project_id: str, request: Request) -> dict:
    return {"storyboard": _view(request, _run(request, lambda: _workflow(request).require(project_id)))}


@router.put("/{project_id}")
async def edit_look(project_id: str, request: Request, subject: str = Form(""), style: str = Form("")) -> dict:
    project = _run(request, lambda: _workflow(request).edit_look(project_id, subject=subject, style=style))
    return {"storyboard": _view(request, project)}


@router.put("/{project_id}/shots/{index}")
async def edit_shot(
    project_id: str, index: int, request: Request, scene: str = Form(...), motion: str = Form(""), speech: str | None = Form(None),
) -> dict:
    project = _run(request, lambda: _workflow(request).edit_shot(project_id, index, scene=scene, motion=motion, speech=speech))
    return {"storyboard": _view(request, project)}


@router.post("/{project_id}/portraits")
async def add_portraits(
    project_id: str,
    request: Request,
    model: str = Form(...),
    request_id: str = Form(...),
    count: int = Form(1),
    params: str = Form("{}"),
) -> dict:
    _, parsed_params = _parse_generation("", params)
    project, new_task_ids = _run(request, lambda: _workflow(request).add_portraits(
        project_id, model=model, count=count, params=parsed_params, request_id=request_id,
    ))
    for task_id in new_task_ids:
        submit_in_background(request.app, task_id)
    return {"storyboard": _view(request, project), "created": len(new_task_ids)}


@router.post("/{project_id}/portrait")
async def choose_portrait(project_id: str, request: Request, task_id: str = Form("")) -> dict:
    project = _run(request, lambda: _workflow(request).choose_portrait(project_id, task_id))
    return {"storyboard": _view(request, project)}


@router.post("/{project_id}/shots/{index}/candidates")
async def add_candidates(
    project_id: str,
    index: int,
    request: Request,
    model: str = Form(...),
    request_id: str = Form(...),
    count: int = Form(2),
    seed: str = Form(""),
    params: str = Form("{}"),
    use_material: bool = Form(False),
) -> dict:
    parsed_seed, parsed_params = _parse_generation(seed, params)
    project, new_task_ids = _run(request, lambda: _workflow(request).add_candidates(
        project_id, index, model=model, count=count, seed=parsed_seed,
        use_material=use_material, params=parsed_params, request_id=request_id,
    ))
    for task_id in new_task_ids:
        submit_in_background(request.app, task_id)
    return {"storyboard": _view(request, project), "created": len(new_task_ids)}


@router.post("/{project_id}/shots/{index}/advice")
async def advise(project_id: str, index: int, request: Request) -> dict:
    """让看图模型给还没看过的候选图各说两句：合不合这一镜的画面、像不像素材图。调接口，会花一点钱。"""
    state, workflow = request.app.state, _workflow(request)
    if not state.judge_api_key:
        raise HTTPException(status_code=400, detail="要让看图模型帮着看，得先在 .env 里填 SILICONFLOW_API_KEY")
    project = _run(request, lambda: workflow.require(project_id))
    waiting = _run(request, lambda: workflow.candidates_to_advise(project_id, index))
    shot = next(shot for shot in project["shots"] if shot["index"] == index)

    def look() -> dict[str, dict]:
        material = read_image(Path(project["material_image_path"])) if project["material_image_path"] else None
        return {
            task.id: advise_on_candidate(
                read_image(Path(task.result_path)), image_prompt(project, shot),
                api_key=state.judge_api_key, material=material, transport=state.judge_transport,
            )
            for task in waiting
        }

    try:
        advice = await asyncio.to_thread(look)
    except AdherenceError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"storyboard": _view(request, workflow.save_advice(project_id, index, advice)), "advised": len(advice)}


@router.post("/{project_id}/shots/{index}/select")
async def select_candidate(project_id: str, index: int, request: Request, task_id: str = Form(...)) -> dict:
    project = _run(request, lambda: _workflow(request).select(project_id, index, task_id))
    return {"storyboard": _view(request, project)}


@router.post("/{project_id}/shots/{index}/video")
async def start_video(
    project_id: str,
    index: int,
    request: Request,
    model: str = Form(...),
    request_id: str = Form(...),
    seed: str = Form(""),
    params: str = Form("{}"),
) -> dict:
    parsed_seed, parsed_params = _parse_generation(seed, params)
    project, new_task_id = _run(request, lambda: _workflow(request).start_video(
        project_id, index, model=model, params=parsed_params, seed=parsed_seed, request_id=request_id,
    ))
    if new_task_id:
        submit_in_background(request.app, new_task_id)
    return {"storyboard": _view(request, project), "created": bool(new_task_id)}


@router.post("/{project_id}/film")
async def make_film(project_id: str, request: Request, rewrite: bool = Form(False)) -> dict:
    """把每一镜最新的那段视频按顺序接成一条。在本机把数据原样搬到一起，不调模型。

    有几帧非重新编码不可的，先不接，在 asks 里说清是哪一镜、为什么、有几帧；人点了头（rewrite=true）再做。
    这是请人拿主意，不是出错，所以照常回 200。
    """
    workflow, asks = _workflow(request), ""
    try:
        project = await asyncio.to_thread(workflow.make_film, project_id, rewrite)  # 要写几秒钟，放到线程里
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这个分镜项目") from error
    except NeedsRewrite as error:
        project, asks = workflow.require(project_id), str(error)
    except WorkflowError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"storyboard": {**_view(request, project), "asks": asks}}
