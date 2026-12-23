"""分镜工作流的接口。页面按顺序调：建项目 → 改文字 → 出候选图 → 挑图 → 出视频。

  GET  /api/storyboards                              所有分镜项目
  POST /api/storyboards                              新建：大纲 +（可选）素材图，拆成镜头
  GET  /api/storyboards/{id}                         一个项目，连同每个镜头用到的任务现在的状态
  PUT  /api/storyboards/{id}                         改每镜都带的主体外观、画面风格
  PUT  /api/storyboards/{id}/shots/{n}               改一个镜头的画面、运动
  POST /api/storyboards/{id}/shots/{n}/candidates    给这个镜头出几张候选分镜图
  POST /api/storyboards/{id}/shots/{n}/advice        让看图模型给候选图提参考意见（可选）
  POST /api/storyboards/{id}/shots/{n}/select        挑一张
  POST /api/storyboards/{id}/shots/{n}/video         拿挑中的那张当首帧出视频
  POST /api/storyboards/{id}/film                    把每一镜最新的视频按顺序接成一条（在本机做，不调模型）
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile

from app.evaluation.adherence import AdherenceError, advise_on_candidate
from app.evaluation.diversity import judge_diversity, measure_diversity
from app.evaluation.media import MediaReadError, read_clip, read_image
from app.storyboard.planner import PlanError, image_prompt, parse_manual, plan as split_into_shots, video_prompt
from app.intent.catalog import FILM_IDS
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of
from app.storyboard.film import FilmError, check_joins, read_ends
from app.storyboard.script import check_script
from app.storyboard.workflow import StoryboardWorkflow, WorkflowError, latest_videos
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


def _view(request: Request, project: dict) -> dict:
    """给页面的样子：任务号换成任务现在的状态，再把两段真正发给模型的提示词也带上。"""
    tasks = _workflow(request).tasks_of(project)
    clips = latest_videos(project, tasks)

    def expand(task_ids: list[str]) -> list[dict]:
        return [task_to_json(tasks[task_id]) for task_id in task_ids if task_id in tasks]

    return {
        **{key: value for key, value in project.items() if key not in ("material_image_path", "film")},
        "material_image_url": _file_url(project["material_image_path"]),
        "scene_label": label_of(project.get("scene", "")),
        "script_check": check_script(project["shots"], project.get("kind", ""), project["brief"]),
        "joins": _joins(clips),
        "film": _film_view(project, clips),
        "shots": [
            {
                **shot,
                "candidates": expand(shot["candidates"]),
                "videos": expand(shot["videos"]),
                "image_prompt": image_prompt(project, shot),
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


@router.get("")
async def list_storyboards(request: Request) -> dict:
    projects = _workflow(request).list_projects()
    return {
        "storyboards": [
            {"id": project["id"], "title": project["title"], "shots": len(project["shots"]), "created_at": project["created_at"]}
            for project in projects
        ],
        "planner_available": bool(request.app.state.judge_api_key),
    }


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
) -> dict:
    if (kind and kind not in FILM_IDS) or (scene and scene not in SCENE_BY_ID):
        raise HTTPException(status_code=400, detail="没有这一类成片或这个业务场景")
    _, recommended = _parse_generation("", models)
    _, wanted = _parse_generation("", film_params)
    material = await _read_upload(image) if image is not None else None
    state = request.app.state
    try:
        if mode == "model":
            if not state.judge_api_key and state.intent_client is None:
                raise HTTPException(status_code=400, detail="要让模型拆镜头，得先在 .env 里填 SILICONFLOW_API_KEY 或 ANTHROPIC_API_KEY")
            # 调接口要等几秒，放到线程里，不堵住别的请求
            plan = await asyncio.to_thread(
                split_into_shots,
                brief,
                shot_count,
                api_key=state.judge_api_key,
                transport=state.judge_transport,
                claude=state.intent_client,
                claude_model=state.intent_model,
                material_image=material,
                kind=kind,
            )
        else:
            plan = {"shots": parse_manual(shots_text)}
    except PlanError as error:
        status = 502 if mode == "model" else 400
        raise HTTPException(status_code=status, detail=str(error)) from error
    project = _run(request, lambda: _workflow(request).create_project(
        brief=brief, plan=plan, material_image=material, kind=kind, scene=scene, plan_id=plan_id, models=recommended,
        film_params={key: wanted[key] for key in ("aspect_ratio", "duration_seconds") if wanted.get(key)},
    ))
    return {"storyboard": _view(request, project)}


@router.get("/{project_id}")
async def read_storyboard(project_id: str, request: Request) -> dict:
    return {"storyboard": _view(request, _run(request, lambda: _workflow(request).require(project_id)))}


@router.put("/{project_id}")
async def edit_look(project_id: str, request: Request, subject: str = Form(""), style: str = Form("")) -> dict:
    project = _run(request, lambda: _workflow(request).edit_look(project_id, subject=subject, style=style))
    return {"storyboard": _view(request, project)}


@router.put("/{project_id}/shots/{index}")
async def edit_shot(project_id: str, index: int, request: Request, scene: str = Form(...), motion: str = Form("")) -> dict:
    project = _run(request, lambda: _workflow(request).edit_shot(project_id, index, scene=scene, motion=motion))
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
async def make_film(project_id: str, request: Request) -> dict:
    """把每一镜最新的那段视频按顺序接成一条。只是本机把画面重新写一遍，不调模型。"""
    workflow = _workflow(request)
    try:
        project = await asyncio.to_thread(workflow.make_film, project_id)  # 要写几秒钟，放到线程里
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这个分镜项目") from error
    except WorkflowError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"storyboard": _view(request, project)}
