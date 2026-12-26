"""页面调用的接口。只做三件事：检查输入、调用任务规则、把结果变成 JSON。

注意两类接口的分工：
- POST /api/tasks 才会新建任务、才可能花钱。
- 所有 GET 都只读数据库，绝不会触发生成。所以页面刷新、反复查询都不会重复提交。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.benchmark.store import page_scoreboard
from app.intent.choose import usual_model
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of
from app.providers.catalog import ModelListing
from app.providers.fake import FakeProvider
from app.tasks.models import TERMINAL_STATUSES, Capability, Task
from app.tasks.service import InvalidTaskInput, RequestIdConflict, TaskService
from app.tasks.sidecar import sidecar_path_for
from app.tasks.store import TaskStore

RECENT_TASK_LIMIT = 50
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SSE_CHECK_INTERVAL_SECONDS = 1.0
SSE_HEARTBEAT_EVERY_CHECKS = 15

router = APIRouter(prefix="/api")


def _service(request: Request) -> TaskService:
    return request.app.state.task_service


def _store(request: Request) -> TaskStore:
    return request.app.state.task_store


def task_to_json(task: Task) -> dict:
    return {
        "id": task.id,
        "capability": task.capability.value,
        "prompt": task.prompt,
        "seed": task.seed,
        "seed_applied": task.seed_applied,
        "params": task.params,
        "provider": task.provider,
        "status": task.status.value,
        "provider_task_id": task.provider_task_id,
        "input_image_url": _file_url(task.input_image_path),
        "result_url": _file_url(task.result_path),
        "meta_url": _meta_url(task.result_path),
        "error_kind": task.error_kind.value if task.error_kind else None,
        "error_message": task.error_message,
        "attempts": task.attempts,
        "created_at": task.created_at,
        "elapsed_seconds": task.elapsed_seconds,
        "scene": task.scene,
        "scene_label": label_of(task.scene),
        "plan_id": task.plan_id,  # 是从助手的哪个方案点出来的
    }


def _file_url(path: str | None) -> str | None:
    return f"/files/{Path(path).name}" if path else None


def _meta_url(result_path: str | None) -> str | None:
    """结果旁边那份生成参数。这个功能上线前生成的老结果没有这份文件。"""
    if not result_path:
        return None
    sidecar = sidecar_path_for(Path(result_path))
    return f"/files/{sidecar.name}" if sidecar.is_file() else None


def model_to_json(listing: ModelListing) -> dict:
    provider = listing.provider
    return {
        "id": provider.name,
        "label": provider.label,
        "available": listing.available,
        "missing_settings": list(listing.missing_settings),
        "not_ready": listing.not_ready,  # 密钥以外还差哪一步，比如「先连接 LibTV」
        "cost_note": provider.cost_note,
        "yuan_per_second": provider.yuan_per_second,
        "yuan_per_image": provider.yuan_per_image,
        "yuan_per_input_image": getattr(provider, "yuan_per_input_image", 0.0),  # 改图时原图另收的钱，多数型号没有
        "credits_per_second": getattr(provider, "credits_per_second", {}),  # 按积分收的型号才有。积分和元不能相加
        "prompt_limit": getattr(provider, "prompt_limit", 0),  # 提示词最多多少字，0 是没说有上限
        "can_look_again": hasattr(provider, "look_again"),  # 提交结果不明的，能不能去对方那边找回来
        "capabilities": [
            {
                "value": capability.value,
                "supports_seed": provider.supports_seed(capability),
                "params": [
                    {
                        "name": field.name,
                        "label": field.label,
                        "options": list(field.options),
                        "default": field.default,
                    }
                    for field in provider.param_fields(capability)
                ],
            }
            for capability in Capability
            if capability in provider.capabilities
        ],
    }


@router.get("/meta")
def read_meta(request: Request) -> dict:
    """页面开头读一次：有哪些能力、哪些型号、每个型号能选什么参数、怎么收费，每种能力先选好哪个型号。"""
    models, rows = [model_to_json(listing) for listing in request.app.state.model_listings], page_scoreboard()["rows"]
    return {
        "capabilities": [
            {"value": capability.value, "needs_input_image": capability.needs_input_image}
            for capability in Capability
        ],
        "models": models,
        "usual_models": {capability.value: usual_model(capability.value, models, rows) for capability in Capability},
    }


@router.post("/tasks")
async def create_task(
    request: Request,
    model: str = Form(...),
    capability: str = Form(...),
    prompt: str = Form(...),
    request_id: str = Form(...),
    seed: str = Form(""),
    params: str = Form("{}"),
    image: UploadFile | None = None,
    scene: str = Form(""),
    plan_id: str = Form(""),
) -> dict:
    prompt = prompt.replace("\r\n", "\n")  # 浏览器交表单会把换行变成两个字符，字数就和页面上数的对不上了
    if scene and scene not in SCENE_BY_ID:
        raise HTTPException(status_code=400, detail=f"没有「{scene}」这个业务场景")
    try:
        parsed_capability = Capability(capability)
        parsed_seed = int(seed) if seed.strip() else None
        parsed_params = json.loads(params)
    except (ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"输入格式不对：{error}") from error
    if not isinstance(parsed_params, dict):
        raise HTTPException(status_code=400, detail="params 必须是一个 JSON 对象")

    input_image = await _read_upload(image) if image is not None else None
    service = _service(request)
    try:
        task, created = service.create_task(
            model=model,
            capability=parsed_capability,
            prompt=prompt,
            seed=parsed_seed,
            params=parsed_params,
            input_image=input_image,
            request_id=request_id,
            scene=scene,
            plan_id=plan_id,
        )
    except InvalidTaskInput as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RequestIdConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    if created:
        submit_in_background(request.app, task.id)
    return {"task": task_to_json(task), "created": created}


def submit_in_background(app, task_id: str) -> None:
    """不等结果：任务先还给页面，把它发给模型接口这件事放到后台去做。分镜工作流也用这个。"""
    background = asyncio.create_task(app.state.task_service.submit(task_id))
    app.state.background_jobs.add(background)
    background.add_done_callback(app.state.background_jobs.discard)


async def _read_upload(image: UploadFile) -> tuple[bytes, str]:
    extension = (image.filename or "").rsplit(".", 1)[-1].lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="只接受 png、jpg、webp、bmp 图片")
    content = await image.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="图片不能超过 20MB")
    return content, extension


@router.get("/tasks")
def list_tasks(request: Request) -> dict:
    tasks = _store(request).list_recent(RECENT_TASK_LIMIT)
    practicing = any(listing.provider.name == FakeProvider.name for listing in request.app.state.model_listings)
    # 以前测试时画的假图还在库里，给人用的平台上不摆出来
    return {"tasks": [task_to_json(task) for task in tasks if practicing or task.provider != FakeProvider.name]}


@router.get("/tasks/{task_id}")
def read_task(task_id: str, request: Request) -> dict:
    store = _store(request)
    task = store.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="没有这个任务")
    return {"task": task_to_json(task), "events": store.list_events(task_id)}


@router.post("/tasks/{task_id}/requery")
async def requery_task(task_id: str, request: Request) -> dict:
    try:
        task = await _service(request).requery(task_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这个任务") from error
    return {"task": task_to_json(task)}


@router.get("/tasks/{task_id}/stream")
async def stream_task(task_id: str, request: Request) -> StreamingResponse:
    """SSE：一个不挂断的 HTTP 响应，状态一变就往回推一条。

    每条带一个递增编号。浏览器断线重连时会用 Last-Event-ID 请求头告诉我们
    「上次收到第几条」，我们就从那一条之后接着发，不漏也不重复。
    """
    store = _store(request)
    if store.get(task_id) is None:
        raise HTTPException(status_code=404, detail="没有这个任务")
    last_event_id = int(request.headers.get("last-event-id", "0") or 0)

    async def event_stream():
        last_sent = last_event_id
        checks_since_data = 0
        while not await request.is_disconnected():
            events = store.list_events(task_id, after_event_id=last_sent)
            for event in events:
                last_sent = event["id"]
                payload = json.dumps(
                    {"status": event["status"], "at": event["at"]}, ensure_ascii=False
                )
                yield f"id: {event['id']}\nevent: status\ndata: {payload}\n\n"
            task = store.get(task_id)
            if task is None or (task.status in TERMINAL_STATUSES and not events):
                yield "event: done\ndata: {}\n\n"
                return
            checks_since_data = 0 if events else checks_since_data + 1
            if checks_since_data >= SSE_HEARTBEAT_EVERY_CHECKS:
                # 心跳：以冒号开头的行是注释，浏览器会忽略，只用来保持连接不被中间设备掐断
                yield ": keep-alive\n\n"
                checks_since_data = 0
            await asyncio.sleep(SSE_CHECK_INTERVAL_SECONDS)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

