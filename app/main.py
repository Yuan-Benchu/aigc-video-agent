"""后端入口：把配置、数据库、模型接口、任务规则、页面拼在一起。

启动命令见 README。
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import Settings, load_settings
from app.providers.base import Provider
from app.providers.fake import FakeProvider
from app.tasks.routes import router as tasks_router
from app.tasks.service import TaskService
from app.tasks.store import TaskStore

WEB_DIR = Path(__file__).resolve().parent / "web"
logger = logging.getLogger("aigc")


def build_provider(name: str) -> Provider:
    if name == "fake":
        return FakeProvider()
    raise ValueError(f"还没有接入这家模型接口：{name}。现在可用：fake")


async def _poll_forever(service: TaskService, interval_seconds: float) -> None:
    while True:
        try:
            await service.poll_once()
        except Exception:  # 一轮出错不能让轮询器停掉，记下来，下一轮照常
            logger.exception("轮询出错")
        await asyncio.sleep(interval_seconds)


def create_app(settings: Settings | None = None, provider: Provider | None = None) -> FastAPI:
    settings = settings or load_settings()
    provider = provider or build_provider(settings.provider_name)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = TaskStore(settings.database_path)
        service = TaskService(
            store, provider, settings.files_dir, settings.task_deadline_seconds
        )
        app.state.task_store = store
        app.state.task_service = service
        app.state.provider = provider
        app.state.background_jobs = set()

        # 重启恢复：上次没走完的任务，按规则各归各位
        for task_id in service.recover_after_restart():
            job = asyncio.create_task(service.submit(task_id))
            app.state.background_jobs.add(job)
            job.add_done_callback(app.state.background_jobs.discard)

        poller = asyncio.create_task(_poll_forever(service, settings.poll_interval_seconds))
        try:
            yield
        finally:
            poller.cancel()
            with suppress(asyncio.CancelledError):
                await poller
            store.close()

    app = FastAPI(title="AIGC 生图生视频平台", lifespan=lifespan)
    app.include_router(tasks_router)
    settings.files_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=settings.files_dir), name="files")
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
