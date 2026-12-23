"""后端入口：把配置、数据库、型号清单、任务规则、页面拼在一起。

启动命令见 README。
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.agent.routes import router as agent_router
from app.benchmark.routes import router as benchmark_router
from app.benchmark.store import BenchmarkStore
from app.config import Settings, load_settings
from app.feedback.routes import router as feedback_router
from app.feedback.store import FeedbackStore
from app.local_access import LocalAccessMiddleware
from app.evaluation.routes import router as evaluation_router
from app.intent.claude import build_client
from app.intent.gpt import GPTClient
from app.intent.gemini import GeminiClient
from app.intent.routes import router as intent_router
from app.providers.catalog import ModelListing, build_model_listings
from app.storyboard.recut import router as recut_router
from app.storyboard.routes import router as storyboard_router
from app.storyboard.workflow import StoryboardStore, StoryboardWorkflow
from app.tasks.routes import router as tasks_router
from app.tasks.service import TaskService
from app.tasks.store import TaskStore

WEB_DIR = Path(__file__).resolve().parent / "web"
logger = logging.getLogger("aigc")


class AlwaysFreshStaticFiles(StaticFiles):
    """页面文件每次都先问一下后端「改过没有」，没改才用浏览器存的那份。

    不这样的话，更新代码以后浏览器可能还在用旧的页面脚本：
    新加的收费型号已经出现在列表里，按钮上却不显示这一次要花多少钱。
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


async def _poll_forever(service: TaskService, interval_seconds: float) -> None:
    while True:
        try:
            await service.poll_once()
        except Exception:  # 一轮出错不能让轮询器停掉，记下来，下一轮照常
            logger.exception("轮询出错")
        await asyncio.sleep(interval_seconds)


def create_app(
    settings: Settings | None = None, model_listings: list[ModelListing] | None = None
) -> FastAPI:
    settings = settings or load_settings()
    model_listings = model_listings or build_model_listings(settings)
    usable_providers = {
        listing.provider.name: listing.provider
        for listing in model_listings
        if listing.available
    }

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = TaskStore(settings.database_path)
        service = TaskService(
            store, usable_providers, settings.files_dir, settings.task_deadline_seconds
        )
        app.state.task_store = store
        app.state.task_service = service
        app.state.model_listings = model_listings
        app.state.storyboard_workflow = StoryboardWorkflow(
            StoryboardStore(settings.storyboards_dir), service, store, settings.files_dir
        )
        app.state.feedback_store = FeedbackStore(settings.database_path)
        app.state.benchmark_store = BenchmarkStore(settings.data_dir / "benchmark")
        app.state.repairs_dir = settings.data_dir / "repairs"
        app.state.files_dir = settings.files_dir
        app.state.background_jobs = set()
        app.state.evaluations_dir = settings.evaluations_dir
        app.state.verdicts_dir = settings.verdicts_dir
        app.state.evaluation_lock = asyncio.Lock()
        app.state.ocr_engine = None  # 认字模型第一次评测时才加载，不拖慢启动
        app.state.judge_api_key = settings.siliconflow_api_key  # 看图模型裁判用硅基流动的密钥
        app.state.judge_transport = None  # 测试时换成假服务器，平时是 None（真的去连）
        # 意图识别用的 Claude：没填密钥就是 None，对话框退回关键词规则。测试时换成连假服务器的
        app.state.intent_client = (
            build_client(settings.anthropic_api_key, settings.intent_base_url) if settings.anthropic_api_key else None
        )
        app.state.intent_model = settings.intent_model
        # GPT 也能做这两步，和 Claude 并列；没填 OpenAI 的密钥就是 None
        app.state.gpt_client = GPTClient(settings.openai_api_key) if settings.openai_api_key else None
        app.state.gpt_model = settings.gpt_intent_model
        app.state.gemini_client = GeminiClient(settings.gemini_api_key) if settings.gemini_api_key else None
        app.state.gemini_model = settings.gemini_intent_model
        app.state.intent_brain = settings.intent_brain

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
            if app.state.gemini_client is not None:
                app.state.gemini_client.close()
            app.state.feedback_store.close()
            store.close()

    app = FastAPI(title="AIGC 生图生视频平台", lifespan=lifespan)
    app.add_middleware(LocalAccessMiddleware)
    app.include_router(tasks_router)
    app.include_router(evaluation_router)
    app.include_router(storyboard_router)
    app.include_router(recut_router)
    app.include_router(intent_router)
    app.include_router(feedback_router)
    app.include_router(benchmark_router)
    app.include_router(agent_router)
    settings.files_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=settings.files_dir), name="files")
    app.mount("/", AlwaysFreshStaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
