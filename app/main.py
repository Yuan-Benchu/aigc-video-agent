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
from app.assistant.conversations import Conversations, router as conversations_router
from app.assistant.library import SkillLibrary
from app.assistant.memory import Memory
from app.assistant.paper_routes import router as papers_router
from app.assistant.papers import PaperStore
from app.assistant.routes import router as assistant_router
from app.assistant.speech import Speech, router as speech_router
from app.benchmark.routes import router as benchmark_router
from app.benchmark.store import BenchmarkStore
from app.config import Settings, load_settings
from app.connect.libtv import MCP_URL, LibTV
from app.connect.routes import router as connect_router
from app.creative.routes import router as creative_router
from app.feedback.routes import router as feedback_router
from app.feedback.store import FeedbackStore
from app.local_access import LocalAccessMiddleware
from app.evaluation.routes import router as evaluation_router
from app.intent.claude import build_client
from app.intent.deepseek import deepseek_client
from app.intent.gpt import GPTClient
from app.intent.gemini import GeminiClient
from app.intent.routes import router as intent_router
from app.providers.catalog import ModelListing, build_model_listings
from app.storyboard.lossless import NO_FFMPEG, find_ffmpeg
from app.storyboard.onetake_routes import router as onetake_router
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
    libtv = LibTV(settings.connect_dir or settings.data_dir / "connect", url=settings.libtv_url or MCP_URL)
    model_listings = model_listings or build_model_listings(settings, libtv)
    usable_providers = {
        listing.provider.name: listing.provider
        for listing in model_listings
        if not listing.missing_settings  # LibTV 的型号开机时多半还没连上，也要放进来：连上就能用，不用重启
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
        app.state.speech = (
            Speech(settings.bailian_api_key, settings.bailian_workspace_id) if settings.bailian_api_key and settings.bailian_workspace_id else None
        )
        app.state.libtv = libtv  # 页面上的「连接 LibTV」按钮和它的几个型号用的是同一个
        app.state.storyboard_workflow = StoryboardWorkflow(
            StoryboardStore(settings.storyboards_dir), service, store, settings.files_dir
        )
        app.state.feedback_store = FeedbackStore(settings.database_path)
        app.state.conversations = Conversations(settings.data_dir / "conversations")
        app.state.papers = PaperStore(settings.data_dir / "papers")  # 助手写的剧本和分镜，人也在上面改
        app.state.memory = Memory(settings.data_dir / "memory.json")
        app.state.skills = SkillLibrary(settings.skill_dirs, settings.skill_pinned)
        app.state.benchmark_store = BenchmarkStore(settings.data_dir / "benchmark")
        app.state.repairs_dir = settings.data_dir / "repairs"
        app.state.creative_dir = settings.data_dir / "creative"
        app.state.files_dir = settings.files_dir
        app.state.background_jobs = set()
        app.state.splits = {}  # 让模型拆镜头的那几次：{点击的编号: 哪一份、谁在办}。只在内存里，平台一关就没了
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
        app.state.agent_model = settings.agent_model  # 助手想事情用的，比判断一句话的那个强
        app.state.gpt_agent_model = settings.gpt_agent_model
        # GPT 也能做这两步，和 Claude 并列；没填 OpenAI 的密钥就是 None
        app.state.gpt_client = GPTClient(settings.openai_api_key) if settings.openai_api_key else None
        app.state.gpt_model = settings.gpt_intent_model
        app.state.deepseek_client = deepseek_client(settings.deepseek_api_key) if settings.deepseek_api_key else None
        app.state.deepseek_model = settings.deepseek_model
        app.state.gemini_client = GeminiClient(settings.gemini_api_key) if settings.gemini_api_key else None
        app.state.gemini_model = settings.gemini_intent_model
        app.state.intent_brain = settings.intent_brain
        # 接成一条、切开现成的片子靠 ffmpeg 原样搬数据；没有它只能重新编码，页面要先说清楚
        app.state.ffmpeg = find_ffmpeg()
        if app.state.ffmpeg is None:
            logger.warning(NO_FFMPEG)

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
            await libtv.close()
            if app.state.gemini_client is not None:
                app.state.gemini_client.close()
            app.state.feedback_store.close()
            store.close()

    app = FastAPI(title="AIGC 生图生视频平台", lifespan=lifespan)
    app.add_middleware(LocalAccessMiddleware, key=settings.miniprogram_key)
    app.include_router(tasks_router)
    app.include_router(evaluation_router)
    app.include_router(storyboard_router)
    app.include_router(onetake_router)
    app.include_router(recut_router)
    app.include_router(intent_router)
    app.include_router(conversations_router)
    app.include_router(papers_router)
    app.include_router(assistant_router)
    app.include_router(speech_router)
    app.include_router(feedback_router)
    app.include_router(benchmark_router)
    app.include_router(agent_router)
    app.include_router(connect_router)
    app.include_router(creative_router)
    settings.files_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=settings.files_dir), name="files")
    app.mount("/", AlwaysFreshStaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
