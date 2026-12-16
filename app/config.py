"""运行配置：全部从环境变量（.env）读，代码里不写死密钥和路径。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_TASK_DEADLINE_SECONDS = 1800.0
DEFAULT_GEMINI_INTENT_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    poll_interval_seconds: float
    task_deadline_seconds: float
    # repr=False：万一有人把配置打印进日志，密钥也不会跟着出来
    siliconflow_api_key: str = field(default="", repr=False)
    bailian_api_key: str = field(default="", repr=False)
    bailian_workspace_id: str = field(default="", repr=False)
    anthropic_api_key: str = field(default="", repr=False)  # 意图识别用
    intent_model: str = "claude-opus-5-5"
    intent_base_url: str = ""  # 留空就连 Anthropic 官方地址
    openai_api_key: str = field(default="", repr=False)  # GPT Image 生图，和让 GPT 做意图识别
    gpt_intent_model: str = "gpt-6.1-terra"
    intent_brain: str = ""  # 留空先用 Claude，再用 GPT。Gemini 仅在手选或配置为首选时使用
    gemini_api_key: str = field(default="", repr=False)
    gemini_intent_model: str = DEFAULT_GEMINI_INTENT_MODEL

    @property
    def database_path(self) -> Path:
        return self.data_dir / "tasks.sqlite3"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def evaluations_dir(self) -> Path:
        return self.data_dir / "evaluations"

    @property
    def verdicts_dir(self) -> Path:
        return self.data_dir / "verdicts"

    @property
    def storyboards_dir(self) -> Path:
        return self.data_dir / "storyboards"


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    data_dir = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
    return Settings(
        data_dir=data_dir,
        poll_interval_seconds=float(
            os.getenv("POLL_INTERVAL_SECONDS", DEFAULT_POLL_INTERVAL_SECONDS)
        ),
        task_deadline_seconds=float(
            os.getenv("TASK_DEADLINE_SECONDS", DEFAULT_TASK_DEADLINE_SECONDS)
        ),
        siliconflow_api_key=os.getenv("SILICONFLOW_API_KEY", "").strip(),
        bailian_api_key=os.getenv("BAILIAN_API_KEY", "").strip(),
        bailian_workspace_id=os.getenv("BAILIAN_WORKSPACE_ID", "").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        intent_model=os.getenv("INTENT_MODEL", "").strip() or "claude-opus-5-5",
        # 故意不读 ANTHROPIC_BASE_URL：别的程序（比如写代码的工具）也会设它，读了会连错地方
        intent_base_url=os.getenv("INTENT_BASE_URL", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        gpt_intent_model=os.getenv("OPENAI_INTENT_MODEL", "").strip() or "gpt-6.1-terra",
        intent_brain=os.getenv("INTENT_BRAIN", "").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_intent_model=os.getenv("GEMINI_INTENT_MODEL", "").strip() or DEFAULT_GEMINI_INTENT_MODEL,
    )
