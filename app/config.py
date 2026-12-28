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
    intent_model: str = "claude-opus-5-5"  # 改写、写大纲，和两家便宜的说法不一样时用它
    intent_base_url: str = ""  # 留空就连 Anthropic 官方地址
    openai_api_key: str = field(default="", repr=False)  # GPT Image 生图，和让 GPT 做意图识别
    gpt_intent_model: str = "gpt-6.1-terra"
    deepseek_api_key: str = field(default="", repr=False)  # 填了就由它先来：聊天写稿、判断、改写、拆镜头，别家接班
    deepseek_model: str = "deepseek-flash"
    # 留空：两家便宜的先判，说法不一样再问 Claude（intent/relay.py）；凑不齐两家的密钥，就先 Claude 再 GPT。
    # 填 claude、gpt、gemini 之一：不接力，先问填的那家。Gemini 仅在手选或在这里填了时使用
    intent_brain: str = ""
    gemini_api_key: str = field(default="", repr=False)
    gemini_intent_model: str = DEFAULT_GEMINI_INTENT_MODEL
    # 助手（聊天、写剧本、写分镜）用哪个型号。填了 DeepSeek 的密钥先用它，再 Claude，再 GPT
    agent_model: str = "claude-opus-5-6"
    gpt_agent_model: str = "gpt-6.2-sol"
    # 技能库在本机的哪几个文件夹（GitHub 仓库的克隆），排在最前的当自家的。空着就不带技能库
    skill_dirs: tuple[Path, ...] = ()
    skill_pinned: tuple[str, ...] = ()  # 摆在明面上给助手挑的那几张，写技能的编号。空着就是第一个文件夹里的全部
    # 画假图的假接口，只给测试用：测试和走查页面的脚本自己打开它。给人用的平台里没有它，不会有人拿假图当真
    practice_model: bool = field(default_factory=lambda: os.getenv("PRACTICE_MODEL", "") == "1")
    miniprogram_key: str = field(default="", repr=False)  # 小程序的通行码。空着就不接小程序
    connect_dir: Path | None = None  # 连 LibTV 的授权存在哪个文件夹。留空就是数据目录里的 connect
    libtv_url: str = ""  # 留空就连真的 LibTV。拿假的 LibTV 走查页面时，指到本机那个（scripts/smoke_libtv.py）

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
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "").strip() or "deepseek-flash",
        intent_brain=os.getenv("INTENT_BRAIN", "").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_intent_model=os.getenv("GEMINI_INTENT_MODEL", "").strip() or DEFAULT_GEMINI_INTENT_MODEL,
        agent_model=os.getenv("AGENT_MODEL", "").strip() or "claude-opus-5-6",
        gpt_agent_model=os.getenv("OPENAI_AGENT_MODEL", "").strip() or "gpt-6.2-sol",
        skill_dirs=tuple(Path(folder.strip()) for folder in os.getenv("SKILL_DIRS", "").split(";") if folder.strip()),
        skill_pinned=tuple(name.strip() for name in os.getenv("SKILL_PINNED", "").split(";") if name.strip()),
        miniprogram_key=os.getenv("MINIPROGRAM_KEY", "").strip(),
        connect_dir=Path(folder) if (folder := os.getenv("CONNECT_DIR", "").strip()) else None,
        libtv_url=os.getenv("LIBTV_MCP_URL", "").strip(),
    )
