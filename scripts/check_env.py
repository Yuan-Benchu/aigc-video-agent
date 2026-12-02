"""检查本机配置对不对。只说「有没有」，不会把密钥内容打印出来。

用法：python scripts/check_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT, load_settings  # noqa: E402


def main() -> None:
    env_file = PROJECT_ROOT / ".env"
    settings = load_settings()
    print(f".env 文件：{'有' if env_file.exists() else '没有（会用默认值，模型接口是 fake）'}")
    print(f"模型接口：{settings.provider_name}")
    print(f"数据目录：{settings.data_dir}")
    print(f"轮询间隔：{settings.poll_interval_seconds} 秒")
    print(f"任务期限：{settings.task_deadline_seconds} 秒")


if __name__ == "__main__":
    main()
