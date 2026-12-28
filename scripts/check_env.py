"""检查本机配置对不对。只说「有没有」，不会把密钥内容打印出来。

用法：python scripts/check_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT, load_settings  # noqa: E402
from app.connect.libtv import MCP_URL, LibTV  # noqa: E402
from app.providers.catalog import build_model_listings  # noqa: E402


def main() -> None:
    env_file = PROJECT_ROOT / ".env"
    settings = load_settings()
    print(f".env 文件：{'有' if env_file.exists() else '没有（只能用假接口）'}")
    print(f"数据目录：{settings.data_dir}")
    print(f"轮询间隔：{settings.poll_interval_seconds} 秒")
    print(f"任务期限：{settings.task_deadline_seconds} 秒")
    for name, configured in (("DeepSeek", settings.deepseek_api_key), ("Claude", settings.anthropic_api_key), ("GPT", settings.openai_api_key),
                             ("Gemini", settings.gemini_api_key)):
        print(f"大模型 {name}：{'已配置' if configured else '未配置'}")
    print("型号：")
    # 只看本机存没存着授权，不去连 LibTV
    libtv = LibTV(settings.connect_dir or settings.data_dir / "connect", url=settings.libtv_url or MCP_URL)
    for listing in build_model_listings(settings, libtv):
        state = "能用" if listing.available else listing.not_ready or f"还没填 {'、'.join(listing.missing_settings)}"
        print(f"  {listing.provider.label}：{state}")


if __name__ == "__main__":
    main()
