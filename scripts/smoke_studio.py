"""浏览器回归。只启动隔离的本地演示，临时目录保存数据，不加载项目的 .env。

可选依赖 playwright 和 Chromium。在仓库根目录运行 python scripts/smoke_studio.py。
"""

from __future__ import annotations

import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SERVER = """
import sys
from pathlib import Path
import uvicorn
from app.main import create_app
from app.config import Settings

app = create_app(Settings(Path(sys.argv[1]), poll_interval_seconds=0.2, task_deadline_seconds=30))
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
"""


def exercise(page, base: str) -> None:
    errors, posts = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda r: posts.append(r.url.removeprefix(base)) if r.method == "POST" else None)
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base + "/") else r.abort())
    page.goto(base)
    find = page.locator
    find("#task-empty").wait_for()
    assert find("#model").input_value() == "fake"

    def resize(width):
        page.set_viewport_size({"width": width, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width

    for width in (1440, 961, 768, 390, 320):
        resize(width)
        assert find("#assistant-title").is_visible()
        assert find(".idea").all_inner_texts() == ["动漫插画", "商品海报", "动画短片"]
        assert all(label.is_visible() for label in find(".idea small").all())
    find("#prompt").fill("保留提示词")
    find("#ask-input").fill("未发送的想法")
    find("#prompt-help").click()
    assert find("#ask-input:focus").count() and find(".ask .is-highlighted").count()
    assert find("#prompt").input_value() == "保留提示词"
    assert find("#ask-input").input_value() == "未发送的想法" and not posts
    find("#ask-input").fill("")
    find("#tab-tasks").focus()
    for panel in ("storyboard", "summary", "tasks"):
        page.keyboard.press("ArrowRight")
        find("#panel-" + panel).wait_for()
        resize(320)

    def ask(text: str):
        find("#ask-input").fill(text)
        find("#ask-button").click()
        find("#ask-form[aria-busy=false]").wait_for()

    find(".idea").first.click()
    assert "橘猫" in find("#ask-input").input_value() and not posts
    ask("来一张水母海报和一段鲨鱼视频")
    find(".ask-actions button").filter(has_text="先做图片").click()
    find("#ask-input").press("Enter")
    find("#ask-form[aria-busy=false]").wait_for()
    prompt = find("#prompt").input_value()
    assert find("#assistant-title").is_visible()
    assert "水母" in prompt and "鲨鱼" not in prompt
    find("#ask-reset").click()
    find("#ask-auto").check()
    ask("生成 7 秒的海边慢动作短片")
    assert find(".adjustment").count() and "/api/tasks" not in posts
    find("#ask-reset").click()
    assert not find("#ask-auto").is_checked()
    find("#capability-options label").first.click()
    find("#prompt").fill("本机测试")
    find("#submit-button").click()
    find(".task .badge.ok").first.wait_for(timeout=15000)
    find("#task-filter").select_option("video")
    assert find("#task-empty").is_visible()
    find("#task-filter").select_option("image")
    find("#submit-button").click()
    find("dialog button[value=cancel]").click()
    assert posts.count("/api/tasks") == 1

    # 只在浏览器伪造可用状态。后端没有真实模型，取消弹窗也不应产生任何提交。
    def mock_meta(route):
        data = route.fetch().json()
        for model in data["models"]:
            if model["id"] == "siliconflow-z-image-turbo":
                model["available"] = True
        route.fulfill(json=data)

    resize(1280)
    page.route(base + "/api/meta", mock_meta)
    page.reload()
    find("#model").select_option("siliconflow-z-image-turbo")
    find("#prompt").fill("测试报价")
    find("#submit-button").click()
    assert "0.10 元" in find("dialog").inner_text()
    page.keyboard.press("Escape")
    assert posts.count("/api/tasks") == 1
    find("#tab-storyboard").click()
    find("#sb-brief").fill("咖啡馆开业")
    find("#sb-lines").fill("窗边的咖啡杯 | 缓慢推近\n杯子里的拉花 | 热气升腾")
    find("#panel-storyboard button[type=submit]").click()
    find("#sb-image-model").select_option("siliconflow-z-image-turbo")
    find(".shot").first.get_by_role("button", name="张分镜图").click()
    assert "元" in find("dialog").inner_text()
    page.keyboard.press("Escape")
    assert not any("candidates" in path for path in posts)
    resize(320)

    # 大纲还在写时不让拆镜头，不然拿去拆的是用户那句原话。本机规则不写大纲，这里在浏览器里装作要写
    held = []

    def ask_for_outline(route):
        route.fulfill(json={**route.fetch().json(), "rewrite_request": {"kind": "short_drama", "skills": []}})

    page.route(base + "/api/intent", ask_for_outline)
    page.route(base + "/api/intent/rewrite", lambda route: held.append(route))
    find("#ask-input").fill("生成一个小猫的短剧视频")
    find("#ask-button").click()
    find("#sb-split[disabled]").wait_for()
    held.pop().fulfill(json={"prompt": "片名：够毛线球", "ask": "", "usage": None, "seconds": 0})
    find("#sb-split:enabled").wait_for()
    assert find("#sb-brief").input_value() == "片名：够毛线球"
    assert not errors, errors


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    with tempfile.TemporaryDirectory() as data:
        proc = subprocess.Popen(
            [str(python) if python.exists() else sys.executable, "-B", "-c", SERVER, data, str(port)],
            cwd=ROOT,
        )
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("演示服务启动失败")
                try:
                    with urlopen(base + "/", timeout=1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("演示服务启动超时")
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(locale="zh-CN", reduced_motion="reduce")
                page.set_default_timeout(7000)
                exercise(page, base)
                browser.close()
            print("浏览器回归通过")
        finally:
            proc.terminate()
            proc.wait(timeout=8)


if __name__ == "__main__":
    main()
