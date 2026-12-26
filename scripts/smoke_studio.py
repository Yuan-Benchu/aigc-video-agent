"""浏览器回归。只启动隔离的本地演示，临时目录保存数据，不加载项目的 .env。
不接大模型，不联网；接了大模型的那些走法在 smoke_assistant.py 里。

可选依赖 playwright 和 Chromium（没有就用电脑里的 Chrome）。在仓库根目录运行 python scripts/smoke_studio.py。
平台用 .venv 里的 Python 起，没有 .venv 就用 --python 指一个。
"""

from __future__ import annotations

import os
import argparse
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import Error, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
os.environ["PRACTICE_MODEL"] = "1"  # 走查用画假图的假接口，平台那个进程会跟着打开它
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
    find("#talk-no-mind").wait_for()
    find("#tab-tasks").click()
    find("#task-empty").wait_for()
    assert find("#model").input_value() == "fake"

    def resize(width):
        page.set_viewport_size({"width": width, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width

    for width in (1440, 961, 768, 390, 320):
        resize(width)
        assert find(".idea").all_inner_texts() == ["动漫插画", "商品海报", "动画短片"]
        assert all(label.is_visible() for label in find(".idea small").all())
    find("#prompt").fill("保留提示词")
    find("#prompt-help").click()
    assert find("#talk-input:focus").count() and find("#panel-chat").is_visible()
    find("#talk-input").fill("")
    find("#tab-chat").focus()
    for panel in ("tasks", "storyboard", "summary"):
        page.keyboard.press("ArrowRight")
        find("#panel-" + panel).wait_for()
        resize(320)
    find("#tab-tasks").click()
    assert find("#prompt").input_value() == "保留提示词"

    find(".idea").first.click()
    assert "橘猫" in find("#talk-input").input_value() and not posts
    # 没接大模型：照关键词猜一张方案卡，不替他交
    find("#talk-input").fill("生成 7 秒的海边慢动作短片")
    find("#talk-send").click()
    find(".talk-card.plan .adjustment").first.wait_for()
    assert "/api/tasks" not in posts
    find("#tab-tasks").click()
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

    # 刷新时正好有一张在自己改字，列表会抢在评测读到之前先画：评过的结果照样要出来。改字的记录是在浏览器里假装的
    find(".task").first.get_by_role("button", name="评测").click()
    find("dialog button[value=confirm]").click()
    find(".task .dimensions").wait_for(timeout=15000)
    evaluated = next(iter(page.request.get(base + "/api/evaluations").json()["evaluations"]))
    going_on = {"repairs": {evaluated: {"status": "running", "expected": ["开业"], "steps": []}}, "rounds": 2}
    page.route(base + "/api/repairs", lambda route: route.fulfill(json=going_on))
    held = []
    page.route(base + "/api/evaluations", lambda route: held.append(route))
    page.reload()
    find("#tab-tasks").click()
    find(".task .repair").wait_for()
    held.pop().continue_()
    find(".task .dimensions").wait_for()
    page.unroute(base + "/api/repairs")
    page.unroute(base + "/api/evaluations")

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
    find("#tab-tasks").click()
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

    # 拆镜头时模型一直不回话：停得下来，大纲还在，可以再拆
    held.clear()
    page.route(base + "/api/storyboards", lambda route: held.append(route))
    find("#panel-storyboard").get_by_role("button", name="新建分镜").click()
    find("#sb-brief").fill("片名：够毛线球")
    find("#sb-split").click()
    find("#panel-storyboard").get_by_role("button", name="停下来").click()
    held.pop().abort()
    find("#sb-split:enabled").wait_for()
    assert "已停下" in find("#sb-status").inner_text() and find("#sb-brief").input_value() == "片名：够毛线球"
    resize(320)
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description="浏览器回归")
    parser.add_argument("--python", help="起平台用哪个 Python，默认是 .venv 里的")
    args = parser.parse_args()
    installed = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python = args.python or (str(installed) if installed.exists() else sys.executable)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as data:
        proc = subprocess.Popen([python, "-B", "-c", SERVER, data, str(port)], cwd=ROOT)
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
                try:
                    browser = pw.chromium.launch()
                except Error:  # 没装 Playwright 自带的 Chromium，就用电脑里的 Chrome
                    browser = pw.chromium.launch(channel="chrome")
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
