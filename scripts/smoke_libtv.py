"""连接 LibTV 的浏览器回归：点连接、同意、选可灵、传首帧、看清积分、出片、断开，从头点到尾。
中间故意出两回岔子：片子做到一半授权没了，提交的回音没回到页面上。两回都不许多交一次，也就不会多扣积分。

LibTV 是假的（scripts/fake_libtv.py），开在本机另一个端口上，不联网，不碰真账号，不扣积分。
平台是真的，数据放在临时目录，不加载项目的 .env。
可选依赖 playwright 和 Chromium（没有就用电脑里的 Chrome）。在仓库根目录运行 python scripts/smoke_libtv.py，加 --shots <文件夹> 会把每一步截下来。
平台用 .venv 里的 Python 起，没有 .venv 就用 --python 指一个。
"""

from __future__ import annotations

import os
import argparse
import json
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
KLING = "libtv-kling-4-5"
WIDTHS = (1440, 375)
SERVER = """
import sys
from pathlib import Path
import uvicorn
from app.main import create_app
from app.config import Settings

settings = Settings(Path(sys.argv[1]), poll_interval_seconds=0.3, task_deadline_seconds=60, libtv_url=sys.argv[3])
uvicorn.run(create_app(settings), host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(url: str, process: subprocess.Popen) -> None:
    for _ in range(200):
        if process.poll() is not None:
            raise RuntimeError(f"没起来：{url}")
        try:
            urlopen(url, timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"等太久了：{url}")


def exercise(page, base: str, libtv: str, shoot) -> None:
    find, errors, size = page.locator, [], page.viewport_size
    page.on("pageerror", lambda error: errors.append(str(error)))

    def fits() -> None:
        """这个宽度和最窄的手机上，整页、小窗口、窗口里能滚的那一列，都不许横着撑出去。"""
        for width in (size["width"], 320):
            page.set_viewport_size({**size, "width": width})
            too_wide = page.evaluate("""() => [document.documentElement, ...document.querySelectorAll("dialog[open], dialog[open] .info-list")]
                .filter((node) => node.scrollWidth > node.clientWidth).map((node) => node.className || node.tagName)""")
            assert not too_wide, (width, too_wide)
        page.set_viewport_size(size)

    def group() -> list:
        """创作台的型号下拉里 LibTV 那一组：组名，然后每一条的字和能不能选。"""
        return find("#model optgroup").evaluate("node => [node.label, ...[...node.children].map(o => [o.textContent, o.disabled])]")

    def panel_says(words: str) -> None:
        find(".connect", has_text=words).wait_for()

    def answer(choice: str, words: str) -> None:
        """点「连接 LibTV」，在新开的那一页上点同意或者不同意。"""
        with page.context.expect_page() as opened:
            find(".connect button").click()
        tab = opened.value
        tab.locator(choice).click()
        tab.get_by_role("heading", name=words).wait_for()
        assert "code=" not in tab.url  # 一次性的授权码用完就从地址栏抹掉
        tab.close()

    page.goto(base)
    find("#tab-tasks").click()  # 打开先是创作助手那一页
    find("#task-empty").wait_for()
    find("#capability-options label", has_text="图生视频").click()
    find("#prompt").fill("一只橘猫在列车窗边打盹，尾巴慢慢晃，窗外的海一直往后退。")
    label, *options = group()
    assert label == "先连接 LibTV" and len(options) == 4 and all(disabled for _, disabled in options)

    # 没连的时候：说清要做什么、令牌存在哪；点不同意，什么都不变
    find("#connect-libtv").click()
    panel_says("令牌只存在这台电脑上")
    shoot("1_没连上")
    fits()
    answer("#refuse", "没连上")
    panel_says("没连上，再点一次")
    # 浏览器拦住新标签页的时候，留一个链接给人自己点。拿到别的浏览器里去点也行，人一回到这里就更新
    page.evaluate("() => { window.openTab = window.open; window.open = () => null; }")
    find(".connect button").click()
    link = find(".connect a").get_attribute("href")
    elsewhere = page.context.browser.new_page()
    elsewhere.goto(link)
    elsewhere.locator("#agree").click()
    elsewhere.get_by_role("heading", name="连好了").wait_for()
    elsewhere.context.close()
    page.evaluate("() => { window.open = window.openTab; window.dispatchEvent(new Event('focus')); }")
    panel_says("积分管理")
    find(".connect button").click()
    panel_says("断开了")

    answer("#agree", "连好了，可以关掉这一页")
    panel_says("LibTV 已连接")
    panel_says("积分管理")  # 核对完了：能用，还剩多少积分要去哪看
    assert "先连接 LibTV" not in find("dialog[open]").inner_text()  # 下面的清单跟着变了
    shoot("2_连上了")
    fits()
    find("dialog[open]").get_by_role("button", name="知道了").click()
    assert find("#prompt").input_value().startswith("一只橘猫") and find("#connect-libtv").is_hidden()

    # 选可灵，传首帧，确认框写清积分，片子回到记录里
    label, *options = group()
    assert label == "LibTV" and not any(disabled for _, disabled in options) and "每秒 12 积分" in options[0][0]
    find("#model").select_option(KLING)
    assert "约 60 积分" in find("#submit-button").inner_text()
    frame = find(".idea img").first.screenshot()
    find("#image").set_input_files({"name": "first.png", "mimeType": "image/png", "buffer": frame})
    shoot("3_选好可灵")
    find("#submit-button").click()
    assert "约 60 积分" in find("dialog[open]").inner_text()
    shoot("4_确认积分")
    fits()
    find("dialog button[value=confirm]").click()
    clip = find(".task video").first
    clip.wait_for(timeout=20000)
    page.wait_for_function("document.querySelector('.task video').readyState >= 2")
    saved = clip.get_attribute("src").split("#")[0]
    assert urlopen(base + saved).read() == urlopen(f"{libtv}/clip/original").read(), "片子要原样取回来，一个字节都不能变"
    assert "约 60 积分" in find(".task .task-meta").first.inner_text()
    clip.scroll_into_view_if_needed()
    shoot("5_片子回来了")
    sent = [given for tool, given in json.load(urlopen(f"{libtv}/ran")) if tool == "create_node"]
    assert len(sent) == 1, "只该交一次，多交一次就多扣一次积分"
    assert (sent[0]["model"], sent[0]["params"]) == ("kling-v4-5", {"resolution": "480p", "duration": 5, "count": 1})

    # 片子做到一半，授权没了：卡片上写着为什么一直没结果，下拉框旁边露出「连接 LibTV」；重新连上接着取，不会再交一次
    urlopen(f"{libtv}/hold").close()
    find("#prompt").fill("橘猫醒了，伸了个懒腰。")
    find("#submit-button").click()
    find("dialog button[value=confirm]").click()
    find(".task .badge", has_text="排队中").or_(find(".task .badge", has_text="生成中")).first.wait_for()
    urlopen(f"{libtv}/take-back").close()
    find(".task", has_text="还没拿到结果，会接着问。原因：先连接 LibTV").wait_for()
    shoot("5b_做到一半授权没了")
    find("#connect-libtv").click()
    answer("#agree", "连好了，可以关掉这一页")
    panel_says("积分管理")
    find(".connect button").click()  # 自己点断开的话，当场就提醒
    panel_says("还有 1 条片子没取回来")
    answer("#agree", "连好了，可以关掉这一页")
    panel_says("积分管理")
    find("dialog[open]").get_by_role("button", name="知道了").click()
    urlopen(f"{libtv}/let-go").close()
    page.wait_for_function("document.querySelectorAll('.task video').length === 2")
    assert find(".task .task-error").count() == 0, "拿到片子以后，那句「还没拿到」要擦掉"
    assert [tool for tool, _ in json.load(urlopen(f"{libtv}/ran"))].count("create_node") == 2
    find("#model").select_option(KLING)  # 授权没了的时候它变灰了，选中的换成了别的

    # 分镜工坊也选得到
    find("#tab-storyboard").click()
    find("#sb-brief").fill("列车上的猫")
    find("#sb-lines").fill("橘猫趴在窗边 | 尾巴慢慢晃\n窗外的海 | 镜头缓缓右移")
    find("#panel-storyboard button[type=submit]").click()
    find("#sb-video-model").select_option(KLING)
    find(".shot").first.get_by_role("button", name="用选中的图生成视频（约 60 积分）").wait_for()
    assert find("#sb-video-model optgroup").get_attribute("label") == "LibTV"
    shoot("6_分镜工坊")
    fits()

    # 平台收下了，回音却没回到页面上（正好赶上重启）：人照原样再点一次，LibTV 那边只能多出一条
    shot, asked = find(".shot").first, []
    shot.get_by_role("button", name="张分镜图").click()
    shot.locator("button.candidate").first.click()
    shot.locator(".candidate-tag").wait_for()

    def lose_the_first_answer(route) -> None:
        asked.append(route)
        if len(asked) == 1:
            route.fetch()
            route.abort()
        else:
            route.continue_()

    page.route("**/shots/1/video", lose_the_first_answer)
    for outcome in ("#sb-shot-status-1.form-message", ".shot video.shot-video"):
        shot.get_by_role("button", name="用选中的图生成视频（约 60 积分）").click()
        find("dialog button[value=confirm]").click()
        find(outcome).wait_for(timeout=20000)
    assert len(asked) == 2 and [tool for tool, _ in json.load(urlopen(f"{libtv}/ran"))].count("create_node") == 3

    # 断开：令牌删掉，型号又变灰
    find("#model-list").click()
    panel_says("积分管理")
    find(".connect button").click()
    panel_says("断开了")
    page.wait_for_function("models.filter(onLibTV).every((model) => !model.available)")
    shoot("7_断开了")
    find("dialog[open]").get_by_role("button", name="知道了").click()
    page.wait_for_function("!document.querySelector('#sb-video-model optgroup')")
    assert not errors, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="拿假的 LibTV 把连接到出片走一遍")
    parser.add_argument("--shots", type=Path, help="截图存到哪个文件夹")
    parser.add_argument("--clip", type=Path, help="拿哪段片子当「生成」的结果")
    parser.add_argument("--python", help="起平台用哪个 Python，默认是 .venv 里的")
    args = parser.parse_args()
    python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    command = [args.python or (str(python) if python.exists() else sys.executable), "-X", "utf8", "-B"]
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Error:  # 没装 Playwright 自带的 Chromium，就用电脑里的 Chrome
            browser = pw.chromium.launch(channel="chrome")
        for width in WIDTHS:
            libtv, base = (f"http://127.0.0.1:{free_port()}" for _ in range(2))
            clip = ["--clip", str(args.clip.resolve())] if args.clip else []
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
                servers = [
                    subprocess.Popen([*command, "scripts/fake_libtv.py", "--port", libtv.rsplit(":", 1)[1], *clip], cwd=ROOT),
                    subprocess.Popen([*command, "-c", SERVER, data, base.rsplit(":", 1)[1], f"{libtv}/mcp"], cwd=ROOT),
                ]
                try:
                    for url, server in zip((f"{libtv}/ran", base), servers):
                        wait_for(url, server)
                    page = browser.new_page(locale="zh-CN", reduced_motion="reduce", viewport={"width": width, "height": 900})
                    page.set_default_timeout(8000)
                    exercise(page, base, libtv, lambda name: args.shots and page.screenshot(path=args.shots / f"{width}_{name}.png"))
                    page.context.close()
                    assert not list((Path(data) / "connect").glob("*.json")), "断开以后，令牌不该还在"
                finally:
                    for server in servers:
                        server.terminate()
                        server.wait(timeout=8)
            print(f"{width} 宽走通了")
        browser.close()


if __name__ == "__main__":
    main()
