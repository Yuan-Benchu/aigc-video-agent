"""对话断了接不接得上：真浏览器里把每种断法各走一遍，看页面上还剩什么，数大模型被问了几次。

大模型是假的：这个脚本在本机开一个，照 Anthropic 的接口回话，问一次记一笔，还能让它「想」着先不回。
平台是真的，单独一个进程，说杀就杀；数据放在临时目录，不加载项目的 .env，不联网。
浏览器和平台、平台和大模型中间各隔着一根「线」（一个转发端口），剪断就是断网，接上就是网好了。

  python scripts/smoke_conversation.py                 走这份代码。哪里丢了、哪里多问了，当场报错
  python scripts/smoke_conversation.py --code 文件夹    走另一份代码，同样的断法，只记不报错。存着的「以前」是提交 dad9e1c，
                                                       用 git archive dad9e1c app docs 拿出来的
  python scripts/smoke_conversation.py --save now      把结果记进 docs/intent/interruptions.json（以前的记成 before）
  python scripts/smoke_conversation.py --waiting       不断线的时候，SSE 和每秒来问一次比一比，也记进那个文件；加 show 只从文件里重算

可选依赖 playwright 和 Chromium（没有就用电脑里的 Chrome）。平台用 .venv 里的 Python 起，没有 .venv 就用 --python 指一个。
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import cycle
from pathlib import Path
from statistics import median
from urllib.parse import urlencode
from urllib.request import urlopen

from playwright.sync_api import Error, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs" / "intent" / "interruptions.json"
SERVER = """
import sys
from pathlib import Path
import uvicorn
from app.main import create_app
from app.config import Settings

settings = Settings(Path(sys.argv[1]), poll_interval_seconds=0.5, task_deadline_seconds=60, anthropic_api_key="not-real", intent_base_url=sys.argv[3])
uvicorn.run(create_app(settings), host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
"""
JUDGE, WRITE = "judge", "write"
WAIT_SECONDS = 20
SAYING = "生成一个小猫够毛线球的短剧视频"
ROUNDS = (SAYING, "画风换成日式动漫的", "结尾改成下雨天")
OUTLINE = {
    "named": ["小猫", "毛线球"], "title": "够毛线球", "hero": "灰猫趴在窗台上", "want": "楼下的毛线球", "trouble": "门关着",
    "turn": "咬住线头把球拽上来", "ending": "抱住球睡着了", "tone": "暖", "ask": "",
}
HAS_OUTLINE = "document.getElementById('sb-brief')?.value.startsWith('片名：够毛线球')"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeModel:
    """假的大模型。asked 是问过它的每一次：判断还是写大纲。hold 让它在某一步收到了先不回，let_go 才回。"""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self._held, self._answering = "", threading.Event()
        model = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                rules, message = body["system"][0]["text"], body["messages"][0]["content"]
                step = WRITE if "大纲编写员" in rules or "改写员" in rules else JUDGE
                model.asked.append(step)
                if step == model._held:
                    model._answering.wait(WAIT_SECONDS)
                said = message.split("<user_input>\n")[-1].split("\n</user_input>")[0]
                self._reply(body["model"], model.write(rules, message) if step == WRITE else model.judge(said))

            def _reply(self, name: str, answer: dict) -> None:
                content = json.dumps({
                    "id": "msg", "type": "message", "role": "assistant", "model": name, "stop_reason": "end_turn", "stop_sequence": None,
                    "content": [{"type": "text", "text": json.dumps(answer, ensure_ascii=False)}], "usage": {"input_tokens": 900, "output_tokens": 60},
                }).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                except OSError:
                    pass  # 平台已经被杀掉了，没人听

            def log_message(self, *_) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def judge(self, said: str) -> dict:
        return {
            "intent": "short_drama", "reason": "要讲一个小故事", "brief": said, "uses_reference_image": False, "hold": False, "question": "", "choices": [],
            "duration_seconds": 0, "shot_count": 0, "shots_said": False, "aspect_ratio": "", "style": "fluffy", "style_stated": False, "use": "story", "needs": [],
            "models_wanted": [], "models_refused": [],
        }

    def write(self, rules: str, message: str) -> dict:
        return OUTLINE

    def hold(self, step: str) -> None:
        self._held = step
        self._answering.clear()

    def let_go(self) -> None:
        self._held = ""
        self._answering.set()

    def wait_until_asked(self, what: str, times: int = 1) -> None:
        deadline = time.monotonic() + WAIT_SECONDS
        while self.asked.count(what) < times:
            assert time.monotonic() < deadline, f"等了 {WAIT_SECONDS} 秒，大模型没被问到第 {times} 次「{what}」"
            time.sleep(0.02)


class Line:
    """两头中间的一根线。剪断以后，正连着的全断，新的也连不上。"""

    def __init__(self, target_port: int) -> None:
        self._target, self._whole, self._ends = target_port, True, set()
        self._listener = socket.create_server(("127.0.0.1", 0), backlog=50)
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def cut(self) -> None:
        self._whole = False
        for end in list(self._ends):
            end.close()

    def mend(self) -> None:
        self._whole = True

    def _accept(self) -> None:
        while True:
            near, _ = self._listener.accept()
            try:
                far = socket.create_connection(("127.0.0.1", self._target), timeout=2) if self._whole else None
            except OSError:  # 平台没开着
                far = None
            if far is None:
                near.close()
                continue
            far.settimeout(None)
            for source, sink in ((near, far), (far, near)):
                self._ends.add(source)
                threading.Thread(target=self._carry, args=(source, sink), daemon=True).start()

    def _carry(self, source: socket.socket, sink: socket.socket) -> None:
        try:
            while data := source.recv(65536):
                sink.sendall(data)
            sink.shutdown(socket.SHUT_WR)  # 这一头说完了。只告诉那一头，先不挂：反方向的可能还没传完
        except OSError:  # 剪断了
            source.close()
            sink.close()
        self._ends.discard(source)


class Studio:
    """平台的那个进程。kill 是直接杀掉，不给它收尾的机会，和断电、任务管理器里结束一样。"""

    def __init__(self, code: Path, python: str, data: str, model_url: str) -> None:
        self.port = free_port()
        self._command = [python, "-X", "utf8", "-B", "-c", SERVER, data, str(self.port), model_url]
        self._code = code
        self.start()

    def start(self) -> None:
        self._process = subprocess.Popen(self._command, cwd=self._code)
        deadline = time.monotonic() + WAIT_SECONDS
        while True:
            assert self._process.poll() is None and time.monotonic() < deadline, "平台没起来"
            try:
                return urlopen(f"http://127.0.0.1:{self.port}/", timeout=1).close()
            except OSError:
                time.sleep(0.1)

    def kill(self) -> None:
        self._process.kill()
        self._process.wait(timeout=8)


class Walk:
    """一种断法走一遍要用的东西，和真人会做的几个动作。"""

    def __init__(self, browser, model: FakeModel, line: Line, studio: Studio, outside: Line | None = None) -> None:
        self.model, self.line, self.studio = model, line, studio
        self.outside = outside  # 平台和大模型之间的那根线
        self.context = browser.new_context(locale="zh-CN", reduced_motion="reduce", viewport={"width": 1280, "height": 900})
        self.errors: list[str] = []
        self.page = self.open_tab()

    def open_tab(self):
        page = self.context.new_page()
        page.set_default_timeout(WAIT_SECONDS * 1000)
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        page.goto(f"http://127.0.0.1:{self.line.port}/")
        self.settle(page)
        return page

    def settle(self, page) -> None:
        """等这一页自己把该读的读完：型号、分镜、上次的对话（以前的版本没有这一样）。"""
        page.wait_for_function("document.getElementById('ask-note').textContent !== ''")
        page.evaluate("""async () => {
            await workspaceReady;
            if (typeof conversationReady !== "undefined") await conversationReady;
        }""")

    def refresh(self, page=None) -> None:
        (page or self.page).reload()
        self.settle(page or self.page)

    def say(self, text: str, page=None, twice: bool = False) -> None:
        page = page or self.page
        page.locator("#ask-input").fill(text)
        button = page.locator("#ask-button")
        button.dblclick() if twice else button.click()

    def until_idle(self, page=None) -> None:
        (page or self.page).locator("#ask-form:not([aria-busy=true])").wait_for()

    def seen(self, page=None) -> dict:
        """页面上现在看得到什么：说过几句、几张方案卡、表单里有没有写好的大纲。"""
        return (page or self.page).evaluate(f"""() => ({{
            sentences: document.querySelectorAll(".ask-turn.user").length, plans: document.querySelectorAll(".ask-plan").length,
            outline: Boolean({HAS_OUTLINE}) }})""")

    def get_outline(self, page=None, sayings: tuple[str, ...] = (SAYING,)) -> str:
        """像真人那样把大纲弄到手：页面上在写就等着，有「接着写」「再写一次」就点，都没有就只好从头再说一遍。回他做了什么。"""
        page = page or self.page
        self.until_idle(page)
        if page.evaluate(HAS_OUTLINE):
            return "等着就行"
        for name in ("接着写", "再写一次"):
            if (button := page.get_by_role("button", name=name)).count():
                button.click()
                page.wait_for_function(HAS_OUTLINE)
                return f"点一下「{name}」"
        for text in sayings:
            self.say(text, page)
            self.until_idle(page)
        page.wait_for_function(HAS_OUTLINE)
        return f"重说 {len(sayings)} 句"


# ---- 每种断法：做到断开、接上为止，回那一刻页面上还剩什么，和人要怎样才拿得到大纲 ----

def refresh_while_judging(walk: Walk) -> tuple[dict, str]:
    walk.model.hold(JUDGE)
    walk.say(SAYING)
    walk.model.wait_until_asked(JUDGE)
    walk.refresh()
    left = walk.seen()
    walk.model.let_go()
    return left, walk.get_outline()


def write_halfway(walk: Walk) -> None:
    """说一句，方案摆出来了，大模型正写着大纲，停在这里。"""
    walk.model.hold(WRITE)
    walk.say(SAYING)
    walk.page.locator(".ask-plan").wait_for()
    walk.model.wait_until_asked(WRITE)


def refresh_while_writing(walk: Walk) -> tuple[dict, str]:
    write_halfway(walk)
    walk.refresh()
    left = walk.seen()
    walk.model.let_go()
    return left, walk.get_outline()


def lose_the_network_while_writing(walk: Walk) -> tuple[dict, str]:
    write_halfway(walk)
    walk.line.cut()
    walk.model.let_go()  # 断着网的时候，后端那边写好了
    time.sleep(1.5)
    walk.line.mend()
    walk.settle(walk.page)
    left = walk.seen()
    return left, walk.get_outline()


def lose_the_model_while_writing(walk: Walk) -> tuple[dict, str]:
    """外网断了：页面和平台还连着，平台连不上大模型。"""
    write_halfway(walk)
    walk.outside.cut()
    walk.model.let_go()
    walk.until_idle()  # 平台自己会再试两次，都没连上才算没写成
    left = walk.seen()
    walk.outside.mend()
    return left, walk.get_outline()


def kill_the_platform_while_writing(walk: Walk) -> tuple[dict, str]:
    write_halfway(walk)
    walk.studio.kill()
    walk.model.let_go()
    walk.studio.start()
    walk.refresh()
    left = walk.seen()
    return left, walk.get_outline()


def open_a_second_tab(walk: Walk) -> tuple[dict, str]:
    walk.say(SAYING)
    walk.page.wait_for_function(HAS_OUTLINE)
    walk.until_idle()
    second = walk.open_tab()
    left = walk.seen(second)
    return left, walk.get_outline(second)


def click_send_twice(walk: Walk) -> tuple[dict, str]:
    """第一下发出去以后，欢迎图收起来，版面往上挪，第二下落在别的按钮上。"""
    walk.say(SAYING, twice=True)
    walk.until_idle()
    return walk.seen(), walk.get_outline()


def send_again_after_a_lost_reply(walk: Walk) -> tuple[dict, str]:
    """后端收到了、也判完了，回音丢在半路。人看到没成，照原样再点一次。"""
    lost = []

    def lose_the_first(route) -> None:
        if lost:
            return route.continue_()
        lost.append(route.request.url)
        route.fetch()
        walk.model.wait_until_asked(JUDGE)
        route.abort()

    walk.page.route(re.compile(r"/api/intent(/conversations/\w+/say)?$"), lose_the_first)
    walk.say(SAYING)
    walk.page.locator(".ask-turn .form-message").wait_for()
    walk.until_idle()
    left = walk.seen()
    assert walk.page.locator("#ask-input").input_value() == SAYING, "没发成的那句，要还给人"
    walk.page.locator("#ask-button").click()
    walk.page.wait_for_function(HAS_OUTLINE)
    walk.until_idle()
    return left, "照原样再点一次"


def refresh_after_three_rounds(walk: Walk) -> tuple[dict, str]:
    for number, text in enumerate(ROUNDS, start=1):
        walk.say(text)
        walk.model.wait_until_asked(WRITE, number)
        walk.until_idle()
    walk.refresh()
    left = walk.seen()
    return left, walk.get_outline(sayings=ROUNDS)


# 名字、怎么断、不断的话本来要问几次（判断、写大纲）、现在的版本应该问几次
CASES = (
    ("判断途中刷新页面", refresh_while_judging, (1, 1), (1, 1)),
    ("写大纲途中刷新页面", refresh_while_writing, (1, 1), (1, 1)),
    ("写大纲途中页面和平台断了线，再连上", lose_the_network_while_writing, (1, 1), (1, 1)),
    ("写大纲途中平台连不上大模型，网好了再来", lose_the_model_while_writing, (1, 1), (1, 2)),  # 断掉的那次没有回音，要再写一遍
    ("写大纲途中平台被杀掉，再起来", kill_the_platform_while_writing, (1, 1), (1, 2)),  # 被杀掉的那次没有回音，要再写一遍
    ("第二个标签页打开同一个对话", open_a_second_tab, (1, 1), (1, 1)),
    ("连点两次「发送」", click_send_twice, (1, 1), (1, 1)),
    ("发出去了，回音丢在半路，再点一次", send_again_after_a_lost_reply, (1, 1), (1, 1)),
    ("聊了三轮再刷新", refresh_after_three_rounds, (3, 3), (3, 3)),
)


def run(browser, code: Path, python: str, case: tuple, strict: bool) -> dict:
    name, act, smooth, expected = case
    model = FakeModel()
    outside = Line(model.port)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        studio = Studio(code, python, data, f"http://127.0.0.1:{outside.port}")
        walk = Walk(browser, model, Line(studio.port), studio, outside)
        try:
            left, did = act(walk)
            asked = Counter(model.asked)
            row = {
                "case": name, "left": left, "to_get_it_back": did, "asked": {JUDGE: asked[JUDGE], WRITE: asked[WRITE]},
                "asked_if_nothing_broke": dict(zip((JUDGE, WRITE), smooth)),
            }
            if strict:
                assert (asked[JUDGE], asked[WRITE]) == expected, f"{name}：大模型被问了 {dict(asked)}，应该是 {expected}"
                assert "重说" not in did, f"{name}：话丢了，人得{did}"
                assert not walk.errors, walk.errors
            return row
        finally:
            model.let_go()
            walk.context.close()
            studio.kill()


# ---- 等的时候：SSE 和隔一会儿来问一次 ----

ASK_EVERY_SECONDS = 1.0
AT_ONCE = 12  # 同时聊几个。只是为了快点量完


class SlowModel(FakeModel):
    """每一步都装作想那么久。秒数是真的大模型跑出来的：话里带着「第几次」，照着去查。"""

    def __init__(self, waits: list[tuple[float, float]]) -> None:
        super().__init__()
        self._waits = waits

    def judge(self, said: str) -> dict:
        time.sleep(self._waits[int(said.split("#")[1])][0])
        return super().judge(said)

    def write(self, rules: str, message: str) -> dict:
        time.sleep(self._waits[int(message.split("#")[1].split("\n")[0])][1])
        return super().write(rules, message)


def _by_sse(root: str) -> tuple[int, list[float]]:
    """一条线听到底。回（发了几次请求，每一条记录写好以后晚了几秒才拿到）。"""
    late = []
    with urlopen(f"{root}/stream", timeout=60) as line_by_line:
        for line in line_by_line:
            if line.startswith(b"data: ") and b'"at"' in line:
                late.append(time.time() - json.loads(line[6:])["at"])
    return 1, late


def _by_asking(root: str) -> tuple[int, list[float]]:
    """每秒来问一次，问到办完为止。"""
    asked, late = 0, []
    while len(late) < 3:  # 用户的话、方案、大纲
        time.sleep(ASK_EVERY_SECONDS)
        items = json.load(urlopen(root, timeout=60))["items"]
        asked, late = asked + 1, [*late, *(time.time() - item["at"] for item in items[len(late):])]
    return asked, late


def measure_waiting(code: Path, python: str) -> list[dict]:
    """同一次对话，两种办法同时等。等多久照真的来：判断用两级接力连着问的秒数，写大纲用 48 份大纲各自的秒数。"""
    def seconds(path: str, wanted=lambda row: True) -> list[float]:
        rows = (json.loads(line) for line in (ROOT / "docs" / path).read_text(encoding="utf-8").splitlines())
        return [row["seconds"] for row in rows if wanted(row)]

    judged = seconds("intent/timing.jsonl", lambda row: (row["way"], row["mood"]) == ("relay", "warm"))
    waits = list(zip(cycle(judged), seconds("outline/results/new/outlines.jsonl")))
    model = SlowModel(waits)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        studio = Studio(code, python, data, model.url)

        def one(number: int) -> dict:
            root = f"http://127.0.0.1:{studio.port}/api/intent/conversations/{uuid.uuid4().hex}"
            body = urlencode({"text": f"{SAYING}#{number}", "request_id": str(number), "method": "claude"}).encode()
            urlopen(f"{root}/say", data=body, timeout=60).close()
            with ThreadPoolExecutor(2) as both:
                sse, asking = both.submit(_by_sse, root), both.submit(_by_asking, root)
                row = {"seconds": [round(wait, 2) for wait in waits[number]]}
                for name, (requests, late) in (("sse", sse.result()), ("asking", asking.result())):
                    row[name] = {"requests": requests, "late": [round(wait, 3) for wait in late[1:]]}  # 第一条是用户自己的话，不用等
            return row

        try:
            with ThreadPoolExecutor(AT_ONCE) as pool:
                return list(pool.map(one, range(len(waits))))
        finally:
            studio.kill()


def show_waiting(rows: list[dict]) -> None:
    for name, words in (("sse", "SSE 一条线等着"), ("asking", f"每 {ASK_EVERY_SECONDS:g} 秒来问一次")):
        late = [wait for row in rows for wait in row[name]["late"]]
        print(f"{words}：{len(rows)} 句话一共发了 {sum(row[name]['requests'] for row in rows)} 次请求，"
              f"记录写好以后，一半的时候晚不到 {median(late):.2f} 秒拿到，最慢晚 {max(late):.2f} 秒")


def show(rows: list[dict]) -> None:
    for row in rows:
        left, asked, smooth = row["left"], row["asked"], row["asked_if_nothing_broke"]
        print(f"{row['case']}：页面上还剩 {left['sentences']} 句话、{left['plans']} 张方案，大纲{'在' if left['outline'] else '不在'}；"
              f"要拿到大纲：{row['to_get_it_back']}；大模型被问 {asked[JUDGE]} 次判断、{asked[WRITE]} 次写大纲（不断的话 {smooth[JUDGE]}、{smooth[WRITE]}）")


def save(**parts) -> None:
    saved = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.is_file() else {}
    RESULT.write_text(json.dumps({**saved, **parts}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="对话断了接不接得上，每种断法走一遍")
    parser.add_argument("--code", type=Path, default=ROOT, help="走哪一份代码，默认是这一份")
    parser.add_argument("--python", help="起平台用哪个 Python，默认是 .venv 里的")
    parser.add_argument("--only", help="只走名字里带这几个字的")
    parser.add_argument("--save", choices=("before", "now"), help="把结果记进 docs/intent/interruptions.json 的哪一栏")
    parser.add_argument("--waiting", nargs="?", const="run", choices=("run", "show"), help="比 SSE 和每秒来问一次")
    args = parser.parse_args()
    installed = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python = args.python or (str(installed) if installed.exists() else sys.executable)
    if args.waiting:
        if args.waiting == "run":
            save(waiting=measure_waiting(args.code.resolve(), python))
        return show_waiting(json.loads(RESULT.read_text(encoding="utf-8"))["waiting"])
    cases = [case for case in CASES if not args.only or args.only in case[0]]

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Error:  # 没装 Playwright 自带的 Chromium，就用电脑里的 Chrome
            browser = pw.chromium.launch(channel="chrome")
        rows = [run(browser, args.code.resolve(), python, case, strict=args.code.resolve() == ROOT) for case in cases]
        browser.close()
    show(rows)
    if args.save:
        save(**{args.save: rows})


if __name__ == "__main__":
    main()
