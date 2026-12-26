"""创作助手的页面：真浏览器里从头到尾用一遍，再把每种断法各走一遍，数大模型被问了几次。

大模型是假的：这个脚本在本机开一个，照 Anthropic 的接口一点一点往回送字，问一次记一笔，还能让它写到一半停住。
平台是真的，单独一个进程，说杀就杀；数据放在临时目录，不加载项目的 .env，不联网。
浏览器和平台中间隔着一根「线」（一个转发端口），剪断就是断网，接上就是网好了。

  python scripts/smoke_assistant.py                     哪一样不对，当场报错
  python scripts/smoke_assistant.py --shots 文件夹       顺手在三个宽度各截一套图
  python scripts/smoke_assistant.py --only 杀掉          只走名字里带这几个字的
  python scripts/smoke_assistant.py --save              把每一样问了几次记进 docs/assistant/interruptions.json

要 playwright 和电脑里的 Chrome。平台用 .venv 里的 Python 起，没有 .venv 就用 --python 指一个。
"""

from __future__ import annotations

import os
import argparse
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
os.environ["PRACTICE_MODEL"] = "1"  # 走查用画假图的假接口，平台那个进程会跟着打开它
sys.path.insert(0, str(ROOT))
RESULT = ROOT / "docs" / "assistant" / "interruptions.json"
SERVER = """
import sys
from pathlib import Path
import uvicorn
from app.main import create_app
from app.config import Settings

key, skills = ("not-real" if sys.argv[3] else ""), ((Path(sys.argv[4]),) if sys.argv[4] else ())
settings = Settings(Path(sys.argv[1]), poll_interval_seconds=0.3, task_deadline_seconds=60,
                    anthropic_api_key=key, intent_base_url=sys.argv[3], skill_dirs=skills)
uvicorn.run(create_app(settings), host="127.0.0.1", port=int(sys.argv[2]), log_level="critical")
"""
WAIT_SECONDS = 20
EVENT_SECONDS = 0.006  # 两个事件之间停这么久，像真的在写
WIDTHS = (390, 900, 1440)


def claude_events(step: dict) -> list[bytes]:
    from tests import fake_minds  # 要装着平台那几个包

    return fake_minds.claude_events(step)


# ---- 假的大模型写的东西 ----

SCRIPT_TITLE = "最后一碗面"
BEATS = [
    ("面馆门口，傍晚下雨", "老周把「今天打烊」的牌子翻过来，手停在半空", [("老周", "最后一天了。", "小声")], "雨声"),
    ("面馆里", "一个浑身湿透的姑娘推门进来，抱着一只纸箱", [("姑娘", "还能下一碗吗？", "喘着气")], "门铃响"),
    ("灶台前", "老周看了看空荡荡的锅，重新点火", [("老周", "坐吧，面管够。", "不抬头")], "打火声"),
    ("靠窗的桌子", "姑娘从纸箱里拿出一张旧照片，照片上是年轻的老周和一个小女孩", [("姑娘", "您认得她吗？", "盯着他")], ""),
    ("灶台前", "老周手里的筷子掉进锅里，水花溅起来", [("老周", "你从哪儿拿的？", "声音发抖")], "水声"),
    ("靠窗的桌子", "姑娘把照片翻过来，背面写着一行字", [("姑娘", "我妈让我替她还一碗面钱。", "忍着哭")], ""),
    ("面馆里", "老周端来一碗卧了两个蛋的面，在她对面坐下", [("老周", "钱收过了。", "笑了一下"), ("姑娘", "什么时候？", "愣住")], "碗放在桌上"),
    ("面馆门口，雨停了", "老周把「今天打烊」又翻回「营业中」", [("旁白", "有些账，一辈子都不用还。", "平静")], "门铃响"),
]
PEOPLE = [
    {"name": "老周", "look": "六十岁，花白短发，蓝布围裙", "want": "体面地关店", "voice": "话少，短句"},
    {"name": "姑娘", "look": "二十五岁，齐肩湿发，米色风衣", "want": "替妈妈了一件事", "voice": "先急后慢"},
]
SIZES = ("远景", "中景", "近景", "特写")


def script_content() -> dict:
    beats = [{"seconds": 7.5, "place": place, "picture": picture, "sound": sound,
              "lines": [{"who": who, "text": text, "manner": manner} for who, text, manner in lines]} for place, picture, lines, sound in BEATS]
    return {"change_note": "初稿", "kind": "short_drama", "title": SCRIPT_TITLE, "logline": "面馆打烊那天，来了一个替妈妈还面钱的姑娘",
            "audience": "在外打拼、想家的年轻人，看到照片那一下会停住", "seconds": 60, "aspect_ratio": "9:16", "style": "写实，暖黄灯光，带一点胶片颗粒",
            "characters": PEOPLE, "beats": beats, "must_have": []}


def storyboard_content() -> dict:
    """12 镜：前四格各拆两镜，台词跟第一镜走。"""
    shots = []
    for number, (place, picture, lines, sound) in enumerate(BEATS, start=1):
        for part in range(2 if number <= 4 else 1):
            count = len(shots)
            shots.append({
                "seconds": 5, "size": SIZES[count % 4], "camera": "机位齐胸，慢慢推近" if not part else "侧面跟拍，手持",
                "scene": f"{place}：{picture}" if not part else f"{place}的细节：{['门牌上的雨珠', '滴水的纸箱角', '灶上蓝色的火苗', '照片发黄的边'][number - 1]}",
                "motion": "人物照画面里的动作做完，停住" if not part else "镜头从细节抬到人脸上", "in_frame": ["老周"] if count % 2 == 0 else ["老周", "姑娘"],
                "lines": [] if part else [{"who": who, "text": text, "manner": manner} for who, text, manner in lines],
                "sound": "" if part else sound, "link": "顺着视线接" if count else "", "beats": [number],
            })
    return {"change_note": "照剧本拆", "script_id": "script-1", "kind": "short_drama", "title": SCRIPT_TITLE, "seconds": 60,
            "aspect_ratio": "9:16", "style": "写实，暖黄灯光", "characters": [{"name": one["name"], "look": one["look"]} for one in PEOPLE],
            "shots": shots, "must_have": []}


def next_step(body: dict) -> dict:
    """照用户这句话、和刚用过哪样工具，决定这一步说什么、用什么。"""
    last = body["messages"][-1]["content"]
    if not isinstance(last, str) and last[0]["type"] == "tool_result":
        used = body["messages"][-2]["content"][-1]["name"]
        if used == "read_skill":
            return {"think": ["想怎么埋那张照片"], "use": [("write_script", script_content())]}
        return {"say": {
            "write_script": "写好了，**60 秒，8 格**：\n- 第 4 格拿出照片\n- 结尾把牌子翻回来<choices>拆成分镜|结尾再狠一点</choices>",
            "write_storyboard": "拆成了 12 镜，台词一字没改。看着行就送进分镜工坊。",
            "edit_paper": "第 3 格改紧了。",
            "prepare_generation": "方案摆好了，点「开始生成」就出图。",
        }[used]}
    said = (last if isinstance(last, str) else last[-1]["text"]).split("\n")[-1]
    if "短剧" in said:
        return {"say": "我先读一张技能卡。", "use": [("read_skill", {"skill": "short-hook"})]}
    if "拆成分镜" in said:
        return {"think": ["数一数要几镜"], "use": [("write_storyboard", storyboard_content())]}
    if "紧张" in said:
        return {"use": [("edit_paper", {"paper_id": "script-1", "change_note": "第 3 格更紧", "changes": [
            {"op": "replace", "row": 3, "value": {"picture": "老周盯着空锅看了很久，猛地拧开火"}}]})]}
    if "海报" in said:
        return {"use": [("prepare_generation", {"kind": "poster_image", "request": "给「周记面馆」画一张开业海报，写上「开业大吉」，竖版 3:4",
                                                "uses_picture": False, "start_now": False})]}
    return {"say": "在的。想写剧本、拆分镜，还是画张图？直接说。"}


JUDGEMENT = {
    "intent": "poster_image", "reason": "要一张带字的海报", "brief": "给「周记面馆」画一张开业海报，写上「开业大吉」，竖版 3:4", "uses_reference_image": False,
    "hold": False, "question": "", "choices": [], "duration_seconds": 0, "shot_count": 0, "shots_said": False, "aspect_ratio": "3:4",
    "style": "fluffy", "style_stated": False, "use": "shop", "needs": [], "models_wanted": [], "models_refused": [],
}
PROMPT = "竖版 3:4 开业海报：暖黄灯光下的小面馆门口，红色横幅写着「开业大吉」，招牌「周记面馆」，热气腾腾的一碗面摆在前景。"


class FakeModel:
    """假的大模型。asked 是问过它的每一次：想一步、判类别、改提示词。hold 让它写某样工具写到一半停住，let_go 才接着送。"""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.bodies: list[dict] = []
        self.held = ""
        self.waiting, self._go = threading.Event(), threading.Event()
        model = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                try:
                    model.stream(self, body) if body.get("stream") else model.answer(self, body)
                except OSError:
                    pass  # 平台已经被杀掉了、点了停，没人听

            def log_message(self, *_) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stream(self, handler, body: dict) -> None:
        self.asked.append("想一步")
        self.bodies.append(body)
        step = next_step(body)
        events = claude_events(step)
        halfway = len(events) * 2 // 3 if self.held and any(name == self.held for name, _ in step.get("use", [])) else -1
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for number, event in enumerate(events):
            if number == halfway:
                self.held = ""
                self.waiting.set()
                self._go.wait(WAIT_SECONDS)
            handler.wfile.write(event)
            handler.wfile.flush()
            time.sleep(EVENT_SECONDS)

    def answer(self, handler, body: dict) -> None:
        judging = "intent" in body["output_config"]["format"]["schema"]["properties"]
        self.asked.append("判类别" if judging else "改提示词")
        content = json.dumps({
            "id": "msg", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": "end_turn", "stop_sequence": None,
            "content": [{"type": "text", "text": json.dumps(JUDGEMENT if judging else {"prompt": PROMPT}, ensure_ascii=False)}],
            "usage": {"input_tokens": 900, "output_tokens": 60},
        }).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(content)))
        handler.end_headers()
        handler.wfile.write(content)

    def hold(self, tool: str) -> None:
        self.held = tool
        self.waiting.clear()
        self._go.clear()

    def wait_until_held(self) -> None:
        assert self.waiting.wait(WAIT_SECONDS), "等了很久，大模型没写到要停的地方"

    def let_go(self) -> None:
        self.held = ""
        self._go.set()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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
    """平台的那个进程。kill 是直接杀掉，不给它收尾的机会，和断电、任务管理器里结束一样。model_url 空着就是没接大模型。"""

    def __init__(self, code: Path, python: str, data: str, model_url: str, skills: str = "") -> None:
        self.port = free_port()
        self._command = [python, "-X", "utf8", "-B", "-c", SERVER, data, str(self.port), model_url, skills]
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


def fake_skills(folder: Path) -> str:
    """现写两张假的技能卡。"""
    for name, title in (("short-hook", "短剧怎么开头"), ("poster-words", "海报上的字")):
        card = folder / "Jianjiskills" / "skills" / name
        card.mkdir(parents=True)
        (card / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {title}\n---\n# {title}\n\n前三秒先给人一个放不下的画面。\n", encoding="utf-8")
    return str(folder / "Jianjiskills" / "skills")


class Walk:
    """走一遍要用的东西，和真人会做的几个动作。"""

    def __init__(self, browser, folder: Path, python: str, shots: Path | None, mind: bool = True) -> None:
        self.model, self.shots, self.errors = FakeModel(), shots, []
        self.studio = Studio(ROOT, python, str(folder / "data"), self.model.url if mind else "", fake_skills(folder))
        self.line = Line(self.studio.port)
        self.context = browser.new_context(locale="zh-CN", reduced_motion="reduce", viewport={"width": 1440, "height": 900})
        self.page = self.open_tab()

    def close(self) -> None:
        self.model.let_go()
        self.context.close()
        self.studio.kill()

    def open_tab(self):
        page = self.context.new_page()
        page.set_default_timeout(WAIT_SECONDS * 1000)
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        page.goto(f"http://127.0.0.1:{self.line.port}/")
        self.settle(page)
        return page

    def settle(self, page) -> None:
        """等这一页自己把该读的读完：型号、上次的对话、技能库。"""
        page.evaluate("async () => { await workspaceReady; await conversationReady; await aboutReady; await planMetaReady; }")

    def reload(self) -> None:
        self.page.reload()
        self.settle(self.page)

    def find(self, selector: str):
        return self.page.locator(selector)

    def say(self, text: str, twice: bool = False) -> None:
        self.find("#talk-input").fill(text)
        button = self.find("#talk-send")
        button.dblclick() if twice else button.click()

    def idle(self, page=None) -> None:
        (page or self.page).wait_for_function("!talkBusy && !restoring")

    def talk(self, text: str) -> None:
        turns = self.find("#thread .turn.helper").count()
        self.say(text)
        self.find("#thread .turn.helper").nth(turns).locator(".prose p, .prose li").first.wait_for()
        self.idle()

    def papers(self, page=None) -> dict:
        return (page or self.page).evaluate("async () => (await (await fetch(`/api/conversations/${conversationId}/papers`)).json()).papers")

    def kept(self, page=None) -> dict:
        """页面上现在看得到什么：说过几句、几份稿子、稿纸上几行。"""
        page = page or self.page
        return page.evaluate("""() => ({ said: document.querySelectorAll("#thread .turn.user").length, papers: papers.size,
            rows: document.querySelectorAll("#sheet tbody tr").length })""")

    def snap(self, name: str, opened: str = "") -> None:
        """三个宽度各看一眼：页面不能左右滚，创作助手那一页连上下也不滚。opened 是每换一个宽度要重新点开的菜单。"""
        for width in WIDTHS:
            self.page.set_viewport_size({"width": width, "height": 844 if width == 390 else 900})
            self.page.wait_for_timeout(120)
            if opened:
                self.find(f'[popovertarget="{opened}"]').click()
                self.find(f"#{opened} button").first.wait_for()
            wide = self.page.evaluate("""() => [...document.querySelectorAll("#sheet, #talk-scroll, #paper-bar, .talk-head, .talk-foot, html")]
                .filter((node) => node.offsetParent !== null || node === document.documentElement)
                .filter((node) => node.scrollWidth > node.clientWidth + 1).map((node) => node.id || node.className || node.tagName)""")
            assert not wide, f"{name} 在 {width} 宽时横向装不下：{wide}"
            if self.page.locator("#panel-chat:visible").count():
                assert self.page.evaluate("document.documentElement.scrollHeight <= innerHeight + 1"), f"{name} 在 {width} 宽时整页能上下滚"
            if self.shots:
                self.page.screenshot(path=self.shots / f"{name}-{width}.png")
            if self.shots and width == 390 and self.find("#pane-paper:visible").count():  # 窄屏另有稿子那一页
                self.find("#pane-paper").click()
                self.page.screenshot(path=self.shots / f"{name}稿子-{width}.png")
                self.find("#pane-chat").click()
            if opened:
                self.page.keyboard.press("Escape")
        self.page.set_viewport_size({"width": 1440, "height": 900})


# ---- 从头到尾用一遍。每一样回（名字，大模型被问了几次） ----

def walk_through(walk: Walk) -> list[dict]:
    rows, seen = [], [0]

    def done(name: str, expected: int) -> None:
        asked = len(walk.model.asked) - seen[0]
        seen[0] = len(walk.model.asked)
        assert asked == expected, f"{name}：大模型被问了 {asked} 次，应该是 {expected} 次（{walk.model.asked[-asked:]}）"
        assert not walk.errors, f"{name}：页面报错 {walk.errors}"
        rows.append({"case": name, "asked": asked})

    find, page = walk.find, walk.page
    walk.snap("01-empty")
    find(".starter").first.click()
    assert find("#talk-input").input_value() == "写个一分钟的短剧" and not walk.model.asked, "起手的话只填进框里，不直接发"
    find("#talk-input").fill("你好呀")
    find("#talk-input").press("Enter")
    find("#thread .prose p").first.wait_for()
    walk.idle()
    walk.snap("02-chat")
    done("聊一句", 1)

    walk.model.hold("write_script")
    walk.say("写个一分钟的短剧")
    walk.model.wait_until_held()
    find("#sheet .writing").wait_for()
    early = find("#sheet tbody tr").count()
    assert 0 < early <= 8 and find("#paper-pane").is_visible()
    walk.snap("03-writing")
    walk.model.let_go()
    walk.idle()
    find("#sheet .point").first.wait_for(state="attached")
    assert [paper["version"] for paper in walk.papers()] == [1] and find("#sheet tbody tr").count() == 8
    find(".turn.helper .work summary").last.click()
    assert "Jianjiskills" in find(".turn.helper .work").last.inner_text()
    find(".turn.helper .work summary").last.click()
    walk.snap("04-script")
    done("写剧本，看着它长出来，版本是 1", 3)

    find('.cell[data-path="beats.1.lines"]').click()
    find("#sheet textarea").fill("姑娘（喘着气）：老板，还能下一碗面吗？")
    find("#sheet textarea").press("Control+Enter")
    find('.cell[data-path="beats.1.lines"][role=button]', ).filter(has_text="老板").wait_for()
    find('.cell[data-path="beats.1.sound"]').click()  # 接着改第二格：版本号还是同一版，存的次数不一样了
    find("#sheet textarea").fill("门铃响，雨声")
    find("#sheet textarea").press("Control+Enter")
    find('.cell[data-path="beats.1.sound"][role=button]').filter(has_text="雨声").wait_for()
    assert [paper["version"] for paper in walk.papers()] == [2] and not find("#sheet .form-message").count(), "接连改两格不能说「刚改过」"
    find("#talk-file").set_input_files({"name": "面馆.png", "mimeType": "image/png", "buffer": find(".talk-head").screenshot()})
    find("#talk-chips img").wait_for()
    walk.talk("我改了一句台词，你看看")
    told = json.dumps(walk.model.bodies[-1]["messages"][-1], ensure_ascii=False)
    assert "<hand_edits>" in told and "老板，还能下一碗面吗" in told, "他改了什么，要跟着这句话交上去"
    done("手改一格台词再说一句", 1)

    find('#sheet tbody tr[data-row="3"]').hover()
    find('#sheet tbody tr[data-row="3"] .point').click()
    assert "第 3 格" in find("#talk-chips").inner_text() and page.evaluate("document.activeElement.id") == "talk-input"
    walk.talk("这一格再紧张一点")
    told = json.dumps(walk.model.bodies[-2]["messages"][-1], ensure_ascii=False)
    assert "第 3 格说的" in told and find("#talk-chips").is_hidden()
    find('#sheet tbody tr[data-row="3"]', ).filter(has_text="猛地拧开火").wait_for()
    done("对着第 3 格说", 2)

    find("#paper-bar").get_by_role("button", name="拆成分镜").click()
    find("#sheet.is-storyboard tbody tr").nth(11).wait_for()
    walk.idle()
    find("#paper-bar").get_by_role("button", name="送进分镜工坊").wait_for()
    assert find("#sheet tbody tr").count() == 12
    walk.snap("05-storyboard")
    done("拆成分镜", 2)

    find("#paper-bar").get_by_role("button", name="送进分镜工坊").click()
    find("#panel-storyboard .shot").nth(11).wait_for()
    text = find("#panel-storyboard").inner_text()
    speeches = page.evaluate("[...document.querySelectorAll('#panel-storyboard textarea')].map((box) => box.value).join('\\n')")
    assert "最后一天了" in speeches and "5 秒" in text and "从创作助手送来" in text and "画面里：老周" in text, "工坊里要看得到台词、秒数"
    walk.snap("06-workshop")
    done("送进分镜工坊，那边有台词和秒数", 0)

    find("#tab-chat").click()
    walk.talk("画一张开业海报")
    card = find(".talk-card.plan").last
    card.locator(".card-actions .soft:enabled").wait_for()
    card.scroll_into_view_if_needed()
    walk.snap("07-plan")
    card.locator(".card-actions .soft").click()
    card.locator(".plan-results img").wait_for()
    page.wait_for_function("document.querySelector('.plan-results img').complete")
    assert "null" not in card.inner_text(), "结果下面不能冒出 null"
    find("#talk-scroll").evaluate("(box) => box.scrollTop = box.scrollHeight")
    walk.snap("08-plan-done")
    done("出图方案点开始，图出现在卡片里", 4)

    walk.reload()
    find(".talk-card.plan .plan-results img").wait_for()
    assert find("#thread .turn.user").count() == 6 and find(".talk-card.plan .card-actions").is_hidden()
    done("刷新以后对话、稿子、图都还在", 0)

    find("#talk-new").click()
    find("#welcome").wait_for()
    walk.snap("09-past", opened="past-menu")
    find('[popovertarget="past-menu"]').click()
    find("#past-menu button").first.wait_for()
    find("#past-menu button").first.press("Enter")
    walk.idle()
    find("#sheet tbody tr").first.wait_for()
    done("从「以前的」里打开", 0)
    return rows


# ---- 每种断法 ----

SAYING = "写个一分钟的短剧"


def write_halfway(walk: Walk) -> None:
    walk.model.hold("write_script")
    walk.say(SAYING)
    walk.model.wait_until_held()
    walk.find("#sheet tbody tr").first.wait_for()


def finish(walk: Walk, page=None) -> None:
    """办完以后：一句话、一份稿子、八格，一样不少。"""
    page = page or walk.page
    page.locator("#sheet .point").nth(7).wait_for(state="attached")
    walk.idle(page)
    assert walk.kept(page) == {"said": 1, "papers": 1, "rows": 8}, walk.kept(page)


def refresh_while_writing(walk: Walk) -> None:
    write_halfway(walk)
    walk.reload()
    walk.find("#sheet tbody tr").first.wait_for()  # 写到一半的那几格，刷新回来还看得到
    walk.model.let_go()
    finish(walk)


def cut_the_line_while_writing(walk: Walk) -> None:
    write_halfway(walk)
    walk.line.cut()
    walk.find("#talk-offline").wait_for()
    walk.model.let_go()
    time.sleep(1.0)
    walk.line.mend()
    finish(walk)


def kill_the_platform_while_writing(walk: Walk) -> None:
    write_halfway(walk)
    walk.studio.kill()
    walk.model.let_go()
    walk.studio.start()
    walk.page.get_by_role("button", name="接着办").click()
    finish(walk)


def click_send_twice(walk: Walk) -> None:
    walk.say(SAYING, twice=True)
    finish(walk)
    assert walk.find("#thread .ending").inner_text() == "", "连点两下，第二下不能变成「停下」"


def press_stop(walk: Walk) -> None:
    write_halfway(walk)
    walk.find("#talk-send").click()
    walk.find("#thread .ending").get_by_text("你点了停").wait_for()
    walk.model.let_go()
    walk.idle()
    time.sleep(0.5)
    assert walk.kept() == {"said": 1, "papers": 0, "rows": 0} and walk.find("#paper-pane").is_hidden(), walk.kept()


def open_a_second_tab(walk: Walk) -> None:
    write_halfway(walk)
    second = walk.open_tab()
    second.locator("#sheet tbody tr").first.wait_for()
    walk.model.let_go()
    finish(walk)
    finish(walk, second)


def send_again_after_a_lost_reply(walk: Walk) -> None:
    """后端收到了，回音丢在半路。人看到没成，照原样再点一次。"""
    ids = []

    def lose_the_first(route) -> None:
        ids.append(re.search(r'name="request_id"\r\n\r\n(\w[\w-]*)', route.request.post_data)[1])
        if len(ids) > 1:
            return route.continue_()
        route.fetch()
        route.abort()

    walk.page.route(re.compile(r"/say$"), lose_the_first)
    walk.say(SAYING)
    walk.find("#talk-problem").get_by_text("没等到").wait_for()
    assert walk.find("#talk-input").input_value() == SAYING, "没发成的那句，要还给人"
    walk.find("#talk-send").click()
    finish(walk)
    assert ids[0] == ids[1], "照原样重发，要沿用同一个请求编号"


# 名字、怎么断、大模型该被问几次。不断的话是 3 次：读卡、写剧本、回话
BREAKS = (
    ("写到一半刷新页面", refresh_while_writing, 3),
    ("写到一半剪断网线，再接上", cut_the_line_while_writing, 3),
    ("写到一半杀掉平台，起来点「接着办」", kill_the_platform_while_writing, 4),  # 被杀掉的那次没有回音，要再写一遍
    ("连点两下「发送」", click_send_twice, 3),
    ("写到一半点「停下」", press_stop, 2),
    ("第二个标签页打开同一次对话", open_a_second_tab, 3),
    ("发出去了，回音丢在半路，再点一次", send_again_after_a_lost_reply, 3),
)


def run_break(browser, folder: Path, python: str, shots: Path | None, case: tuple) -> dict:
    name, act, expected = case
    walk = Walk(browser, folder, python, shots)
    try:
        act(walk)
        time.sleep(0.3)
        assert len(walk.model.asked) == expected, f"{name}：大模型被问了 {len(walk.model.asked)} 次，应该是 {expected} 次"
        assert not walk.errors, f"{name}：页面报错 {walk.errors}"
        return {"case": name, "asked": expected, "asked_if_nothing_broke": 2 if act is press_stop else 3, **walk.kept()}
    finally:
        walk.close()


def without_a_mind(browser, folder: Path, python: str, shots: Path | None) -> None:
    walk = Walk(browser, folder, python, shots, mind=False)
    try:
        walk.find("#talk-no-mind").wait_for()
        walk.snap("10-no-mind")
        walk.talk("写个短剧")
        assert "还没接上大模型" in walk.find("#thread .prose").inner_text() and not walk.errors
    finally:
        walk.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="创作助手的页面走查")
    parser.add_argument("--python", help="起平台用哪个 Python，默认是 .venv 里的")
    parser.add_argument("--only", help="只走名字里带这几个字的")
    parser.add_argument("--shots", type=Path, help="三个宽度的截图放哪")
    parser.add_argument("--save", action="store_true", help="结果记进 docs/assistant/interruptions.json")
    args = parser.parse_args()
    installed = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python = args.python or (str(installed) if installed.exists() else sys.executable)
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    started, rows = time.monotonic(), []

    with sync_playwright() as pw, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        browser = pw.chromium.launch(channel="chrome")
        folder = lambda name: Path(data) / name
        if not args.only or args.only in "从头到尾":
            walk = Walk(browser, folder("all"), python, args.shots)
            try:
                rows += walk_through(walk)
            finally:
                walk.close()
            without_a_mind(browser, folder("none"), python, args.shots)
        for number, case in enumerate(BREAKS):
            if not args.only or args.only in case[0]:
                rows.append(run_break(browser, folder(str(number)), python, args.shots, case))
        browser.close()
    for row in rows:
        print(f"过  {row['case']}：大模型被问 {row['asked']} 次")
    print(f"全部走完，{time.monotonic() - started:.0f} 秒")
    if args.save and not args.only:
        RESULT.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
