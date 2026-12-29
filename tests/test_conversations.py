"""对话断了接着来：先存再办、页面不在也照样办完、断线从下一条接着收、重发不多问、重启以后接着办、能停能删。不联网。"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
import time
from base64 import b64decode
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.assistant import conversations
from app.assistant.minds import PICTURE_SIDE
from app.config import PROJECT_ROOT
from app.evaluation.records import write_json
from app.main import create_app
from tests.fake_minds import Script, fake_claude
from tests.provider_helpers import PNG_SIGNATURE
from tests.test_intent import settings_for

ID = "0123456789abcdef0123456789abcdef"
WAIT_SECONDS = 10
CAT = "写个小猫够毛线球的短剧"
NOTE = {"change_note": "初稿", "title": "够毛线球", "text": "灰猫趴在窗台上。"}


def small_picture() -> bytes:
    kept = BytesIO()
    Image.new("RGB", (4, 4), "red").save(kept, "PNG")
    return kept.getvalue()


def until(done) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not done():
        assert time.monotonic() < deadline, "等太久了"
        time.sleep(0.01)


class Talk:
    """跟助手聊一次。它照 script 里的步子演；hold 让它收到下一次提问先不回，let_go 再放开。"""

    def __init__(self, client: TestClient, *steps, conversation_id: str = ID) -> None:
        self.client, self.root = client, f"/api/conversations/{conversation_id}"
        self.path = client.app.state.conversations._path(conversation_id)
        self.script = Script(*steps)
        self.gate = threading.Event()
        self.gate.set()
        client.app.state.intent_client = fake_claude(self.script)

    def plays(self, *steps) -> None:
        self.script.steps = list(steps)

    def held(self, step: dict):
        """这一步先不回，等 let_go。"""
        self.gate.clear()

        def wait(_):
            self.gate.wait(WAIT_SECONDS)
            return step

        return wait

    def post(self, path: str, **fields):
        return self.client.post(self.root + path, data=fields)

    def say(self, text: str, request_id: str = "", **fields):
        return self.post("/say", text=text, request_id=request_id or text, **fields)

    def listen(self, after: int = 0, headers: dict | None = None) -> tuple[list[int], dict]:
        """听到它说办完了为止。回（收到了第几条到第几条，最后那句）。"""
        lines = self.client.get(f"{self.root}/stream", params={"after": after}, headers=headers or {}).text.split("\n")
        numbers = [int(line[4:]) for line in lines if line.startswith("id: ")]
        return numbers, json.loads(lines[lines.index("event: done") + 1].removeprefix("data: "))

    def items(self) -> list[dict]:
        return self.client.get(self.root).json()["items"]

    def kinds(self) -> list[str]:
        return [item["type"] for item in self.items()]

    def until_asked(self, times: int) -> None:
        until(lambda: len(self.script.asked) >= times)


WRITES_THEN_TALKS = ({"use": [("write_note", NOTE)]}, {"say": "写好了。"})


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as opened:
        yield opened


@pytest.fixture
def talk(client):
    opened = Talk(client, *WRITES_THEN_TALKS)
    yield opened
    opened.gate.set()


# ---- 先存，再办 ----

def test_the_sentence_is_on_disk_before_the_model_is_asked(talk):
    talk.plays(talk.held({"say": "在呢。"}))
    assert talk.say(CAT).json() == {"received": CAT}  # 大模型还没回，页面已经知道收到了
    talk.until_asked(1)
    assert [item["text"] for item in json.loads(talk.path.read_text(encoding="utf-8"))["items"]] == [CAT]


def test_a_turn_is_finished_with_no_page_open(talk):
    talk.say(CAT)
    until(lambda: talk.kinds() == ["said", "step", "reply"])  # 一次都没有去听
    said, step, reply = talk.items()
    assert step["paper"]["title"] == "够毛线球" and reply["text"] == "写好了。"
    assert talk.client.get(f"{talk.root}/papers/note-1").json()["paper"]["content"]["text"] == NOTE["text"]


def test_what_is_kept_for_the_model_never_reaches_the_page(talk):
    talk.say(CAT)
    talk.listen()
    kept = json.loads(talk.path.read_text(encoding="utf-8"))["items"][1]
    assert kept["_call"]["input"] == NOTE and "第 1 版" in kept["_result"]
    assert not [key for item in talk.items() for key in item if key.startswith("_")]


def test_another_start_of_the_platform_reads_the_same_conversation(talk, tmp_path):
    talk.say(CAT)
    talk.listen()
    before = talk.client.get(talk.root).json()
    with TestClient(create_app(settings_for(tmp_path))) as reopened:
        assert reopened.get(talk.root).json() == before
        assert Talk(reopened).listen() == ([1, 2, 3], {"cut": False, "gone": False})


# ---- 断线重连、重发 ----

def test_after_a_dropped_line_it_continues_from_the_next_record(talk):
    talk.say(CAT)
    assert talk.listen()[0] == [1, 2, 3]
    assert talk.listen(after=1)[0] == [2, 3]
    assert talk.listen(after=0, headers={"Last-Event-ID": "2"})[0] == [3]  # 浏览器重连时，网址还是当初那个，新的位置在这个头里
    assert talk.listen(after=3) == ([], {"cut": False, "gone": False})


def test_the_page_sees_the_words_while_they_are_being_written(talk, monkeypatch):
    """写到一半，说的话、稿子已经写好的那几格都送得过来；存成记录以后，正在写的那一段就清空。"""
    monkeypatch.setattr(conversations, "CHECK_SECONDS", 0)
    request = SimpleNamespace(app=talk.client.app, headers={}, is_disconnected=lambda: asyncio.sleep(0, False))
    store = talk.client.app.state.conversations
    job = store.say(ID, {"request_id": "r", "text": CAT, "who": "auto", "picture": None, "quote": None, "view": None})
    script = json.dumps({"title": "买家", "beats": [{"seconds": 7, "picture": "女儿推开老房子的门"}]}, ensure_ascii=False)

    async def listen() -> list[dict]:
        seen, stream = [], (await conversations.stream_conversation(ID, request)).body_iterator
        async for piece in stream:
            if piece.startswith("event: live"):
                seen.append(json.loads(piece.split("data: ")[1]))
                if len(seen) == 1:
                    job.show(text="我先写个开头 <choi")
                elif len(seen) == 2:
                    job.show(tool="write_script", written=script[: script.index("老房子")])
                elif len(seen) == 3:
                    job.record("reply", text="好了", choices=[], _said="好了")
        return seen

    first, words, writing = asyncio.run(listen())[:3]
    assert first["status"] == "想一想…" and words["text"] == "我先写个开头"  # 半个标签不给人看
    assert writing["status"] == "写剧本…" and writing["draft"] == {"type": "script", "content": {"title": "买家", "beats": [{"seconds": 7, "picture": "女儿推开"}]}}
    assert job.live()["draft"] is None


def test_the_same_request_never_asks_twice(talk):
    talk.plays(talk.held(WRITES_THEN_TALKS[0]), WRITES_THEN_TALKS[1])
    talk.say(CAT, "r1")
    talk.until_asked(1)
    assert talk.say(CAT, "r1").status_code == 200  # 正在办的时候又来一次
    talk.gate.set()
    talk.listen()
    assert talk.say(f"  {CAT} ", "r1").status_code == 200  # 办完了以后又来一次
    assert talk.listen()[0] == [1, 2, 3] and len(talk.script.asked) == 2
    assert talk.say("画一只狗", "r1").status_code == 409 and talk.kinds() == ["said", "step", "reply"]


def test_the_next_sentence_waits_for_the_last_one(talk):
    talk.plays(talk.held({"say": "在呢。"}), {"say": "好。"})
    talk.say(CAT)
    talk.until_asked(1)
    assert talk.say("画一只狗").status_code == 409  # 另一个标签页抢着说
    talk.gate.set()
    talk.listen()
    assert talk.say("画一只狗").status_code == 200


# ---- 平台重启 ----

def cut_after(talk: Talk, left: int) -> None:
    """办到第几条被杀掉。"""
    saved = json.loads(talk.path.read_text(encoding="utf-8"))
    talk.path.write_text(json.dumps({**saved, "items": saved["items"][:left]}, ensure_ascii=False), encoding="utf-8")


def test_after_a_restart_it_goes_on_from_what_is_already_done(talk, tmp_path):
    talk.say(CAT)
    talk.listen()
    cut_after(talk, 2)  # 稿子写好了，话还没说
    with TestClient(create_app(settings_for(tmp_path))) as reopened:
        again = Talk(reopened, {"say": "刚才写好了。"})
        assert again.listen(after=2) == ([], {"cut": True, "gone": False}) and again.script.asked == []  # 只说断了，不自己花钱
        assert again.post("/resume").status_code == 200
        assert again.post("/resume").status_code == 200  # 连点两下
        assert again.listen()[1]["cut"] is False and again.kinds() == ["said", "step", "reply"]
        (asked,) = again.script.asked
        done = asked["messages"][-1]["content"][0]
        assert done["type"] == "tool_result" and "第 1 版" in done["content"][0]["text"]  # 它知道稿子已经写过了，不再写一遍
        again.post("/resume")  # 都办完了，再点也不多问
        assert again.listen()[0] == [1, 2, 3] and len(again.script.asked) == 1


def test_cut_off_right_after_it_spoke_still_goes_on(talk, tmp_path):
    talk.plays({"say": "我先写一稿。", "use": [("write_note", NOTE)]}, {"say": "写好了。"})
    talk.say(CAT)
    talk.listen()
    cut_after(talk, 2)  # 话说了，工具还没用
    with TestClient(create_app(settings_for(tmp_path))) as reopened:
        again = Talk(reopened, *WRITES_THEN_TALKS)
        again.post("/resume")
        again.listen()
        assert again.kinds() == ["said", "note", "step", "reply"]
        assert again.script.asked[0]["messages"][-1]["role"] == "user"  # 最后一句不是用户的，接口不收


def test_sending_the_same_sentence_again_after_a_restart_carries_on(talk, tmp_path):
    talk.say(CAT, "r1")
    talk.listen()
    cut_after(talk, 2)
    with TestClient(create_app(settings_for(tmp_path))) as reopened:
        again = Talk(reopened, {"say": "接着说。"})
        again.say(CAT, "r1")
        again.listen()
        assert len(again.script.asked) == 1 and again.kinds() == ["said", "step", "reply"]


# ---- 没办成、停下 ----

def test_a_failure_says_why_and_trying_again_keeps_what_was_done(talk):
    talk.plays(WRITES_THEN_TALKS[0], 500, 500)
    talk.say(CAT)
    talk.listen()
    assert talk.kinds() == ["said", "step", "problem"] and "Claude 接口报错（500）" in talk.items()[-1]["text"]
    talk.plays({"say": "写好了。"})
    talk.post("/resume")
    talk.listen()
    assert talk.kinds() == ["said", "step", "problem", "again", "reply"] and len(talk.script.asked) == 4


def test_an_error_nobody_thought_of_does_not_hang_the_page(talk, monkeypatch):
    monkeypatch.setattr(conversations, "run_turn", lambda *_: 1 / 0)
    talk.say(CAT)
    assert talk.listen()[1]["cut"] is False and "没想到的错" in talk.items()[-1]["text"]


def test_stopping_keeps_the_words_said_so_far_and_drops_what_comes_later(talk):
    talk.plays(talk.held({"say": "晚到的话"}), {"say": "行，听你的。"})
    talk.say(CAT)
    talk.until_asked(1)
    _, job = talk.client.app.state.conversations.look(ID)
    job.show(text="我打算先写")
    assert talk.post("/stop").status_code == 200
    assert talk.items()[-1] | {"at": 0} == {"n": 2, "at": 0, "type": "dropped", "text": "我打算先写"}
    talk.gate.set()
    until(lambda: not talk.client.app.state.background_jobs)
    assert talk.kinds() == ["said", "dropped"]
    talk.say("先别写，聊聊")
    talk.listen()
    history = talk.script.asked[-1]["messages"]
    assert history[1]["content"][0]["text"] == "我打算先写" and "他点了停" in history[-1]["content"][0]["text"]  # 下一句它知道刚才被叫停了
    assert talk.post("/stop").status_code == 200 and talk.kinds()[-1] == "reply"  # 没有在办的，点了也没事


def test_stopping_before_the_first_tool_is_done_does_not_break_later_sentences(talk):
    """它说了「我先写一稿」、工具还没用就被叫停。以前这样以后，这个对话每一句都报错。"""
    talk.plays({"say": "好。"}, {"say": "我先写一稿。", "use": [("write_note", NOTE)]})
    talk.say("在吗")
    talk.listen()
    talk.say(CAT)
    talk.listen()
    cut_after(talk, 4)  # 在吗、好、写个短剧、我先写一稿
    talk.post("/stop")
    talk.plays({"say": "在。"})
    talk.say("还在吗")
    talk.listen()
    assert talk.kinds()[-2:] == ["said", "reply"]


def test_conversations_from_the_old_version_still_go_on(talk):
    old = [{"type": "said", "text": "画只猫", "request_id": "a", "picture": None}, {"type": "plan", "plan": {"memo": "走文生图。内容：猫"}, "kept": False, "writes": False},
           {"type": "said", "text": "换成狗", "request_id": "b", "picture": None}, {"type": "dropped", "step": "judge"}]
    write_json(talk.path, {"id": ID, "at": 0, "items": [{"n": number, "at": number, **item} for number, item in enumerate(old, start=1)], "desk": {}})
    assert talk.listen(after=4)[1] == {"cut": False, "gone": False}
    talk.plays({"say": "画的是狗。"})
    talk.say("现在画的是什么")
    talk.listen()
    assert talk.kinds()[-1] == "reply" and "走文生图。内容：猫" in json.dumps(talk.script.asked[-1]["messages"], ensure_ascii=False)
    saved = json.loads(talk.path.read_text(encoding="utf-8"))
    talk.path.write_text(json.dumps({**saved, "items": saved["items"][:2]}), encoding="utf-8")
    assert talk.listen(after=2)[1]["cut"] is False  # 停在旧的方案上，是办完了，不是断了


def test_trying_again_works_even_after_an_older_plan_was_used(talk):
    talk.plays(500, 500, {"say": "这回好了。"})
    talk.say(CAT)
    talk.listen()
    talk.post("/submitted", plan_id="x", message="已提交")
    talk.post("/resume")
    talk.listen()
    assert talk.kinds() == ["said", "problem", "submitted", "again", "reply"]


def test_too_long_or_empty_sentences_are_refused_before_they_are_kept(talk):
    for text in ("   ", "猫" * (conversations.MAX_TEXT_LENGTH + 1)):
        assert talk.say(text, "r").status_code == 400
    assert talk.post("/say", text="猫", request_id="r", who="谁").status_code == 400
    assert talk.post("/say", text="猫", request_id="r", quote="[1]").status_code == 400
    assert not talk.path.exists()


# ---- 图、清单、用掉的方案 ----

def test_a_picture_goes_with_the_sentence_and_the_model_really_sees_it(talk, tmp_path):
    Image.new("RGB", (3000, 40), "red").save(tmp_path / "杯子.png")
    content = (tmp_path / "杯子.png").read_bytes()
    first = talk.client.post(f"{talk.root}/pictures", files={"image": ("杯子.png", content)}).json()
    again = talk.client.post(f"{talk.root}/pictures", files={"image": ("又一次.png", content)}).json()
    assert first["name"] == "杯子.png" and first["file"] == again["file"]  # 同一张图只存一份
    assert talk.client.get(f"{talk.root}/pictures/{first['file']}").content == content
    talk.plays({"say": "红色的长条。"})
    talk.say("这是什么", picture=json.dumps(first))
    talk.listen()
    picture, words = talk.script.asked[0]["messages"][0]["content"]
    sent = Image.open(BytesIO(b64decode(picture["source"]["data"])))
    assert (sent.format, sent.width) == ("JPEG", PICTURE_SIDE) and words["text"] == "这是什么"  # 缩小了再给它看
    assert talk.items()[0]["picture"] == first
    for name, broken in (("坏.txt", b"x"), ("坏.png", PNG_SIGNATURE + b"cat")):  # 后缀对、内容坏的也不收
        assert talk.client.post(f"{talk.root}/pictures", files={"image": (name, broken)}).status_code == 400
    talk.client.app.state.conversations.picture(ID, first["file"]).write_bytes(b"x")  # 存下以后文件坏了
    talk.plays({"say": "嗯。"})
    talk.say("继续")
    talk.listen()
    assert talk.kinds()[-1] == "reply"  # 看不了就不看，不能卡住后面每一句


def test_earlier_conversations_are_listed_by_their_papers_name(talk):
    talk.say(CAT)
    talk.listen()
    other = Talk(talk.client, {"say": "在。"}, conversation_id=ID[::-1])
    other.say("在吗")
    other.listen()
    listed = talk.client.get("/api/conversations").json()["conversations"]
    assert [(one["title"], one["papers"]) for one in listed] == [("在吗", 0), ("够毛线球", 1)]


# ---- 删掉 ----

def test_deleting_removes_the_words_the_papers_and_the_pictures(talk):
    talk.client.post(f"{talk.root}/pictures", files={"image": ("猫.png", small_picture())})
    talk.plays(WRITES_THEN_TALKS[0], talk.held({"say": "写好了。"}))
    talk.say(CAT)
    talk.until_asked(2)
    papers = talk.path.parents[1] / "papers"
    assert list(papers.iterdir())
    assert talk.client.delete(talk.root).status_code == 200
    assert talk.client.app.state.conversations.look(ID) == (None, None)  # 在办的那份也停了，别的标签页不用等它
    talk.gate.set()  # 那一份这时候才写好，不能把对话变回来
    until(lambda: not talk.client.app.state.background_jobs)
    assert not list(talk.path.parent.iterdir()) and not list(papers.iterdir())
    assert talk.client.get(talk.root).status_code == 404
    assert talk.listen() == ([], {"cut": False, "gone": True})  # 别的标签页还在听的，告诉它没了


def test_a_page_left_open_does_not_quietly_start_over_after_the_file_is_gone(talk):
    """页面上画到第 3 条，文件却没了。悄悄另起一份的话，新记录又从 1 数起，他说的话页面上看不到。"""
    talk.say(CAT)
    talk.listen()
    talk.path.unlink()
    assert talk.say("结尾改成下雨天", drawn=3).status_code == 404 and not talk.path.is_file()
    assert talk.say("结尾改成下雨天").status_code == 200


def test_only_ids_we_made_are_looked_up(talk):
    talk.say(CAT)
    talk.listen()
    for path in ("ABC", "x" * 32, "..%2F..%2Ftasks", ID[:-1]):
        assert talk.client.get(f"/api/conversations/{path}").status_code == 404
        assert talk.client.post(f"/api/conversations/{path}/say", data={"text": "猫", "request_id": "x"}).status_code in (404, 405)
    for name in ("..%2F..%2Ftasks.sqlite3", "0123456789abcdef.png", f"{ID}.json"):
        assert talk.client.get(f"{talk.root}/pictures/{name}").status_code == 404


# ---- 只存本机 ----

@pytest.mark.skipif(not shutil.which("git"), reason="这台电脑没装 git")
def test_conversations_never_go_into_the_repository():
    private = [f"data/conversations/{ID}.json", f"data/conversations/{ID}_0.png", f"data/papers/{ID}_script-1.json", "data/memory.json"]
    ignored = subprocess.run(["git", "check-ignore", *private], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if ignored.returncode == 128:
        pytest.skip("不在 git 仓库里")
    assert len(ignored.stdout.split()) == len(private)


def test_the_mini_program_sees_the_thinking_until_the_writing_starts(tmp_path):
    store = conversations.Conversations(tmp_path)
    job = store.say("a" * 32, {"request_id": "r", "text": "写"})
    job.show(thought="Let me think. ")
    assert job.progress()["thought"] == ""  # 用外文想的不给人看
    job.show(thought="很早以前想的。" * 40 + "女主先认出那枚戒指")
    assert job.progress()["thought"].endswith("女主先认出那枚戒指") and len(job.progress()["thought"]) <= 120
    job.show(tool="write_script", written='{"beats": [{"seconds": 5}, {"seconds": 6}')
    live = job.progress()
    assert (live["status"], live["thought"], live["rows"]) == ("写剧本…", "", 2) and "draft" not in live
