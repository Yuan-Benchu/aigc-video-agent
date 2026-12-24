"""对话断了接着来：先存再判断、页面不在也照样写完、断线从下一条接着收、重发不多问、重启以后接着写。不联网。"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT
from app.intent import conversations
from app.intent.offline import SUBMITTED_NOTE
from app.main import create_app
from tests.provider_helpers import PNG_SIGNATURE
from tests.test_intent import API_KEY, answer, claude_reply, fake_claude, settings_for

ID = "0123456789abcdef0123456789abcdef"
WAIT_SECONDS = 10
CAT = "生成一个小猫的短剧视频"
DRAMA = answer("short_drama", brief="小猫够毛线球", style="fluffy", use="story")
CELLS = {"named": ["小猫"], "title": "够毛线球", "hero": "灰猫", "want": "毛线球", "trouble": "门关着", "turn": "拽上来", "ending": "睡着了", "tone": "暖", "ask": ""}


class Talk:
    """跟平台聊一次。judged、written 是大模型怎么判、怎么写，asked 是它被问了哪几步。hold 让它在某一步收到了先不回。"""

    def __init__(self, client: TestClient, conversation_id: str = ID) -> None:
        self.client, self.root = client, f"/api/intent/conversations/{conversation_id}"
        self.path = client.app.state.conversations._path(conversation_id)
        self.judged, self.written = DRAMA, CELLS
        self.asked: list[str] = []
        self.messages: list[str] = []
        self.held, self.gate = "", threading.Event()
        client.app.state.intent_client, _ = fake_claude(self._reply)

    def _reply(self, request):
        body = json.loads(request.content)
        step = "write" if any(writer in body["system"][0]["text"] for writer in ("大纲编写员", "改写员")) else "judge"
        self.messages.append(body["messages"][0]["content"])
        self.asked.append(step)
        if step == self.held:
            self.gate.wait(WAIT_SECONDS)
        answered = self.written if step == "write" else self.judged
        return claude_reply(answered) if isinstance(answered, dict) else answered

    def hold(self, step: str) -> None:
        self.held = step
        self.gate.clear()

    def let_go(self) -> None:
        self.held = ""
        self.gate.set()

    def post(self, path: str, **fields):
        return self.client.post(self.root + path, data=fields)

    def say(self, text: str, request_id: str = "", **fields):
        return self.post("/say", text=text, request_id=request_id or text, method="claude", **fields)

    def listen(self, after: int = 0, headers: dict | None = None) -> tuple[list[int], dict]:
        """听到它说办完了为止。回（收到了第几条到第几条，最后那句）。"""
        lines = self.client.get(f"{self.root}/stream", params={"after": after}, headers=headers or {}).text.split("\n")
        numbers = [int(line[4:]) for line in lines if line.startswith("id: ")]
        return numbers, json.loads(lines[lines.index("event: done") + 1].removeprefix("data: "))

    def items(self) -> list[dict]:
        return self.client.get(self.root).json()["items"]

    def kinds(self) -> list[str]:
        return [item["type"] for item in self.items()]

    def until_asked(self, step: str, times: int = 1) -> None:
        until(lambda: self.asked.count(step) >= times)


def until(done) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not done():
        assert time.monotonic() < deadline, "等太久了"
        time.sleep(0.01)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as opened:
        yield opened


@pytest.fixture
def talk(client):
    opened = Talk(client)
    yield opened
    opened.let_go()


# ---- 先存，再办 ----

def test_the_sentence_is_on_disk_before_the_model_is_asked(talk):
    talk.hold("judge")
    assert talk.say(CAT).json() == {"received": CAT}  # 大模型还没回，页面已经知道收到了
    talk.until_asked("judge")
    assert [item["text"] for item in json.loads(talk.path.read_text(encoding="utf-8"))["items"]] == [CAT]


def test_the_outline_gets_written_with_no_page_open(talk):
    talk.say(CAT)
    until(lambda: talk.kinds() == ["said", "plan", "draft"])  # 一次都没有去听
    plan, draft = talk.items()[1]["plan"], talk.items()[2]
    assert draft["plan_id"] == plan["plan_id"] and draft["draft"]["prompt"].startswith("片名：够毛线球")
    assert talk.client.app.state.feedback_store.get_plan(plan["plan_id"])["draft"] == draft["draft"]["prompt"]  # 指标那边也记得
    assert talk.asked == ["judge", "write"]


def test_another_start_of_the_platform_reads_the_same_conversation(talk, tmp_path):
    talk.say(CAT)
    talk.listen()
    before = talk.client.get(talk.root).json()
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as reopened:
        assert reopened.get(talk.root).json() == before
        assert Talk(reopened).listen() == ([1, 2, 3], {"cut": False, "gone": False})


# ---- 断线重连、重发 ----

def test_after_a_dropped_line_it_continues_from_the_next_record(talk):
    talk.say(CAT)
    assert talk.listen()[0] == [1, 2, 3]
    assert talk.listen(after=1)[0] == [2, 3]
    assert talk.listen(after=0, headers={"Last-Event-ID": "2"})[0] == [3]  # 浏览器重连时，网址还是当初那个，新的位置在这个头里
    assert talk.listen(after=3) == ([], {"cut": False, "gone": False})


def test_each_record_is_sent_the_moment_it_is_done(talk):
    """大纲还在写的时候，方案已经送到了；写好了接着在同一条线上送过来。"""
    talk.hold("write")
    talk.say(CAT)
    talk.until_asked("write")
    request = SimpleNamespace(app=talk.client.app, headers={}, is_disconnected=lambda: asyncio.sleep(0, False))

    async def listen() -> list[str]:
        got = []
        async for piece in (await conversations.stream_conversation(ID, request)).body_iterator:
            got.append(piece.split("\n")[0])
            if piece.startswith("id: 2"):
                assert talk.kinds() == ["said", "plan"]
                talk.let_go()
        return got

    assert asyncio.run(listen()) == [f"retry: {conversations.RECONNECT_MILLISECONDS}", "id: 1", "id: 2", "id: 3", "event: done"]


def test_the_same_request_never_asks_twice(talk):
    talk.hold("judge")
    talk.say(CAT, "r1")
    talk.until_asked("judge")
    assert talk.say(CAT, "r1").status_code == 200  # 正在判断的时候又来一次
    talk.let_go()
    talk.listen()
    assert talk.say(f"  {CAT} ", "r1").status_code == 200  # 办完了以后又来一次
    assert talk.listen()[0] == [1, 2, 3] and talk.asked == ["judge", "write"]
    refused = talk.say("画一只狗", "r1")
    assert refused.status_code == 409 and talk.kinds() == ["said", "plan", "draft"]


def test_the_next_sentence_waits_for_the_last_one(talk):
    talk.hold("judge")
    talk.say(CAT)
    talk.until_asked("judge")
    assert talk.say("画一只狗").status_code == 409  # 另一个标签页抢着说
    talk.let_go()
    talk.listen()
    assert talk.kinds() == ["said", "plan", "draft"] and talk.say("画一只狗").status_code == 200


# ---- 平台重启 ----

@pytest.mark.parametrize(("left", "missing"), [(1, ["judge", "write"]), (2, ["write"])])
def test_after_a_restart_only_the_missing_steps_are_asked_again(talk, tmp_path, left, missing):
    talk.say(CAT)
    talk.listen()
    saved = json.loads(talk.path.read_text(encoding="utf-8"))
    talk.path.write_text(json.dumps({**saved, "items": saved["items"][:left]}, ensure_ascii=False), encoding="utf-8")  # 办到这里被杀掉
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as reopened:
        again = Talk(reopened)
        assert again.listen(after=left) == ([], {"cut": True, "gone": False}) and again.asked == []  # 只说断了，不自己花钱
        assert again.post("/resume").status_code == 200
        assert again.post("/resume").status_code == 200  # 连点两下
        assert again.listen()[1]["cut"] is False
        assert again.asked == missing and again.kinds() == ["said", "plan", "draft"]
        again.post("/resume")  # 都办完了，再点也不多问
        assert again.listen()[0] == [1, 2, 3] and again.asked == missing


def test_sending_the_same_sentence_again_after_a_restart_carries_on(talk, tmp_path):
    talk.say(CAT, "r1")
    talk.listen()
    saved = json.loads(talk.path.read_text(encoding="utf-8"))
    talk.path.write_text(json.dumps({**saved, "items": saved["items"][:2]}, ensure_ascii=False), encoding="utf-8")
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as reopened:
        again = Talk(reopened)
        again.say(CAT, "r1")
        again.listen()
        assert again.asked == ["write"] and again.kinds() == ["said", "plan", "draft"]


# ---- 没办成 ----

def test_a_failed_outline_says_why_and_can_be_written_again(talk):
    talk.written = claude_reply("", stop_reason="refusal")
    talk.say(CAT)
    talk.listen()
    failed = talk.items()[-1]
    assert failed["draft"] is None and "安全规则" in failed["problem"]
    talk.written = CELLS
    talk.post("/resume")
    talk.listen()
    assert talk.kinds() == ["said", "plan", "draft", "again", "draft"] and talk.items()[-1]["draft"]
    assert talk.asked == ["judge", "write", "write"]  # 方案还在，不用重新判断


def test_a_failed_judgement_ends_with_a_reason_instead_of_waiting_forever(talk, monkeypatch):
    talk.judged = claude_reply("这不是约定的格式")
    talk.say(CAT)
    assert talk.listen()[1]["cut"] is False
    assert talk.kinds() == ["said", "problem"] and "约定的格式" in talk.items()[-1]["text"]

    monkeypatch.setattr(conversations, "plan_for", lambda *_, **__: 1 / 0)  # 谁也没想到的错
    talk.say("再来一句")
    assert talk.listen()[1]["cut"] is False and "没想到的错" in talk.items()[-1]["text"]


def test_nothing_is_written_when_there_is_no_form_to_put_it_in(talk):
    """要改片子、看成绩的，页面上没有地方放稿子，写了也是白花钱。"""
    for intent in ("recut", "evaluate", "clarify", "out_of_scope"):
        talk.judged = answer(intent, brief="把第二段换掉", style="fluffy", needs=["motion"])
        talk.say(f"换掉第二段（{intent}）")
        assert talk.listen()[1]["cut"] is False
    assert talk.asked == ["judge"] * 4 and talk.kinds() == ["said", "plan"] * 4


def test_too_long_or_empty_sentences_are_refused_before_they_are_kept(talk):
    assert talk.say("猫" * 501, "long").status_code == 400 and talk.say("   ", "blank").status_code == 400
    assert talk.post("/say", text="猫", request_id="x", method="magic").status_code == 400
    assert not talk.path.is_file()


# ---- 人改了主意 ----

def test_an_answer_that_comes_after_the_person_took_over_is_thrown_away(talk):
    talk.hold("write")
    talk.say(CAT)
    talk.until_asked("write")
    plan_id = talk.items()[1]["plan"]["plan_id"]
    talk.post("/drop", drawn=2)
    talk.let_go()
    until(lambda: not talk.client.app.state.background_jobs)  # 那一次的回话这时候才到
    assert talk.kinds() == ["said", "plan", "dropped"] and talk.items()[-1]["step"] == "write"
    assert talk.client.app.state.feedback_store.get_plan(plan_id)["draft"] == ""  # 没给他看过，不能算他改了草稿
    talk.post("/drop", drawn=3)  # 没有活在办，再说一遍也不多记
    assert talk.kinds() == ["said", "plan", "dropped"]


@pytest.mark.parametrize("held", ["write", ""])
def test_a_plan_the_person_never_saw_does_not_count(talk, held):
    """方案（和稿）刚办好、页面还只画到他那句话，人就动手改了表单。刷新以后不能再冒出来，把他改的盖掉。"""
    talk.hold(held)
    talk.say(CAT)
    talk.until_asked("write") if held else talk.listen()
    talk.post("/drop", drawn=1)
    talk.let_go()
    until(lambda: not talk.client.app.state.background_jobs)
    assert talk.kinds() == ["said", "unseen", *([] if held else ["unseen"]), "dropped"] and talk.items()[-1]["step"] == "judge"
    talk.say("画一只狗")
    talk.listen()
    told = [message for message, step in zip(talk.messages, talk.asked) if step == "judge"][-1]
    assert "earlier_turns" not in told and talk.client.get(talk.root).json()["used"] == []  # 下一句也不接着它说


def test_correcting_the_kind_while_the_outline_is_being_written(talk):
    """按错的类别写的那份不要了，马上按对的写，不用等。"""
    talk.hold("write")
    talk.say(CAT)
    talk.until_asked("write")
    wrong = talk.items()[1]["plan"]["plan_id"]
    assert talk.say("应该是广告视频生成", corrects=wrong, intent="ad_video").status_code == 200
    talk.until_asked("write", 2)
    talk.let_go()
    talk.listen()
    until(lambda: not talk.client.app.state.background_jobs)
    assert talk.kinds() == ["said", "plan", "said", "plan", "draft"]
    plan, draft = talk.items()[-2:]
    assert plan["plan"]["intent"] == "ad_video" and draft["plan_id"] == plan["plan"]["plan_id"] != wrong
    assert talk.asked.count("judge") == 2  # 改正类别后，各格由大模型按这一类重想一遍
    told = [message for message, step in zip(talk.messages, talk.asked) if step == "judge"][-1]
    assert "<user_correction>ad_video（广告视频生成）</user_correction>" in told and "earlier_turns" not in told  # 问的还是他原来那句话


def test_when_only_the_kind_changes_the_persons_own_version_is_kept(talk):
    talk.say(CAT)
    talk.listen()
    wrong = talk.items()[1]["plan"]["plan_id"]
    forms = {"own": {"tasks": "", "storyboard": "片名：我自己改的"}, "keep": "storyboard"}
    talk.say("应该是广告视频生成", corrects=wrong, intent="ad_video", forms=json.dumps(forms))
    talk.listen()
    said, plan = talk.items()[-2:]
    assert said["own"] == forms["own"] and plan["kept"] is True and talk.asked == ["judge", "write", "judge"]  # 不再写一份
    talk.say("应该是图片生成", corrects=plan["plan"]["plan_id"], intent="image", forms=json.dumps(forms))
    talk.listen()
    assert talk.kinds()[-2:] == ["plan", "draft"] and talk.asked[-1] == "write"  # 换到另一张表单，那一版用不上，要重新写


# ---- 之前聊过的 ----

def test_the_model_sees_what_was_agreed_earlier_and_not_what_led_nowhere(talk):
    talk.say(CAT)
    talk.listen()
    plan = talk.items()[1]["plan"]
    talk.judged = answer("out_of_scope")
    talk.say("帮我查一下明天的天气")
    talk.listen()
    talk.judged = claude_reply("坏了")
    talk.say("换成粉色")
    talk.listen()
    talk.judged = DRAMA
    talk.post("/submitted", plan_id=plan["plan_id"], message="已提交")
    talk.say("结尾改成下雨天")
    talk.listen()

    told = [message for message, step in zip(talk.messages, talk.asked) if step == "judge"][-1]
    assert f"<user>{CAT}</user>\n<assistant>{plan['memo']}</assistant>\n<assistant>{SUBMITTED_NOTE}</assistant>" in told
    assert "天气" not in told and "粉色" not in told
    follows = talk.client.app.state.feedback_store.get_plan(talk.items()[-2]["plan"]["plan_id"])["result"]["follows"]
    assert follows == plan["plan_id"]  # 还是同一件事


def test_a_long_talk_only_carries_the_latest_turns():
    plan = {"type": "plan", "plan": {"intent": "image", "memo": "好"}}
    items = [item for number in range(9) for item in ({"type": "said", "text": f"第 {number} 句"}, plan)]
    turns = conversations.turns_of(items)
    assert len(turns) == 8 and turns[0]["text"] == "第 5 句"


# ---- 图、表单、用掉的方案 ----

def test_the_picture_is_kept_with_the_conversation(talk):
    content = PNG_SIGNATURE + b"cat"
    first = talk.client.post(f"{talk.root}/pictures", files={"image": ("我的猫.png", content)}).json()
    again = talk.client.post(f"{talk.root}/pictures", files={"image": ("又一次.png", content)}).json()
    assert first["name"] == "我的猫.png" and first["file"] == again["file"]  # 同一张图只存一份
    assert talk.client.get(f"{talk.root}/pictures/{first['file']}").content == content
    talk.client.put(f"{talk.root}/desk", data={"changes": json.dumps({"picture": first})})  # 图先到，一句话都还没说
    assert talk.client.get(talk.root).json()["desk"]["picture"] == first

    talk.judged = answer("image", brief="把背景换成雪山", uses_reference_image=True)
    talk.say("把背景换成雪山", picture=json.dumps(first))
    talk.listen()
    assert "<attachments>用户传了 1 张图</attachments>" in talk.messages[0]
    plan = talk.items()[1]["plan"]
    assert plan["route"]["capability"] == "i2i" and plan["route"]["needs_upload"] is False
    talk.post("/submitted", plan_id=plan["plan_id"], message="已提交")
    assert talk.client.get(talk.root).json()["desk"]["picture"] is None  # 跟着任务交出去了
    assert talk.client.post(f"{talk.root}/pictures", files={"image": ("坏.txt", b"x")}).status_code == 400


def test_two_tabs_can_each_change_their_own_part_of_the_desk(talk):
    for changes in ({"tasks": {"fields": {"prompt": "猫"}}}, {"storyboard": {"fields": {"sb-brief": "片名"}}}):
        assert talk.client.put(f"{talk.root}/desk", data={"changes": json.dumps(changes)}).status_code == 200
    desk = talk.client.get(talk.root).json()["desk"]
    assert desk["tasks"]["fields"]["prompt"] == "猫" and desk["storyboard"]["fields"]["sb-brief"] == "片名"
    assert talk.client.put(f"{talk.root}/desk", data={"changes": "[1]"}).status_code == 400


def test_a_page_left_open_does_not_bring_a_deleted_conversation_back(talk):
    talk.say(CAT)
    drawn = len(talk.listen()[0])
    talk.client.delete(talk.root)
    late = talk.client.put(f"{talk.root}/desk", data={"changes": json.dumps({"storyboard": {"fields": {}}}), "drawn": drawn})
    assert late.status_code == 404 and not talk.path.exists()


def test_the_page_can_tell_which_plans_were_already_used(talk):
    talk.say(CAT)
    talk.listen()
    drama = talk.items()[1]["plan"]["plan_id"]
    assert talk.client.get(talk.root).json()["used"] == []
    talk.client.post("/api/storyboards", data={"brief": "猫", "mode": "manual", "shots_text": "猫在窗台", "plan_id": drama})
    assert talk.client.get(talk.root).json()["used"] == [drama]

    talk.judged = answer("image", brief="一只猫")
    talk.say("画一只猫")
    talk.listen()
    image = talk.items()[-2]["plan"]["plan_id"]
    talk.client.post("/api/tasks", data={"model": "fake", "capability": "t2i", "prompt": "猫", "request_id": "t", "plan_id": image})
    assert sorted(talk.client.get(talk.root).json()["used"]) == sorted([drama, image])


# ---- 删掉 ----

def test_deleting_removes_the_words_and_the_pictures(talk):
    picture = talk.client.post(f"{talk.root}/pictures", files={"image": ("猫.png", PNG_SIGNATURE)}).json()
    talk.client.put(talk.root.replace(ID, ID[::-1]) + "/desk", data={"changes": "{}"})  # 另一次对话，不能被一起删掉
    talk.hold("write")
    talk.say(CAT, picture=json.dumps(picture))
    talk.until_asked("write")
    assert talk.client.delete(talk.root).status_code == 200
    assert talk.client.app.state.conversations.look(ID) == (None, False)  # 在办的那份也停了，别的标签页不用等它
    talk.let_go()  # 那一份这时候才写好，不能把对话变回来
    until(lambda: not talk.client.app.state.background_jobs)
    assert [path.name for path in talk.path.parent.iterdir()] == [f"{ID[::-1]}.json"]
    assert talk.client.get(talk.root).status_code == 404
    assert talk.listen() == ([], {"cut": False, "gone": True})  # 别的标签页还在听的，告诉它没了


def test_a_page_left_open_does_not_quietly_start_over_after_the_file_is_gone(talk):
    """页面上画到第 3 条，文件却没了。悄悄另起一份的话，新记录又从 1 数起，他说的话页面上看不到。"""
    talk.say(CAT)
    talk.listen()
    talk.path.unlink()
    assert talk.say("结尾改成下雨天", drawn=3).status_code == 404 and not talk.path.is_file()
    assert talk.say("结尾改成下雨天").status_code == 200 and talk.listen()[0] == [1, 2, 3]


def test_only_ids_we_made_are_looked_up(talk):
    talk.say(CAT)
    talk.listen()
    for path in ("ABC", "x" * 32, "..%2F..%2Ftasks", ID[:-1]):
        assert talk.client.get(f"/api/intent/conversations/{path}").status_code == 404
        assert talk.client.post(f"/api/intent/conversations/{path}/say", data={"text": "猫", "request_id": "x"}).status_code in (404, 405)
    for name in ("..%2F..%2Ftasks.sqlite3", "0123456789abcdef.png", f"{ID}.json"):
        assert talk.client.get(f"{talk.root}/pictures/{name}").status_code == 404


# ---- 页面 ----

WEB = PROJECT_ROOT / "app" / "web"
PAGE = """
const vm = require("vm"), fs = require("fs");
const storage = () => { const kept = {}; return { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; } }; };
const sent = [], drawn = [];
let answers = true;
const page = {
  console, setTimeout, clearTimeout, WeakMap, Event, crypto, localStorage: storage(), sessionStorage: storage(), attachedFile: null,
  addEventListener() {}, describeBrain() {}, clearPassing() {}, showWork() {}, drawItem: async (item) => { drawn.push(item.n); },
  document: { getElementById: () => ({ addEventListener() {} }) }, BroadcastChannel: class { addEventListener() {} postMessage() {} },
  formBody: (fields) => fields, fetch: async (_, { body }) => { sent.push(body.request_id); if (!answers) throw new Error("断了"); return { ok: true, json: async () => ({}) }; },
};
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), page);
(async () => {
  const say = (text) => vm.runInContext(`sayInConversation(${JSON.stringify(text)}, {}).then(() => "收到", () => "没回音")`, page);
  const said = [];
  answers = false; said.push(await say("画一只猫"), await say("画一只猫"));
  answers = true; said.push(await say("画一只猫"), await say("画一只猫"));
  answers = false; said.push(await say("画一只狗"));
  await vm.runInContext(`drawInOrder([{ n: 1, request_id: ${JSON.stringify(sent[4])} }, { n: 1 }, { n: 2 }])`, page);
  answers = true; said.push(await say("画一只狗"));
  console.log(JSON.stringify({ said, sent, drawn, same: page.localStorage.getItem("conversation-id") === page.sessionStorage.getItem("conversation-id") }));
})();
"""


@pytest.mark.skipif(not shutil.which("node"), reason="这台电脑没装 node")
def test_the_page_reuses_the_request_id_until_it_hears_back():
    run = subprocess.run(["node", "-e", PAGE, str(WEB / "conversation.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
    seen = json.loads(run.stdout)
    first, second, third, fourth, dog, dog_again = seen["sent"]
    assert seen["said"] == ["没回音", "没回音", "收到", "收到", "没回音", "收到"] and seen["same"]
    assert first == second == third != fourth  # 没等到回音的，照原样再发是同一个编号；收到了以后再说同样的话，是新的一句
    assert dog != dog_again  # 没等到回音，可是记录里看见它了，说明后端收到过
    assert seen["drawn"] == [1, 2]  # 同一条来两次只画一次


def test_the_page_loads_the_conversation_script_between_its_neighbours():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert page.index('src="ask.js"') < page.index('src="conversation.js"') < page.index('src="studio.js"') and 'id="ask-delete"' in page


def test_what_was_said_is_never_put_on_the_page_as_html():
    for name in ("ask.js", "conversation.js"):
        source = (WEB / name).read_text(encoding="utf-8")
        assert not any(danger in source for danger in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"))


def test_the_saved_walk_loses_nothing_and_asks_nothing_twice():
    """九种断法要真浏览器才走得了（scripts/smoke_conversation.py），这里对它存下来的结果。说明文档里的数也从这里来。"""
    saved = json.loads((PROJECT_ROOT / "docs" / "intent" / "interruptions.json").read_text(encoding="utf-8"))
    assert [row["case"] for row in saved["before"]] == [row["case"] for row in saved["now"]]
    assert not any("重说" in row["to_get_it_back"] for row in saved["now"])
    asked = {when: sum(sum(row["asked"].values()) for row in saved[when]) for when in ("before", "now")}
    smooth = sum(sum(row["asked_if_nothing_broke"].values()) for row in saved["now"])
    assert (smooth, asked["before"], asked["now"]) == (22, 41, 24)  # 多的两次是没等到回音的，只好再写一遍
    requests = {name: sum(row[name]["requests"] for row in saved["waiting"]) for name in ("sse", "asking")}
    assert requests == {"sse": 48, "asking": 448}


# ---- 只存本机 ----

@pytest.mark.skipif(not shutil.which("git"), reason="这台电脑没装 git")
def test_conversations_never_go_into_the_repository():
    ignored = subprocess.run(["git", "check-ignore", f"data/conversations/{ID}.json", f"data/conversations/{ID}_0.png"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if ignored.returncode == 128:
        pytest.skip("不在 git 仓库里")
    assert len(ignored.stdout.split()) == 2
