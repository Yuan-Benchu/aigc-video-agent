"""考创作助手的脚本：照约定的接口走得通、一题只收一次钱、盲比不偏、成绩数得对。平台和大模型都是假的，不联网。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi import FastAPI, Form, HTTPException

from app.assistant.papers import check, clean
from app.config import Settings
from scripts import evaluate_assistant as exam

REAL_DOCS = exam.DOCS
SCRIPT = clean("script", {
    "kind": "short_drama", "title": "够毛线球", "seconds": 8, "aspect_ratio": "9:16", "style": "暖",
    "characters": [{"name": "阿灰", "look": "灰猫"}, {"name": "奶奶", "look": "白头发"}],
    "beats": [
        {"seconds": 4, "place": "客厅", "picture": "阿灰趴在柜子边，伸爪子够毛线球", "lines": [{"who": "奶奶", "text": "阿灰，下来", "manner": "笑"}]},
        {"seconds": 4, "place": "客厅", "picture": "毛线球滚下来，阿灰愣住", "lines": []},
    ],
    "must_have": [{"said": "毛线球", "rows": [1]}],
})
STORYBOARD = clean("storyboard", {
    "script_id": "script-1", "kind": "short_drama", "title": "够毛线球", "seconds": 8, "aspect_ratio": "9:16", "style": "暖", "characters": SCRIPT["characters"],
    "shots": [
        {"seconds": 4, "size": "全景", "camera": "平视", "scene": "阿灰趴在柜子边", "motion": "伸爪子", "in_frame": ["阿灰"], "lines": SCRIPT["beats"][0]["lines"], "beats": [1]},
        {"seconds": 4, "size": "特写", "camera": "俯视", "scene": "毛线球滚过地板", "motion": "往前滚", "in_frame": ["阿灰"], "lines": [], "beats": [2]},
    ],
})
BRIEF = {"id": "p-b-01", "kind": "short_drama", "text": "小猫够毛线球的短剧", "must_show": ["毛线球", "下大雨"]}


def turn(text: str, edit: dict | None = None, stop: bool = False) -> dict:
    return {"text": text, "edit": edit, "stop": stop}


class FakePlatform:
    """照接口约定写的小平台。说「写」就交剧本，说「拆」就交分镜；shy 是先反问几回，breaks 是头几回办不成。"""

    def __init__(self) -> None:
        self.items: dict[str, list[dict]] = {}
        self.papers: dict[str, dict[str, dict]] = {}
        self.heard: list[dict] = []
        self.shy, self.breaks, self.slow = 0, 0, False
        self.app = FastAPI()
        root = "/api/conversations/{talk}"
        self.app.post(root + "/say")(self.say)
        self.app.post(root + "/stop")(self.stop)
        self.app.get(root + "/papers")(self.listed)
        self.app.get(root + "/papers/{paper}")(self.one)
        self.app.put(root + "/papers/{paper}")(self.put)
        self.app.get(root)(self.read)

    def _add(self, talk: str, kind: str, **cells) -> None:
        items = self.items.setdefault(talk, [])
        items.append({"n": len(items) + 1, "type": kind, **cells})

    def _write(self, talk: str, paper_type: str, content: dict) -> None:
        papers = self.papers.setdefault(talk, {})
        old = papers.pop(f"{paper_type}-1", {"version": 0})
        papers[f"{paper_type}-1"] = {"id": f"{paper_type}-1", "type": paper_type, "version": old["version"] + 1, "revision": old["version"] + 1, "content": content, "checks": []}

    def say(self, talk: str, request_id: str = Form(...), text: str = Form(...), view: str = Form("")) -> dict:
        self.heard.append({"talk": talk, "text": text, "view": view})
        self._add(talk, "said", text=text)
        if self.breaks:
            self.breaks -= 1
            self._add(talk, "problem", text="断线了")
        elif self.slow:
            self._add(talk, "note", text="我先想想")
        else:
            wants = "storyboard" if "拆" in text or ("直接写" in text and "script-1" in self.papers.get(talk, {})) else "script" if "写" in text or "短剧" in text else ""
            if self.shy and wants:
                self.shy -= 1
            elif wants:
                self._add(talk, "step", tool=f"write_{wants}", label="写稿", ok=True, seconds=1)
                self._write(talk, wants, SCRIPT if wants == "script" else STORYBOARD)
            self._add(talk, "reply", text="好了", choices=["行"], model="m", seconds=3.0, yuan=0.72)
        return {"received": request_id}

    def stop(self, talk: str) -> dict:
        self._add(talk, "dropped", text="我打算")
        self.slow = False
        return {}

    def read(self, talk: str) -> dict:
        if talk not in self.items:
            raise HTTPException(404, "没有")
        return {"id": talk, "items": self.items[talk], "busy": False}

    def listed(self, talk: str) -> dict:
        return {"papers": [{key: view[key] for key in ("id", "type", "version")} for view in reversed(self.papers.get(talk, {}).values())]}

    def one(self, talk: str, paper: str) -> dict:
        return {"paper": self.papers[talk][paper]}

    def put(self, talk: str, paper: str, content: str = Form(...), base: int = Form(...)) -> dict:
        if base != self.papers[talk][paper]["revision"]:
            raise HTTPException(409, "这份稿子刚被改过，先看最新的")
        self._write(talk, paper.split("-")[0], json.loads(content))
        return self.one(talk, paper)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, poll_interval_seconds=1.0, task_deadline_seconds=60.0)


@pytest.fixture
def platform(monkeypatch):
    fake = FakePlatform()
    monkeypatch.setattr(exam, "create_app", lambda settings: fake.app)
    monkeypatch.setattr(exam, "POLL_SECONDS", 0.0)
    monkeypatch.setattr(exam, "STOP_AFTER_SECONDS", 0.0)
    return fake


@pytest.fixture
def docs(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    monkeypatch.setattr(exam, "DOCS", folder)
    return folder


def talk(settings: Settings, *turns: dict) -> dict:
    return exam.with_desk(settings, lambda desk: exam.talk_through(desk, {"turns": turns}))


def write(settings: Settings) -> dict:
    return exam.with_desk(settings, lambda desk: exam.write_with_assistant(desk, BRIEF))


# ---- 考卷 ----

def test_the_final_papers_are_still_the_ones_that_were_frozen():
    assert {kind: exam.fingerprint(exam.read_paper(kind, "final")) for kind in exam.FROZEN} == exam.FROZEN


@pytest.mark.parametrize("paper, talks, briefs, named", [("final", 16, 12, 6), ("practice", 4, 3, 2)])
def test_papers_can_be_sat_as_they_are(paper, talks, briefs, named):
    cases, asked = exam.read_paper("context", paper), exam.read_paper("briefs", paper)
    assert (len(cases), len(asked), sum(bool(brief["must_show"]) for brief in asked)) == (talks, briefs, named)
    assert not [fault for case in cases for fault in exam.faults_of_context(case)]
    assert paper == "practice" or {case["covers"] for case in cases} == set(exam.COVERS)


def test_faults_in_a_paper_are_said_out_loud():
    case = {"covers": "动手改稿", "turns": [turn("写"), turn(" "), turn("拆")], "points": [{"after": 1, "point": ""}, {"after": 9, "point": ""}]}
    assert len(exam.faults_of_context(case)) == 4  # 没有第 9 句、最后一句没评分点、第 2 句是空的、没有动手改


def test_every_section_of_the_instructions_is_there():
    for name in ("对话", "对话·正式卷", "对话·练习卷", "需求", "需求·正式卷", "需求·练习卷"):
        assert len(exam.section(name)) > 40 and "【" not in exam.section(name)


# ---- 跟平台聊 ----

def test_a_talk_keeps_what_was_said_and_the_papers_of_that_moment(settings, platform):
    row = talk(settings, turn("写个短剧"), turn("结尾为什么停在这"), turn("拆分镜"))
    assert [[paper["id"] for paper in one["papers"]] for one in row["turns"]] == [["script-1"], [], ["storyboard-1"]]
    assert row["turns"][0]["tools"] == ["write_script"] and row["usd"] == pytest.approx(0.3)
    assert [json.loads(one["view"] or "{}").get("paper") for one in platform.heard] == [None, "script-1", "script-1"]


def test_a_hand_edit_is_saved_before_the_next_sentence_and_not_taken_for_the_assistants(settings, platform):
    row = talk(settings, turn("写个短剧"), turn("我改了一点", {"paper": "script", "what": "name", "to": "小满"}))
    assert "「阿灰」全改叫「小满」" in row["turns"][1]["edited"] and row["turns"][1]["papers"] == []
    saved = next(iter(platform.papers.values()))["script-1"]["content"]
    assert saved["characters"][0]["name"] == "小满" and "阿灰" not in json.dumps(saved, ensure_ascii=False)


def test_editing_a_paper_that_was_never_written_is_told_to_the_judges(settings, platform):
    row = talk(settings, turn("你好"), turn("我改了一点", {"paper": "storyboard", "what": "title", "to": "新"}))
    assert "还没写出分镜" in row["turns"][1]["edited"]


def test_stop_is_pressed_while_it_is_still_working(settings, platform):
    platform.slow = True
    row = talk(settings, turn("写个短剧", stop=True), turn("接着写"))
    assert [one["end"] for one in row["turns"]] == ["dropped", "reply"]
    assert "点了停下。停之前助手说到：我打算" in exam.transcript(row["turns"]) and row["usd"] == pytest.approx(0.1)


@pytest.mark.parametrize("what, where, value", [
    ("title", ("title",), "新"), ("line", ("beats", 0, "lines", 0, "text"), "新"), ("picture", ("beats", 1, "picture"), "新"),
])
def test_hand_edits_change_one_place(what, where, value):
    content, _ = exam.hand_edit({"paper": "script", "what": what, "to": value}, SCRIPT)
    found = content
    for key in where:
        found = found[key]
    assert found == value and content != SCRIPT


def test_dropping_the_last_shot_leaves_the_original_alone():
    content, said = exam.hand_edit({"paper": "storyboard", "what": "drop", "to": ""}, STORYBOARD)
    assert len(content["shots"]) == 1 and len(STORYBOARD["shots"]) == 2 and "剩 1 镜" in said


# ---- 写作 ----

def test_writing_gets_a_script_then_a_storyboard(settings, platform):
    row = write(settings)
    assert [one["said"] for one in row["turns"]] == [BRIEF["text"], exam.SPLIT_IT]
    assert row["script"]["content"] == SCRIPT and row["storyboard"]["content"] == STORYBOARD
    assert "点名" not in row["script"]["text"]


def test_an_assistant_that_asks_first_is_answered_once(settings, platform):
    platform.shy = 1
    assert [one["said"] for one in write(settings)["turns"]] == [BRIEF["text"], exam.GO_AHEAD, exam.SPLIT_IT]
    platform.shy = 9
    assert write(settings)["script"] is None


def test_the_previous_version_gets_its_kind_corrected_when_it_guessed_wrong(monkeypatch):
    usage = {"input_tokens": 1_000_000}
    judged = {"model": "gpt-6.1-sol", "usage": usage, "steps": [], "shot_count": 0}
    seen = {}
    monkeypatch.setattr(exam, "plan_for", lambda *said: {**judged, "intent": "video_clip", "plan_id": "x", "route": {}, "rewritten": True})
    monkeypatch.setattr(exam, "corrected_plan", lambda state, plan_id, kind, _: {**judged, "intent": kind, "rewrite_request": {"brief": "猫"}})
    monkeypatch.setattr(exam, "write_for", lambda state, brief: {"prompt": "片名：猫", "named": ["毛线球"], "shot_count": 4, "usage": usage})

    def split(brief, count, **options):
        seen.update(brief=brief, count=count, **options)
        return {"subject": "猫", "style": "暖", "model": "gpt-6.1-sol", "usage": usage, "check_calls": [], "shots": [{"shot_size": "近景", "scene": "猫趴着", "motion": "伸爪"}]}
    monkeypatch.setattr(exam, "split_into_shots", split)
    state = type("State", (), {"intent_model": "gpt-6.1-sol", "judge_api_key": "", "gpt_client": None, "intent_client": None})
    row = exam.write_before(state, BRIEF)
    assert row["corrected"] and (seen["brief"], seen["count"], seen["kind"], seen["named"]) == ("片名：猫", 4, "short_drama", ["毛线球"])
    assert row["script"]["text"] == "片名：猫" and "第 1 镜（近景）\n画面：猫趴着" in row["storyboard"]["text"]
    assert row["usd"] == pytest.approx(8.0, abs=0.01)  # 判断两次、写大纲一次、拆镜头一次，每次 2 美元


# ---- 存着，不重复花钱 ----

def test_a_case_that_broke_is_kept_apart_and_only_it_is_sat_again(settings, platform, docs, capsys):
    platform.breaks = 1
    jobs = {docs / f"{name}.json": lambda: talk(settings, turn("写")) for name in ("a", "b")}
    exam.do_all(jobs, budget=9, workers=1)
    assert [exam.load(path) is not None for path in jobs] == [False, True]
    assert len(list(docs.glob("a.broken-*.json"))) == 1 and "断线了" in capsys.readouterr().out


def test_spending_stops_at_the_budget(docs, capsys):
    exam.do_all({docs / f"{number}.json": lambda: {"usd": 1.0} for number in range(5)}, budget=2, workers=1)
    assert len(list(docs.glob("*.json"))) == 2 and "还剩 3 题没开" in capsys.readouterr().out


# ---- 裁判 ----

def answers(monkeypatch, reply) -> list[tuple[str, str]]:
    asked = []

    def ask_model(settings, model, instructions, message, schema):
        asked.append((model, message))
        return reply(model, message), 0.01
    monkeypatch.setattr(exam, "ask_model", ask_model)
    return asked


def drafts(name: str) -> dict:
    return {stage: {"text": f"{name}的{stage}"} for stage in exam.STAGES}


def test_a_judge_who_always_picks_the_left_gives_nobody_a_win(settings, monkeypatch):
    answers(monkeypatch, lambda model, message: {"pick": "left", "why": ""})
    row = exam.duel(settings, BRIEF, "bare", drafts("甲"), drafts("乙"))
    assert exam.duel_scores({"x": row}) == dict.fromkeys(exam.STAGES, {"win": 0, "lose": 0, "tie": 1, "luck": None})


def test_judges_are_not_told_which_way_wrote_it(settings, monkeypatch):
    asked = answers(monkeypatch, lambda model, message: {"pick": "left" if "<left>\n甲" in message else "right", "why": ""})
    row = exam.duel(settings, BRIEF, "before", drafts("甲"), {**drafts("乙"), "script": None})
    assert all(score["win"] == 1 for score in exam.duel_scores({"x": row}).values())
    assert not any(way in message for _, message in asked for way in exam.WAYS) and any(exam.NOTHING in message for _, message in asked)


def test_a_point_counts_only_when_both_judges_say_so(settings, monkeypatch):
    case = {"id": "c", "covers": "指代", "points": [{"after": 1, "point": "一"}, {"after": 1, "point": "二"}]}
    answers(monkeypatch, lambda model, message: {"marks": [{"number": 2, "done": model.startswith("gpt"), "why": ""}, {"number": 1, "done": True, "why": ""}]})
    marks = {"c": exam.mark(settings, case, [])}
    scores = exam.context_scores([case], marks)
    assert (scores["done"], scores["points"], scores["whole"], scores["agree"]) == (1, 2, 0, 1) and scores["each"] == {"指代": [1, 2]}


def test_a_judge_who_skips_a_point_has_to_be_asked_again(settings, monkeypatch):
    answers(monkeypatch, lambda model, message: {"marks": []})
    with pytest.raises(exam.Trouble, match="没有把每一条都判到"):
        exam.mark(settings, {"points": [{"after": 1, "point": "一"}]}, [])


def test_only_drafts_that_changed_are_judged_again(settings, docs, monkeypatch):
    answers(monkeypatch, lambda model, message: {"pick": "left", "why": ""})
    (docs / "context_practice.json").write_text("[]", encoding="utf-8")
    (docs / "briefs_practice.json").write_text(json.dumps([BRIEF]), encoding="utf-8")
    for way in ("now", "bare"):
        exam.save(exam.result_path("practice", way, BRIEF["id"]), {**drafts(way), "turns": []})
    assert [path.parent.name for path in exam.judging_jobs(settings, "practice", set())] == ["now-bare"]
    exam.do_all(exam.judging_jobs(settings, "practice", set()), budget=1, workers=1)
    assert not exam.judging_jobs(settings, "practice", set())
    exam.save(exam.result_path("practice", "now", BRIEF["id"]), {**drafts("新的"), "turns": []})
    assert exam.judging_jobs(settings, "practice", set())


# ---- 成绩 ----

def test_crowded_lines_are_counted_from_what_the_platform_says():
    crowded = json.loads(json.dumps(SCRIPT))
    crowded["beats"][1]["lines"] = [{"who": "奶奶", "text": "一二三四五六七八九十，" * 4, "manner": ""}]
    draft = {"content": crowded, "text": exam.plain("script", crowded), "checks": check("script", crowded)}
    scores = exam.written_scores([BRIEF], {BRIEF["id"]: {"script": draft, "storyboard": None}})
    assert (scores["script"]["rushed"], scores["script"]["rows"], scores["script"]["clean"]) == (1, 2, 0)
    assert (scores["script"]["shown"], scores["script"]["named"], scores["storyboard"]["written"]) == (1, 2, 0)


def test_costs_leave_out_turns_that_were_stopped():
    turns = [{"seconds": 10, "yuan": 1.0}, {"seconds": 40, "yuan": 3.0}, {"seconds": None, "yuan": None}]
    assert exam.costs({"a": {"turns": turns}}) == {"turns": 2, "seconds": 25.0, "seconds_max": 40, "yuan": 2.0, "yuan_max": 3.0, "yuan_total": 4.0}
    assert exam.costs({}) == {}


def test_the_report_rewrites_only_the_scores(docs, capsys):
    readme = (REAL_DOCS / "README.md").read_text(encoding="utf-8")
    for name in ("README.md", "context.json", "briefs.json"):
        shutil.copy(REAL_DOCS / name, docs / name)
    exam.save(exam.result_path("final", "talk", "c-01"), {"turns": [{"seconds": 12.5, "yuan": 0.5}]})
    for _ in range(2):
        exam.report("final")
    written = (docs / "README.md").read_text(encoding="utf-8")
    start, end = exam.SCORES_START, exam.SCORES_END
    assert "| 考前后文 | 1 | 12.5 |" in written and written.count(start) == written.count(end) == 1
    assert written.split(start)[0] == readme.split(start)[0] and written.split(end)[1] == readme.split(end)[1]
    assert json.loads((docs / "results.json").read_text(encoding="utf-8"))["papers"] == exam.FROZEN


def test_the_final_paper_is_sat_only_once(monkeypatch):
    monkeypatch.setattr(exam.sys, "argv", ["x", "talk", "--paper", "final", "--again"])
    with pytest.raises(SystemExit, match="只考一遍"):
        exam.main()
