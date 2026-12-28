"""用户行为的指标：改没改、改了多少、有没有往下走。不联网。"""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.feedback.edits import edit_ratio, edited_lines
from app.feedback.metrics import STILL_LOOKING_SECONDS, measure
from app.feedback.store import FeedbackStore
from app.main import create_app
from app.tasks.store import TaskStore
from tests.test_intent import API_KEY, answer, fake_claude, settings_for, staged

NOW = 1_000_000.0
LONG_AGO = NOW - STILL_LOOKING_SECONDS - 1
EARLIER = LONG_AGO - 60
DRAFT = "片名：窗台\n主角：一只灰猫\n转折：毛线球滚回来了"


def plan(plan_id: str, at: float = LONG_AGO, **fields) -> dict:
    return {"id": plan_id, "at": at, "text": "", "intent": "short_drama", "scene": "short_drama", "recommended": {},
            "draft_kind": "outline", "draft": DRAFT, "result": {}, **fields}


def shot(index: int = 1, **fields) -> dict:
    return {"index": index, "scene": "猫在窗台", "motion": "猫转头", "draft": {"scene": "猫在窗台", "motion": "猫转头"},
            "candidates": [], "batches": [], "selected": None, "videos": [], **fields}


def project(plan_id: str = "", brief: str = DRAFT, shots: list | None = None, **fields) -> dict:
    return {"id": plan_id or "p", "plan_id": plan_id, "brief": brief, "planned_by": "某个模型", "shots": shots or [shot()], **fields}


def rows_of(plans=(), corrections=(), tasks=(), projects=(), providers=None, status=None, at=LONG_AGO) -> dict[str, dict]:
    """providers：{任务号: 型号}。status 只写没成功的那几条：{任务号: 状态}。"""
    known = {
        task_id: SimpleNamespace(provider=provider, status=(status or {}).get(task_id, "succeeded"), created_at=at)
        for task_id, provider in (providers or {}).items()
    }
    return {row["key"]: row for row in measure(list(plans), list(corrections), list(tasks), list(projects), known.get, NOW)}


def test_edit_size_counts_letters_not_whitespace():
    assert edit_ratio("清晨 女孩在海边奔跑\n", "清晨女孩在海边奔跑") == 0.0
    assert edit_ratio("清晨女孩在海边奔跑", "黄昏女孩在海边慢慢行走") == 0.545  # 动了 6 个字，长的那句 11 个字
    assert edit_ratio("猫", "") == 1.0
    assert edited_lines(DRAFT, DRAFT.replace("毛线球滚回来了", "窗外来了另一只猫")) == ["转折"]
    assert edited_lines(DRAFT, "片名：窗台\n主角：一只灰猫") == ["转折"]  # 整行删掉也算改了
    assert edit_ratio("猫" * 3000, "猫" * 2999 + "狗") > 0  # 再长的稿子，改了一个字也是改了


def test_leaving_is_not_the_same_as_being_happy_with_it():
    plans = [plan("kept"), plan("edited"), plan("left"), plan("just-now", at=NOW - 60)]
    projects = [project("kept"), project("edited", DRAFT.replace("一只灰猫", "一只橘猫"))]
    row = rows_of(plans, projects=projects)["outline"]

    assert (row["shown"], row["used"], row["kept"]) == (3, 2, 1)  # 刚给出一分钟的那份，人可能还在看，不算
    assert row["keep_rate"] == 0.333 and row["edit_rate"] == 0.5 and row["leave_rate"] == 0.333
    assert row["touched"] == [("主角", 1)] and 0 < row["edit_size"] < 0.2
    assert row["enough"] is False and row["keep_range"][0] < 0.333 < row["keep_range"][1]


def test_a_correction_lowers_the_online_accuracy_and_questions_are_left_out():
    plans = [plan("a"), plan("b"), plan("c", intent="clarify"), plan("d", intent="out_of_scope")]
    row = rows_of(plans, corrections=[{"plan_id": key, "at": LONG_AGO, "text": "", "should_be": "film"} for key in "bd"])["intent"]
    # 反问的那句不算判断；说办不了、又被改正的那句要算，那是真的判错了
    assert (row["shown"], row["kept"]) == (3, 1)


def test_walking_away_after_the_judgement_is_shown():
    """没改正也可能是看一眼就走了。判对照算，但走了几成要写出来。"""
    plans = [plan("used"), plan("fixed"), plan("gone"), plan("gone2"), plan("scores", intent="evaluate")]
    row = rows_of(plans, corrections=[{"plan_id": "fixed", "at": LONG_AGO, "should_be": "film", "text": "别的话"}], projects=[project("used")])["intent"]
    assert (row["shown"], row["kept"], row["leave_rate"]) == (5, 4, 0.4)  # 打开成绩表本来就没有下一步，不算走人
    assert row["edit_rate"] == 0.333  # 没走的 3 件里改正过 1 件


def test_one_job_is_counted_once_however_many_times_it_was_changed():
    """说一句 → 判错 → 改正 → 换画风 → 大纲一字没改就拿去拆镜头：是一件事，不是三件。"""
    said, corrected = plan("said", EARLIER, text="小猫短剧", intent="ad_video"), plan("corrected", EARLIER + 5, text="小猫短剧")
    restyled = plan("restyled", EARLIER + 9, text="画风换成动漫", result={"follows": "corrected"})
    correction = {"plan_id": "said", "at": EARLIER + 5, "text": "小猫短剧", "was": "ad_video", "should_be": "short_drama"}
    rows = rows_of([said, corrected, restyled], [correction], projects=[project("restyled")])
    assert (rows["intent"]["shown"], rows["intent"]["kept"]) == (1, 0)  # 改正过一次就是判错了，改出来的那份不能再算判对
    assert (rows["outline"]["shown"], rows["outline"]["used"], rows["outline"]["kept"]) == (1, 1, 1)
    assert rows["outline"]["leave_rate"] == 0 and rows["outline"]["rounds"] == 2  # 类别判错的那份不算大纲的账

    # 上一份已经拿去用了，接着说的就是新的一件事
    again = plan("again", EARLIER + 20, result={"follows": "restyled"})
    rows = rows_of([said, corrected, restyled, again], [correction], projects=[project("restyled")])
    assert rows["intent"]["shown"] == 2 and (rows["outline"]["shown"], rows["outline"]["used"]) == (2, 1)

    # 二十句里改正了五句，就是 75%，不是 80%
    plans = [plan(f"a{n}", text=f"第 {n} 句", intent="ad_video") for n in range(20)] + [plan(f"b{n}", EARLIER + 1, text=f"第 {n} 句") for n in range(5)]
    fixes = [{"plan_id": f"a{n}", "at": EARLIER + 1, "text": f"第 {n} 句", "should_be": "short_drama"} for n in range(5)]
    row = rows_of(plans, fixes)["intent"]
    assert (row["shown"], row["kept"]) == (20, 15)


def test_a_failed_clip_is_not_a_clip_that_worked_the_first_time():
    shots = [shot(n, videos=[f"v{n}"]) for n in range(1, 4)] + [shot(4, videos=["bad", "good"]), shot(5, videos=["queued"])]
    providers = dict.fromkeys(("v1", "v2", "v3", "bad", "good", "queued"), "h3")
    row = rows_of(projects=[project(shots=shots)], providers=providers,
                  status={"v2": "failed", "v3": "timeout", "bad": "failed", "queued": "running"})["clip"]
    assert (row["shown"], row["used"], row["kept"]) == (4, 2, 1)  # 还在生成的那条先不算
    assert row["leave_rate"] == 0.5 and row["edit_rate"] == 0.5  # 两镜一条都没成，一镜是重出才成的


def test_what_was_made_a_minute_ago_is_not_counted_as_abandoned():
    fresh = [shot(1, candidates=["a"], batches=[["a"]]), shot(2)]
    rows = rows_of([plan("p", NOW - 60)], projects=[project(shots=fresh, created_at=NOW - 60)], providers={"a": "wan"}, at=NOW - 30)
    assert rows["intent"]["shown"] == rows["frame"]["shown"] == rows["film"]["shown"] == 0
    assert (rows["script"]["shown"], rows["script"]["used"]) == (1, 1)  # 第 1 镜已经拿去出图了，第 2 镜人还在看


def test_pictures_from_before_batches_were_recorded_still_count_as_an_earlier_round():
    old = shot(candidates=["a", "b", "c"], batches=[["c"]], selected="c")
    row = rows_of(projects=[project(shots=[old])], providers=dict.fromkeys("abc", "wan"))["frame"]
    assert (row["shown"], row["kept"], row["rounds"]) == (1, 0, 2)


def test_every_stage_has_its_own_words_for_not_good():
    words = {key: row["not_good"] for key, row in rows_of().items()}
    assert words["outline"] == words["prompt"] == words["script"] == "改过"
    assert (words["intent"], words["model"], words["frame"], words["clip"]) == ("被改正了类别", "换了别的型号", "第一批没挑中", "重出过")
    assert all(words.values())


def test_pictures_and_clips_are_judged_by_how_many_rounds_they_took():
    shots = [
        shot(1, candidates=["a", "b"], batches=[["a", "b"]], selected="b", videos=["v1"]),
        shot(2, candidates=["c", "d"], batches=[["c"], ["d"]], selected="d", videos=["v2", "v3"], scene="猫在沙发"),
        shot(3, candidates=["x", "e"], batches=[["x"], ["e"]], selected="e"),  # x 是本机演示的假图，不算一批
        shot(4),
    ]
    providers = {**dict.fromkeys("abcde", "wan"), "x": "fake", "v1": "h3", "v2": "h3", "v3": "h3"}
    rows = rows_of(projects=[project(shots=shots, film={"path": "film.mp4"})], providers=providers)

    assert (rows["frame"]["shown"], rows["frame"]["kept"], rows["frame"]["rounds"]) == (3, 2, 1.333)
    assert (rows["clip"]["shown"], rows["clip"]["kept"]) == (2, 1)
    assert (rows["script"]["shown"], rows["script"]["used"], rows["script"]["kept"]) == (4, 3, 2)  # 第 2 镜改过字，第 4 镜没往下走
    assert rows["film"]["kept"] == 1


def test_a_film_made_in_one_go_is_a_finished_film():
    """一次出完：只有第一镜出图，整条一次交出去。后面几镜没出图不算没人要，也不用再接成片。"""
    shots = [shot(1, candidates=["a"], batches=[["a"]], selected="a"), shot(2), shot(3)]
    one_go = project("p", shots=shots, onetake={"videos": [{"task_id": "whole", "seconds": [3, 3, 3]}]})
    made = {"a": "image-model", "whole": "video-model"}

    rows = rows_of(projects=[one_go], providers=made)
    assert (rows["script"]["shown"], rows["script"]["used"]) == (3, 3)
    assert [(rows[key]["shown"], rows[key]["kept"]) for key in ("clip", "film")] == [(1, 1), (1, 1)]

    failed = rows_of(projects=[one_go], providers=made, status={"whole": "failed"})
    assert [(failed[key]["shown"], failed[key]["kept"]) for key in ("clip", "film")] == [(1, 0), (1, 0)]


def test_the_recommended_model_counts_as_taken_only_when_it_was_used():
    plans = [plan("a", draft_kind="prompt", draft="一只猫", recommended={"image": "wan"}),
             plan("b", draft_kind="prompt", draft="一只狗", recommended={"image": "wan"}),
             plan("film", recommended={"image": "wan", "video": "h3"})]
    tasks = [SimpleNamespace(plan_id="a", provider="wan", prompt="一只猫"), SimpleNamespace(plan_id="b", provider="qwen", prompt="一只大狗")]
    film = project("film", shots=[shot(candidates=["i"], batches=[["i"]], videos=["v"])])
    rows = rows_of(plans, tasks=tasks, projects=[film], providers={"i": "wan", "v": "wan3"})
    assert (rows["model"]["shown"], rows["model"]["kept"]) == (4, 2)
    assert (rows["prompt"]["used"], rows["prompt"]["kept"]) == (2, 1)

    # 先用本机演示试一遍流程，再用推荐的型号，算用了推荐的；只能推荐演示的，不算推荐
    trial = project("film", shots=[shot(candidates=["x", "i"], batches=[["x"], ["i"]])])
    demo = plan("demo", draft_kind="prompt", draft="猫", recommended={"image": "fake"})
    row = rows_of([plans[2], demo], tasks=[SimpleNamespace(plan_id="demo", provider="fake", prompt="猫")], projects=[trial],
                  providers={"x": "fake", "i": "wan"})["model"]
    assert (row["shown"], row["kept"]) == (1, 1)


def test_an_old_database_gets_the_new_columns_and_keeps_its_tasks(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    store = TaskStore(path)
    store.close()
    old = sqlite3.connect(path)
    for column in ("scene", "plan_id"):
        old.execute(f"ALTER TABLE tasks DROP COLUMN {column}")
    old.execute(
        "INSERT INTO tasks (id, request_id, capability, prompt, seed, seed_applied, params, provider, status, created_at, updated_at)"
        " VALUES ('old', 'r', 't2i', '猫', 1, 1, '{}', 'fake', 'succeeded', 1, 1)"
    )
    old.commit()
    old.close()

    reopened = TaskStore(path)
    task = reopened.get("old")
    assert task.prompt == "猫" and (task.scene, task.plan_id) == ("", "") and reopened.list_from_plans() == []
    reopened.close()


def test_the_last_correction_wins(tmp_path):
    store = FeedbackStore(tmp_path / "f.sqlite3")
    for should_be in ("film", "short_drama"):
        store.add_correction(at=1.0, plan_id="a", text="猫", was="ad_video", should_be=should_be)
    assert [item["should_be"] for item in store.list_corrections()] == ["short_drama"]
    store.close()


def test_from_a_sentence_to_the_numbers(tmp_path):
    """整条线走一遍：一句话 → 判错 → 用户改正 → 写大纲 → 改一行 → 拆镜头 → 指标表里看得到。"""
    outline = {"title": "窗台", "hero": "一只灰猫", "want": "够到毛线球", "trouble": "球滚下了楼", "turn": "狗把球叼回来", "ending": "猫和狗一起趴着", "tone": "温暖"}
    judged = answer("ad_video", brief="小猫的短剧", style="cinematic", use="brand")
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, seen = fake_claude(staged(judged, outline, writer="大纲编写员"))
        first = client.post("/api/intent", data={"text": "生成一个小猫的短剧视频", "rewrite": "later"}).json()
        judged.update(use="story")
        fixed = client.post("/api/intent/correct", data={"plan_id": first["plan_id"], "intent": "short_drama"}).json()
        asked = len(seen)
        request = fixed["rewrite_request"]
        written = client.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])}).json()
        client.post("/api/storyboards", data={
            "brief": written["prompt"].replace("一只灰猫", "一只橘猫"), "mode": "manual", "shots_text": "猫趴在窗台\n球滚下楼",
            "kind": fixed["route"]["kind"], "scene": fixed["scene"], "plan_id": fixed["plan_id"],
            "models": json.dumps({"image": "fake", "video": "fake"}),
        })
        stages = {row["key"]: row for row in client.get("/api/pipeline").json()["stages"]}
        refused = client.post("/api/intent/correct", data={"plan_id": first["plan_id"], "intent": "evaluate"})
        missing = client.post("/api/intent/correct", data={"plan_id": "nope", "intent": "film"})

    assert first["intent"] == "ad_video" and asked == 2  # 改正类别：把这一类告诉大模型，再想一遍
    assert "<user_correction>short_drama（短剧视频生成）</user_correction>" in seen[1].content.decode("utf-8")
    assert fixed["intent"] == "short_drama" and fixed["scene"] == "short_drama" and fixed["tag_labels"]["use"] == "剧情故事"
    assert request["kind"] == "short_drama" and written["prompt"].splitlines()[0] == "片名：窗台"
    assert written["outline"]["turn"] == "狗把球叼回来"
    assert (stages["intent"]["shown"], stages["intent"]["kept"]) == (1, 0)  # 一句话判错了，改正以后那一份不能再算判对
    assert (stages["outline"]["used"], stages["outline"]["kept"], stages["outline"]["touched"]) == (1, 0, [["主角", 1]])
    assert refused.status_code == 400 and missing.status_code == 404



def test_ad_video_scores_keep_pairs_separate_from_the_blind_choice(tmp_path, monkeypatch):
    from app.feedback import offline

    score = offline.offline_scores()["clip"]
    assert (score["good"], score["total"]) == (5, 6)
    assert "短写 4/6" in score["detail"] and "仅详写过 1" in score["detail"]
    assert "都过 4，都没过 1" in score["detail"]
    path = tmp_path / "video.json"
    paper = json.loads(offline.VIDEO_RESULT.read_text(encoding="utf-8"))
    monkeypatch.setattr(offline, "VIDEO_RESULT", path)
    assert "clip" not in offline.offline_scores()
    for invalid in (paper["rows"] * 2, [{"id": "missing", "arms": {}}], []):
        path.write_text(json.dumps({**paper, "rows": invalid}), encoding="utf-8")
        assert "clip" not in offline.offline_scores()


def test_the_film_step_says_how_many_frames_come_through_untouched():
    """接成一条最要紧的是原片动没动过。页面上的数和 docs/film/joins.json 是同一份，以前的做法是多少也写。"""
    from app.feedback.offline import FILM_RESULT, offline_scores

    film, rows = offline_scores()["film"], json.loads(FILM_RESULT.read_text(encoding="utf-8"))["joins"]
    alike = [row["new"] for row in rows if not row["differs"]]
    assert (film["good"], film["total"]) == (sum(new["same"] for new in alike), sum(new["frames"] for new in alike))
    assert "以前逐帧重写" in film["detail"] and "停下来问" in film["detail"]


def test_the_script_step_says_how_much_of_what_was_asked_for_gets_filmed():
    """拆分镜最要紧的是「点名的东西拍没拍到」，离线那一格要看得到，不能只说没有重复。"""
    from app.feedback.offline import OUTLINE_RESULT, offline_scores

    script, fresh = offline_scores()["script"], json.loads(OUTLINE_RESULT.read_text(encoding="utf-8"))["fresh"]
    now, before = (fresh["versions"][fresh[which]]["shots"]["asked"] for which in ("current", "previous"))
    assert [script["good"], script["total"]] == now and 0 < script["good"] <= script["total"]  # 现在这版在没看过的那份题上考的
    assert "点名" in script["name"] and "重复" in script["detail"] and f"上一版是 {before[0]}/{before[1]}" in script["detail"]


def test_the_prompt_step_says_how_rewriting_compares_with_the_users_own_words():
    """改写到底有没有用，得和「原话直接出图」比。页面上赢的输的都写，数和存着的成绩是同一份。"""
    from app.feedback.offline import REWRITE_RESULT, offline_scores

    prompt, exam = offline_scores()["prompt"], json.loads(REWRITE_RESULT.read_text(encoding="utf-8"))["second"]["summary"]
    assert (prompt["good"], prompt["total"]) == (exam["usable"]["now"], exam["total"])
    for pair, whom in (("now:plain", "比原话"), ("now:before", "比上一版")):
        assert "{} {good} 好 {same} 平 {bad} 差".format(whom, **exam["duels"][pair]) in prompt["detail"]


def test_pipeline_matches_the_active_classifier_without_contacting_a_model(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, deepseek_api_key=API_KEY, anthropic_api_key=API_KEY, openai_api_key=API_KEY))) as client:
        state = client.app.state

        def stages():
            return {row["key"]: row for row in client.get("/api/pipeline").json()["stages"]}

        rows = stages()
        score = rows["intent"]["offline"]
        assert (score["good"], score["total"]) == (98, 100)
        assert "DeepSeek" in score["name"] and "未考助手多轮" in score["detail"]
        assert "旧" in rows["outline"]["offline"]["name"] and "旧" in rows["script"]["offline"]["name"]

        state.intent_brain = "claude"
        assert stages()["intent"]["offline"]["good"] == 99
        state.intent_brain = "gpt"
        assert "gpt-6.1-terra" in stages()["intent"]["offline"]["detail"]
        state.intent_brain = ""
        state.deepseek_model = "unexamined"
        row = stages()["intent"]
        assert row["offline"] is None and "暂无盲测成绩" in row["label"]

        state.deepseek_client = None
        relay = stages()["intent"]["offline"]
        assert "两级接力" in relay["name"] and (relay["good"], relay["total"]) == (100, 100)
        state.intent_model = "different-tiebreaker"
        assert stages()["intent"]["offline"] is None
        state.intent_client = state.gpt_client = None
        local = stages()["intent"]["offline"]
        assert "本机规则" in local["name"] and (local["good"], local["total"]) == (47, 100)


def test_unknown_or_broken_exam_does_not_borrow_another_score(tmp_path, monkeypatch):
    from app.feedback import offline

    monkeypatch.setattr(offline, "INTENT_RESULTS", tmp_path)
    with TestClient(create_app(settings_for(tmp_path, deepseek_api_key=API_KEY))) as client:
        state = client.app.state
        assert "intent" not in offline.offline_scores(state)
        path = tmp_path / "deepseek@deepseek-flash+blind.json"
        path.write_text("{", encoding="utf-8")
        assert "intent" not in offline.offline_scores(state)
        result = {"method": "deepseek", "model": state.deepseek_model, "paper": "blind", "accuracy_range": [0.9, 1],
                  "correct": 100, "cases": 100, "answered_by_other_model": 2}
        path.write_text(json.dumps(result), encoding="utf-8")
        assert "intent" not in offline.offline_scores(state)
        assert "intent" not in offline.offline_scores()
