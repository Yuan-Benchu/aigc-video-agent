"""稿纸进入分镜工坊的首次采用情况。只建本地项目，不生成图片或视频。"""

import json

import pytest
from fastapi.testclient import TestClient

from app.assistant.workshop import open_project
from app.feedback import adoption
from app.main import create_app
from tests.test_intent import settings_for
from tests.test_papers import ID, OTHER, script, storyboard


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as session:
        yield session


def counts(client):
    return client.get("/api/pipeline").json()["assistant_adoption"]


def test_unsent_manual_and_same_ids_in_different_conversations(client):
    state = client.app.state
    assert counts(client)["storyboard"]["keep_rate"] is None
    for conversation in (ID, OTHER):
        state.papers.save(conversation, "storyboard", storyboard(script_id=""), by="agent")
    state.papers.save(ID, "script", script(), by="user")
    proposal = state.papers.propose(ID, "script-1", script(title="助手润色"), note="", base=1)
    state.papers.decide(ID, "script-1", proposal["id"], True)
    state.papers.save(ID, "note", {"title": "", "text": "笔记"}, by="agent")
    open_project(state, ID, "storyboard-1")
    data = counts(client)
    assert data["storyboard"] == {
        "total": 2, "sent": 1, "unchanged": 1, "edited": 0, "unknown": 0, "manual": 0, "unsent": 1,
        "keep_rate": 0.5, "send_rate": 0.5, "edit_rate": 0,
    }
    assert data["script"]["manual"] == 1 and data["script"]["total"] == 0


def test_first_send_keeps_the_actual_hand_edit_and_linked_script(client):
    state = client.app.state
    papers = state.papers
    papers.save(ID, "script", script(), by="agent")
    papers.save(ID, "storyboard", storyboard(), by="agent")
    papers.save_by_hand(ID, "script-1", script(title="先改剧本"), 1)
    papers.save_by_hand(ID, "storyboard-1", storyboard(title="先改分镜"), 1)
    first = open_project(state, ID, "storyboard-1")
    assert first["paper"]["script"]["id"] == "script-1"
    assert first["paper"]["script"]["agent_version"] == 1
    assert open_project(state, ID, "storyboard-1")["id"] == first["id"]
    # 接连手改会把第 2 版覆盖掉。改回原稿再送，仍应按第一次改过计。
    papers.save_by_hand(ID, "script-1", script(), 2)
    papers.save_by_hand(ID, "storyboard-1", storyboard(), 2)
    assert open_project(state, ID, "storyboard-1")["id"] != first["id"]
    papers.save(ID, "storyboard", storyboard(), by="agent")
    open_project(state, ID, "storyboard-2")
    data = counts(client)
    assert (data["storyboard"]["total"], data["storyboard"]["edited"], data["storyboard"]["unchanged"]) == (2, 1, 1)
    assert (data["script"]["total"], data["script"]["edited"], data["script"]["edit_rate"]) == (1, 1, 1)


def test_restore_before_sending_and_agent_rewrites_use_latest_ai_version(client):
    state = client.app.state
    papers = state.papers
    papers.save(ID, "script", script(), by="agent")
    papers.save_by_hand(ID, "script-1", script(title="改了又撤销"), 1)
    papers.restore(ID, "script-1", 1, "user")
    papers.save(ID, "storyboard", storyboard(), by="agent")
    papers.save(ID, "storyboard", storyboard(title="助手重写"), by="agent", paper_id="storyboard-1")
    project = open_project(state, ID, "storyboard-1")
    assert project["paper"]["agent_version"] == 2
    for kind in ("storyboard", "script"):
        assert counts(client)[kind]["unchanged"] == 1


def test_older_projects_do_not_claim_a_missing_script_version_or_overwritten_edit(client):
    state = client.app.state
    papers = state.papers
    papers.save(ID, "script", script(), by="agent")
    papers.save(ID, "storyboard", storyboard(), by="agent")
    project = open_project(state, ID, "storyboard-1")
    old_ref = {key: project["paper"][key] for key in ("conversation", "id", "version", "revision")}
    legacy = {**project, "paper": old_ref}
    data = adoption.assistant_adoption(papers, [legacy])
    assert data["storyboard"]["unchanged"] == 1
    assert data["script"]["unknown"] == 1 and data["script"]["keep_rate"] is None
    legacy["created_at"] = 1
    data = adoption.assistant_adoption(papers, [legacy])
    assert data["storyboard"]["unknown"] == 1 and data["unreadable"] == 1
    assert data["script"]["send_rate"] is None


def test_deleting_a_sent_conversation_does_not_hide_the_rates_of_the_rest(client):
    state = client.app.state
    for conversation in (ID, OTHER):
        state.papers.save(conversation, "script", script(), by="agent")
        state.papers.save(conversation, "storyboard", storyboard(), by="agent")
    project = open_project(state, OTHER, "storyboard-1")
    old_ref = {key: project["paper"][key] for key in ("conversation", "id", "version", "revision")}
    open_project(state, ID, "storyboard-1")
    state.papers.delete_all(OTHER)

    data = counts(client)
    assert data["unreadable"] == 0
    assert [(data[kind]["total"], data[kind]["keep_rate"]) for kind in ("script", "storyboard")] == [(1, 1), (1, 1)]
    assert adoption.assistant_adoption(state.papers, [{**project, "paper": old_ref}])["unreadable"] == 0  # 旧项目也一样


def test_a_single_lost_paper_in_a_kept_conversation_still_counts_as_unverifiable(client, tmp_path):
    papers = client.app.state.papers
    papers.save(ID, "script", script(), by="agent")
    papers.save(ID, "storyboard", storyboard(), by="agent")
    open_project(client.app.state, ID, "storyboard-1")
    (tmp_path / "papers" / f"{ID}_storyboard-1.json").rename(tmp_path / "lost.json")
    assert counts(client)["unreadable"] == 1


def test_cache_reads_only_changed_papers_and_handles_bad_history(client, tmp_path, monkeypatch):
    papers = client.app.state.papers
    papers.save(ID, "script", script(), by="agent")
    papers.save(ID, "storyboard", storyboard(), by="agent")
    calls, read = [], adoption.read_json

    def counted(path):
        calls.append(path)
        return read(path)

    monkeypatch.setattr(adoption, "read_json", counted)
    assert counts(client)["script"]["unsent"] == 1
    counts(client)
    assert len(calls) == 2
    papers.save_by_hand(ID, "script-1", script(title="手改"), 1)
    counts(client)
    assert len(calls) == 3
    (tmp_path / "papers" / f"{ID}_script-2.json").write_text(json.dumps({}), encoding="utf-8")
    result = counts(client)
    assert result["unreadable"] == 1 and result["script"]["keep_rate"] is None
    papers.delete_all(ID)
    assert counts(client)["script"]["total"] == 0
