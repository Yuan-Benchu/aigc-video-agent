"""分镜稿 → 分镜工坊里的一个项目：在那边一镜一镜出图、挑图、出视频，再接成一条。

送过去只是建一个项目，不开始生成：出图出视频还是人在工坊里一步步点。推荐哪两个型号，照用途和场景成绩挑好带过去，不用再选一遍。
"""

from __future__ import annotations

from app.assistant.papers import to_project_plan, to_text
from app.intent.routes import plan
from app.intent.tags import EMPTY_TAGS


def open_project(state, conversation_id: str, paper_id: str, picture: tuple[bytes, str] | None = None) -> dict:
    """picture 是用户传的参考图（内容，后缀），带过去当素材图。同一版分镜送过了，就回上次那个项目，不再开一个。"""
    paper = state.papers.get(conversation_id, paper_id)
    if paper["type"] != "storyboard":
        raise ValueError("只有分镜稿能送进分镜工坊，剧本要先拆成分镜")
    if not paper["content"]["shots"]:
        raise ValueError("这份分镜里一镜都没有")
    sent = {"conversation": conversation_id, "id": paper_id, "version": paper["version"], "revision": paper["revision"]}
    # 稿件版本决定是否已送过。新增的采纳快照不参与去重，旧项目也能直接打开。
    for project in state.storyboard_workflow.list_projects():
        ref = project.get("paper") or {}
        if isinstance(ref, dict) and all(ref.get(key) == value for key, value in sent.items()):
            return project
    board = paper["content"]
    snapshot, original = _as_sent(state, conversation_id, paper)
    sent.update(snapshot, script=None)
    story = paper
    if board["script_id"]:
        try:
            story = state.papers.get(conversation_id, board["script_id"])
        except KeyError:
            pass  # 找不到关联剧本就沿用分镜，不能算剧本也送过
        else:
            sent["script"], original = _as_sent(state, conversation_id, story)
    advice = plan(state, paper["title"], {
        "intent": board["kind"], "reason": "", "brief": paper["title"], "prompt": paper["title"], "uses_reference_image": picture is not None,
        "hold": False, "question": "", "choices": [], "duration_seconds": round(board["seconds"]), "shot_count": len(board["shots"]),
        "shots_said": False, "aspect_ratio": board["aspect_ratio"], **EMPTY_TAGS, "named_models": [], "excluded_models": [], "method": "agent",
        "judged_by": "创作助手",
    }, 1 if picture else 0)
    text = to_text(story["type"], story["content"])
    by_agent = to_text(original["type"], original["content"])
    state.feedback_store.set_draft(advice["plan_id"], by_agent)  # 助手写的那一版。和人改过的一比，就知道稿子有没有被采纳
    models = {step: model["id"] for step, model in (advice["route"].get("model_advice") or {}).items()}
    return state.storyboard_workflow.create_project(
        brief=text, plan=to_project_plan(board), material_image=picture, kind=board["kind"], scene=advice["scene"], plan_id=advice["plan_id"],
        models=models, film_params=advice["route"].get("film_params"), title=paper["title"], paper=sent,
    )


def _as_sent(state, conversation_id: str, paper: dict) -> tuple[dict, dict]:
    """送出当时比一次。人接连改字会覆盖同一个版本号，事后只拿版本号会对错稿。"""
    written = next((v["n"] for v in reversed(paper["versions"]) if v["by"] == "agent"), None)
    original = paper
    if written and written != paper["version"]:
        original = state.papers.get(conversation_id, paper["id"], written)
    snapshot = {key: paper[key] for key in ("id", "version", "revision")}
    snapshot.update(agent_version=written, unchanged=paper["content"] == original["content"] if written else None)
    return snapshot, original
