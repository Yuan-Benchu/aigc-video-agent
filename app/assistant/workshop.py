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
    if made := next((project for project in state.storyboard_workflow.list_projects() if project.get("paper") == sent), None):
        return made
    board = paper["content"]
    story = _story_of(state, conversation_id, board, paper_id)
    advice = plan(state, paper["title"], {
        "intent": board["kind"], "reason": "", "brief": paper["title"], "prompt": paper["title"], "uses_reference_image": picture is not None,
        "hold": False, "question": "", "choices": [], "duration_seconds": round(board["seconds"]), "shot_count": len(board["shots"]),
        "shots_said": False, "aspect_ratio": board["aspect_ratio"], **EMPTY_TAGS, "named_models": [], "excluded_models": [], "method": "agent",
        "judged_by": "创作助手",
    }, 1 if picture else 0)
    text, by_agent = story
    state.feedback_store.set_draft(advice["plan_id"], by_agent)  # 助手写的那一版。和人改过的一比，就知道稿子有没有被采纳
    models = {step: model["id"] for step, model in (advice["route"].get("model_advice") or {}).items()}
    return state.storyboard_workflow.create_project(
        brief=text, plan=to_project_plan(board), material_image=picture, kind=board["kind"], scene=advice["scene"], plan_id=advice["plan_id"],
        models=models, film_params=advice["route"].get("film_params"), title=paper["title"], paper=sent,
    )


def _story_of(state, conversation_id: str, board: dict, paper_id: str) -> tuple[str, str]:
    """这条片子讲什么：有剧本用剧本，没有就用分镜自己。回（现在的样子，助手最后写的那一版）。"""
    story_id = paper_id
    if board["script_id"]:
        try:
            state.papers.get(conversation_id, board["script_id"])
            story_id = board["script_id"]
        except KeyError:
            pass  # 剧本不在了，用分镜自己
    now = state.papers.get(conversation_id, story_id)
    written = next((version["n"] for version in reversed(now["versions"]) if version["by"] == "agent"), now["version"])
    before = state.papers.get(conversation_id, story_id, written)
    return to_text(now["type"], now["content"]), to_text(before["type"], before["content"])
