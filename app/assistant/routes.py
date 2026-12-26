"""助手的另外几个接口：技能库里有什么、记住了哪些习惯、把分镜送进工坊。对话在 conversations.py，稿子在 paper_routes.py。

  GET    /api/assistant                                     哪几家大模型能用、接上了哪几个技能库
  GET    /api/assistant/memory                              记住的习惯
  DELETE /api/assistant/memory/{编号}                       忘掉一条
  POST   /api/conversations/{对话}/papers/{稿子}/project    把分镜送进分镜工坊，和助手自己送是同一条路
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request

from app.assistant.minds import minds_for
from app.assistant.tools import Desk, picture_file
from app.assistant.workshop import open_project

router = APIRouter(prefix="/api")


@router.get("/assistant")
async def about(request: Request) -> dict:
    state = request.app.state
    return {
        "minds": [{"id": mind.id, "name": mind.name, "model": mind.model} for mind in minds_for(state)],
        "libraries": await asyncio.to_thread(lambda: state.skills.libraries),  # 第一次要把技能库翻一遍，别堵住别的请求
    }


@router.get("/assistant/memory")
def list_memory(request: Request) -> dict:
    return {"items": request.app.state.memory.list()}


@router.delete("/assistant/memory/{item_id}")
def forget(item_id: int, request: Request) -> dict:
    try:
        request.app.state.memory.remove(item_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这一条") from error
    return {"items": request.app.state.memory.list()}


@router.post("/conversations/{conversation_id}/papers/{paper_id}/project")
def send_to_workshop(conversation_id: str, paper_id: str, request: Request) -> dict:
    state = request.app.state
    try:
        conversation, _ = state.conversations.look(conversation_id)
        picture = picture_file(Desk(state, conversation_id, conversation["items"] if conversation else []))
        project = open_project(state, conversation_id, paper_id, picture)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这份稿子") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"project": {"id": project["id"], "title": project["title"], "shots": len(project["shots"])}}
