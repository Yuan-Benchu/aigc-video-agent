"""稿子的接口：页面拿来看、改、换回旧的一版、下载。助手自己写稿不走这里，直接用 papers.py。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from urllib.parse import quote

from fastapi import APIRouter, Form, HTTPException, Request, Response

from app.assistant.papers import PaperError, StalePaper, to_markdown

router = APIRouter(prefix="/api/conversations/{conversation_id}/papers")
FILE_NAME_LENGTH = 60


def _run(action: Callable):
    try:
        return action()
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这份稿子，或者没有这一版") from error
    except StalePaper as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except PaperError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("")
def list_papers(conversation_id: str, request: Request) -> dict:
    return {"papers": _run(lambda: request.app.state.papers.list(conversation_id))}


@router.get("/{paper_id}")
def read_paper(conversation_id: str, paper_id: str, request: Request, version: int = 0) -> dict:
    return {"paper": _run(lambda: request.app.state.papers.get(conversation_id, paper_id, version))}


@router.put("/{paper_id}")
def edit_paper(conversation_id: str, paper_id: str, request: Request, content: str = Form(...), base: int = Form(...)) -> dict:
    try:
        written = json.loads(content)
    except (ValueError, RecursionError) as error:
        raise HTTPException(status_code=400, detail="content 要是一段 JSON") from error
    return {"paper": _run(lambda: request.app.state.papers.save_by_hand(conversation_id, paper_id, written, base))}


@router.post("/{paper_id}/restore")
def restore_paper(conversation_id: str, paper_id: str, request: Request, version: int = Form(...)) -> dict:
    return {"paper": _run(lambda: request.app.state.papers.restore(conversation_id, paper_id, version, "user"))}


@router.get("/{paper_id}/proposals/{proposal_id}")
def read_proposal(conversation_id: str, paper_id: str, proposal_id: str, request: Request) -> dict:
    return {"paper": _run(lambda: request.app.state.papers.proposed(conversation_id, paper_id, proposal_id))}


@router.post("/{paper_id}/proposals/{proposal_id}")
def decide_proposal(conversation_id: str, paper_id: str, proposal_id: str, request: Request, agreed: bool = Form(...)) -> dict:
    """用户改过的稿子，助手要再改得他点头：这里就是那个「同意」和「不改」。"""
    state = request.app.state
    paper = _run(lambda: state.papers.decide(conversation_id, paper_id, proposal_id, agreed))
    _run(lambda: state.conversations.decided(conversation_id, proposal_id, agreed, paper["title"]))
    return {"paper": paper}


@router.get("/{paper_id}/download")
def download_paper(conversation_id: str, paper_id: str, request: Request) -> Response:
    paper = _run(lambda: request.app.state.papers.get(conversation_id, paper_id))
    # 这几个符号 Windows 不许出现在文件名里。请求头里只能放英文字母，中文名要编码，浏览器会还原
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", paper["title"]).strip(" .")[:FILE_NAME_LENGTH].strip(" .") or paper_id
    return Response(
        to_markdown(paper), media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name + '.md', safe='')}"},
    )
