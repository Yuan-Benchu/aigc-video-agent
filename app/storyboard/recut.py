"""改一条现成片子中间的一段：传上来 → 按切镜头的位置切开 → 换掉其中一段 → 接回去。全程在本机做，不调模型。

  POST /api/recuts                     传一条片子，切成几段
  GET  /api/recuts/{id}                现在的样子：每一段、相邻两段接不接得上、接好的片子
  POST /api/recuts/{id}/shots/{n}      把第 n 段换成传上来的这一段
  POST /api/recuts/{id}/film           按顺序接回成一条

「换掉一段」中间那一步用平台自己的功能做：拿那一段的第一帧去「图生图」改，再拿改好的图去「图生视频」重新出。
和 scripts/edit_shots.py 是同一套做法，这里只是搬到了页面上。每一次改片的东西都放在 files 目录下它自己的文件夹里。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile

from app.storyboard import film as film_tools
from app.storyboard.film import FilmError, assemble, check_joins, read_ends, split_at_cuts

router = APIRouter(prefix="/api/recuts")

ALLOWED_VIDEO_EXTENSIONS = ("mp4", "mov", "webm")
MAX_VIDEO_BYTES = 200 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
FOLDER_PREFIX = "recut_"
STATE_FILE = "recut.json"
FILM_FILE = "film.mp4"


def _folder(request: Request, recut_id: str) -> Path:
    # 编号只认我们自己发的那种（32 位十六进制），别的一律当成没有，免得被拿来拼出别处的路径
    folder = request.app.state.files_dir / f"{FOLDER_PREFIX}{recut_id}"
    if not re.fullmatch(r"[0-9a-f]{32}", recut_id) or not (folder / STATE_FILE).is_file():
        raise HTTPException(status_code=404, detail="没有这次改片的记录")
    return folder


def _load(folder: Path) -> dict:
    return json.loads((folder / STATE_FILE).read_text(encoding="utf-8"))


def _save(folder: Path, state: dict) -> None:
    (folder / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


async def _save_upload(video: UploadFile, folder: Path, stem: str) -> Path:
    """把传上来的视频边读边写到文件里，不整个放进内存。"""
    extension = (video.filename or "").rsplit(".", 1)[-1].lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="只接受 mp4、mov、webm 视频")
    path, written = folder / f"{stem}.{extension}", 0
    with path.open("wb") as file:
        while chunk := await video.read(CHUNK_BYTES):
            written += len(chunk)
            if written > MAX_VIDEO_BYTES:
                break
            file.write(chunk)
    if written > MAX_VIDEO_BYTES or written == 0:
        path.unlink()
        raise HTTPException(status_code=400, detail="视频是空的" if written == 0 else "视频不能超过 200MB")
    return path


def _view(folder: Path, state: dict) -> dict:
    base = f"/files/{folder.name}"
    parts = [folder / (shot["replacement"] or shot["file"]) for shot in state["shots"]]
    try:
        joins = check_joins([(shot["shot"], read_ends(path)) for shot, path in zip(state["shots"], parts)])
    except FilmError:
        joins = []
    film = state.get("film")
    return {
        "id": state["id"],
        "source_name": state["source_name"],
        "shots": [
            {
                "shot": shot["shot"],
                "start_seconds": shot["start_seconds"],
                "seconds": shot["seconds"],
                "url": f"{base}/{shot['file']}",
                # 现在这一段用的是哪个文件：换过就是传上来的那个。带上改动时间，再换一次时浏览器不会放旧的
                "current_url": f"{base}/{path.name}?v={int(path.stat().st_mtime)}",
                "plays_in_browser": bool(shot["replacement"]) or shot.get("plays_in_browser", False),
                "first_frame_url": f"{base}/{shot['first_frame']}",
                "replaced": bool(shot["replacement"]),
            }
            for shot, path in zip(state["shots"], parts)
        ],
        # 说明里的「镜头 1 → 镜头 2」在这里是「第 1 段 → 第 2 段」
        "joins": [{**join, "words": join["words"].replace("镜头", "第", 1).replace(" → ", " 段接第 ", 1).replace("：", " 段：", 1)} for join in joins],
        "film": film and {**film, "url": f"{base}/{FILM_FILE}?v={int(film['made_at'])}"},
    }


@router.post("")
async def start_recut(request: Request, video: UploadFile) -> dict:
    recut_id = uuid.uuid4().hex
    folder = request.app.state.files_dir / f"{FOLDER_PREFIX}{recut_id}"
    folder.mkdir(parents=True)
    try:
        source = await _save_upload(video, folder, "source")
        # 要读一遍、写一遍，放到线程里。先试 H.264，写得出来的话各段在页面上能直接放
        shots = await asyncio.to_thread(split_at_cuts, source, folder, film_tools.CODECS)
    except (HTTPException, FilmError) as error:
        for leftover in folder.iterdir():
            leftover.unlink()
        folder.rmdir()
        if isinstance(error, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=str(error)) from error
    state = {
        "id": recut_id,
        "source_name": Path(video.filename or "").name,
        "shots": [{**shot, "replacement": None} for shot in shots],
        "film": None,
    }
    _save(folder, state)
    return {"recut": _view(folder, state)}


@router.get("/{recut_id}")
async def read_recut(recut_id: str, request: Request) -> dict:
    folder = _folder(request, recut_id)
    return {"recut": await asyncio.to_thread(_view, folder, _load(folder))}


@router.post("/{recut_id}/shots/{number}")
async def replace_shot(recut_id: str, number: int, request: Request, video: UploadFile) -> dict:
    folder = _folder(request, recut_id)
    state = _load(folder)
    shot = next((shot for shot in state["shots"] if shot["shot"] == number), None)
    if shot is None:
        raise HTTPException(status_code=404, detail=f"没有第 {number} 段")
    replacement = await _save_upload(video, folder, f"replacement_{number:02d}")
    try:
        await asyncio.to_thread(read_ends, replacement)  # 读得出头尾两帧，才算一段能用的视频
    except FilmError as error:
        replacement.unlink()
        raise HTTPException(status_code=400, detail=str(error)) from error
    shot["replacement"] = replacement.name
    state["film"] = None  # 换过段以后，之前接好的那条就不作数了
    _save(folder, state)
    return {"recut": await asyncio.to_thread(_view, folder, state)}


@router.post("/{recut_id}/film")
async def join_recut(recut_id: str, request: Request) -> dict:
    folder = _folder(request, recut_id)
    state = _load(folder)
    parts = [folder / (shot["replacement"] or shot["file"]) for shot in state["shots"]]
    try:
        film = await asyncio.to_thread(assemble, parts, folder / FILM_FILE)
    except FilmError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    state["film"] = {**film, "made_at": time.time(), "replaced": [shot["shot"] for shot in state["shots"] if shot["replacement"]]}
    _save(folder, state)
    return {"recut": await asyncio.to_thread(_view, folder, state)}
