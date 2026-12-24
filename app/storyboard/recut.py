"""改一条现成片子中间的一段：传上来 → 按切镜头的位置切开 → 换掉其中一段 → 接回去。全程在本机做，不调模型。

  POST /api/recuts                     传一条片子，切成几段
  GET  /api/recuts/{id}                现在的样子：每一段、相邻两段接不接得上、接好的片子
  POST /api/recuts/{id}/texts          填上该有的字，逐段认一遍，看该换哪一段（在 evaluation/routes.py）
  POST /api/recuts/{id}/shots/{n}      把第 n 段换成传上来的这一段
  POST /api/recuts/{id}/film           按顺序接回成一条；非重新编码不可的先不接，在 asks 里说清楚，点了头（rewrite=true）再做

「换掉一段」中间那一步用平台自己的功能做：拿那一段的第一帧去「图生图」改，再拿改好的图去「图生视频」重新出。
和 scripts/edit_shots.py 是同一套做法，这里只是搬到了页面上。每一次改片的东西都放在 files 目录下它自己的文件夹里。

没换的那几段，接回去时直接从传上来的原片里拿，画面和声音原样不动；挨着的几段中间那一刀根本不用切。
成片的尺寸、帧率照原片来，换上去的那段不一样，就只重新编码它。
能不能原样切、什么时候要重新编码，规矩都在 lossless.py 里。
"""

from __future__ import annotations

import asyncio
import re
import shutil
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile

from app.evaluation.media import MediaReadError, read_image
from app.evaluation.records import read_json, write_json
from app.storyboard import film as film_tools
from app.storyboard.film import Ends, assemble, check_joins, read_ends, split_at_cuts
from app.storyboard.lossless import NO_FFMPEG, FilmError, NeedsRewrite, Piece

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
    return read_json(folder / STATE_FILE)


def _save(folder: Path, state: dict) -> None:
    write_json(folder / STATE_FILE, state)


def _shot(state: dict, number: int) -> dict:
    for shot in state["shots"]:
        if shot["shot"] == number:
            return shot
    raise HTTPException(status_code=404, detail=f"没有第 {number} 段")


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


def _source(folder: Path) -> Path:
    return next(folder.glob("source.*"))


def _pieces(folder: Path, state: dict) -> list[Piece]:
    """接回去用的几段：换过的用换上去的文件，没换的直接从原片里拿。"""
    return [
        Piece(folder / shot["replacement"], name=f"第 {shot['shot']} 段") if shot["replacement"]
        else Piece(_source(folder), shot["start_frame"], shot["start_frame"] + shot["frames"], f"第 {shot['shot']} 段")
        for shot in state["shots"]
    ]


def _ends(folder: Path, shot: dict) -> Ends:
    """这一段的头尾两帧。没换过的有现成的 png；换过的，或者老版本切的（没存最后一帧），才去解视频。"""
    if shot["replacement"] or "last_frame" not in shot:
        return read_ends(folder / (shot["replacement"] or shot["file"]))
    return Ends(read_image(folder / shot["first_frame"]), read_image(folder / shot["last_frame"]), shot["fps"])


def _playing(folder: Path, shot: dict) -> str:
    """页面上放这一段用哪个地址：换过的放换上去的，原样切出来的放它自己的文件，切不出来的放原片、只放这几秒。"""
    path, seconds = folder / (shot["replacement"] or shot["file"] or _source(folder).name), ""
    if not shot["replacement"] and not shot["file"]:
        begin, end = shot["start_frame"] / shot["fps"], (shot["start_frame"] + shot["frames"]) / shot["fps"]
        seconds = f"#t={begin + 0.001:.3f},{end - 0.001:.3f}"
    # 带上改动时间，再换一次时浏览器不会放旧的
    return f"/files/{folder.name}/{path.name}?v={int(path.stat().st_mtime)}{seconds}"


def _view(folder: Path, state: dict) -> dict:
    base = f"/files/{folder.name}"
    try:
        joins = check_joins([(shot["shot"], _ends(folder, shot)) for shot in state["shots"]])
    except (FilmError, MediaReadError):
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
                "url": f"{base}/{shot['file']}" if shot["file"] else None,  # 切不出来的没有自己的文件
                "current_url": _playing(folder, shot),
                "plays_in_browser": bool(shot["replacement"]) or shot.get("plays_in_browser", False),
                "first_frame_url": f"{base}/{shot['first_frame']}",
                "replaced": bool(shot["replacement"]),
                "lossless": shot.get("lossless", False),  # 自己的文件和原片里那一截一模一样
                "why": shot.get("why", "以前的版本切的，重新编码过，没有声音"),  # 不一样、或者没有自己的文件，是为什么
            }
            for shot in state["shots"]
        ],
        # 说明里的「镜头 1 → 镜头 2」在这里是「第 1 段 → 第 2 段」
        "joins": [{**join, "words": join["words"].replace("镜头", "第", 1).replace(" → ", " 段接第 ", 1).replace("：", " 段：", 1)} for join in joins],
        "film": film and {**film, "url": f"{base}/{FILM_FILE}?v={int(film['made_at'])}"},
    }


async def _answer(request: Request, folder: Path, state: dict, asks: str = "") -> dict:
    """asks 是要人拿主意的话：有几帧非重新编码不可，接不接。没有要问的就是空的。"""
    view = await asyncio.to_thread(_view, folder, state)
    return {"recut": {**view, "join_note": "" if request.app.state.ffmpeg else NO_FFMPEG, "asks": asks}}


@router.post("")
async def start_recut(request: Request, video: UploadFile) -> dict:
    recut_id = uuid.uuid4().hex
    folder = request.app.state.files_dir / f"{FOLDER_PREFIX}{recut_id}"
    folder.mkdir(parents=True)
    try:
        source = await _save_upload(video, folder, "source")
        # 要从头读一遍，放到线程里。没有 ffmpeg 得重写时先试 H.264，写得出来的话各段在页面上能直接放
        shots = await asyncio.to_thread(split_at_cuts, source, folder, film_tools.CODECS)
    except (HTTPException, FilmError) as error:
        shutil.rmtree(folder)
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
    return await _answer(request, folder, state)


@router.get("/{recut_id}")
async def read_recut(recut_id: str, request: Request) -> dict:
    folder = _folder(request, recut_id)
    return await _answer(request, folder, _load(folder))


@router.post("/{recut_id}/shots/{number}")
async def replace_shot(recut_id: str, number: int, request: Request, video: UploadFile) -> dict:
    folder = _folder(request, recut_id)
    _shot(_load(folder), number)  # 没有这一段，就不用收文件了
    # 每次换都存成新名字：传了个坏文件，之前换好的那段还在
    replacement = await _save_upload(video, folder, f"replacement_{number:02d}_{uuid.uuid4().hex[:6]}")
    try:
        await asyncio.to_thread(read_ends, replacement)  # 读得出头尾两帧，才算一段能用的视频
    except FilmError as error:
        replacement.unlink()
        raise HTTPException(status_code=400, detail=str(error)) from error
    state = _load(folder)  # 收文件、解视频的这几秒里，别的段可能也换过：重新读一遍，只改自己这一段
    _shot(state, number)["replacement"] = replacement.name
    state["film"] = None  # 换过段以后，之前接好的那条就不作数了
    _save(folder, state)
    return await _answer(request, folder, state)


@router.post("/{recut_id}/film")
async def join_recut(recut_id: str, request: Request, rewrite: bool = Form(False)) -> dict:
    """接回去。有几帧非重新编码不可的，先不接，在 asks 里说清是哪一段、为什么、有几帧；人点了头（rewrite=true）再做。"""
    folder = _folder(request, recut_id)
    state = _load(folder)
    try:
        film = await asyncio.to_thread(assemble, _pieces(folder, state), folder / FILM_FILE, rewrite=rewrite, like=_source(folder))
    except NeedsRewrite as error:
        return await _answer(request, folder, _load(folder), asks=str(error))
    except FilmError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    joined, state = state, _load(folder)  # 接的那几秒里可能又换过段：重新读一遍再记，别拿旧的盖回去
    if changed := [str(shot["shot"]) for shot, used in zip(state["shots"], joined["shots"]) if shot["replacement"] != used["replacement"]]:
        raise HTTPException(status_code=409, detail=f"接的时候第 {'、'.join(changed)} 段又换过了，接出来的是换之前的，不算数。再接一次。")
    state["film"] = {**film, "made_at": time.time(), "replaced": [shot["shot"] for shot in state["shots"] if shot["replacement"]]}
    _save(folder, state)
    return await _answer(request, folder, state)
