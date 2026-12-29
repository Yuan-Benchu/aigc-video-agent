"""对话存在后端，断了接着来：刷新、换个标签页、断网、平台重启，说过的话和写好的稿都还在，也不用再问一遍大模型。

一次对话一个文件：数据目录下的 conversations/<编号>.json，只存在本机。里面是一条条编了号的记录，只往后加：

  said       用户说的一句。先存下来，再去办。一轮从这里开始
  note       助手动手之前、中间说的话
  step       助手用了一次工具：读技能、写剧本、改分镜、准备方案……
  reply      这一轮的回话。一轮到这里办完
  problem    没办成，写明为什么。这一轮也到此为止
  again      没办成的，人点了「再试一次」：接着上面办，不从头来
  dropped    人点了停
  submitted  照方案点了生成
  decided    助手想改他改过的稿子，他点了同意或者不改

还有没有没办完的，看最后一轮有没有结尾就知道（unfinished），不另外记一个「正在办」：平台办到一半被关掉时，没人能去把它改回来。
谁正在办只记在内存里，平台一关就没了。所以重启以后，记录上没结尾、又没有人在办的，就是断在那里了，页面上给一个「接着办」。

助手在后台的线程里想，不挂在哪一次请求上：页面关了，照样办完、存好。

页面怎么知道办到哪了：用 SSE，不是隔一会儿来问一次。
- 普通的 HTTP 一问一答，后端不能自己开口。SSE 也是 HTTP，只是这一次的回答先不结束，办好一样就往里添一样。
- 记录带编号。断了线，浏览器自己会重连，用 Last-Event-ID 说「我收到第几条了」，这边从下一条接着发，不漏也不重。
- 正在写的那一段（live）不编号，每次都送整份现在的样子：丢了一次不要紧，下一次就盖过去了。写完才存成记录。
- 它一直占着一条连接，同一个网址浏览器最多同时开 6 条，所以有活在办才开，办完就收。
- 它只管报信。它断了，后台的活照样往下办。

记录里下划线开头的几格（_call、_result 这些）是留给大模型接着想的，不往页面上送。

  GET    /api/conversations                    以前的对话，最近动过的在前
  GET    /api/conversations/{id}               整份对话，打开页面时照着画回来
  GET    /api/conversations/{id}/stream        SSE：第几条以后的，办好一条送一条；正在写的随写随送
  POST   /api/conversations/{id}/say           说一句。同一个请求编号来几次都只算一次
  POST   /api/conversations/{id}/resume        断在半路的、没办成的，接着办
  POST   /api/conversations/{id}/stop          停下，不办了
  POST   /api/conversations/{id}/submitted     照方案点了生成
  POST   /api/conversations/{id}/pictures      存一张图，后面接 /{文件名} 取回来
  DELETE /api/conversations/{id}               删掉这次对话，连同它的稿子和图
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.assistant.minds import CHINESE, can_open, half_written
from app.assistant.tools import BY_NAME
from app.assistant.turn import Stopped, run_turn, split_choices
from app.evaluation.records import _when_free, read_json, write_json
from app.intent.claude import IntentError
from app.tasks.routes import _read_upload

router = APIRouter(prefix="/api/conversations")
logger = logging.getLogger("aigc")

MAX_TEXT_LENGTH = 20000  # 整篇小说、整份旧剧本贴进来也收得下
TITLE_LENGTH = 24
LISTED = 40
ENDINGS = ("reply", "problem", "dropped")
OLD_ENDINGS = ("plan", "draft")  # 早先「一句话填一张表」那时候存下的对话，停在这两种上就是办完了
WRITERS = {"write_script": "script", "write_storyboard": "storyboard", "write_note": "note"}  # 写到一半就能给人看的几样
THOUGHT_LENGTH = 120  # 它想的原话有几千字，页面上只滚动给最后这么多
NOTHING_YET = {"text": "", "status": "", "thought": "", "tool": "", "written": ""}
CHECK_SECONDS = 0.12
QUIET_SECONDS = 15  # 这么久没东西可送，就发一行空话，免得连接被当成断了
RECONNECT_MILLISECONDS = 1000  # 断了线，叫浏览器隔这么久再连一次。不说的话它要等三秒


class NotNow(ValueError):
    """这一下现在收不了，原因写给页面上的人看。"""


def _last_mark(items: list[dict]) -> str:
    """往回找，先碰到的是哪一种开头或结尾。中间点过生成的不算。"""
    return next((item["type"] for item in reversed(items) if item["type"] in ("said", "again", *ENDINGS, *OLD_ENDINGS)), "")


def unfinished(items: list[dict]) -> bool:
    """最后那句话还没办完。"""
    return _last_mark(items) in ("said", "again")


def shown(item: dict) -> dict:
    """给页面的那一份。"""
    return {key: value for key, value in item.items() if not key.startswith("_")}


def tail_of(thought: str) -> str:
    """它想的原话，留最后一小段，从一句话的开头起。偶尔用外文想，那就不给人看。"""
    words = " ".join(thought.split())
    tail = words[-THOUGHT_LENGTH:]
    if len(words) > THOUGHT_LENGTH:
        tail = re.split(r"[。！？；!?;]", tail, maxsplit=1)[-1].strip() or tail
    return tail if CHINESE.search(tail) else ""


class Job:
    """正在办的一轮。live 是助手写到哪了，每变一次 version 加一；只在内存里。"""

    def __init__(self, store: Conversations, conversation_id: str) -> None:
        self._store, self._conversation_id = store, conversation_id
        self.stopped = False
        self.version = 0
        self._live = dict(NOTHING_YET)

    def items(self) -> list[dict]:
        return self._store.look(self._conversation_id)[0]["items"]

    def show(self, **parts) -> None:
        """助手每写出一点就来报一次。人点了停，也是在这里知道的。"""
        if self.stopped:
            raise Stopped
        if parts:
            self._live = {**self._live, **parts}
            self.version += 1

    def record(self, kind: str, **fields) -> bool:
        """办完一样，存一条。不用它办了（人点了停、对话删掉了）就不存，回 False。"""
        if not self._store.record(self._conversation_id, self, kind, **fields):
            return False
        self._live = dict(NOTHING_YET)  # 已经存成记录了，正在写的那一段清空
        self.version += 1
        return True

    def live(self) -> dict:
        """现在写到哪了，整份。稿子写到一半也读得出已经写好的那几格。"""
        now = self._live
        tool = BY_NAME.get(now["tool"])
        draft = {"type": WRITERS[now["tool"]], "content": half_written(now["written"])} if now["tool"] in WRITERS and now["written"] else None
        status = f"{tool.doing}…" if tool else now["status"] or ("" if now["text"] else "想一想…")
        # 开口说话、动手写了，就不用再看它怎么想的
        thought = "" if now["text"] or tool else tail_of(now["thought"])
        return {"text": split_choices(now["text"])[0], "status": status, "thought": thought, "tool": now["tool"], "draft": draft}

    def progress(self) -> dict:
        """同一份进度，给隔一会儿来问一次的小程序：写到一半的稿子不整份送，只说写了几格。"""
        live = self.live()
        content = (live.pop("draft") or {}).get("content") or {}
        return {**live, "rows": len(content.get("beats") or content.get("shots") or [])}


class Conversations:
    """存在本机的对话，和现在哪几次正有人在办。每个动作从读到写都锁着：页面的请求和后台的线程会同时来记，不锁会互相盖掉。"""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}

    def look(self, conversation_id: str) -> tuple[dict | None, Job | None]:
        """这次对话的全部记录，和正在办的那一轮。两样一起看，中间插不进别的，不会把刚办完的看成断了。"""
        path = self._path(conversation_id)
        with self._lock:
            return read_json(path) if path.is_file() else None, self._jobs.get(conversation_id)

    def list(self) -> list[dict]:
        paths = sorted(self._directory.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)[:LISTED]
        found = []
        for path in paths:
            try:
                conversation = read_json(path)
            except (ValueError, OSError):  # 坏了的、正好被删掉的，跳过
                continue
            if conversation["items"]:
                found.append({"id": conversation["id"], "title": conversation.get("title", "没有标题"), "at": conversation["items"][-1]["at"]})
        return found

    def say(self, conversation_id: str, said: dict, drawn: int = 0) -> Job | None:
        """先把这句话存下来，回要去办的那一轮；不用办的回 None。

        同一个请求编号来过了，就是断线重发、连点两下：不再记一遍，也不再办一遍。上次断在半路的，顺着往下办。
        drawn 是页面上画到第几条了。画过东西、文件却没了，不能悄悄另起一份：编号从头数，他说的话页面上就看不到。
        """
        with self._lock:
            conversation = self._required(conversation_id) if drawn else self.look(conversation_id)[0] or _blank(conversation_id)
            before = next((item for item in conversation["items"] if item.get("request_id") == said["request_id"]), None)
            if before is not None and before["text"] != said["text"]:
                raise NotNow("这个请求编号已经用在另一句话上了")
            busy = conversation_id in self._jobs
            if before is None:
                if busy:
                    raise NotNow("上一句还没办完。等它说完，或者先点停下，再发。")
                conversation.setdefault("title", " ".join(said["text"].split())[:TITLE_LENGTH])
                self._add(conversation, "said", **said)
            elif busy:
                return None
            return self._take(conversation)

    def resume(self, conversation_id: str) -> Job | None:
        with self._lock:
            conversation = self._required(conversation_id)
            if conversation_id in self._jobs:
                return None
            if _last_mark(conversation["items"]) == "problem":
                self._add(conversation, "again")
            return self._take(conversation)

    def record(self, conversation_id: str, job: Job, kind: str, **fields) -> bool:
        with self._lock:
            if self._jobs.get(conversation_id) is not job:
                return False
            conversation = self._required(conversation_id)
            if fields.get("paper"):
                conversation["title"] = fields["paper"]["title"][:TITLE_LENGTH] or conversation["title"]
            self._add(conversation, kind, **fields)
            if kind in ENDINGS:
                self.leave(conversation_id, job)
            return True

    def leave(self, conversation_id: str, job: Job) -> None:
        with self._lock:
            if self._jobs.get(conversation_id) is job:
                del self._jobs[conversation_id]

    def stop(self, conversation_id: str) -> None:
        """不办了。已经问出去的那一次收不回来，但回来了也不往对话里记。停下之前说出来的话留着。"""
        with self._lock:
            conversation = self._required(conversation_id)
            job = self._jobs.pop(conversation_id, None)
            if job:
                job.stopped = True
            if unfinished(conversation["items"]):
                self._add(conversation, "dropped", text=job.live()["text"] if job else "")

    def submitted(self, conversation_id: str, plan_id: str, message: str) -> None:
        with self._lock:
            self._add(self._required(conversation_id), "submitted", plan_id=plan_id, message=message)

    def decided(self, conversation_id: str, proposal_id: str, agreed: bool, title: str) -> None:
        with self._lock:
            self._add(self._required(conversation_id), "decided", proposal_id=proposal_id, agreed=agreed, title=title)

    def keep_picture(self, conversation_id: str, content: bytes, extension: str) -> str:
        """文件名是内容算出来的，同一张图传几次都是一份。"""
        name = f"{hashlib.sha256(content).hexdigest()[:16]}.{extension}"
        path = self._path(conversation_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return name

    def picture(self, conversation_id: str, name: str) -> Path:
        path = self._path(conversation_id, name)
        if not path.is_file():
            raise KeyError(name)
        return path

    def delete(self, conversation_id: str) -> None:
        with self._lock:
            path = self._path(conversation_id)
            job = self._jobs.pop(conversation_id, None)
            if job:
                job.stopped = True
            for left in path.parent.glob(f"{conversation_id}*"):
                _when_free(left.unlink)

    def _path(self, conversation_id: str, picture: str = "") -> Path:
        # 编号和图的名字都会从网址里来：只认自己起的那种写法，别的一律当成没有，免得被拿来拼出别处的路径
        if not re.fullmatch(r"[0-9a-f]{32}", conversation_id) or (picture and not re.fullmatch(r"[0-9a-f]{16}\.[a-z]{3,4}", picture)):
            raise KeyError(conversation_id)
        return self._directory / (f"{conversation_id}_{picture}" if picture else f"{conversation_id}.json")

    def _required(self, conversation_id: str) -> dict:
        conversation, _ = self.look(conversation_id)
        if conversation is None:
            raise KeyError(conversation_id)
        return conversation

    def _add(self, conversation: dict, kind: str, **fields) -> None:
        conversation["items"].append({"n": len(conversation["items"]) + 1, "at": time.time(), "type": kind, **fields})
        write_json(self._path(conversation["id"]), conversation)

    def _take(self, conversation: dict) -> Job | None:
        """还没办完的，开一轮。原来那一轮就算不用办了。"""
        if not unfinished(conversation["items"]):
            return None
        self._jobs[conversation["id"]] = job = Job(self, conversation["id"])
        return job


def _blank(conversation_id: str) -> dict:
    return {"id": conversation_id, "at": time.time(), "items": []}


# ---- 后台的活 ----

def _work(state, conversation_id: str, job: Job) -> None:
    """在线程里跑，和哪个页面开着没关系。"""
    try:
        run_turn(state, conversation_id, job)
    except Stopped:
        pass
    except Exception as error:  # 后台跑的，出错要让页面看得到，不能悄悄停在「想一想」
        expected = isinstance(error, (HTTPException, IntentError))
        if not expected:
            logger.exception("对话 %s 这一轮出了没想到的错", conversation_id)
        job.record("problem", text=str(getattr(error, "detail", error)) if expected else "平台出了没想到的错，这一句没办完。再试一次，还不行就看后台的日志。")
    finally:
        state.conversations.leave(conversation_id, job)


def _start(state, conversation_id: str, job: Job | None) -> None:
    """不等它办完：先告诉页面「收到了」。"""
    if job is None:
        return
    task = asyncio.create_task(asyncio.to_thread(_work, state, conversation_id, job))
    state.background_jobs.add(task)
    task.add_done_callback(state.background_jobs.discard)


# ---- 接口 ----

def _run(action: Callable):
    try:
        return action()
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有这次对话") from error
    except NotNow as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _used_plans(state, items: list[dict]) -> list[str]:
    """这次对话的方案里，已经拿去生成的。任务表里本来就有，不在这里另记一份。"""
    ours = {item["plan"]["plan_id"] for item in items if item["type"] == "step" and item.get("plan")}
    return sorted(ours & {task.plan_id for task in state.task_store.list_from_plans()})


def _read_object(raw: str) -> dict | None:
    """表单里的一段 JSON 对象。空的回 None。"""
    if not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    if value is not None and not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="要一个 JSON 对象")
    return value or None


@router.get("")
def list_conversations(request: Request) -> dict:
    state = request.app.state
    return {"conversations": [{**one, "papers": len(state.papers.list(one["id"]))} for one in state.conversations.list()]}


@router.get("/{conversation_id}")
def read_conversation(conversation_id: str, request: Request) -> dict:
    state = request.app.state
    conversation, job = _run(lambda: state.conversations.look(conversation_id))
    if conversation is None:
        raise HTTPException(status_code=404, detail="没有这次对话")
    items = conversation["items"]
    return {**conversation, "items": [shown(item) for item in items], "busy": job is not None, "live": job.progress() if job else None, "used": _used_plans(state, items)}


@router.get("/{conversation_id}/stream")
async def stream_conversation(conversation_id: str, request: Request, after: int = 0) -> StreamingResponse:
    """after 是页面画到第几条了。断线重连时浏览器会在 Last-Event-ID 里报更新的，以它为准。"""
    store = request.app.state.conversations
    _run(lambda: store.look(conversation_id))  # 编号写法不对的，当场回 404
    received = int(request.headers.get("last-event-id") or after)

    async def events():
        sent, drawn_live, quiet = received, None, 0.0
        yield f"retry: {RECONNECT_MILLISECONDS}\n\n"
        while not await request.is_disconnected():
            conversation, job = store.look(conversation_id)
            items = conversation["items"] if conversation else []
            for item in items[sent:]:
                sent, quiet = item["n"], 0.0
                yield f"id: {sent}\nevent: item\ndata: {json.dumps(shown(item), ensure_ascii=False)}\n\n"
            if job is None:
                yield f"event: done\ndata: {json.dumps({'cut': unfinished(items), 'gone': conversation is None})}\n\n"
                return
            if drawn_live != (job, job.version):
                drawn_live, quiet = (job, job.version), 0.0
                yield f"event: live\ndata: {json.dumps(job.live(), ensure_ascii=False)}\n\n"
            if quiet >= QUIET_SECONDS:
                yield ": keep-alive\n\n"  # 冒号开头的是注释，浏览器不当回事
                quiet = 0.0
            await asyncio.sleep(CHECK_SECONDS)
            quiet += CHECK_SECONDS

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{conversation_id}/say")
async def say(
    conversation_id: str,
    request: Request,
    request_id: str = Form(...),
    text: str = Form(...),
    who: str = Form("auto"),  # 交给哪一家想：auto、deepseek、claude、gpt
    picture: str = Form(""),  # 跟着这句话的图：pictures 那个接口回的 {file, name}
    quote: str = Form(""),  # 对着稿子哪一处说的：{paper, row}
    view: str = Form(""),  # 他现在看着哪一页：{tab, paper, project}
    drawn: int = Form(0),
) -> dict:
    """先存，再办。回的只是「收到了」，办到哪一步去 stream 那里等。"""
    text = text.strip().replace("\r\n", "\n")  # 网页交表单时会把换行改成 \r\n，改回来
    if not text:
        raise HTTPException(status_code=400, detail="先写一句想做什么")
    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(status_code=400, detail=f"太长了，一次最多 {MAX_TEXT_LENGTH} 个字。长稿子分几段贴")
    if who not in ("auto", "deepseek", "claude", "gpt"):
        raise HTTPException(status_code=400, detail=f"没有「{who}」这一家")
    state = request.app.state
    said = {"request_id": request_id, "text": text, "who": who, "picture": _read_object(picture), "quote": _read_object(quote), "view": _read_object(view)}
    _start(state, conversation_id, _run(lambda: state.conversations.say(conversation_id, said, drawn)))
    return {"received": request_id}


@router.post("/{conversation_id}/resume")
async def resume(conversation_id: str, request: Request) -> dict:
    """已经办好的不重来：读过的卡、写好的稿都在，接着往下。正有人在办的，也不会多办一份。"""
    state = request.app.state
    _start(state, conversation_id, _run(lambda: state.conversations.resume(conversation_id)))
    return {}


@router.post("/{conversation_id}/stop")
def stop(conversation_id: str, request: Request) -> dict:
    _run(lambda: request.app.state.conversations.stop(conversation_id))
    return {}


@router.post("/{conversation_id}/submitted")
def submitted(conversation_id: str, request: Request, plan_id: str = Form(...), message: str = Form("")) -> dict:
    _run(lambda: request.app.state.conversations.submitted(conversation_id, plan_id, message))
    return {}


@router.post("/{conversation_id}/pictures")
async def keep_picture(conversation_id: str, request: Request, image: UploadFile) -> dict:
    content, extension = await _read_upload(image)
    if not can_open(content):
        raise HTTPException(status_code=400, detail="这张图打不开，换一张再传")
    file = _run(lambda: request.app.state.conversations.keep_picture(conversation_id, content, extension))
    return {"file": file, "name": image.filename}


@router.get("/{conversation_id}/pictures/{name}")
def read_picture(conversation_id: str, name: str, request: Request) -> FileResponse:
    return FileResponse(_run(lambda: request.app.state.conversations.picture(conversation_id, name)))


@router.delete("/{conversation_id}")
def delete(conversation_id: str, request: Request) -> dict:
    state = request.app.state
    _run(lambda: state.conversations.delete(conversation_id))
    state.papers.delete_all(conversation_id)
    return {}
