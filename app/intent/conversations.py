"""对话存在后端，断了接着来：刷新、换个标签页、断网、平台重启，说过的话和写好的稿都还在，也不用再问一遍大模型。

一次对话一个文件：数据目录下的 conversations/<编号>.json，只存在本机。里面是一条条编了号的记录，只往后加：

  said       用户说的一句，或者「判得不对，应该是这一类」。先存下来，再拿去判断
  plan       判断完出的方案
  draft      写好的提示词或大纲；没写成的，写明为什么
  problem    没判成，写明为什么
  again      没写成的，人点了「再写一次」
  dropped    办到一半，人自己动手改了表单，这一句不等了
  unseen     不等了的时候，刚办好、还没给他看过的方案和稿，不算数
  submitted  点了生成

还差哪一步没办，看最后一条就知道（step_left），不另外记一个「正在写」：平台写到一半被关掉时，没人能去把它改回来。
谁正在办只记在内存里，平台一关就没了。所以重启以后，记录上还差一步、又没有人在办的，就是断在那里了，页面上给一个「接着写」。

判断和写稿在后台的线程里办，不挂在哪一次请求上：页面关了，照样办完、存好。

页面怎么知道办到哪了：用 SSE，不是隔一会儿来问一次。
- 普通的 HTTP 一问一答，后端不能自己开口。SSE 也是 HTTP，只是这一次的回答先不结束，办好一样就往里添一样。
- 一句话要等 2 到 15 秒，中间要送的只有方案、大纲两样，来问的多半是白问。拿 48 句话量过：每秒来问一次，要问 448 次，
  写好以后中位数晚 0.48 秒才拿到；SSE 是 48 次、0.09 秒（scripts/smoke_conversation.py --waiting）。
- 每条记录带编号。断了线，浏览器自己会重连，用 Last-Event-ID 说「我收到第几条了」，这边从下一条接着发，不漏也不重。
- 它一直占着一条连接，同一个网址浏览器最多同时开 6 条，所以有活在办才开，办完就收。
- 它只管报信。它断了，后台的活照样往下办。

  GET    /api/intent/conversations/{id}                  整份对话，打开页面时照着画回来
  GET    /api/intent/conversations/{id}/stream           SSE：第几条以后的，办好一条送一条
  POST   /api/intent/conversations/{id}/say              说一句，或者改正类别。同一个请求编号来几次都只算一次
  POST   /api/intent/conversations/{id}/resume           断在半路的接着办，没写成的再写一次
  POST   /api/intent/conversations/{id}/drop             正在办的这一句不等了
  POST   /api/intent/conversations/{id}/submitted        照方案点了生成
  PUT    /api/intent/conversations/{id}/desk             现在附着哪张图、人把表单改成了什么样
  POST   /api/intent/conversations/{id}/pictures         存一张参考图，后面接 /{文件名} 取回来
  DELETE /api/intent/conversations/{id}                  删掉这次对话，连同它的图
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

from app.evaluation.records import _when_free, read_json, write_json
from app.intent.claude import MAX_HISTORY_TURNS
from app.intent.offline import SUBMITTED_NOTE
from app.intent.routes import checked_sentence, corrected_plan, plan_for, write_for
from app.tasks.routes import _read_upload

router = APIRouter(prefix="/api/intent/conversations")
logger = logging.getLogger("aigc")

JUDGE, WRITE = "judge", "write"
CHECK_SECONDS = 0.2
QUIET_SECONDS = 15  # 这么久没东西可送，就发一行空话，免得连接被当成断了
RECONNECT_MILLISECONDS = 1000  # 断了线，叫浏览器隔这么久再连一次。不说的话它要等三秒


class NotNow(ValueError):
    """这一下现在收不了，原因写给页面上的人看。"""


# ---- 一次对话里有什么 ----

def step_left(items: list[dict]) -> str:
    """最后那句话还差哪一步：judge 是判断，write 是写提示词或大纲，都办完了、不办了是空的。"""
    last = items[-1] if items else {"type": ""}
    if last["type"] == "said":
        return JUDGE
    return WRITE if last["type"] == "again" or last.get("writes") else ""


def turns_of(items: list[dict]) -> list[dict]:
    """之前聊过的，给判断的那一家看。判成办不了的、没等到方案的，那几句不带，免得把下一句也带偏；点过生成的，补一句「已提交」。"""
    turns, said = [], ""
    for item in items:
        if item["type"] == "said":
            said = item["text"]
        elif item["type"] == "plan" and item["plan"]["intent"] != "out_of_scope":
            turns += [{"role": "user", "text": said}, {"role": "assistant", "text": item["plan"]["memo"]}]
        elif item["type"] == "submitted" and turns:
            turns.append({"role": "assistant", "text": SUBMITTED_NOTE})
    return turns[-MAX_HISTORY_TURNS:]


def _before(items: list[dict], plan_id: str) -> list[dict]:
    """判出这个方案的那句话之前的记录。中间改正过类别的，往前找到他真正说的那一句。"""
    at = next((index for index, item in enumerate(items) if item["type"] == "plan" and item["plan"]["plan_id"] == plan_id), 0)
    while at > 0 and not (items[at]["type"] == "said" and not items[at]["corrects"]):
        at -= 1
    return items[:at]


def _last_plan(items: list[dict]) -> dict:
    return next((item["plan"] for item in reversed(items) if item["type"] == "plan" and item["plan"]["intent"] != "out_of_scope"), {})


class Conversations:
    """存在本机的对话，和现在哪几次正有人在办。每个动作从读到写都锁着：页面的请求和后台的线程会同时来记，不锁会互相盖掉。"""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.RLock()
        self._jobs: dict[str, str] = {}  # {对话编号: 这一趟活的号}

    def look(self, conversation_id: str) -> tuple[dict | None, bool]:
        """这次对话的全部记录，和有没有人正在办。两样一起看，中间插不进别的，不会把刚办完的看成断了。"""
        path = self._path(conversation_id)
        with self._lock:
            return read_json(path) if path.is_file() else None, conversation_id in self._jobs

    def say(self, conversation_id: str, said: dict, drawn: int = 0) -> str:
        """先把这句话存下来，回这一趟活的号；不用办的回空的。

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
                # 正写着大纲时改正类别，那份是按错的类别写的，不等了；别的都要等上一句办完
                if busy and not (said["corrects"] and step_left(conversation["items"]) == WRITE):
                    raise NotNow("上一句还没办完，等它回话再发。")
                conversation["desk"]["picture"] = said["picture"]
                self._add(conversation, "said", **said)
            elif busy:
                return ""
            return self._take(conversation)

    def resume(self, conversation_id: str) -> str:
        with self._lock:
            conversation = self._required(conversation_id)
            if conversation_id in self._jobs:
                return ""
            if conversation["items"] and conversation["items"][-1].get("problem"):
                self._add(conversation, "again")
            return self._take(conversation)

    def next_step(self, conversation_id: str, job: str) -> tuple[str, list[dict]]:
        """这一趟活接下来办哪一步，连同到现在为止的记录。号对不上，就是不用它办了。"""
        with self._lock:
            if self._jobs.get(conversation_id) != job:
                return "", []
            items = self._required(conversation_id)["items"]
            return step_left(items), items

    def record(self, conversation_id: str, job: str, kind: str, **fields) -> bool:
        """后台办完一步，记一条。号对不上（人改了主意、对话删掉了）就不记，回 False。"""
        with self._lock:
            if self._jobs.get(conversation_id) != job:
                return False
            conversation = self._required(conversation_id)
            self._add(conversation, kind, **fields)
            if not step_left(conversation["items"]):
                self.leave(conversation_id, job)
            return True

    def leave(self, conversation_id: str, job: str) -> None:
        with self._lock:
            if self._jobs.get(conversation_id) == job:
                del self._jobs[conversation_id]

    def drop(self, conversation_id: str, drawn: int) -> None:
        """正在办的不等了。已经问出去的那一次收不回来，但回来了也不往对话里记。

        drawn 是页面上画到第几条了。方案刚办好、还没画出来，人就动手改了表单：这份他没看见，也不算数，
        不然刷新以后它会填进表单，把他改的盖掉。
        """
        with self._lock:
            conversation = self._required(conversation_id)
            items, step = conversation["items"], step_left(conversation["items"])
            self._jobs.pop(conversation_id, None)
            for item in items[drawn:]:
                if item["type"] in ("plan", "draft"):
                    step = JUDGE if item["type"] == "plan" else step or WRITE  # 他看到的还停在这一步
                    item["type"] = "unseen"
            if step:
                self._add(conversation, "dropped", step=step)

    def submitted(self, conversation_id: str, plan_id: str, message: str) -> None:
        with self._lock:
            conversation = self._required(conversation_id)
            conversation["desk"]["picture"] = None  # 图已经跟着任务交出去了
            self._add(conversation, "submitted", plan_id=plan_id, message=message)

    def keep_desk(self, conversation_id: str, changes: dict, drawn: int = 0) -> None:
        """只改说到的那几样：两个标签页各改各的，不会互相盖掉。图可能比第一句话先到，没有这次对话就新开一份。

        drawn 和 say 里的一样：画过东西、文件却没了，是在别处删掉了，不能因为这一页还在改表单又写回来。
        """
        with self._lock:
            conversation = self._required(conversation_id) if drawn else self.look(conversation_id)[0] or _blank(conversation_id)
            conversation["desk"].update(changes)
            self._save(conversation)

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
            self._jobs.pop(conversation_id, None)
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
        self._save(conversation)

    def _save(self, conversation: dict) -> None:
        write_json(self._path(conversation["id"]), conversation)

    def _take(self, conversation: dict) -> str:
        """还差一步没办的，发一个号。原来那一趟就算没办完，号也对不上了。"""
        if not step_left(conversation["items"]):
            return ""
        self._jobs[conversation["id"]] = job = uuid.uuid4().hex
        return job


def _blank(conversation_id: str) -> dict:
    return {"id": conversation_id, "at": time.time(), "items": [], "desk": {}}


# ---- 后台的活 ----

def _judge(state, items: list[dict]) -> tuple[str, dict]:
    said, before = items[-1], items[:-1]
    attachments = 1 if said["picture"] else 0
    try:
        if said["corrects"]:
            plan = corrected_plan(state, said["corrects"], said["intent"], attachments, turns_of(_before(items, said["corrects"])))
        else:
            plan = plan_for(state, said["text"], said["method"], turns_of(before), attachments,
                            rewrite_now=False, follows=_last_plan(before).get("plan_id", ""))
        tab, view = plan["route"].get("tab", ""), plan["route"].get("view", "")
        kept = bool(tab) and said["keep"] == tab  # 只换了类别，表单又没换：人改过的那一版接着用，不再写一份
        has_form = tab == "tasks" or view == "new"  # 反问的、去改片子的、看成绩的，没有地方放稿子
        return "plan", {"plan": plan, "kept": kept, "writes": bool(plan["rewrite_request"]) and has_form and not kept}
    except HTTPException as error:
        return "problem", {"text": error.detail}
    except Exception:  # 后台跑的，出错要让页面看得到，不能悄悄停在「正在判断」
        logger.exception("判断这句话时出了没想到的错")
        return "problem", {"text": "判断时出了没想到的错，再发一次试试。"}


def _write(state, items: list[dict]) -> tuple[str, dict]:
    asked = next(item["plan"]["rewrite_request"] for item in reversed(items) if item["type"] == "plan")
    draft, problem = None, ""
    try:
        draft = write_for(state, **asked)
    except HTTPException as error:
        problem = error.detail
    except Exception:
        logger.exception("写提示词或大纲时出了没想到的错")
        problem = "写的时候出了没想到的错。"
    return "draft", {"plan_id": asked["plan_id"], "draft": draft, "problem": problem}


def _work(state, conversation_id: str, job: str) -> None:
    """看记录还差哪一步就办哪一步，办完一步存一步，办到不差为止。在线程里跑，和哪个页面开着没关系。"""
    store = state.conversations
    try:
        while (found := store.next_step(conversation_id, job))[0]:
            step, items = found
            kind, fields = (_judge if step == JUDGE else _write)(state, items)
            if store.record(conversation_id, job, kind, **fields) and fields.get("draft"):
                state.feedback_store.set_draft(fields["plan_id"], fields["draft"]["prompt"])  # 人不等了的那份没给他看过，不算
    except Exception:
        logger.exception("对话 %s 的后台活出了没想到的错", conversation_id)
    finally:
        store.leave(conversation_id, job)


def _start(state, conversation_id: str, job: str) -> None:
    """不等它办完：先告诉页面「收到了」。"""
    if not job:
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
    """这次对话的方案里，已经拿去生成、拿去拆了镜头的。任务表和分镜项目里本来就有，不在这里另记一份。"""
    ours = {item["plan"]["plan_id"] for item in items if item["type"] == "plan"}
    used = {task.plan_id for task in state.task_store.list_from_plans()}
    used |= {project.get("plan_id", "") for project in state.storyboard_workflow.list_projects()}
    return sorted(ours & used)


def _read_object(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="要一个 JSON 对象")
    return value


@router.get("/{conversation_id}")
def read_conversation(conversation_id: str, request: Request) -> dict:
    state = request.app.state
    conversation, _ = _run(lambda: state.conversations.look(conversation_id))
    if conversation is None:
        raise HTTPException(status_code=404, detail="没有这次对话")
    return {**conversation, "used": _used_plans(state, conversation["items"])}


@router.get("/{conversation_id}/stream")
async def stream_conversation(conversation_id: str, request: Request, after: int = 0) -> StreamingResponse:
    """after 是页面画到第几条了。断线重连时浏览器会在 Last-Event-ID 里报更新的，以它为准。"""
    store = request.app.state.conversations
    _run(lambda: store.look(conversation_id))  # 编号写法不对的，当场回 404
    received = int(request.headers.get("last-event-id") or after)

    async def events():
        sent, quiet = received, 0.0
        yield f"retry: {RECONNECT_MILLISECONDS}\n\n"
        while not await request.is_disconnected():
            conversation, busy = store.look(conversation_id)
            items = conversation["items"] if conversation else []
            for item in items[sent:]:
                sent, quiet = item["n"], 0.0
                yield f"id: {sent}\nevent: item\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
            if not busy:
                ending = {"cut": bool(step_left(items)), "gone": conversation is None}
                yield f"event: done\ndata: {json.dumps(ending)}\n\n"
                return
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
    method: str = Form("auto"),
    picture: str = Form(""),  # 附着的参考图：pictures 那个接口回的 {file, name}
    corrects: str = Form(""),  # 在改正哪个方案的类别，和改成哪一类。说新的一句时是空的
    intent: str = Form(""),
    forms: str = Form("{}"),  # 说这句的时候，表单和上一张卡片是什么样：{own, using, retired, keep}，每样是什么见下面
    drawn: int = Form(0),
) -> dict:
    """先存，再判断。回的只是「收到了」，办到哪一步去 stream 那里等。"""
    state, written = request.app.state, _read_object(forms)
    said = {
        "request_id": request_id, "method": method, "corrects": corrects, "intent": intent,
        "text": checked_sentence(text, method).replace("\r\n", "\n"),  # 网页交表单时会把换行改成 \r\n，改回来
        "picture": _read_object(picture) if picture else None,
        # 人自己写的、还没交的那两版 {tasks, storyboard}。新方案会填进表单，得让他换得回来
        "own": written.get("own", {}),
        # 补画上一张卡片用：它用着哪一版稿（原话、写好的、他改过的）；已经停用了的话，上面写着哪句话
        "using": written.get("using", ""),
        "retired": written.get("retired", ""),
        # 只是改正类别时，哪张表单里他改过的那一版要接着用
        "keep": written.get("keep", ""),
    }
    _start(state, conversation_id, _run(lambda: state.conversations.say(conversation_id, said, drawn)))
    return {"received": request_id}


@router.post("/{conversation_id}/resume")
async def resume(conversation_id: str, request: Request) -> dict:
    """已经办好的不重来：断在写大纲，就只再写大纲，不再判断一遍。正有人在办的，也不会多办一份。"""
    state = request.app.state
    _start(state, conversation_id, _run(lambda: state.conversations.resume(conversation_id)))
    return {}


@router.post("/{conversation_id}/drop")
async def drop(conversation_id: str, request: Request, drawn: int = Form(...)) -> dict:
    _run(lambda: request.app.state.conversations.drop(conversation_id, drawn))
    return {}


@router.post("/{conversation_id}/submitted")
async def submitted(conversation_id: str, request: Request, plan_id: str = Form(...), message: str = Form("")) -> dict:
    _run(lambda: request.app.state.conversations.submitted(conversation_id, plan_id, message))
    return {}


@router.put("/{conversation_id}/desk")
async def keep_desk(conversation_id: str, request: Request, changes: str = Form(...), drawn: int = Form(0)) -> dict:
    _run(lambda: request.app.state.conversations.keep_desk(conversation_id, _read_object(changes), drawn))
    return {}


@router.post("/{conversation_id}/pictures")
async def keep_picture(conversation_id: str, request: Request, image: UploadFile) -> dict:
    content, extension = await _read_upload(image)
    file = _run(lambda: request.app.state.conversations.keep_picture(conversation_id, content, extension))
    return {"file": file, "name": image.filename}


@router.get("/{conversation_id}/pictures/{name}")
def read_picture(conversation_id: str, name: str, request: Request) -> FileResponse:
    return FileResponse(_run(lambda: request.app.state.conversations.picture(conversation_id, name)))


@router.delete("/{conversation_id}")
async def delete(conversation_id: str, request: Request) -> dict:
    _run(lambda: request.app.state.conversations.delete(conversation_id))
    return {}
