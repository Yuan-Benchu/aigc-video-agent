"""「让它自己改到对」的接口。

  POST /api/tasks/{id}/repair   字没写对的图，先照规矩换个型号重出，还不对再让大模型看着结果想。要给出花钱的上限
  GET  /api/repairs             每一次的全过程：每一步是谁定的、想了什么、做了什么、看到什么、最后怎样
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from difflib import SequenceMatcher
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request
from PIL import Image

from app.agent.repair import INSTRUCTIONS, MAX_ROUNDS, SCHEMA, Attempt, Choice, repair
from app.agent.second_look import copy_texts
from app.benchmark.score import written
from app.benchmark.store import page_scoreboard
from app.evaluation.records import evaluate_task_result, inputs_of, judged_before, read_folder, read_json, write_json
from app.evaluation.routes import split_expected_texts
from app.evaluation.summary import dimension_of
from app.evaluation.text import OcrBox, _confident, build_rapidocr_engine
from app.evaluation.text_matching import normalize, wrong_numbers
from app.intent.brains import ask_json, auto_brains
from app.intent.choose import FAKE_MODEL, fit_params
from app.intent.claude import IntentError
from app.tasks.models import TERMINAL_STATUSES, Capability, ErrorKind, Task, TaskStatus
from app.tasks.routes import model_to_json

router = APIRouter(prefix="/api")
logger = logging.getLogger("aigc")
WAIT_SECONDS = 0.5
PICTURES = (Capability.TEXT_TO_IMAGE, Capability.IMAGE_TO_IMAGE)
EXTRA = "text.extra_text_ratio"  # 评测里「多出来的字」那一条的名字
MAYBE_PAID = (ErrorKind.PROVIDER, ErrorKind.NETWORK)  # 对方可能已经画好、收了钱，只是图没拿到


# ---- 有哪些型号可换 ----

def _writing_score(rows: list[dict]) -> tuple[int, int]:
    """场景评测里它写字考过几张，其中几张全对，各个场景加在一起。"""
    counted = [row["dimensions"]["text"] for row in rows if "text" in row["dimensions"]]
    return sum(item["checked"] for item in counted), sum(item["passed"] for item in counted)


def _yuan_of(model: dict, task: Task) -> float:
    """出一张多少钱。改图时有的型号连原图也收钱，要一起算。没标价不等于免费：当成无穷贵，循环就不会自己去点它。"""
    if not model["yuan_per_image"] and not model["cost_note"].startswith("免费"):
        return math.inf
    return (model["yuan_per_image"] or 0.0) + (model["yuan_per_input_image"] if task.input_image_path else 0.0)


def _choices(state, task: Task) -> list[Choice]:
    """能换的真型号：出一张多少钱，写字考得怎么样。"""
    rows = [row for row in page_scoreboard()["rows"] if row["capability"] == task.capability.value]
    return [
        Choice(model["id"], model["label"].split("（")[0], _yuan_of(model, task),
               *_writing_score([row for row in rows if row["model"] == model["id"]]))
        for model in map(model_to_json, state.model_listings)
        if model["available"] and model["id"] != FAKE_MODEL and any(item["value"] == task.capability.value for item in model["capabilities"])
    ]


# ---- 看：读字，和该写的比 ----

def _about(check: dict, what: str) -> bool:
    """评测的这条线，查的是不是这一处字。"""
    return check["metric"] == EXTRA if what == EXTRA else check["label"].startswith(f"「{what}」")


def _faults(report: dict, heard: list[str]) -> dict[str, str]:
    """认字程序说哪几处不对：{那处字: 怎么不对}，多出来的字记在 EXTRA 名下。空的就是都对。

    比评测的及格线严：评测里字对九成就算过，十个字错一个也能过；这里要一个字都不差才停。
    标点只管数字里的，别的不管：感叹号、间隔号认字程序常常读不到，为它重出一张不值。
    """
    failed = [check for check in report["checks"] if dimension_of(check["metric"]) == "text" and not check["passed"]]
    faults = {}
    for target in report["metrics"]["text"]["targets"]:
        text = target["target"]
        if target["missing_rate"]:
            faults[text] = f"没找到「{text}」"
        elif target["char_accuracy"] < 1:
            faults[text] = f"「{text}」写成了「{target['trace'][0]['observed']}」"
        elif numbers := wrong_numbers(text, heard):
            faults[text] = f"「{text}」里的「{'、'.join(numbers)}」没写对"
        elif any(_about(check, text) for check in failed):
            faults[text] = f"「{text}」的样子不够清楚"
    if any(_about(check, EXTRA) for check in failed):
        faults[EXTRA] = "多出了别的字"
    return faults


def _still_wrong(faults: dict[str, str], report: dict, copied: list[str]) -> dict[str, str]:
    """认字程序说的毛病，拿第二双眼睛抄下来的字再对一遍，冤枉的去掉。"""
    left = {
        target["target"]: f"没写对「{target['target']}」"
        for target in report["metrics"]["text"]["targets"] if target["target"] in faults and not written(target["target"], copied)
    }
    if EXTRA in faults:
        # 标题没认出来时，它的碎片也被当成多出来的字，所以拿抄下来的字，按同一条线重算
        line = next(check["line"] for check in report["checks"] if check["metric"] == EXTRA)
        asked = sum(len(normalize(target["target"])) for target in report["metrics"]["text"]["targets"])
        seen = sum(len(normalize(text)) for text in copied)
        if seen - asked > line * seen:
            left[EXTRA] = faults[EXTRA]
    return left


def _swapped(target: dict) -> str:
    """这处字里，认字程序读成了别的字的那几个，没有就回空字符串。

    只认一个换一个的（囤读成国）：换进来的字更多，那是漏读了几个字、旁边另一行串了进来。
    笔画写坏的字，看图模型有时顺着意思抄成对的：真有一张「囤」多写了一横，它照样抄成「囤」。
    拿没见过的 24 张海报考过，见到这种就重出，一张都没多抓到，还多冤枉 3 张。所以不重出，只提醒人放大看一眼。
    """
    text, observed = normalize(target["target"]), target["trace"][0]["observed"]
    steps = SequenceMatcher(None, text, observed, autojunk=False).get_opcodes() if not target["missing_rate"] else []
    return "".join(text[start:end] for kind, start, end, left, right in steps if kind == "replace" and end - start == right - left)


def _clear(report: dict, wronged: set[str]) -> None:
    """冤枉的那几条线改成过，写明是谁说的。不改的话，页面上一边是「改对了」，一边是「文字没过」。"""
    for check in report["checks"]:
        if not check["passed"] and any(_about(check, what) for what in wronged):
            report["problems"] = [problem for problem in report["problems"] if not problem.startswith(check["label"])]
            check.update(passed=True, label=f"{check['label']}（看图模型抄下来是对的）")
    report["passed"] = not report["problems"]


async def _look(state, task: Task, expected: list[str]) -> dict[str, str]:
    """看一张图：读到了什么（read）、哪里不对（wrong）、哪几个字最好请人放大看一眼（doubt）。评测结果顺便存下来，页面上看得到。"""
    path = state.evaluations_dir / f"{task.id}.json"
    before = read_json(path) if path.is_file() else {}
    heard: list[list[str]] = []

    def listen(frame) -> list[OcrBox]:
        # 认字程序照用，顺便把整张图上的字都记下来：评测结果里只有和目标最像的那几处，多出来的字看不到
        boxes = state.ocr_engine(frame)
        heard.append([box.text for box in _confident(boxes)])  # 没把握的和平台盖的水印不算，和评测一个标准
        return boxes

    async with state.evaluation_lock:
        if state.ocr_engine is None:
            state.ocr_engine = await asyncio.to_thread(build_rapidocr_engine)
        report = await asyncio.to_thread(
            evaluate_task_result, task, **{**inputs_of(before), "expected_texts": expected},
            ocr_engine=listen, model_judge=judged_before(before),  # 看图模型以前花钱判过的，原样留着
        )
    read, faults, doubt = heard[0], _faults(report, heard[0]), ""
    if faults and (copied := await asyncio.to_thread(copy_texts, auto_brains(state), Path(task.result_path))) is not None:
        read, left = copied, _still_wrong(faults, report, copied)
        cleared = faults.keys() - left.keys()
        doubt = "".join(_swapped(target) for target in report["metrics"]["text"]["targets"] if target["target"] in cleared)
        _clear(report, cleared)
        faults = left
    write_json(path, report)
    return {"read": "、".join(read), "wrong": "，".join(faults.values()), "doubt": doubt}


# ---- 想：问大模型 ----

def _ask(state, message: str) -> dict:
    """能用的几家挨个问，都没成才算出错。没填密钥的也会走到这里：第一步照规矩，用不着问，点得动。"""
    problems = []
    for brain in auto_brains(state):
        try:
            return ask_json(brain, INSTRUCTIONS, message, SCHEMA)
        except IntentError as error:
            problems.append(str(error))
    raise IntentError("".join(problems) or "要让大模型看着结果接着想，得先在 .env 里填 DeepSeek、Claude 或 GPT 的密钥。")


# ---- 做：再出一张 ----

def _params_for(state, origin: Task, model: str) -> dict:
    """型号没换就照原来的参数。换了型号，尺寸的选项不一样，挑宽高比最接近原图的：竖版海报不能改成方的。"""
    if model == origin.provider:
        return origin.params
    listing = next(item for item in state.model_listings if item.provider.name == model)
    with Image.open(origin.result_path) as picture:
        width, height = picture.size
    return fit_params(model_to_json(listing), origin.capability.value, aspect_ratio=f"{width}x{height}")


async def _make(state, origin: Task, model: str, prompt: str) -> Task:
    """再出一张，等它走完。除了型号和提示词，别的都和原来那张一样。"""
    image = None
    if origin.input_image_path:
        path = Path(origin.input_image_path)
        image = (path.read_bytes(), path.suffix.lstrip("."))
    task, _ = state.task_service.create_task(
        model=model, capability=origin.capability, prompt=prompt, seed=None, params=_params_for(state, origin, model),
        input_image=image, request_id=f"repair:{origin.id}:{uuid.uuid4().hex}", scene=origin.scene,
    )
    await state.task_service.submit(task.id)
    while (task := state.task_store.get(task.id)).status not in TERMINAL_STATUSES:
        await asyncio.sleep(WAIT_SECONDS)
    return task


# ---- 把三样接进循环 ----

def _record_path(state, task_id: str) -> Path:
    return state.repairs_dir / f"{task_id}.json"


def _job_name(task_id: str) -> str:
    return f"repair:{task_id}"


def _is_running(state, task_id: str) -> bool:
    """看的是内存里的活儿，不是文件：改到一半后端重启的话，文件上还写着「正在改」，活儿已经没了。"""
    return any(job.get_name() == _job_name(task_id) and not job.done() for job in state.background_jobs)


async def _run(state, origin: Task, expected: list[str], budget: float, record: dict) -> None:
    def save(**changes) -> None:
        record.update(changes)
        write_json(_record_path(state, origin.id), record)

    async def think(message: str) -> dict:
        return await asyncio.to_thread(_ask, state, message)

    async def act(model: str, prompt: str) -> Attempt:
        task = await _make(state, origin, model, prompt)
        # 对方明说没画的（没过审核、参数不对）不收钱。没等到回音、画好了没拿到的说不准，按收了算，免得超过上限
        refused = task.status is TaskStatus.FAILED and task.error_kind not in MAYBE_PAID
        yuan = 0.0 if refused else price.get(model, 0.0)
        record["steps"][-1].update(task_id=task.id, yuan=yuan)  # 先记账再读字：读字出了错，也看得到出过哪张、花了多少
        save()
        if task.status is not TaskStatus.SUCCEEDED:
            return Attempt(task.id, model, prompt, yuan, error=task.error_message or "对方没说原因")
        attempt = Attempt(task.id, model, prompt, yuan, **await _look(state, task, expected))
        if attempt.wrong and prompt == origin.prompt:
            record["wrote_wrong"].append(model)
        return attempt

    try:
        everyone = _choices(state, origin)
        price = {choice.id: choice.yuan for choice in everyone}
        choices = [choice for choice in everyone if choice.id not in record["wrote_wrong"]]
        first = Attempt(origin.id, origin.provider, origin.prompt, price.get(origin.provider, 0.0), **await _look(state, origin, expected))
        ending = await repair(first, expected, choices, budget, think=think, act=act, note=lambda steps: save(steps=steps))
        save(status=ending)
    except IntentError as error:  # 大模型没答成，或者没填密钥：原因是写给人看的，不用把整段报错留进日志
        logger.warning("自动改图停下了：%s", error)
        save(status="failed", error=str(error))
    except Exception as error:  # 后台跑的，出错要让页面看得到，不能悄悄停在「正在改」
        logger.exception("自动改图出错")
        save(status="failed", error=str(error) or type(error).__name__)


@router.post("/tasks/{task_id}/repair")
async def start_repair(task_id: str, request: Request, expected_text: str = Form(""), budget: float = Form(...)) -> dict:
    state = request.app.state
    task = state.task_store.get(task_id)
    if task is None or not task.result_path:
        raise HTTPException(status_code=404, detail="没有这张图")
    if task.capability not in PICTURES:
        raise HTTPException(status_code=400, detail="现在只会改图片上的字")
    if not all(Path(path).is_file() for path in (task.result_path, task.input_image_path) if path):
        raise HTTPException(status_code=404, detail="这张图或者它的参考图，文件找不到了，没法接着改")
    expected = split_expected_texts(expected_text)
    if not expected or not 0 <= budget < math.inf:
        raise HTTPException(status_code=400, detail="要写明图上该有哪些字，和最多花多少钱")
    if _is_running(state, task_id):
        raise HTTPException(status_code=409, detail="这一张正在改")
    before = read_folder(state.repairs_dir).get(task_id, {})
    record = {
        "task_id": task_id, "expected": expected, "budget": budget, "at": time.time(), "status": "running", "steps": [], "error": "",
        # 照原来那句提示词写错过字的型号，前几次改的时候攒下来的：再点一次，不能又照规矩换成同一个。该有的字改过，以前的对错就不算了
        "wrote_wrong": before.get("wrote_wrong", []) if before.get("expected") == expected else [],
    }
    write_json(_record_path(state, task_id), record)
    job = asyncio.create_task(_run(state, task, expected, budget, record), name=_job_name(task_id))
    state.background_jobs.add(job)
    job.add_done_callback(state.background_jobs.discard)
    return {"repair": record}


@router.get("/repairs")
async def list_repairs(request: Request) -> dict:
    """rounds 是最多再出几张，页面上开始之前要写给人看。"""
    state = request.app.state
    records = read_folder(state.repairs_dir)
    for task_id, record in records.items():
        if record["status"] == "running" and not _is_running(state, task_id):
            record.update(status="failed", error="改到一半后端重启了。已经出的图在生成记录里，可以再点一次。")
    return {"repairs": records, "rounds": MAX_ROUNDS}
