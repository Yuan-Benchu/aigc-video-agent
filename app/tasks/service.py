"""任务的业务规则：建任务、提交、轮询、重启恢复。

三条最要紧的规则：
1. 同一个请求编号只建一条任务（防连点两次）。同一个编号再来时内容必须和上次一样，
   不一样就拒绝，不悄悄把旧任务当成新请求的结果还回去（Stripe 的幂等键也是这个规矩）。
2. 提交时没等到回音，标成「提交结果不明」，不自动重发（防生成两次、扣两次钱）。
3. 只有限流、对方服务器出错这类「等一会儿可能就好」的错才重试。
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from app.providers.base import (
    GenerationRequest,
    ParamField,
    Provider,
    ProviderError,
    QueryOutcome,
    RemoteState,
    SubmitUncertainError,
)
from app.tasks.sidecar import SIDECAR_SUFFIX, write_sidecar
from app.tasks.models import (
    POLLABLE_STATUSES,
    Capability,
    ErrorKind,
    Task,
    TaskStatus,
)
from app.tasks.store import TaskStore

MAX_SEED = 2_147_483_647
RETRY_DELAYS_SECONDS = (1.0, 2.0, 4.0)
MISSES_BEFORE_TELLING = 3  # 连着几轮没拿到进度，才把原因写到卡片上。偶尔断一下，下一轮就好了，不惊动人
REMOTE_STATE_TO_STATUS = {
    RemoteState.QUEUED: TaskStatus.QUEUED,
    RemoteState.RUNNING: TaskStatus.RUNNING,
}
logger = logging.getLogger("aigc")


class InvalidTaskInput(ValueError):
    """用户填的内容不合要求。页面会把这句话原样显示出来。"""


class RequestIdConflict(Exception):
    """同一个请求编号被拿来提交了不一样的内容。"""


def _reason(error: Exception) -> str:
    """给人看的原因。型号自己抛的错，话都是写给人看的；别的错只有名字和参数。"""
    return str(error) if isinstance(error, ProviderError) else repr(error)


def _reject_changed_request(
    existing: Task, *, model: str, capability: Capability, prompt: str, seed: int | None, params: dict
) -> None:
    changed = [
        name
        for name, differs in (
            ("型号", existing.provider != model),
            ("能力", existing.capability is not capability),
            ("提示词", existing.prompt != prompt.strip()),
            ("seed", seed is not None and existing.seed != seed),
            ("参数", any(existing.params.get(name) != value for name, value in params.items())),
        )
        if differs
    ]
    if changed:
        raise RequestIdConflict(
            f"这个请求编号已经用过了，而且这次的{'、'.join(changed)}和上次不一样。要生成新的内容请换一个请求编号。"
        )


def _resolve_params(fields: tuple[ParamField, ...], given: dict) -> dict:
    """把页面传来的参数对一遍：没传的用默认值，传了的必须是允许的选项。

    清晰度、时长直接决定花多少钱，所以不认识的参数和选项以外的值一律拒绝，
    不悄悄改成别的值。
    """
    known_names = {field.name for field in fields}
    unknown_names = set(given) - known_names
    if unknown_names:
        raise InvalidTaskInput(f"这个型号没有这些参数：{sorted(unknown_names)}")
    resolved = {}
    for field in fields:
        value = given.get(field.name, field.default)
        if value not in field.options:
            raise InvalidTaskInput(
                f"{field.label}只能选 {list(field.options)}，收到的是 {value!r}"
            )
        # 存选项表里的那个值，不存页面传来的写法（比如 5.0 统一成 5）
        resolved[field.name] = field.options[field.options.index(value)]
    return resolved


class TaskService:
    def __init__(
        self,
        store: TaskStore,
        providers: dict[str, Provider],
        files_dir: Path,
        deadline_seconds: float,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """providers：现在能用的型号，按型号编号查。没填密钥的型号不在里面。"""
        self._store = store
        self._providers = providers
        self._files_dir = files_dir
        self._deadline_seconds = deadline_seconds
        self._clock = clock
        self._sleep = sleep
        self._misses: dict[str, tuple[int, str]] = {}  # 这几轮没拿到进度的任务 → （连着几轮了，原因）
        files_dir.mkdir(parents=True, exist_ok=True)

    def create_task(
        self,
        *,
        model: str,
        capability: Capability,
        prompt: str,
        seed: int | None,
        params: dict,
        input_image: tuple[bytes, str] | None,
        request_id: str,
        scene: str = "",
        plan_id: str = "",
    ) -> tuple[Task, bool]:
        """返回（任务，是不是这次新建的）。"""
        existing = self._store.get_by_request_id(request_id)
        if existing:
            _reject_changed_request(
                existing, model=model, capability=capability, prompt=prompt, seed=seed, params=params
            )
            return existing, False

        provider = self._providers.get(model)
        if provider is None:
            raise InvalidTaskInput(f"型号 {model} 现在不能用：没有这个型号，或者还没填它的密钥")
        if not_ready := getattr(provider, "not_ready", ""):
            raise InvalidTaskInput(f"{provider.label} 现在还不能用：{not_ready}")
        if capability not in provider.capabilities:
            raise InvalidTaskInput(f"{provider.label} 不支持这个能力")
        if not prompt.strip():
            raise InvalidTaskInput("提示词不能为空")
        if capability.needs_input_image and input_image is None:
            raise InvalidTaskInput("图生图和图生视频需要先上传一张图")
        if seed is not None and not 0 <= seed <= MAX_SEED:
            raise InvalidTaskInput(f"seed 要在 0 到 {MAX_SEED} 之间")
        resolved_params = _resolve_params(provider.param_fields(capability), params)

        task_id = uuid.uuid4().hex
        # seed 留空时自己抽一个并记下来，这样每次用了哪个 seed 都查得到
        chosen_seed = seed if seed is not None else random.randrange(0, MAX_SEED + 1)
        input_image_path = None
        if input_image is not None:
            image_bytes, extension = input_image
            input_image_path = str(self._save_file(f"{task_id}_input.{extension}", image_bytes))

        now = self._clock()
        task = Task(
            id=task_id,
            request_id=request_id,
            capability=capability,
            prompt=prompt.strip(),
            seed=chosen_seed,
            seed_applied=provider.supports_seed(capability),
            params=resolved_params,
            input_image_path=input_image_path,
            provider=provider.name,
            status=TaskStatus.CREATED,
            provider_task_id=None,
            result_path=None,
            error_kind=None,
            error_message=None,
            attempts=0,
            created_at=now,
            updated_at=now,
            finished_at=None,
            scene=scene,
            plan_id=plan_id,
        )
        self._store.insert(task)
        self._store.add_event(task.id, now, TaskStatus.CREATED, {})
        return task, True

    async def submit(self, task_id: str) -> None:
        task = self._require(task_id)
        provider = self._providers.get(task.provider)
        if provider is None:
            self._finish(
                task_id,
                TaskStatus.FAILED,
                {"reason": "型号不可用"},
                error_kind=ErrorKind.PROGRAM,
                error_message=f"型号 {task.provider} 现在不能用，多半是 .env 里的密钥被拿掉了。",
            )
            return
        request = GenerationRequest(
            capability=task.capability,
            prompt=task.prompt,
            seed=task.seed,
            params=task.params,
            input_image_path=task.input_image_path,
            task_id=task.id,
        )
        self._move(task_id, TaskStatus.SUBMITTING, {})

        for attempt_number in range(1, len(RETRY_DELAYS_SECONDS) + 2):
            self._store.update(task_id, attempts=attempt_number)
            try:
                outcome = await provider.submit(request)
            except SubmitUncertainError as error:
                self._submit_unknown(task, ErrorKind.NETWORK, str(error))
                return
            except ProviderError as error:
                retries_left = attempt_number <= len(RETRY_DELAYS_SECONDS)
                if error.retryable and retries_left:
                    delay = RETRY_DELAYS_SECONDS[attempt_number - 1]
                    self._move(
                        task_id,
                        TaskStatus.SUBMITTING,
                        {"retry_in_seconds": delay, "error": str(error)},
                    )
                    await self._sleep(delay)
                    continue
                self._finish(
                    task_id,
                    TaskStatus.FAILED,
                    {"error": str(error)},
                    error_kind=error.kind,
                    error_message=str(error),
                )
                return
            except Exception as error:
                # 没料到的错，多半是对方改了返回的样子。不管的话，这条任务会一直停在「提交中」；
                # 也不能重发：说不准已经交上去了
                logger.exception("提交时出了没料到的错")
                self._submit_unknown(task, ErrorKind.PROGRAM, f"程序出了没料到的错 {error!r}")
                return

            detail = {"raw_request": outcome.raw_request, "raw_response": outcome.raw_response}
            if outcome.result_bytes is not None:
                self._store_result(task_id, outcome.result_bytes, outcome.result_extension, detail)
            else:
                self._store.update(task_id, provider_task_id=outcome.provider_task_id)
                self._move(task_id, TaskStatus.QUEUED, detail)
            return

    def _submit_unknown(self, task: Task, kind: ErrorKind, reason: str) -> None:
        if hasattr(self._providers.get(task.provider), "look_again"):
            next_step = "点「再查一次」，去对方那边找找这一条。"
        else:
            next_step = "先去对方的网站上看一眼，确实没有，再重新生成。"
        self._finish(
            task.id,
            TaskStatus.SUBMIT_UNKNOWN,
            {"reason": reason},
            error_kind=kind,
            error_message=f"{reason}。不知道交没交成，没有自动重发，免得重复收费。{next_step}",
        )

    async def poll_once(self) -> None:
        """把所有还没到终点的任务各问一遍。后台每隔几秒调一次。"""
        for task in self._store.list_by_statuses(POLLABLE_STATUSES):
            # 过了期限的也先问最后一次：平台关着、电脑睡着的时候，对方可能早就做完了
            await self._query_and_apply(task)
            if self._clock() - task.created_at > self._deadline_seconds:
                self._stop_waiting(task.id)

    def _stop_waiting(self, task_id: str) -> None:
        if self._require(task_id).status not in POLLABLE_STATUSES:
            return  # 最后这一问，问到结果了
        _, reason = self._misses.pop(task_id, (0, ""))
        self._finish(
            task_id,
            TaskStatus.TIMEOUT,
            {"deadline_seconds": self._deadline_seconds},
            error_kind=ErrorKind.PROVIDER,
            error_message="等太久了，先标成超时。任务号还在，点「再查一次」接着问。"
            + (f"最近一次没拿到结果的原因：{reason}" if reason else ""),
        )

    async def requery(self, task_id: str) -> Task:
        """手动再查一次，只查不交。超时的：也许对方后来做完了。提交结果不明的：去对方那边找找，当时到底交没交成。"""
        task = self._require(task_id)
        if task.status is TaskStatus.TIMEOUT and task.provider_task_id:
            await self._query_and_apply(task)
        elif task.status is TaskStatus.SUBMIT_UNKNOWN:
            await self._look_again(task)
        return self._require(task_id)

    async def _look_again(self, task: Task) -> None:
        look_again = getattr(self._providers.get(task.provider), "look_again", None)
        if look_again is None:
            return  # 这一家没法找
        try:
            found = await look_again(task.id)
        except Exception as error:
            self._store.add_event(task.id, self._clock(), task.status, {"look_again": repr(error)})
            self._store.update(task.id, error_message=f"不知道交没交成。刚才又去找了一遍：{_reason(error)}")
            return
        if self._require(task.id).status is not TaskStatus.SUBMIT_UNKNOWN:
            return  # 连点了两下，另一下已经接上了
        self._store.update(task.id, provider_task_id=found, error_kind=None, error_message=None, finished_at=None)
        self._move(task.id, TaskStatus.QUEUED, {"found": found})
        await self._query_and_apply(self._require(task.id))

    def recover_after_restart(self) -> list[str]:
        """后端重启后调用。返回需要重新提交的任务编号。

        - 已创建：还没发出去过，可以放心提交。
        - 结果文件已经在硬盘上：只差没记进数据库，补记上就行。
        - 提交中：重启前发没发出去不知道，按「提交结果不明」处理，不重发。
        - 下载中：对方已经做完，退回「生成中」，下一轮轮询会重新取结果。
        - 排队、生成中：什么都不用做，轮询器凭任务号接着查。
        """
        for task in self._store.list_by_statuses((TaskStatus.SUBMITTING, TaskStatus.DOWNLOADING)):
            if saved := self._saved_result(task.id):
                self._record_result(task.id, saved)
        for task in self._store.list_by_statuses((TaskStatus.SUBMITTING,)):
            self._submit_unknown(task, ErrorKind.PROGRAM, "提交到一半，平台重启了")
        for task in self._store.list_by_statuses((TaskStatus.DOWNLOADING,)):
            self._move(task.id, TaskStatus.RUNNING, {"reason": "重启后重新取结果"})
        return [task.id for task in self._store.list_by_statuses((TaskStatus.CREATED,))]

    async def _query_and_apply(self, task: Task) -> None:
        try:
            provider = self._providers.get(task.provider)
            if provider is None:
                raise ProviderError(
                    ErrorKind.PROGRAM, f"型号 {task.provider} 现在不能用，多半是 .env 里的密钥被拿掉了", retryable=True
                )
            self._apply(task, await provider.query(task.provider_task_id))
        except Exception as error:  # 没问到，或者结果存不下来：不改状态，下一轮再来
            self._note_miss(task, error)
        else:
            self._misses.pop(task.id, None)

    def _note_miss(self, task: Task, error: Exception) -> None:
        """这一轮没拿到进度。连着几轮都这样，就把原因写到卡片上：不然人只看到「生成中」，不知道是连接断了、要他去连一下。"""
        reason = _reason(error)
        times, last_reason = self._misses.get(task.id, (0, ""))
        if reason != last_reason:  # 几秒就问一次，原因没变就不重复记
            self._store.add_event(task.id, self._clock(), task.status, {"query_error": repr(error)})
            if not isinstance(error, ProviderError):
                logger.warning("查进度时出了没料到的错", exc_info=error)
        if task.status is TaskStatus.TIMEOUT:
            words = f"等太久了，先标成超时。刚才又去问了一次，没拿到结果：{reason}"
        else:
            self._misses[task.id] = (times + 1, reason)
            words = f"还没拿到结果，会接着问。原因：{reason}"
            if times + 1 < MISSES_BEFORE_TELLING:
                return
        if words != task.error_message:
            kind = error.kind if isinstance(error, ProviderError) else ErrorKind.PROGRAM
            self._store.update(task.id, error_kind=kind, error_message=words)

    def _apply(self, task: Task, outcome: QueryOutcome) -> None:
        detail = {"raw_response": outcome.raw_response}
        if outcome.state is RemoteState.SUCCEEDED:
            self._store_result(task.id, outcome.result_bytes, outcome.result_extension, detail)
        elif outcome.state is RemoteState.FAILED:
            self._finish(
                task.id,
                TaskStatus.FAILED,
                detail,
                error_kind=outcome.error_kind or ErrorKind.MODEL_LIMIT,
                error_message=outcome.error_message or "生成失败",
            )
        else:
            if task.error_message:  # 前几轮没问到、或者标成超时的时候写的话，现在问到了，擦掉
                self._store.update(task.id, error_kind=None, error_message=None, finished_at=None)
            new_status = REMOTE_STATE_TO_STATUS[outcome.state]
            if new_status is not task.status:
                self._move(task.id, new_status, detail)

    def _store_result(
        self, task_id: str, result_bytes: bytes | None, extension: str | None, detail: dict
    ) -> None:
        if not result_bytes:
            self._finish(
                task_id,
                TaskStatus.FAILED,
                detail,
                error_kind=ErrorKind.PROVIDER,
                error_message="对方说成功了，但没有给出结果文件",
            )
            return
        # 先存文件再记数据库：数据库正好被别的程序占着时，花了钱的结果还在，重启后能认回来
        result_path = self._save_file(f"{task_id}.{extension or 'bin'}", result_bytes)
        self._move(task_id, TaskStatus.DOWNLOADING, detail)
        self._record_result(task_id, result_path)

    def _record_result(self, task_id: str, result_path: Path) -> None:
        self._store.update(task_id, result_path=str(result_path))
        sidecar = write_sidecar(result_path, self._require(task_id), self._clock())
        self._finish(task_id, TaskStatus.SUCCEEDED, {"result_file": result_path.name, "meta_file": sidecar.name})

    def _saved_result(self, task_id: str) -> Path | None:
        found = self._files_dir.glob(f"{task_id}.*")
        return next((path for path in found if path.suffix != ".part" and not path.name.endswith(SIDECAR_SUFFIX)), None)

    def _save_file(self, file_name: str, content: bytes) -> Path:
        """先写临时文件再改名：写到一半断电，不会留下一个打不开的半截文件。"""
        final_path = self._files_dir / file_name
        temporary_path = final_path.with_suffix(final_path.suffix + ".part")
        temporary_path.write_bytes(content)
        os.replace(temporary_path, final_path)
        return final_path

    def _move(self, task_id: str, status: TaskStatus, detail: dict) -> None:
        now = self._clock()
        self._store.update(task_id, status=status, updated_at=now)
        self._store.add_event(task_id, now, status, detail)

    def _finish(
        self,
        task_id: str,
        status: TaskStatus,
        detail: dict,
        *,
        error_kind: ErrorKind | None = None,
        error_message: str | None = None,
    ) -> None:
        now = self._clock()
        self._store.update(
            task_id,
            status=status,
            updated_at=now,
            finished_at=now,
            error_kind=error_kind,
            error_message=error_message,
        )
        self._store.add_event(task_id, now, status, detail)

    def _require(self, task_id: str) -> Task:
        task = self._store.get(task_id)
        if task is None:
            raise KeyError(task_id)
        return task
