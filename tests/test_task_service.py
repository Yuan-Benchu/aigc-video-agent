"""任务规则的自动测试。全部用假的模型接口，不调收费接口，也不真的等待。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.providers.base import (
    ParamField,
    ProviderError,
    QueryOutcome,
    RemoteState,
    SubmitOutcome,
    SubmitUncertainError,
)
from app.tasks.models import Capability, ErrorKind, TaskStatus
from app.tasks.service import InvalidTaskInput, RequestIdConflict, TaskService
from app.tasks.store import TaskStore

DEADLINE_SECONDS = 100.0


class ScriptedProvider:
    """按剧本演出的模型接口：提交和查询各按预先排好的结果依次返回。"""

    name = "scripted"
    label = "按剧本演出的型号"
    capabilities = frozenset(Capability)
    cost_note = "免费"
    yuan_per_second: dict[str, float] = {}
    yuan_per_image = 0.0

    def __init__(self, submit_script=(), query_script=(), seed_supported=True, fields=()):
        self.submit_script = list(submit_script)
        self.query_script = list(query_script)
        self.seed_supported = seed_supported
        self.fields = tuple(fields)
        self.submit_calls = 0
        self.query_calls = 0

    def supports_seed(self, capability):
        return self.seed_supported

    def param_fields(self, capability):
        return self.fields

    async def submit(self, request):
        self.submit_calls += 1
        step = self.submit_script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def query(self, provider_task_id):
        self.query_calls += 1
        step = self.query_script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def image_done():
    return SubmitOutcome({}, {"status": "succeeded"}, result_bytes=b"PNG", result_extension="png")


def video_accepted():
    return SubmitOutcome({}, {"task_id": "remote-1"}, provider_task_id="remote-1")


def build(tmp_path: Path, provider, clock=None):
    store = TaskStore(tmp_path / "tasks.sqlite3")
    slept: list[float] = []

    async def record_sleep(seconds: float) -> None:
        slept.append(seconds)

    service = TaskService(
        store,
        {provider.name: provider},
        tmp_path / "files",
        DEADLINE_SECONDS,
        clock=clock or FakeClock(),
        sleep=record_sleep,
    )
    return store, service, slept


def new_task(service, capability=Capability.TEXT_TO_IMAGE, request_id="req-1", **overrides):
    arguments = dict(
        model=ScriptedProvider.name,
        capability=capability,
        prompt="一只猫",
        seed=42,
        params={},
        input_image=None,
        request_id=request_id,
    )
    arguments.update(overrides)
    return service.create_task(**arguments)


def test_same_request_id_creates_only_one_task(tmp_path):
    store, service, _ = build(tmp_path, ScriptedProvider())
    first, first_created = new_task(service)
    second, second_created = new_task(service)
    assert first_created and not second_created
    assert first.id == second.id
    assert len(store.list_recent(10)) == 1


def test_same_request_id_with_an_empty_seed_still_returns_the_first_task(tmp_path):
    """页面断网重发时 seed 栏可能是空的：空不算「和上次不一样」。"""
    _, service, _ = build(tmp_path, ScriptedProvider())
    first, _ = new_task(service, seed=None)
    second, created = new_task(service, seed=None)
    assert (second.id, created) == (first.id, False)


@pytest.mark.parametrize(
    "overrides, changed",
    [
        ({"prompt": "一只狗"}, "提示词"),
        ({"seed": 43}, "seed"),
        ({"capability": Capability.TEXT_TO_VIDEO}, "能力"),
        ({"model": "another"}, "型号"),
    ],
)
def test_reusing_a_request_id_for_different_content_is_refused(tmp_path, overrides, changed):
    """同一个编号换了内容，不能悄悄把旧任务还回去，不然用户以为新内容生成了。"""
    store, service, _ = build(tmp_path, ScriptedProvider())
    new_task(service)

    with pytest.raises(RequestIdConflict) as raised:
        new_task(service, **overrides)

    assert changed in str(raised.value)
    assert len(store.list_recent(10)) == 1


def test_reusing_a_request_id_with_a_different_parameter_is_refused(tmp_path):
    field = ParamField("duration", "时长", (5, 10), 5)
    _, service, _ = build(tmp_path, ScriptedProvider(fields=[field]))
    new_task(service, params={"duration": 5})

    assert new_task(service, params={"duration": 5.0})[1] is False  # 同一个值换个写法不算变了
    with pytest.raises(RequestIdConflict):
        new_task(service, params={"duration": 10})


def test_finished_result_gets_a_record_of_how_it_was_made(tmp_path):
    store, service, _ = build(tmp_path, ScriptedProvider(submit_script=[image_done()]))
    task, _ = new_task(service, prompt="木牌上写着赤壁", seed=7)

    asyncio.run(service.submit(task.id))

    result_path = Path(store.get(task.id).result_path)
    record = json.loads((result_path.parent / f"{task.id}.meta.json").read_text(encoding="utf-8"))
    assert record["ai_generated"] is True
    assert (record["model"], record["prompt"], record["seed"]) == ("scripted", "木牌上写着赤壁", 7)
    assert record["result_file"] == result_path.name
    assert record["created_at"].startswith("1970-01-01T00:16:40")  # 假时钟的 1000 秒


def test_empty_seed_is_drawn_and_recorded(tmp_path):
    _, service, _ = build(tmp_path, ScriptedProvider())
    task, _ = new_task(service, seed=None)
    assert 0 <= task.seed <= 2_147_483_647


def test_seed_marked_not_applied_when_provider_lacks_it(tmp_path):
    _, service, _ = build(tmp_path, ScriptedProvider(seed_supported=False))
    task, _ = new_task(service)
    assert task.seed_applied is False


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"prompt": "   "}, "提示词"),
        ({"capability": Capability.IMAGE_TO_VIDEO}, "上传"),
        ({"seed": -1}, "seed"),
    ],
)
def test_invalid_input_is_rejected(tmp_path, overrides, message):
    _, service, _ = build(tmp_path, ScriptedProvider())
    with pytest.raises(InvalidTaskInput, match=message):
        new_task(service, **overrides)


def test_unknown_or_unconfigured_model_is_rejected(tmp_path):
    _, service, _ = build(tmp_path, ScriptedProvider())
    with pytest.raises(InvalidTaskInput, match="不能用"):
        new_task(service, model="没填密钥的型号")


RESOLUTION_AND_DURATION = (
    ParamField("resolution", "清晰度", ("480P", "720P"), "480P"),
    ParamField("duration", "时长（秒）", (2, 5), 2),
)


def test_missing_params_fall_back_to_the_cheapest_defaults(tmp_path):
    _, service, _ = build(tmp_path, ScriptedProvider(fields=RESOLUTION_AND_DURATION))
    task, _ = new_task(service, params={"duration": 5})
    assert task.params == {"resolution": "480P", "duration": 5}


@pytest.mark.parametrize(
    "params, message",
    [
        ({"resolution": "1080P"}, "清晰度只能选"),
        ({"duration": 30}, "时长"),
        ({"fps": 60}, "没有这些参数"),
    ],
)
def test_params_outside_the_allowed_options_are_rejected(tmp_path, params, message):
    _, service, _ = build(tmp_path, ScriptedProvider(fields=RESOLUTION_AND_DURATION))
    with pytest.raises(InvalidTaskInput, match=message):
        new_task(service, params=params)


def test_task_fails_clearly_when_its_model_is_no_longer_configured(tmp_path):
    store, service, _ = build(tmp_path, ScriptedProvider())
    task, _ = new_task(service)
    # 模拟：任务建好后后端重启，而这时 .env 里的密钥已经被拿掉，这个型号不在可用清单里了
    restarted = TaskService(store, {}, tmp_path / "files", DEADLINE_SECONDS)
    asyncio.run(restarted.submit(task.id))
    saved = store.get(task.id)
    assert saved.status is TaskStatus.FAILED
    assert saved.error_kind is ErrorKind.PROGRAM


def test_sync_image_succeeds_and_file_is_saved(tmp_path):
    store, service, _ = build(tmp_path, ScriptedProvider([image_done()]))
    task, _ = new_task(service)
    asyncio.run(service.submit(task.id))
    saved = store.get(task.id)
    assert saved.status is TaskStatus.SUCCEEDED
    assert Path(saved.result_path).read_bytes() == b"PNG"
    assert not list((tmp_path / "files").glob("*.part"))


def test_async_video_walks_queued_running_succeeded(tmp_path):
    provider = ScriptedProvider(
        [video_accepted()],
        [
            QueryOutcome(RemoteState.QUEUED),
            QueryOutcome(RemoteState.RUNNING),
            QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif"),
        ],
    )
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    assert store.get(task.id).status is TaskStatus.QUEUED
    asyncio.run(service.poll_once())
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.RUNNING
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.SUCCEEDED
    statuses = [event["status"] for event in store.list_events(task.id)]
    assert statuses == [
        "created", "submitting", "queued", "running", "downloading", "succeeded",
    ]


def test_retryable_error_is_retried_with_backoff(tmp_path):
    rate_limited = ProviderError(ErrorKind.PROVIDER, "限流", retryable=True)
    provider = ScriptedProvider([rate_limited, rate_limited, image_done()])
    store, service, slept = build(tmp_path, provider)
    task, _ = new_task(service)
    asyncio.run(service.submit(task.id))
    assert store.get(task.id).status is TaskStatus.SUCCEEDED
    assert slept == [1.0, 2.0]
    assert provider.submit_calls == 3


def test_retry_gives_up_after_limit(tmp_path):
    rate_limited = ProviderError(ErrorKind.PROVIDER, "限流", retryable=True)
    provider = ScriptedProvider([rate_limited] * 4)
    store, service, slept = build(tmp_path, provider)
    task, _ = new_task(service)
    asyncio.run(service.submit(task.id))
    assert store.get(task.id).status is TaskStatus.FAILED
    assert slept == [1.0, 2.0, 4.0]


def test_non_retryable_error_fails_at_once(tmp_path):
    blocked = ProviderError(ErrorKind.PROMPT, "审核不过", retryable=False)
    provider = ScriptedProvider([blocked])
    store, service, slept = build(tmp_path, provider)
    task, _ = new_task(service)
    asyncio.run(service.submit(task.id))
    saved = store.get(task.id)
    assert saved.status is TaskStatus.FAILED
    assert saved.error_kind is ErrorKind.PROMPT
    assert provider.submit_calls == 1 and slept == []


def test_uncertain_submit_is_never_resent(tmp_path):
    provider = ScriptedProvider([SubmitUncertainError("超时")])
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    assert store.get(task.id).status is TaskStatus.SUBMIT_UNKNOWN
    assert provider.submit_calls == 1


def test_task_times_out_after_deadline_but_can_be_requeried(tmp_path):
    clock = FakeClock()
    provider = ScriptedProvider(
        [video_accepted()],
        [QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif")],
    )
    store, service, _ = build(tmp_path, provider, clock)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    clock.now += DEADLINE_SECONDS + 1
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.TIMEOUT
    assert provider.query_calls == 0
    asyncio.run(service.requery(task.id))
    assert store.get(task.id).status is TaskStatus.SUCCEEDED


def test_query_error_keeps_status_for_next_round(tmp_path):
    provider = ScriptedProvider(
        [video_accepted()], [ConnectionError("断网"), QueryOutcome(RemoteState.RUNNING)]
    )
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.QUEUED
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.RUNNING


def test_restart_recovery_rules(tmp_path):
    provider = ScriptedProvider([video_accepted()])
    store, service, _ = build(tmp_path, provider)
    never_sent, _ = new_task(service, request_id="a")
    mid_submit, _ = new_task(service, request_id="b")
    queued, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO, request_id="c")
    store.update(mid_submit.id, status=TaskStatus.SUBMITTING)
    asyncio.run(service.submit(queued.id))

    to_resubmit = service.recover_after_restart()

    assert to_resubmit == [never_sent.id]
    assert store.get(mid_submit.id).status is TaskStatus.SUBMIT_UNKNOWN
    assert store.get(queued.id).status is TaskStatus.QUEUED
    assert provider.submit_calls == 1
