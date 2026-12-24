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
        [
            QueryOutcome(RemoteState.RUNNING),
            QueryOutcome(RemoteState.RUNNING),
            QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif"),
        ],
    )
    store, service, _ = build(tmp_path, provider, clock)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    clock.now += DEADLINE_SECONDS + 1
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.TIMEOUT
    asyncio.run(service.requery(task.id))  # 还在做：卡片上不能一边写「生成中」一边留着「等太久了」
    waiting = store.get(task.id)
    assert (waiting.status, waiting.error_message, waiting.finished_at) == (TaskStatus.RUNNING, None, None)
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.SUCCEEDED


def test_a_clip_finished_while_the_studio_was_closed_is_fetched_not_timed_out(tmp_path):
    """关了平台过一夜再开：先问一句再说超不超时。直接标超时，人会以为没做成，再花一次钱。"""
    clock = FakeClock()
    done = QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif")
    store, service, _ = build(tmp_path, ScriptedProvider([video_accepted()], [done]), clock)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    clock.now += DEADLINE_SECONDS * 100
    asyncio.run(service.poll_once())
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
    assert store.get(task.id).error_message is None  # 只断了一下，不惊动人
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.RUNNING


def test_when_progress_cannot_be_read_the_card_says_why_until_it_can(tmp_path):
    clock = FakeClock()
    lost = ProviderError(ErrorKind.PROGRAM, "先连接 LibTV", retryable=False)
    provider = ScriptedProvider([video_accepted()], [lost] * 5 + [QueryOutcome(RemoteState.RUNNING)] + [lost] * 2)
    store, service, _ = build(tmp_path, provider, clock)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))

    for _ in range(5):
        asyncio.run(service.poll_once())
    waiting = store.get(task.id)
    assert waiting.status is TaskStatus.QUEUED and "会接着问" in waiting.error_message and "先连接 LibTV" in waiting.error_message
    # 几秒问一次，同一个原因只记一条，不然半小时能记几百条
    assert sum("query_error" in event["detail"] for event in store.list_events(task.id)) == 1

    asyncio.run(service.poll_once())  # 连好了
    assert (store.get(task.id).status, store.get(task.id).error_message) == (TaskStatus.RUNNING, None)

    clock.now += DEADLINE_SECONDS + 1  # 又断了，一直断到期限
    asyncio.run(service.poll_once())
    given_up = store.get(task.id)
    assert given_up.status is TaskStatus.TIMEOUT
    assert "再查一次" in given_up.error_message and "先连接 LibTV" in given_up.error_message
    asyncio.run(service.requery(task.id))  # 点了「再查一次」还是没问到，也要说一声
    assert "刚才又去问了一次" in store.get(task.id).error_message


def test_a_waiting_task_says_so_when_its_model_is_no_longer_configured(tmp_path):
    store, service, _ = build(tmp_path, ScriptedProvider([video_accepted()]))
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    restarted = TaskService(store, {}, tmp_path / "files", DEADLINE_SECONDS, clock=FakeClock())
    for _ in range(3):
        asyncio.run(restarted.poll_once())
    assert store.get(task.id).status is TaskStatus.QUEUED and "密钥被拿掉了" in store.get(task.id).error_message


def test_a_result_that_cannot_be_saved_is_told_and_does_not_hold_up_the_others(tmp_path, monkeypatch):
    done = QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif")
    provider = ScriptedProvider([video_accepted()] * 2, [done] * 9)
    store, service, _ = build(tmp_path, provider)
    first, second = (new_task(service, capability=Capability.TEXT_TO_VIDEO, request_id=name)[0] for name in ("a", "b"))
    for task in (first, second):
        asyncio.run(service.submit(task.id))
    save = service._save_file

    def full_disk(name, content):
        if name.startswith(first.id):
            raise OSError(28, "No space left on device")
        return save(name, content)

    monkeypatch.setattr(service, "_save_file", full_disk)
    for _ in range(3):
        asyncio.run(service.poll_once())

    assert store.get(second.id).status is TaskStatus.SUCCEEDED
    assert "No space left" in store.get(first.id).error_message
    monkeypatch.setattr(service, "_save_file", save)
    asyncio.run(service.poll_once())
    assert (store.get(first.id).status, store.get(first.id).error_message) == (TaskStatus.SUCCEEDED, None)


@pytest.mark.parametrize("surprise", [KeyError(0), AttributeError("'str' object has no attribute 'get'"), OSError(2, "文件没了")])
def test_an_error_nobody_expected_does_not_leave_the_task_submitting_forever(tmp_path, surprise):
    """多半是对方改了返回的样子。说不准交没交成，所以不重发，也不说「失败」。"""
    provider = ScriptedProvider([surprise])
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    saved = store.get(task.id)
    assert (saved.status, saved.error_kind) == (TaskStatus.SUBMIT_UNKNOWN, ErrorKind.PROGRAM)
    assert repr(surprise) in saved.error_message and "没有自动重发" in saved.error_message
    assert provider.submit_calls == 1


class FindableProvider(ScriptedProvider):
    """提交时断了的，能去对方那边找回来。look_script 是每次去找的结果：任务号，或者一个错。"""

    def __init__(self, look_script, **scripts):
        super().__init__(**scripts)
        self.look_script = list(look_script)
        self.looked_for = []

    async def look_again(self, task_id):
        self.looked_for.append(task_id)
        await asyncio.sleep(0)  # 让另一下点击插得进来
        step = self.look_script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.mark.parametrize("how", ["断线", "重启"])
def test_a_submit_that_got_lost_can_be_found_again_without_paying_twice(tmp_path, how):
    not_there = ProviderError(ErrorKind.NETWORK, "那边没有这一条，多半没交成", retryable=False)
    done = QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif")
    provider = FindableProvider(
        [not_there, "remote-9"], submit_script=[SubmitUncertainError("没有回音")], query_script=[ConnectionError("又断了一下"), done]
    )
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    if how == "断线":
        asyncio.run(service.submit(task.id))
    else:
        store.update(task.id, status=TaskStatus.SUBMITTING)
        assert service.recover_after_restart() == []
    assert store.get(task.id).status is TaskStatus.SUBMIT_UNKNOWN and "再查一次" in store.get(task.id).error_message

    asyncio.run(service.requery(task.id))
    assert store.get(task.id).status is TaskStatus.SUBMIT_UNKNOWN and "多半没交成" in store.get(task.id).error_message
    asyncio.run(service.requery(task.id))
    found = store.get(task.id)
    assert (found.status, found.provider_task_id) == (TaskStatus.QUEUED, "remote-9")
    assert found.error_message is found.finished_at is None  # 接上了，就不再写「不知道交没交成」和耗时
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.SUCCEEDED
    assert provider.looked_for == [task.id, task.id]
    assert provider.submit_calls == (1 if how == "断线" else 0)


def test_pressing_look_again_twice_does_not_reopen_a_finished_task(tmp_path):
    done = QueryOutcome(RemoteState.SUCCEEDED, result_bytes=b"GIF", result_extension="gif")
    provider = FindableProvider(["remote-9"] * 2, submit_script=[SubmitUncertainError("没有回音")], query_script=[done])
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))

    async def twice():
        await asyncio.gather(service.requery(task.id), service.requery(task.id))

    asyncio.run(twice())
    assert store.get(task.id).status is TaskStatus.SUCCEEDED and provider.query_calls == 1


def test_a_provider_that_cannot_look_says_where_to_look_instead(tmp_path):
    provider = ScriptedProvider([SubmitUncertainError("读超时")])
    store, service, _ = build(tmp_path, provider)
    task, _ = new_task(service, capability=Capability.TEXT_TO_VIDEO)
    asyncio.run(service.submit(task.id))
    said = store.get(task.id).error_message
    assert "读超时" in said and "对方的网站" in said and "再查一次" not in said
    assert asyncio.run(service.requery(task.id)).error_message == said  # 没有办法再查，什么都不变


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
