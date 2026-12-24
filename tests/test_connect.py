"""连接 LibTV 的测试：注册、授权、换令牌、调工具、自动续期、断开，还有各种没办成的时候。

假的 LibTV 在 connect_helpers.py，不联网。最要紧的两条反复测：
令牌不出现在任何接口回应、日志和错误说明里；说不准做没做的调用，绝不自动再发一次（再发可能多扣一次积分）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

from app.connect import mcp
from app.connect.grants import LOCK_STALE_SECONDS, Grant
from app.connect.line import Line
from app.connect.libtv import LOGIN_SECONDS, CallUncertain, LibTV, LoginFailed, NotConnected, NotSent, ToolFailed
from tests.connect_helpers import (
    SERVER_METADATA,
    TOKEN_LASTS_SECONDS,
    FakeLibTV,
    ToolError,
    connect,
    studio_with,
)

API = "/api/connect/libtv"
HERE = "http://127.0.0.1:8765"


@pytest.fixture
def fake() -> FakeLibTV:
    return FakeLibTV()


@pytest.fixture
def libtv(fake, tmp_path) -> LibTV:
    return LibTV(tmp_path / "connect", fake.transport, fake.clock)


@pytest.fixture
def studio(fake, tmp_path):
    with TestClient(studio_with(fake, tmp_path / "connect"), base_url=HERE) as client:
        yield client


def rpc_method(request: httpx.Request) -> str:
    """这个请求在调 MCP 的哪个方法。不是发给 MCP 的回空。"""
    return json.loads(request.content)["method"] if request.url.path == "/mcp" else ""


def run(work):
    """跑一个协程，最多 10 秒。这里有好几条测的就是「别一直等下去」，写坏了要报错，不能把整套测试挂住。"""
    return asyncio.run(asyncio.wait_for(work, 10))


def after_connecting(libtv: LibTV, fake: FakeLibTV, *steps):
    """先连好，再按顺序做 steps 里的每一件。是协程就等它，回最后一件的结果。"""

    async def scenario():
        await connect(libtv, fake)
        result = None
        for step in steps:
            result = step()
            if asyncio.iscoroutine(result):
                result = await result
        return result

    return run(scenario())


# ---- 从点「连接 LibTV」到「断开」，整个走一遍 ----


def test_connect_use_renew_and_disconnect(studio, fake, tmp_path):
    libtv = studio.app.state.libtv
    assert studio.get(API).json()["connected"] is False

    url = studio.post(f"{API}/start").json()["url"]
    page = studio.get(fake.agree(url))
    assert page.status_code == 200 and "连好了，可以关掉这一页" in page.text
    status = studio.get(API).json()
    assert (status["connected"], status["usable"]) == (True, True)

    assert run(libtv.call("echo", {"提示词": "一只猫"})) == {"提示词": "一只猫"}
    fake.now += TOKEN_LASTS_SECONDS - 30  # 还差半分钟过期：先续好再用，不等它失效
    assert run(libtv.call("echo", {"n": 2})) == {"n": 2}
    assert fake.renewals == 1

    said = studio.post(f"{API}/disconnect").json()
    assert said["connected"] is False and "已经作废" in said["message"]
    assert fake.access_tokens == {} and fake.refresh_tokens == {}  # LibTV 那边真的作废了
    assert list((tmp_path / "connect").iterdir()) == []  # 本机一个文件都没留下
    with pytest.raises(NotConnected):
        run(libtv.call("echo", {}))


def test_registers_every_usual_address_and_comes_back_to_the_one_in_use(fake, tmp_path):
    usual = {f"http://{host}:{port}{API}/callback" for host in ("127.0.0.1", "localhost") for port in (8765, 8766)}
    for base in ("http://localhost:8766", "http://127.0.0.1:9000"):  # 开在别的端口也能连
        with TestClient(studio_with(fake, tmp_path), base_url=base) as client:
            asked = parse_qs(urlsplit(client.post(f"{API}/start").json()["url"]).query)
        here = f"{base}{API}/callback"
        assert asked["redirect_uri"] == [here]
        assert set(fake.clients[asked["client_id"][0]]["redirect_uris"]) == usual | {here}


def test_the_grant_survives_a_restart(fake, libtv, tmp_path):
    after_connecting(libtv, fake)
    restarted = LibTV(tmp_path / "connect", fake.transport, fake.clock)
    assert restarted.connected
    assert run(restarted.call("echo", {"n": 1})) == {"n": 1}
    assert len(fake.clients) == 1  # 没有再麻烦用户一次


def test_starting_again_while_connected_is_refused(studio, fake):
    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    again = studio.post(f"{API}/start")
    assert again.status_code == 409 and "先点「断开」" in again.json()["detail"]
    assert len(fake.clients) == 1


def test_refreshing_the_success_page_or_finishing_a_second_tab_keeps_the_connection(studio, fake, tmp_path):
    first, second = (studio.post(f"{API}/start").json()["url"] for _ in range(2))
    studio.get(fake.agree(first))
    saved = (tmp_path / "connect" / "libtv.json").read_text(encoding="utf-8")
    for visit in (f"{API}/callback", fake.agree(second)):
        assert "连好了" in studio.get(visit).text
    assert (tmp_path / "connect" / "libtv.json").read_text(encoding="utf-8") == saved


# ---- 授权没办成 ----


def test_a_wrong_state_changes_nothing_and_the_right_one_still_works(studio, fake):
    right = fake.agree(studio.post(f"{API}/start").json()["url"])
    page = studio.get(re.sub(r"state=[^&]+", "state=guessed", right))
    assert page.status_code == 400 and "没连上" in page.text and "连好了" not in page.text
    assert not any(request.url.path == "/token" for request in fake.requests)
    assert studio.get(API).json()["connected"] is False
    assert studio.get(right).status_code == 200  # 别人乱猜一次，不能把用户正在办的这次搅黄
    assert studio.get(API).json()["connected"] is True


def test_coming_back_too_late_is_refused(studio, fake):
    back = fake.agree(studio.post(f"{API}/start").json()["url"])
    fake.now += LOGIN_SECONDS + 1
    assert "过期了" in studio.get(back).text
    assert studio.get(API).json()["connected"] is False


def test_the_user_says_no(studio, fake):
    page = studio.get(fake.refuse(studio.post(f"{API}/start").json()["url"]))
    assert page.status_code == 400 and "没有点同意" in page.text
    assert "<b>" not in page.text  # 网址里带来的话不往页面上放
    assert studio.get(API).json()["connected"] is False
    assert not any(request.url.path == "/token" for request in fake.requests)


def test_network_down_when_starting(studio, fake):
    fake.meddle = unreachable
    answer = studio.post(f"{API}/start")
    assert answer.status_code == 502 and "连不上" in answer.json()["detail"]


def test_network_down_when_coming_back(studio, fake):
    back = fake.agree(studio.post(f"{API}/start").json()["url"])
    fake.meddle = unreachable
    assert "连不上" in studio.get(back).text
    fake.meddle = None
    assert "过期了" in studio.get(back).text  # 每次授权只能用一回，要重新点「连接 LibTV」
    assert "连好了" in studio.get(fake.agree(studio.post(f"{API}/start").json()["url"])).text


async def unreachable(request, respond):
    raise httpx.ConnectError("没有网", request=request)


@pytest.mark.parametrize("change", [
    {"code_challenge_methods_supported": ["plain"]},
    {"token_endpoint": "http://mcp.liblib.tv/token"},
    {"revocation_endpoint": None},
])
def test_an_unsafe_authorization_server_is_refused(studio, fake, change):
    async def meddle(request, respond):
        if request.url.path.endswith("oauth-authorization-server"):
            return httpx.Response(200, json=SERVER_METADATA | change)
        return await respond(request)

    fake.meddle = meddle
    assert studio.post(f"{API}/start").status_code == 502
    assert fake.clients == {}


def test_a_folder_that_cannot_be_written_is_explained(fake, tmp_path):
    (tmp_path / "connect").write_text("这里本来该是个文件夹", encoding="utf-8")
    with pytest.raises(NotConnected, match="没法在"):
        after_connecting(LibTV(tmp_path / "connect", fake.transport, fake.clock), fake)


def test_status_and_the_start_button_agree_when_the_new_token_cannot_be_saved(studio, fake, monkeypatch):
    run(connect(studio.app.state.libtv, fake))
    fake.now += TOKEN_LASTS_SECONDS

    def full_disk(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("app.connect.grants.os.replace", full_disk)
    status = studio.get(API).json()
    assert (status["connected"], status["usable"]) == (True, False) and "存不进" in status["message"]
    assert studio.post(f"{API}/start").status_code == 409
    assert studio.post(f"{API}/disconnect").status_code == 200  # 断得开，就不会卡在中间
    assert studio.post(f"{API}/start").status_code == 200


def test_a_broken_file_counts_as_not_connected(libtv, fake, tmp_path):
    after_connecting(libtv, fake)
    (tmp_path / "connect" / "libtv.json").write_text('{"client_id": "写到一', encoding="utf-8")
    assert libtv.connected is False


# ---- 续期 ----


def test_calls_that_arrive_together_renew_only_once(libtv, fake):
    async def together():
        return await asyncio.gather(*(libtv.call("echo", {"n": n}) for n in range(5)))

    answers = after_connecting(libtv, fake, lambda: wait_seconds(fake, TOKEN_LASTS_SECONDS), together)
    assert answers == [{"n": n} for n in range(5)]
    assert fake.renewals == 1  # 续期令牌多用一次，整份授权就没了


def wait_seconds(fake: FakeLibTV, seconds: float) -> None:
    fake.now += seconds


@pytest.mark.parametrize("met_before", [False, True])  # 握手的时候被拒，或者握过手了、调工具的时候才被拒
def test_a_token_refused_early_is_renewed_and_the_tool_runs_once(libtv, fake, met_before):
    answer = after_connecting(
        libtv, fake,
        lambda: libtv.call("doctor", {}) if met_before else None,
        lambda: fake.access_tokens.clear(),  # 没到时间，LibTV 自己先不认了
        lambda: libtv.call("echo", {"n": 1}),
    )
    assert answer == {"n": 1} and fake.renewals == 1
    assert fake.ran.count(("echo", {"n": 1})) == 1


def test_giving_up_halfway_does_not_lose_the_new_token(libtv, fake):
    """查进度最多等 30 秒就取消。正好取消在续期途中，新令牌也要存下来。"""

    async def scenario():
        await connect(libtv, fake)
        fake.now += TOKEN_LASTS_SECONDS
        renewed, let_go = asyncio.Event(), asyncio.Event()

        async def slow_answer(request, respond):
            answer = await respond(request)
            if request.url.path == "/token":
                renewed.set()  # LibTV 已经换了新的，旧的作废了，回音还在路上
                await let_go.wait()
            return answer

        fake.meddle = slow_answer
        waiting = asyncio.create_task(libtv.call("echo", {}))
        await renewed.wait()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        let_go.set()
        return await libtv.call("echo", {"n": 1})

    assert run(scenario()) == {"n": 1}
    assert fake.renewals == 1 and libtv.connected


def test_closing_the_studio_waits_for_a_renewal_in_progress(libtv, fake, tmp_path):
    async def scenario():
        await connect(libtv, fake)
        fake.now += TOKEN_LASTS_SECONDS
        renewed = asyncio.Event()

        async def slow_answer(request, respond):
            answer = await respond(request)
            if request.url.path == "/token":
                renewed.set()
                await asyncio.sleep(0.05)
            return answer

        fake.meddle = slow_answer
        waiting = asyncio.create_task(libtv.call("echo", {}))
        await renewed.wait()
        waiting.cancel()
        await libtv.close()

    run(scenario())
    fake.meddle = None
    reopened = LibTV(tmp_path / "connect", fake.transport, fake.clock)
    assert run(reopened.call("echo", {"n": 1})) == {"n": 1}
    assert fake.renewals == 1


def test_network_down_while_renewing_keeps_the_grant(libtv, fake):
    async def scenario():
        await connect(libtv, fake)
        fake.now += TOKEN_LASTS_SECONDS
        fake.meddle = unreachable
        with pytest.raises(NotSent):  # 工具没调出去，等网好了再来就行，不用让人重新连
            await libtv.call("echo", {})
        fake.meddle = None
        return await libtv.call("echo", {"n": 1})

    assert run(scenario()) == {"n": 1}


@pytest.mark.parametrize("where", ["/token", "/.well-known/oauth-authorization-server"])
@pytest.mark.parametrize("answer", [
    httpx.Response(200, text="<html>防火墙的验证页</html>"),
    httpx.Response(405, text="<html>防火墙拦了一下</html>"),
    httpx.Response(429, json={"error": "too_many_requests"}),
    httpx.Response(503, json={"error": "server_error"}),
])
def test_something_in_the_way_of_a_renewal_does_not_cost_the_grant(libtv, fake, tmp_path, where, answer):
    async def blocked(request, respond):
        return answer if request.url.path == where else await respond(request)

    after_connecting(libtv, fake, lambda: wait_seconds(fake, TOKEN_LASTS_SECONDS))
    restarted = LibTV(tmp_path / "connect", fake.transport, fake.clock)  # 重启过：它的几个网址也要重新问
    fake.meddle = blocked
    with pytest.raises(NotSent):
        run(restarted.call("echo", {}))
    fake.meddle = None
    assert run(restarted.call("echo", {"n": 1})) == {"n": 1}


def test_when_libtv_will_not_renew_the_user_has_to_connect_again(libtv, fake):
    after_connecting(libtv, fake, lambda: fake.refresh_tokens.clear(), lambda: wait_seconds(fake, TOKEN_LASTS_SECONDS))
    with pytest.raises(NotConnected, match="invalid_grant") as caught:
        run(libtv.call("echo", {}))
    assert "原话" not in str(caught.value)  # 只说错误码，不带对方的原话
    assert libtv.connected is False and fake.ran == []


def test_a_new_token_refused_too_is_libtvs_trouble_and_the_grant_is_kept(studio, fake):
    async def accepts_nobody(request, respond):
        return httpx.Response(401) if request.url.path == "/mcp" else await respond(request)

    libtv = studio.app.state.libtv
    run(connect(libtv, fake))
    fake.meddle = accepts_nobody
    with pytest.raises(NotSent):
        run(libtv.call("echo", {}))
    assert fake.renewals == 1 and fake.ran == []  # 只续一次就停，不来回换
    status = studio.get(API).json()
    assert (status["connected"], status["usable"]) == (True, False) and "断开重新连" in status["message"]
    fake.meddle = None  # 它好了，我们这边什么都不用做
    assert run(libtv.call("echo", {"n": 1})) == {"n": 1}


def test_two_studios_sharing_one_folder_do_not_break_each_other(fake, tmp_path):
    mine, other = (LibTV(tmp_path, fake.transport, fake.clock) for _ in range(2))

    async def scenario():
        await connect(mine, fake)
        assert other.connected  # 一边连上，另一边不用重启就知道
        fake.now += TOKEN_LASTS_SECONDS
        await asyncio.gather(mine.call("echo", {"n": 1}), other.call("echo", {"n": 2}))
        assert fake.renewals == 1
        await other.disconnect()
        assert not mine.connected

    run(scenario())


def test_a_lock_left_behind_by_a_dead_program_is_cleared(fake, libtv, tmp_path):
    folder = tmp_path / "connect"
    folder.mkdir()
    lock = folder / "libtv.lock"
    lock.touch()
    long_ago = time.time() - LOCK_STALE_SECONDS - 1
    os.utime(lock, (long_ago, long_ago))
    after_connecting(libtv, fake)
    assert libtv.connected and not lock.exists()


# ---- 调工具：能不能再发一次 ----


@pytest.mark.parametrize("trouble", [
    httpx.ReadError("断了"), httpx.RemoteProtocolError("没回话就挂了"), httpx.ReadTimeout("太久"), 500, 502, 504,
])
def test_a_lost_answer_is_uncertain_and_never_sent_again(libtv, fake, trouble):
    async def lose_the_answer(request, respond):
        answer = await respond(request)
        if rpc_method(request) != "tools/call":
            return answer
        if isinstance(trouble, int):
            return httpx.Response(trouble, text="upstream error")
        raise trouble

    after_connecting(libtv, fake)
    fake.meddle = lose_the_answer
    with pytest.raises(CallUncertain):
        run(libtv.call("echo", {"扣积分": True}))
    assert len(fake.ran) == 1


def test_a_stream_that_only_sends_heartbeats_does_not_wait_forever(libtv, fake, monkeypatch):
    async def heartbeats():
        while True:
            yield b": ping\r\n\r\n"
            await asyncio.sleep(0.01)

    async def never_answers(request, respond):
        answer = await respond(request)
        if rpc_method(request) != "tools/call":
            return answer
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=heartbeats())

    after_connecting(libtv, fake)
    fake.meddle = never_answers
    monkeypatch.setattr(mcp, "ANSWER_SECONDS", 0.2)
    with pytest.raises(CallUncertain, match="没有结果"):
        run(libtv.call("echo", {}))


def test_a_stream_that_ends_without_a_result_is_uncertain(libtv, fake):
    async def cut_off(request, respond):
        answer = await respond(request)
        if rpc_method(request) != "tools/call":
            return answer
        progress = b'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1}}\n\n'
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=progress + b'data: {"jsonrpc"')

    after_connecting(libtv, fake)
    fake.meddle = cut_off
    with pytest.raises(CallUncertain, match="没给结果"):
        run(libtv.call("echo", {}))
    assert len(fake.ran) == 1


@pytest.mark.parametrize("trouble", [httpx.ConnectError("没有网"), httpx.ConnectTimeout("连太久"), httpx.ProxyError("代理不让过")])
def test_when_it_never_left_it_is_safe_to_try_again(libtv, fake, trouble):
    async def cannot_connect(request, respond):
        raise trouble

    after_connecting(libtv, fake)
    fake.meddle = cannot_connect
    with pytest.raises(NotSent) as caught:
        run(libtv.call("echo", {}))
    assert isinstance(caught.value, ToolFailed) and caught.value.retryable is True
    assert fake.ran == []


def test_a_handshake_that_got_lost_means_the_tool_never_ran(libtv, fake):
    async def lose_the_handshake(request, respond):
        if rpc_method(request) == "initialize":
            raise httpx.ReadError("断了")
        return await respond(request)

    after_connecting(libtv, fake)
    fake.meddle = lose_the_handshake
    with pytest.raises(NotSent, match="握手"):
        run(libtv.call("echo", {}))


@pytest.mark.parametrize("status", [404, 400])  # 协议规定 404，官方 SDK 的老版本回 400
def test_an_expired_session_shakes_hands_again_and_the_tool_runs_once(libtv, fake, status):
    async def old_wording(request, respond):
        answer = await respond(request)
        if answer.status_code == 404:
            return httpx.Response(status, text="Bad Request: No valid session ID provided")
        return answer

    fake.meddle = old_wording
    answer = after_connecting(
        libtv, fake,
        lambda: libtv.call("echo", {"n": 1}),
        lambda: fake.sessions.clear(),  # LibTV 重启了一次
        lambda: libtv.call("echo", {"n": 2}),
    )
    assert answer == {"n": 2} and fake.ran == [("echo", {"n": 1}), ("echo", {"n": 2})]
    assert [rpc_method(request) for request in fake.requests].count("initialize") == 2


def test_a_session_that_is_never_accepted_stops_after_two_tries(libtv, fake):
    async def forgetful(request, respond):
        answer = await respond(request)
        return httpx.Response(404) if rpc_method(request) == "tools/call" else answer

    after_connecting(libtv, fake)
    fake.meddle = forgetful
    with pytest.raises(NotSent, match="两次"):
        run(libtv.call("echo", {}))
    assert [rpc_method(request) for request in fake.requests].count("tools/call") == 2


def test_calls_that_arrive_together_shake_hands_only_once(libtv, fake):
    async def together():
        await asyncio.gather(*(libtv.call("echo", {"n": n}) for n in range(5)))

    after_connecting(libtv, fake, together)
    assert [rpc_method(request) for request in fake.requests].count("initialize") == 1


def test_one_http_client_is_shared_until_it_cannot_connect():
    """造一个客户端要半秒，还会卡住整个后端，所以共用；连不上就换新的，好重读一遍代理设置。"""

    async def scenario():
        line = Line(httpx.MockTransport(lambda request: httpx.Response(200)))
        async with line.use() as first:
            pass
        with pytest.raises(httpx.ReadError):
            async with line.use() as second:
                raise httpx.ReadError("断了")
        with pytest.raises(httpx.ConnectError):
            async with line.use() as third:
                raise httpx.ConnectError("没有网")
        async with line.use() as fourth:
            assert not third.is_closed  # 别的调用可能还在上面等结果
        await line.close()
        assert fourth.is_closed
        return first is second is third, third is fourth

    assert run(scenario()) == (True, False)


# ---- 调工具：读懂回话 ----


@pytest.mark.parametrize("piece", [1, 2, 7, 64, 100_000])
def test_a_streamed_answer_can_be_cut_anywhere(libtv, fake, piece):
    """每段只推几个字节：会断在半个汉字、\\r\\n 中间。里面还混着 U+2028 和 U+0085，它们不是换行。"""
    fake.sse_piece = piece
    given = {"提示词": "橘猫\u2028跳上窗台\u0085看雪", "第二行": "a\nb\r\nc"}
    assert after_connecting(libtv, fake, lambda: libtv.call("echo", given)) == given


@pytest.mark.parametrize("keeps_going", [False, True])
def test_the_rest_of_the_stream_is_read_but_not_waited_for(libtv, fake, monkeypatch, keeps_going):
    """读到收尾，连接才能留着接着用。对方给了答案却一直不挂断，也不能陪着它等。"""
    monkeypatch.setattr(mcp, "TAIL_SECONDS", 0.05)
    finished = []

    async def answer_then_linger(request, respond):
        answer = await respond(request)
        if rpc_method(request) != "tools/call":
            return answer

        async def stream():
            yield b"data: " + answer.content + b"\n\n"
            while keeps_going:
                yield b": ping\n\n"
                await asyncio.sleep(0.01)
            finished.append(True)

        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=stream())

    after_connecting(libtv, fake)
    fake.meddle = answer_then_linger
    assert run(libtv.call("echo", {"n": 1})) == {"n": 1}
    assert finished == ([] if keeps_going else [True])


@pytest.mark.parametrize("said, read", [
    ('{"nodeId": "v-1"}', {"nodeId": "v-1"}),
    ("画好了", {"text": "画好了"}),
    ("[1, 2]", {"text": "[1, 2]"}),
    ("", {"text": ""}),
])
def test_text_answers_are_read_as_json_when_they_are_json(libtv, fake, said, read):
    fake.tools["say"] = lambda _: said
    assert after_connecting(libtv, fake, lambda: libtv.call("say", {})) == read


@pytest.mark.parametrize("content", [None, 7, "好了", {"type": "text"}, [None, 7]])
def test_an_answer_in_an_odd_shape_is_empty_not_a_crash(libtv, fake, content):
    async def odd(request, respond):
        if rpc_method(request) != "tools/call":
            return await respond(request)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": json.loads(request.content)["id"], "result": {"content": content}})

    after_connecting(libtv, fake)
    fake.meddle = odd
    assert run(libtv.call("echo", {})) == {"text": ""}


@pytest.mark.parametrize("said, retryable", [
    ("PROJECT_WRITE_BUSY: Another write is still running. Retry shortly with the same idempotencyKey.", True),
    ("SNAPSHOT_REVISION_MISMATCH: read the project again", True),
    ("NODE_VALIDATION_FAILED: Media reference is not connected", False),
    ("INSUFFICIENT_CREDITS: not enough credits", False),
])
def test_tool_errors_keep_libtvs_own_words(libtv, fake, said, retryable):
    def refuse(_):
        raise ToolError(said)

    fake.tools["create_node"] = refuse
    with pytest.raises(ToolFailed) as caught:
        after_connecting(libtv, fake, lambda: libtv.call("create_node", {}))
    assert str(caught.value) == f"Error executing tool create_node: {said}"
    assert caught.value.retryable is retryable


@pytest.mark.parametrize("answer, retryable", [
    (httpx.Response(200, json={"jsonrpc": "2.0", "id": 0, "error": {"code": -32602, "message": "Unknown tool"}}), False),
    (httpx.Response(200, json={"jsonrpc": "2.0", "id": 0, "error": {"code": -32603, "message": "Internal error"}}), True),
    (httpx.Response(403, json={"error": "insufficient_scope"}), False),
    (httpx.Response(429, text="slow down"), True),
])
def test_a_plain_refusal_says_whether_trying_later_helps(libtv, fake, answer, retryable):
    async def refuse(request, respond):
        if rpc_method(request) != "tools/call":
            return await respond(request)
        if answer.status_code != 200:
            return answer
        return httpx.Response(200, json=json.loads(answer.content) | {"id": json.loads(request.content)["id"]})

    after_connecting(libtv, fake)
    fake.meddle = refuse
    with pytest.raises(ToolFailed) as caught:
        run(libtv.call("echo", {}))
    assert caught.value.retryable is retryable and not isinstance(caught.value, NotSent)


def test_the_tool_list_comes_in_pages(libtv, fake):
    fake.tools["create_node"] = lambda _: {}
    tools = after_connecting(libtv, fake, libtv.tools)
    assert [tool["name"] for tool in tools] == ["create_node", "doctor", "echo"]


# ---- 页面上看到的状态 ----


def test_status_says_the_balance_is_unknown_and_gives_no_account_details(studio, fake):
    before = studio.get(API).json()
    assert (before["connected"], before["usable"], before["credits"]) == (False, False, None)
    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    after = studio.get(API)
    assert after.json()["credits"] is None and "积分管理" in after.json()["credits_note"]
    assert "某个昵称" not in after.text and "10086" not in after.text


def test_status_when_libtv_is_not_taking_new_work(studio, fake):
    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    fake.tools["doctor"] = lambda _: {"status": "ready", "executionAdmission": {"canvasRun": False}}
    status = studio.get(API).json()
    assert (status["connected"], status["usable"]) == (True, False) and "不接新的生成" in status["message"]


def test_status_when_libtv_cannot_be_reached(studio, fake):
    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    fake.meddle = unreachable
    status = studio.get(API).json()
    assert (status["connected"], status["usable"]) == (True, False) and "授权还在" in status["message"]


def test_status_notices_that_the_grant_was_taken_back(studio, fake):
    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    fake.access_tokens.clear(), fake.refresh_tokens.clear()  # 用户在 LibTV 那边把授权收回了
    status = studio.get(API).json()
    assert status["connected"] is False and "重新连" in status["message"]
    assert studio.post(f"{API}/start").status_code == 200


def test_disconnect_always_clears_this_computer(studio, fake, tmp_path):
    assert "本来就没连" in studio.post(f"{API}/disconnect").json()["message"]
    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    fake.meddle = unreachable
    said = studio.post(f"{API}/disconnect").json()
    assert "没能请 LibTV 作废" in said["message"]
    assert list((tmp_path / "connect").iterdir()) == []


# ---- 只认本机，不漏令牌 ----


@pytest.mark.parametrize("action", ["start", "disconnect"])
@pytest.mark.parametrize("headers", [
    {"Origin": "https://example.org"}, {"Origin": "http://127.0.0.1:8766"}, {"Sec-Fetch-Site": "cross-site"}, {"Host": "example.org"},
])
def test_other_sites_cannot_press_the_buttons(studio, fake, action, headers):
    assert studio.post(f"{API}/{action}", headers=headers).status_code == 403
    assert fake.requests == []


def test_coming_back_from_libtv_is_allowed_though_it_is_another_site(studio, fake):
    back = fake.agree(studio.post(f"{API}/start").json()["url"])
    assert studio.get(back, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200
    assert studio.get(back, headers={"Host": "example.org"}).status_code == 403


def test_secrets_never_reach_the_page_the_log_or_an_error(studio, fake, caplog):
    caplog.set_level(logging.DEBUG)
    libtv = studio.app.state.libtv
    seen = []

    def visit(method: str, path: str) -> httpx.Response:
        answer = studio.request(method, path)
        seen.append(answer.text + str(answer.headers))
        return answer

    visit("GET", API)
    back = fake.agree(visit("POST", f"{API}/start").json()["url"])
    visit("GET", back.replace("state=", "state=x"))
    visit("GET", back)
    visit("GET", back)
    visit("GET", API)
    fake.now += TOKEN_LASTS_SECONDS
    run(libtv.call("echo", {}))
    fake.now += TOKEN_LASTS_SECONDS
    fake.refresh_tokens.clear()
    visit("GET", API)
    with pytest.raises(NotConnected) as caught:
        run(libtv.call("echo", {}))
    seen.append(repr(caught.value))
    visit("GET", fake.agree(visit("POST", f"{API}/start").json()["url"]))
    visit("POST", f"{API}/disconnect")

    # 测试客户端扮的是浏览器，它自己会记下访问过的网址，不算平台的日志
    log = "\n".join(record.getMessage() for record in caplog.records if HERE not in record.getMessage())
    assert "mcp.liblib.tv/token" in log  # 确实记到了日志，不是什么都没抓着
    assert {secret.split("-")[0] for secret in fake.issued} >= {"code", "access", "refresh"} and len(fake.issued) >= 8
    for secret in fake.issued:
        assert secret not in log and not any(secret in text for text in seen)


def test_a_gateway_that_echoes_our_headers_does_not_put_the_token_on_the_page(studio, fake):
    async def echo(request, respond):
        if rpc_method(request) != "tools/call":
            return await respond(request)
        return httpx.Response(403, text=f"blocked, headers were: {dict(request.headers)}")

    studio.get(fake.agree(studio.post(f"{API}/start").json()["url"]))
    fake.meddle = echo
    said = studio.get(API).json()["message"]
    assert "headers were" in said and "（令牌）" in said
    assert not any(secret in said for secret in fake.issued)


def test_the_access_log_does_not_get_the_one_time_code(fake, tmp_path):
    """uvicorn 在开始回话时才写访问日志，写的是当时的 query_string：这时候它应该已经空了。"""
    app, logged = studio_with(fake, tmp_path), []

    async def like_uvicorn(scope, receive, send):
        async def send_and_log(message):
            if message["type"] == "http.response.start":
                logged.append((scope["path"], scope["query_string"]))
            await send(message)

        await app(scope, receive, send_and_log)

    client = TestClient(like_uvicorn, base_url=HERE)
    back = fake.agree(client.post(f"{API}/start").json()["url"])
    assert client.get(back).status_code == 200
    assert logged[-1] == (f"{API}/callback", b"")


def test_printing_a_grant_does_not_show_the_tokens():
    assert "secret" not in repr(Grant("client-1", "secret-access", "secret-refresh", 1.0))


def test_login_failed_is_readable_on_its_own(libtv, fake):
    with pytest.raises(LoginFailed, match="不是从这个泡泡片场点开的"):
        run(libtv.finish("没见过的 state", "某个授权码", ""))
