"""正式平台真的装上了连接 LibTV 的几个接口；存授权的文件夹能换；走查用的假 LibTV 能顶上；关平台时会收尾。细节在 test_connect.py。"""

from __future__ import annotations

import asyncio
from urllib.parse import parse_qs, urlsplit

import httpx
from fastapi.testclient import TestClient

from app import main
from app.config import Settings, load_settings
from app.connect.libtv import MCP_URL, LibTV
from app.main import create_app
from app.providers.libtv import LIBTV_MODELS
from scripts import check_env
from scripts.fake_libtv import fake_app

FAKE = "http://127.0.0.1:8799"


def settings_for(tmp_path, **more) -> Settings:
    return Settings(data_dir=tmp_path / "data", poll_interval_seconds=0.1, task_deadline_seconds=60.0, **more)


def test_the_studio_serves_the_connection_to_this_computer_only(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        assert client.get("/api/connect/libtv").json()["connected"] is False
        assert isinstance(client.app.state.libtv, LibTV)
        assert client.post("/api/connect/libtv/start", headers={"Origin": "https://example.org"}).status_code == 403


def test_the_grant_is_kept_in_the_data_folder_unless_told_otherwise(tmp_path, monkeypatch):
    for settings, folder in (
        (settings_for(tmp_path), tmp_path / "data" / "connect"),
        (settings_for(tmp_path, connect_dir=tmp_path / "shared"), tmp_path / "shared"),
    ):
        folder.mkdir(parents=True)
        (folder / "libtv.json").write_text(
            '{"client_id": "c", "access_token": "a", "refresh_token": "r", "expires_at": 0}', encoding="utf-8"
        )
        with TestClient(create_app(settings)) as client:
            assert client.app.state.libtv.connected
        (folder / "libtv.json").unlink()
    monkeypatch.setenv("CONNECT_DIR", str(tmp_path / "shared"))
    assert load_settings().connect_dir == tmp_path / "shared"
    monkeypatch.setenv("CONNECT_DIR", " ")
    assert load_settings().connect_dir is None


def test_the_check_script_sees_the_connection_and_prints_no_token(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_env, "load_settings", lambda: settings_for(tmp_path))
    said = []
    for connected in (False, True):
        if connected:
            folder = tmp_path / "data" / "connect"
            folder.mkdir(parents=True)
            (folder / "libtv.json").write_text(
                '{"client_id": "c", "access_token": "secret-a", "refresh_token": "secret-r", "expires_at": 0}', encoding="utf-8"
            )
        check_env.main()
        said.append([line for line in capsys.readouterr().out.splitlines() if "LibTV" in line])
    assert len(said[0]) == len(LIBTV_MODELS) and all(line.endswith("：先连接 LibTV") for line in said[0])
    assert all(line.endswith("：能用") for line in said[1]) and "secret" not in "".join(said[1])


def test_it_talks_to_the_real_libtv_unless_pointed_at_the_fake_one(tmp_path, monkeypatch):
    asked = []

    class Noted(LibTV):
        def __init__(self, folder, url):
            asked.append(url)
            super().__init__(folder, url=url)

    monkeypatch.setattr(main, "LibTV", Noted)
    for address in ("", f"{FAKE}/mcp"):
        monkeypatch.setenv("LIBTV_MCP_URL", address)
        create_app(settings_for(tmp_path, libtv_url=load_settings().libtv_url))
    assert asked == [MCP_URL, f"{FAKE}/mcp"]


class OnlyTheFakeOne(httpx.ASGITransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(f"{FAKE}/"), f"指到假的了，还去连 {request.url}"
        return await super().handle_async_request(request)


def test_the_fake_one_connects_and_answers(tmp_path):
    """scripts/fake_libtv.py：页面走查靠它，它要是坏了，在这里先看出来。它开在本机，走的是 http。"""
    network = OnlyTheFakeOne(app=fake_app(FAKE, b"clip", "webm"))
    real_grant = tmp_path / "libtv.json"
    real_grant.write_text('{"client_id": "c", "access_token": "真的", "refresh_token": "r", "expires_at": 0}', encoding="utf-8")
    before = real_grant.read_bytes()

    async def scene() -> dict:
        libtv = LibTV(tmp_path, network, url=f"{FAKE}/mcp")
        assert not libtv.connected  # 真的那份授权在，也不拿去给假的看
        asked = await libtv.start(["http://127.0.0.1:8765/api/connect/libtv/callback"])
        async with httpx.AsyncClient(transport=network) as browser:
            assert "泡泡片场" in (await browser.get(asked)).text
            back = await browser.get(asked.replace("/authorize?", "/agree?"))
        given = parse_qs(urlsplit(back.headers["location"]).query)
        await libtv.finish(given["state"][0], given["code"][0], "")
        status = await libtv.status()
        await libtv.disconnect()
        return status

    assert asyncio.run(scene())["usable"]
    assert real_grant.read_bytes() == before


def test_closing_the_studio_hangs_up(tmp_path, monkeypatch):
    closed = []

    async def close(self):
        closed.append(self)

    monkeypatch.setattr(LibTV, "close", close)
    with TestClient(create_app(settings_for(tmp_path))) as client:
        libtv = client.app.state.libtv
        assert closed == []
    assert closed == [libtv]
