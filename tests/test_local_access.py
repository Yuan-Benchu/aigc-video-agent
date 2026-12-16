"""只测试本机页面的请求边界，不加载项目配置或生成接口。"""

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.local_access import LocalAccessMiddleware


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(LocalAccessMiddleware)

    @app.api_route("/", methods=["GET", "POST", "PUT", "DELETE"])
    async def local_page():
        return "ok"

    @app.get("/stream")
    async def stream():
        return StreamingResponse(iter(["data: ok\n\n"]), media_type="text/event-stream")

    with TestClient(app) as http:
        yield http


@pytest.mark.parametrize("base", [
    "http://127.0.0.1:8000", "http://localhost", "http://localhost:38231", "http://[::1]:8080",
])
def test_same_origin_and_command_line(client, base):
    assert client.post(base + "/").status_code == 200
    headers = {"Origin": base, "Sec-Fetch-Site": "same-origin"}
    assert client.post(base + "/", headers=headers).status_code == 200
    stream = client.get(base + "/stream", headers=headers)
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert stream.text == "data: ok\n\n"


def test_testclient_and_framing(client):
    assert client.post("/").status_code == 200
    assert client.post("http://localhost/", headers={"Origin": "http://localhost:80"}).status_code == 200
    page = client.get("/")
    assert page.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]


@pytest.mark.parametrize("host", ["example.org", "localhost.invalid", "localhost:99999", "testserver"])
def test_only_local_hosts(client, host):
    assert client.get("http://localhost/", headers={"Host": host}).status_code == 403


@pytest.mark.parametrize("method,headers", [
    ("POST", {"Origin": "https://example.org"}),
    ("POST", {"Origin": "http://localhost:8001"}),
    ("POST", {"Origin": "https://localhost:8000"}),
    ("POST", {"Origin": "null"}),
    ("PUT", {"Sec-Fetch-Site": "cross-site"}),
    ("DELETE", {"Sec-Fetch-Site": "same-site"}),
])
def test_writes_require_same_origin(client, method, headers):
    assert client.request(method, "http://localhost:8000/", headers=headers).status_code == 403
