"""页面上的「改一条现成片子中间的一段」：传上来切开、换一段、接回去。不联网，视频是测试里现画的。"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.test_storyboard_film import COLD, WARM, frames_of, scene, write_clip, write_two_shot_clip


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path / "data", poll_interval_seconds=0.1, task_deadline_seconds=60.0))) as test_client:
        yield test_client


def upload(path: Path) -> dict:
    return {"video": (path.name, path.read_bytes(), "video/mp4")}


def test_a_film_is_split_one_part_is_replaced_and_the_parts_are_joined_again(client, tmp_path):
    film = write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)  # 暖色 1.5 秒，冷色 1 秒

    recut = client.post("/api/recuts", files=upload(film)).json()["recut"]

    assert [(shot["shot"], shot["start_seconds"], shot["seconds"], shot["replaced"]) for shot in recut["shots"]] == [(1, 0.0, 1.5, False), (2, 1.5, 1.0, False)]
    assert recut["film"] is None and recut["source_name"] == "two.mp4"
    [join] = recut["joins"]
    assert not join["passed"] and join["words"].startswith("第 1 段接第 2 段：")  # 暖色接冷色，本来就是切镜头
    first_frame = client.get(recut["shots"][1]["first_frame_url"])
    assert first_frame.status_code == 200 and first_frame.headers["content-type"] == "image/png"
    assert client.get(recut["shots"][0]["url"]).status_code == 200

    # 第二段换成一段暖色的：接得上了
    new_part = write_clip(tmp_path / "new.mp4", scene(WARM, brightness=160), frames=20, fps=30)
    recut = client.post(f"/api/recuts/{recut['id']}/shots/2", files=upload(new_part)).json()["recut"]

    assert [shot["replaced"] for shot in recut["shots"]] == [False, True]
    assert recut["joins"][0]["passed"]
    assert client.get(recut["shots"][1]["current_url"]).content == new_part.read_bytes()  # 页面上放的是换上去的那一段
    assert recut["shots"][1]["plays_in_browser"] and recut["shots"][0]["current_url"].startswith(recut["shots"][0]["url"])

    recut = client.post(f"/api/recuts/{recut['id']}/film").json()["recut"]

    assert (recut["film"]["parts"], recut["film"]["frames"], recut["film"]["replaced"]) == (2, 65, [2])  # 45 帧加新的 20 帧
    saved = tmp_path / "film.mp4"
    saved.write_bytes(client.get(recut["film"]["url"]).content)
    written = frames_of(saved)
    blue, green, red = written[-1][120, 160].astype(int)
    assert len(written) == 65 and red > blue  # 结尾已经是换上去的暖色那段
    assert client.get(f"/api/recuts/{recut['id']}").json()["recut"] == recut  # 刷新页面回来还是这个样子


def test_what_is_not_a_usable_video_is_refused_and_leaves_nothing_behind(client, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    text = tmp_path / "notes.txt"
    text.write_text("hello", encoding="utf-8")
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")

    assert client.post("/api/recuts", files=upload(broken)).status_code == 400
    assert client.post("/api/recuts", files=upload(text)).status_code == 400
    assert client.post("/api/recuts", files=upload(empty)).status_code == 400
    assert not list((tmp_path / "data" / "files").glob("recut_*"))

    film = write_two_shot_clip(tmp_path / "two.mp4", first_frames=30, second_frames=30)
    recut = client.post("/api/recuts", files=upload(film)).json()["recut"]
    assert client.post(f"/api/recuts/{recut['id']}/shots/2", files=upload(broken)).status_code == 400
    assert client.post(f"/api/recuts/{recut['id']}/shots/9", files=upload(film)).status_code == 404
    assert [shot["replaced"] for shot in client.get(f"/api/recuts/{recut['id']}").json()["recut"]["shots"]] == [False, False]


def test_an_unknown_or_odd_looking_id_is_not_found(client):
    assert client.get("/api/recuts/" + "0" * 32).status_code == 404
    assert client.get("/api/recuts/..").status_code == 404
    assert client.post("/api/recuts/not-an-id/film").status_code == 404


def test_a_film_with_no_cut_is_one_part_and_cannot_be_joined(client, tmp_path):
    one = write_clip(tmp_path / "one.mp4", scene(COLD), frames=20, fps=30)

    recut = client.post("/api/recuts", files=upload(one)).json()["recut"]
    joined = client.post(f"/api/recuts/{recut['id']}/film")

    assert len(recut["shots"]) == 1 and recut["joins"] == []
    assert joined.status_code == 400 and "至少要有两段" in joined.json()["detail"]
