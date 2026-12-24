"""改现成的片子：切开以后逐段认字，看该换哪一段。不联网；视频是现画的，认字程序是假的（看画面是冷是暖回不同的字）。"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.evaluation_helpers import box
from tests.test_recut import upload
from tests.test_storyboard_film import COLD, WARM, scene, write_clip, write_two_shot_clip


@pytest.fixture
def studio(tmp_path):
    """暖色画面上写着「净白洗衣液」，冷色画面上写着「净白洗农液」。read_count 数一共认了几帧。"""
    with TestClient(create_app(Settings(data_dir=tmp_path / "data", poll_interval_seconds=0.1, task_deadline_seconds=60.0))) as client:
        client.read_count = 0

        def read(frame):
            client.read_count += 1
            blue, _, red = frame.reshape(-1, 3).mean(axis=0)
            return [box("净白洗衣液" if red > blue else "净白洗农液")]

        client.app.state.ocr_engine = read
        yield client


def split(client, film) -> str:
    return client.post("/api/recuts", files=upload(film)).json()["recut"]["id"]


def test_the_bad_part_is_found_and_checked_again_after_it_is_replaced(studio, tmp_path):
    recut_id = split(studio, write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30))  # 暖色 1.5 秒，冷色 1 秒

    def look(**form) -> dict:
        return studio.post(f"/api/recuts/{recut_id}/texts", data=form).json()["texts"]

    assert look(again=True) == {"expected": [], "shots": [], "never_seen": []} and studio.read_count == 0  # 没填该有的字，就不认

    texts = look(expected_text="净白洗衣液，全场五折,净白洗衣液,，！")

    assert texts["expected"] == ["净白洗衣液", "全场五折"]  # 重复的、只有标点的去掉
    assert texts["never_seen"] == ["全场五折"]
    first, second = texts["shots"]
    assert (first["shot"], first["texts"][0]["wrong_from"]) == (1, None)
    assert (second["shot"], second["texts"][0]["wrong_from"], second["texts"][0]["observed"]) == (2, 0.0, "净白洗农液")

    read_before = studio.read_count
    assert look(again=True) == texts and studio.read_count == read_before  # 刷新页面回来：照上次填的，认过的不重认

    new_part = write_clip(tmp_path / "new.mp4", scene(WARM, brightness=160), frames=20, fps=30)
    studio.post(f"/api/recuts/{recut_id}/shots/2", files=upload(new_part))

    assert [shot["texts"][0]["wrong_from"] for shot in look(again=True)["shots"]] == [None, None]
    assert studio.read_count == read_before + 16  # 只认了新换上来的那一段
    assert look(expected_text="")["shots"] == [] and look(again=True)["expected"] == []  # 把字清空，就都不标了


def test_two_requests_at_once_read_each_part_only_once(studio, tmp_path):
    """接连换两段，两次请求会撞在一起：同一段也只认一遍，两边拿到的一样。"""
    recut_id, quick = split(studio, write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)), studio.app.state.ocr_engine
    studio.app.state.ocr_engine = lambda frame: time.sleep(0.005) or quick(frame)  # 慢一点，才撞得上

    def ask(_) -> dict:
        return studio.post(f"/api/recuts/{recut_id}/texts", data={"expected_text": "净白洗衣液"}).json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(ask, range(2))

    assert first == second and studio.read_count == 2 * 16


def test_parts_are_read_from_the_original_film(studio, tmp_path):
    """没换过的段从原片里拿：切出来的小文件没了也照样认。以前的版本切的没记帧率，也认得了。"""
    recut_id = split(studio, write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30))
    folder = tmp_path / "data" / "files" / f"recut_{recut_id}"
    for small in folder.glob("shot_*.mp4"):
        small.unlink()
    record = json.loads((folder / "recut.json").read_text(encoding="utf-8"))
    for shot in record["shots"]:
        del shot["fps"]
    (folder / "recut.json").write_text(json.dumps(record), encoding="utf-8")

    parts = studio.post(f"/api/recuts/{recut_id}/texts", data={"expected_text": "净白洗衣液"}).json()["texts"]["shots"]

    assert [part["texts"][0]["wrong_from"] for part in parts] == [None, 0.0]


def test_texts_of_an_unknown_recut_are_not_found(studio):
    for odd in ("0" * 32, "not-an-id"):
        assert studio.post(f"/api/recuts/{odd}/texts", data={"expected_text": "赤壁"}).status_code == 404


def test_the_numbers_in_the_docs_come_out_the_same_from_the_saved_readings():
    """docs/text_ladder/parts.json 里存着每一帧读到的框。规矩改了而成绩没重算，这一条会报。"""
    from scripts import validate_part_texts as exam

    saved = json.loads(exam.READINGS.read_text(encoding="utf-8"))
    assert exam.score(saved["films"]) == saved["summary"]
