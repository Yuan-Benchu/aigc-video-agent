"""页面上的「改一条现成片子中间的一段」：传上来切开、换一段、接回去。不联网，视频是测试里现画的。"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.records import read_json, write_json
from app.main import create_app
from app.storyboard import recut as recut_module
from app.storyboard.lossless import _ffmpeg
from tests.test_storyboard_film import (  # noqa: F401 —— ffmpeg 是 fixture，pytest 按名字找它
    COLD, WARM, beep, beeps_in, encode, ffmpeg, frames_of, same_frames, scene, write_clip, write_two_shot_clip,
)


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


def two_shots(program: str, path: Path, *keyframes: str) -> Path:
    """暖色 1.5 秒接冷色 1 秒，第 1 秒响一声。keyframes 说哪儿有关键帧（能单独解开的整帧）。"""
    drawn = write_two_shot_clip(path.with_suffix(".drawn.mp4"), first_frames=45, second_frames=30)
    _ffmpeg(program, "-i", drawn, "-f", "lavfi", "-i", beep(1.0, 3), "-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "0", *keyframes,
            "-c:a", "aac", "-shortest", path)
    return path


def send(client, address: str, path: Path | None = None, **form):
    return client.post(address, data=form, files=upload(path) if path else None)


def test_the_parts_nobody_replaced_come_back_untouched_with_their_sound(ffmpeg, client, tmp_path):  # noqa: F811
    source = two_shots(ffmpeg, tmp_path / "source.mp4", "-force_key_frames", "1.5")
    new_part = encode(ffmpeg, tmp_path / "new.mp4", "testsrc2=", look="s=320x240:r=30")

    recut = send(client, "/api/recuts", source).json()["recut"]
    assert recut["join_note"] == "" and [(shot["lossless"], shot["why"]) for shot in recut["shots"]] == [(True, ""), (True, "")]
    send(client, f"/api/recuts/{recut['id']}/shots/2", new_part)
    film = send(client, f"/api/recuts/{recut['id']}/film").json()["recut"]["film"]

    saved = tmp_path / "film.mp4"
    saved.write_bytes(client.get(film["url"]).content)
    assert same_frames(frames_of(saved), frames_of(source)[:45] + frames_of(new_part))
    assert (film["copied_frames"], film["frames"], film["has_audio"]) == (75, 75, True) and "一模一样" in film["words"]
    assert beeps_in(ffmpeg, saved) == pytest.approx([1.0], abs=0.013)


def test_a_part_that_cannot_be_cut_out_untouched_is_said_so_and_waits_for_a_yes(ffmpeg, client, tmp_path):  # noqa: F811
    source = two_shots(ffmpeg, tmp_path / "source.mp4", "-sc_threshold", "0", "-g", "999")  # 整条只有开头一个关键帧
    new_part = encode(ffmpeg, tmp_path / "new.mp4", "testsrc2=", look="s=320x240:r=30")
    recut = send(client, "/api/recuts", source).json()["recut"]
    root = f"/api/recuts/{recut['id']}"

    first, second = recut["shots"]
    assert first["lossless"] and first["url"]  # 从头开始的那一段切得出来
    assert not second["lossless"] and second["url"] is None and "不是关键帧" in second["why"]
    assert "source.mp4" in second["current_url"] and second["current_url"].endswith("#t=1.501,2.499")  # 页面上放原片里的这一秒
    assert client.get(second["first_frame_url"]).status_code == 200 and len(recut["joins"]) == 1

    send(client, f"{root}/shots/1", new_part)  # 换掉前一段，后一段就得从中间接起
    asks = send(client, f"{root}/film").json()["recut"]["asks"]
    assert "第 2 段：要从片子中间接起" in asks and "30 帧全都要重新编码" in asks
    assert client.get(root).json()["recut"]["film"] is None

    film = send(client, f"{root}/film", rewrite="true").json()["recut"]["film"]
    assert (film["parts"], film["frames"], film["copied_frames"]) == (2, 60, 30)  # 点了头，也只动切不开的那 30 帧


def test_a_new_first_part_of_another_size_is_the_only_one_redone(ffmpeg, client, tmp_path):  # noqa: F811
    source = two_shots(ffmpeg, tmp_path / "source.mp4", "-force_key_frames", "1.5")
    new_part = encode(ffmpeg, tmp_path / "new.mp4", "testsrc2=", look="s=160x160:r=30")
    root = f"/api/recuts/{send(client, '/api/recuts', source).json()['recut']['id']}"

    send(client, f"{root}/shots/1", new_part)
    asks = send(client, f"{root}/film").json()["recut"]["asks"]
    film = send(client, f"{root}/film", rewrite="true").json()["recut"]["film"]

    assert "第 1 段：规格不一样（尺寸 160×160，要 320×240）" in asks and "第 2 段" not in asks
    assert (film["width"], film["height"], film["copied_frames"], film["resized_parts"]) == (320, 240, 30, [1])


def test_a_recut_saved_by_the_old_version_still_opens_and_joins(client, tmp_path):
    source = write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)
    recut_id = send(client, "/api/recuts", source).json()["recut"]["id"]
    folder = tmp_path / "data" / "files" / f"recut_{recut_id}"
    state = read_json(folder / "recut.json")
    for number, shot in enumerate(state["shots"], start=1):  # 老版本没记这几样，每一段都有自己的文件
        for key in ("last_frame", "fps", "lossless", "why"):
            del shot[key]
        shot["file"] = f"shot_{number:02d}.mp4"
        (folder / shot["file"]).write_bytes(source.read_bytes())
    write_json(folder / "recut.json", state)

    recut = client.get(f"/api/recuts/{recut_id}").json()["recut"]
    joined = send(client, f"/api/recuts/{recut_id}/film", rewrite="true")

    assert len(recut["joins"]) == 1 and all("以前的版本切的" in shot["why"] for shot in recut["shots"])
    assert joined.status_code == 200 and joined.json()["recut"]["film"]["frames"] == 75


def test_the_page_is_told_when_there_is_no_ffmpeg(client, tmp_path):
    client.app.state.ffmpeg = None
    recut = send(client, "/api/recuts", write_clip(tmp_path / "one.mp4", scene(WARM), frames=10, fps=30)).json()["recut"]
    assert "会重新编码" in recut["join_note"] and "imageio-ffmpeg" in recut["join_note"]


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

    # 换好以后再给同一段传坏文件：之前换好的那段还在，这条改片记录照样打得开
    root = f"/api/recuts/{recut['id']}"
    good = client.post(f"{root}/shots/2", files=upload(film)).json()["recut"]["shots"][1]["current_url"]
    for bad in (broken, empty):
        assert client.post(f"{root}/shots/2", files=upload(bad)).status_code == 400
        assert client.get(root).json()["recut"]["shots"][1]["current_url"] == good and client.get(good).content == film.read_bytes()


def test_two_parts_swapped_at_the_same_time_are_both_kept(client, tmp_path, monkeypatch):
    film, new_part = write_two_shot_clip(tmp_path / "two.mp4", 30, 30), write_clip(tmp_path / "new.mp4", scene(WARM), frames=20, fps=30)
    recut_id = send(client, "/api/recuts", film).json()["recut"]["id"]
    both_here, seen, real = threading.Barrier(2, timeout=10), set(), recut_module.read_ends

    def read_together(path):
        if path not in seen:  # 新传来的文件头一回被读：等另一段也走到这一步，再一起往下走
            seen.add(path)
            both_here.wait()
        return real(path)

    monkeypatch.setattr(recut_module, "read_ends", read_together)
    with ThreadPoolExecutor(max_workers=2) as pool:
        swaps = list(pool.map(lambda number: send(client, f"/api/recuts/{recut_id}/shots/{number}", new_part), (1, 2)))

    assert [swap.status_code for swap in swaps] == [200, 200]
    assert [shot["replaced"] for shot in client.get(f"/api/recuts/{recut_id}").json()["recut"]["shots"]] == [True, True]


def test_a_part_swapped_while_the_film_is_being_joined_is_not_lost(client, tmp_path, monkeypatch):
    film, new_part = write_two_shot_clip(tmp_path / "two.mp4", 30, 30), write_clip(tmp_path / "new.mp4", scene(WARM), frames=20, fps=30)
    root = f"/api/recuts/{send(client, '/api/recuts', film).json()['recut']['id']}"
    real = recut_module.assemble

    def swap_in_the_middle(*parts, **options):
        send(client, f"{root}/shots/2", new_part)
        return real(*parts, **options)

    monkeypatch.setattr(recut_module, "assemble", swap_in_the_middle)
    late = send(client, f"{root}/film", rewrite="true")
    monkeypatch.undo()

    recut = client.get(root).json()["recut"]
    assert [shot["replaced"] for shot in recut["shots"]] == [False, True] and recut["film"] is None  # 接出来的是换之前的，不算数
    assert late.status_code == 409 and "第 2 段又换过了" in late.json()["detail"]
    assert send(client, f"{root}/film", rewrite="true").json()["recut"]["film"]["replaced"] == [2]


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
