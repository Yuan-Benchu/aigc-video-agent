"""分镜的几段视频：相邻两镜接不接得上，接成一条文件，把一条切成几段。不联网，视频是测试里现画的。

直拷那几条要用 ffmpeg，机器上没有就跳过。装了 imageio-ffmpeg，或者环境变量 FFMPEG 指到它，就会跑。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.evaluation.media import MediaReadError, read_clip
from app.storyboard import film as film_module, lossless
from app.storyboard.film import Ends, assemble, check_joins, read_ends, split_at_cuts
from app.storyboard.lossless import FilmError, NeedsRewrite, Piece, Sound, _plan_sound, find_ffmpeg, read_spec

LINES = {"min_tone_similarity": 0.3, "max_brightness_jump": 0.15}
WARM, COLD = 15, 110  # 色相：橙黄、蓝


def scene(hue: int, brightness: int = 150, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """一幅整体是一个色调、带点明暗起伏的画面。"""
    width, height = size
    noise = np.random.default_rng(1).integers(-20, 20, (height, width))
    hsv = np.zeros((height, width, 3), np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = np.clip(160 + noise, 0, 255)
    hsv[..., 2] = np.clip(brightness + noise, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def ends_of(first: np.ndarray, last: np.ndarray | None = None, fps: float = 24.0) -> Ends:
    return Ends(first, first if last is None else last, fps)


def write_clip(path: Path, frame: np.ndarray, frames: int, fps: float) -> Path:
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def ffmpeg() -> str:
    program = find_ffmpeg()
    if program is None:
        pytest.skip("这台机器没有 ffmpeg")
    return program


@pytest.fixture
def no_ffmpeg(monkeypatch):
    monkeypatch.setattr(film_module, "find_ffmpeg", lambda: None)


def encode(program: str, path: Path, picture: str, *options: str, sound: str = "", seconds: float = 1.0, look: str = "s=160x120:r=24") -> Path:
    """用 ffmpeg 现压一段 H.264。picture、sound 是它自带的画图、发声的办法，look 是尺寸和每秒几帧。"""
    inputs = ["-f", "lavfi", "-t", seconds, "-i", f"{picture}{look}"] + (["-f", "lavfi", "-i", sound] if sound else [])
    lossless._ffmpeg(program, *inputs, "-pix_fmt", "yuv420p", "-c:v", "libx264", *options, path)
    return path


def beep(at: float, seconds: float) -> str:
    """一条没声音的声音轨，只在第 at 秒响 50 毫秒。"""
    return f"aevalsrc='0.6*sin(2*PI*1000*t)*between(t,{at},{at + 0.05})':s=48000:d={seconds}"


def beeps_in(program: str, path: Path) -> list[float]:
    """把声音从头到尾连着解开（浏览器就是这么放的），说出每一声响在第几秒。"""
    lossless._ffmpeg(program, "-i", path, "-map", "0:a:0", "-f", "s16le", path.with_suffix(".pcm"))
    loud = np.flatnonzero(np.abs(np.fromfile(path.with_suffix(".pcm"), np.int16).astype(int)) > 6000) / 48000
    return [float(loud[0])] + [float(after) for before, after in zip(loud, loud[1:]) if after - before > 0.2]


def same_frames(first: list[np.ndarray], second: list[np.ndarray]) -> bool:
    return len(first) == len(second) and all(np.array_equal(one, other) for one, other in zip(first, second))


def frames_of(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        decoded, frame = capture.read()
        if not decoded:
            break
        frames.append(frame)
    capture.release()
    return frames


# ---- 接不接得上 ----


def test_two_shots_of_the_same_occasion_join():
    [join] = check_joins([(1, ends_of(scene(WARM))), (2, ends_of(scene(WARM, brightness=165)))], LINES)

    assert join["passed"] and (join["from"], join["to"]) == (1, 2)
    assert join["tone_similarity"] > 0.9 and "接得上" in join["words"]


def test_a_warm_shot_followed_by_a_cold_one_is_flagged_for_tone():
    [join] = check_joins([(1, ends_of(scene(WARM))), (2, ends_of(scene(COLD)))], LINES)

    assert not join["passed"] and join["tone_similarity"] < 0.3
    assert "色调差得多" in join["words"] and "亮度" not in join["words"]


def test_a_sudden_jump_in_brightness_is_flagged_even_when_the_tone_is_the_same():
    [join] = check_joins([(1, ends_of(scene(WARM, brightness=60))), (2, ends_of(scene(WARM, brightness=220)))], LINES)

    assert not join["passed"] and join["brightness_jump"] > 0.15
    assert "亮度跳得多" in join["words"] and "色调" not in join["words"]


def test_the_join_looks_at_the_last_frame_before_and_the_first_frame_after():
    # 第一镜开头是冷色、结尾变成暖色；第二镜从头到尾是暖色。接的地方两边都是暖色，接得上。
    first, second = ends_of(scene(COLD), last=scene(WARM)), ends_of(scene(WARM))

    assert check_joins([(1, first), (2, second)], LINES)[0]["passed"]
    assert not check_joins([(2, second), (1, first)], LINES)[0]["passed"]  # 倒过来接：暖色的结尾撞上冷色的开头


def test_every_neighbouring_pair_gets_its_own_result_and_size_differences_are_said():
    clips = [(1, ends_of(scene(WARM))), (2, ends_of(scene(WARM, size=(240, 240)))), (4, ends_of(scene(COLD)))]

    joins = check_joins(clips, LINES)

    assert [(join["from"], join["to"], join["passed"]) for join in joins] == [(1, 2, True), (2, 4, False)]
    assert not joins[0]["same_size"] and "320×240 和 240×240" in joins[0]["words"]
    assert check_joins(clips[:1], LINES) == []  # 只有一镜，没有接的地方


# ---- 接成一条：原样搬 ----


def test_clips_of_one_spec_are_carried_over_without_changing_a_pixel(ffmpeg, tmp_path):
    first = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=", "-colorspace", "bt709", "-metadata", "AIGC=made by a model", "-movflags", "use_metadata_tags")
    # 编码的细节不一样（档次、参考几帧、时间刻度、颜色标记），规格一样，照样搬得到一起
    second = encode(ffmpeg, tmp_path / "b.mp4", "mandelbrot=", "-colorspace", "smpte170m", "-profile:v", "baseline", "-video_track_timescale", "90000")

    film = assemble([first, second, first], tmp_path / "film.mp4")

    assert (film["parts"], film["frames"], film["copied_frames"], film["seconds"], film["fps"]) == (3, 72, 72, 3.0, 24.0)
    assert (film["width"], film["height"], film["codec"], film["plays_in_browser"], film["has_audio"]) == (160, 120, "h264", True, False)
    assert same_frames(frames_of(tmp_path / "film.mp4"), frames_of(first) + frames_of(second) + frames_of(first))
    joined = read_spec(ffmpeg, tmp_path / "film.mp4")
    assert {after - before for before, after in zip(joined.shown, joined.shown[1:])} == {joined.video[0].lasts}  # 接口上也是一帧接一帧，不快不慢
    assert {path.name for path in tmp_path.iterdir()} == {"a.mp4", "b.mp4", "film.mp4"}  # 没留下中间文件

    assemble([second, first], tmp_path / "film.mp4")
    assert b"made by a model" in (tmp_path / "film.mp4").read_bytes()  # 「AI 生成」的标识，只有后一段带着也跟得过来


@pytest.mark.parametrize("sound_seconds", [1.0, 0.8])  # 声音和画面一样长；比画面短一截
def test_the_sound_stays_in_step_however_many_clips_are_joined(ffmpeg, tmp_path, sound_seconds):
    clip = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=", "-c:a", "aac", sound=beep(0.5, sound_seconds))

    film = assemble([clip] * 8, tmp_path / "film.mp4")

    assert film["has_audio"] and film["copied_frames"] == 192
    assert beeps_in(ffmpeg, tmp_path / "film.mp4") == pytest.approx([number + 0.5 for number in range(8)], abs=0.013)  # 半包是 11 毫秒


def test_sound_that_needs_a_silent_stretch_is_turned_into_plain_aac(ffmpeg, tmp_path):
    long, short = (encode(ffmpeg, tmp_path / f"{seconds}.mp4", "testsrc2=", "-c:a", "aac", sound=beep(0.5, seconds)) for seconds in (1.0, 0.8))
    special = Sound("aac (HE-AACv2)", 44100, "stereo")  # 静音包是普通 AAC，混不进这一种
    specs = {path: replace(read_spec(ffmpeg, path), sound=special) for path in (long, short)}

    assert _plan_sound([Piece(long), Piece(short)], specs, specs[long]) == special  # 早完的是最后一段，后面不用垫
    assert _plan_sound([Piece(short), Piece(long)], specs, specs[short]) == special._replace(codec="aac (LC)")


def test_a_clip_without_sound_becomes_a_silent_stretch(ffmpeg, tmp_path):
    loud = encode(ffmpeg, tmp_path / "loud.mp4", "testsrc2=", "-c:a", "aac", sound=beep(0.5, 1.0))
    silent = encode(ffmpeg, tmp_path / "silent.mp4", "mandelbrot=")

    for clips, expected in (([loud, silent, loud], [0.5, 2.5]), ([silent, loud], [1.5])):
        film = assemble(clips, tmp_path / "film.mp4")
        assert film["has_audio"] and film["copied_frames"] == film["frames"]
        assert beeps_in(ffmpeg, tmp_path / "film.mp4") == pytest.approx(expected, abs=0.013)


def test_a_clip_of_another_spec_is_named_and_only_redone_when_someone_agrees(ffmpeg, tmp_path):
    first = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=", "-c:a", "aac", sound=beep(0.5, 1.0))
    other = encode(ffmpeg, tmp_path / "b.mp4", "color=c=orange:", "-c:a", "aac", "-ar", "44100", sound=beep(0.2, 1.0), look="s=120x120:r=12")

    with pytest.raises(NeedsRewrite) as refused:
        assemble([Piece(first), Piece(other, name="镜头 4")], tmp_path / "film.mp4")

    words = str(refused.value)
    assert "镜头 4：规格不一样（尺寸 120×120，要 160×120；帧率 12，要 24），12 帧全都要重新编码。\n" in words
    assert "镜头 4：声音是 aac (LC) 44100 Hz mono，要转成 aac (LC) 48000 Hz mono" in words and "第 1 段" not in words
    assert not (tmp_path / "film.mp4").exists() and len(list(tmp_path.iterdir())) == 2

    film = assemble([first, other], tmp_path / "film.mp4", rewrite=True)

    assert (film["frames"], film["copied_frames"], film["resized_parts"], film["retimed_parts"]) == (48, 24, [2], [2])
    written = frames_of(tmp_path / "film.mp4")
    assert same_frames(written[:24], frames_of(first))  # 点了头，也只动搬不了的那一段
    assert written[40][60, 3].max() < 40 and written[40][60, 80, 2] > 200  # 方的放进宽画面，左右补黑边，没拉伸
    assert beeps_in(ffmpeg, tmp_path / "film.mp4") == pytest.approx([0.5, 1.2], abs=0.013)


def test_when_the_first_part_is_replaced_the_film_still_follows_the_original(ffmpeg, tmp_path):
    original = encode(ffmpeg, tmp_path / "original.mp4", "testsrc2=", "-g", "24", "-c:a", "aac", sound=beep(1.5, 2.0), seconds=2.0)
    new = encode(ffmpeg, tmp_path / "new.mp4", "color=c=orange:", "-c:a", "aac", "-ar", "44100", sound=beep(0.2, 1.0), look="s=120x120:r=12")
    pieces = [Piece(new), Piece(original, 24, 48)]

    with pytest.raises(NeedsRewrite) as refused:
        assemble(pieces, tmp_path / "film.mp4", like=original)
    words = str(refused.value)
    assert "第 1 段：规格不一样（尺寸 120×120，要 160×120；帧率 12，要 24）" in words and "第 1 段：声音是 aac (LC) 44100 Hz mono，要转成 aac (LC) 48000 Hz" in words
    assert "第 2 段" not in words and "照成片的规格（h264、160×120、每秒 24 帧、yuv420p）重出" in words

    film = assemble(pieces, tmp_path / "film.mp4", rewrite=True, like=original)
    assert (film["width"], film["height"], film["copied_frames"], film["resized_parts"], film["retimed_parts"]) == (160, 120, 24, [1], [1])
    assert same_frames(frames_of(tmp_path / "film.mp4")[24:], frames_of(original)[24:])  # 没换的那一段一帧没动

    renewed = assemble([Piece(new), Piece(new)], tmp_path / "film.mp4", like=original)  # 每一段都换掉了：照新的来，用不着重压
    assert (renewed["width"], renewed["copied_frames"], renewed["frames"]) == (120, 24, 24)


def test_a_cut_inside_a_clip_is_only_free_where_the_packets_allow_it(ffmpeg, tmp_path):
    clip = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=", "-g", "12", "-bf", "2", seconds=2.0)  # 48 帧，每 12 帧一个关键帧
    original = frames_of(clip)

    kept = assemble([Piece(clip, 0, 12), Piece(clip, 24, 48)], tmp_path / "film.mp4")  # 切口都在关键帧上
    assert kept["copied_frames"] == 36 and same_frames(frames_of(tmp_path / "film.mp4"), original[:12] + original[24:])

    whole = assemble([Piece(clip, 0, 17), Piece(clip, 17, 48)], tmp_path / "film.mp4")  # 首尾挨着，中间那一刀用不着真切
    assert whole["copied_frames"] == 48 and same_frames(frames_of(tmp_path / "film.mp4"), original)

    pieces = [Piece(clip, 0, 12), Piece(clip, 20, 48)]
    with pytest.raises(NeedsRewrite, match="第 2 段：要从片子中间接起，那一帧不是关键帧.*28 帧里有 4 帧要重新编码"):
        assemble(pieces, tmp_path / "film.mp4")
    loose = assemble(pieces, tmp_path / "film.mp4", rewrite=True)
    written = frames_of(tmp_path / "film.mp4")
    assert (loose["frames"], loose["copied_frames"]) == (40, 36)
    assert same_frames(written[:12] + written[16:], original[:12] + original[24:])  # 只有切口到下一个关键帧那 4 帧动过
    assert max(np.abs(one.astype(int) - other.astype(int)).mean() for one, other in zip(written[12:16], original[20:24])) < 2


def test_a_keyframe_that_leans_on_the_part_before_it_is_no_place_to_start(ffmpeg, tmp_path):
    # 第 24 帧是关键帧，存的时候排在第 21 个；放的时候它前面还插着 3 帧，要靠上一截才解得开。从那里搬，搬过去会花
    clip = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=", "-x264-params", "open-gop=1:keyint=24:bframes=3:b-adapt=0:scenecut=0", seconds=2.0)
    pieces = [clip, Piece(clip, 21, 48)]

    with pytest.raises(NeedsRewrite, match="第 2 段：.*27 帧全都要重新编码"):
        assemble(pieces, tmp_path / "film.mp4")
    film = assemble(pieces, tmp_path / "film.mp4", rewrite=True)

    assert (film["frames"], film["copied_frames"]) == (75, 48)


def test_a_clip_stored_sideways_is_never_shown_sideways(ffmpeg, tmp_path):
    upright = encode(ffmpeg, tmp_path / "upright.mp4", "color=c=orange:", look="s=120x160:r=24")
    encode(ffmpeg, tmp_path / "wide.mp4", "testsrc2=")
    phone = tmp_path / "phone.mp4"  # 手机竖着拍的：横着存，标上「放的时候转 90 度」
    lossless._ffmpeg(ffmpeg, "-display_rotation:v:0", "90", "-i", tmp_path / "wide.mp4", "-c", "copy", phone)

    same = assemble([phone, phone], tmp_path / "film.mp4")
    assert (same["copied_frames"], same["width"], same["height"]) == (48, 120, 160)  # 都是这么标的，照样原样搬，标记也带着
    assert same_frames(frames_of(tmp_path / "film.mp4"), frames_of(phone) * 2)

    with pytest.raises(NeedsRewrite, match="第 1 段：规格不一样（旋转标记 90 度，要 0 度），24 帧全都要重新编码"):
        assemble([phone, upright], tmp_path / "film.mp4")
    mixed = assemble([phone, upright], tmp_path / "film.mp4", rewrite=True)
    written = frames_of(tmp_path / "film.mp4")
    assert (mixed["copied_frames"], mixed["resized_parts"], written[30].shape[:2]) == (24, [], (160, 120))
    assert np.abs(written[5].astype(int) - frames_of(phone)[5].astype(int)).mean() < 3 and written[30][5, 60, 2] > 200  # 两段都是正的


def test_a_file_that_hides_frames_is_not_copied_blindly(ffmpeg, tmp_path):
    clip = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=", seconds=2.0)
    lossless._ffmpeg(ffmpeg, "-ss", "1", "-i", clip, "-c", "copy", tmp_path / "cut.mp4")  # 只剪不重压：前面 24 帧还存着，只是不放
    shown = frames_of(tmp_path / "cut.mp4")

    with pytest.raises(NeedsRewrite):
        assemble([clip, tmp_path / "cut.mp4"], tmp_path / "film.mp4")
    film = assemble([clip, tmp_path / "cut.mp4"], tmp_path / "film.mp4", rewrite=True)

    assert len(shown) == 24 and (film["frames"], film["copied_frames"]) == (72, 48)


def test_a_film_that_does_not_match_the_originals_is_not_handed_over(ffmpeg, tmp_path, monkeypatch):
    clip = encode(ffmpeg, tmp_path / "a.mp4", "testsrc2=")
    real = lossless._fingerprints
    monkeypatch.setattr(lossless, "_fingerprints", lambda program, path: real(program, path)[::-1] if "film" in path.name else real(program, path))

    with pytest.raises(FilmError, match="对不上"):
        assemble([clip, clip], tmp_path / "film.mp4")

    assert [path.name for path in tmp_path.iterdir()] == ["a.mp4"]


def test_an_ffmpeg_that_lacks_what_we_need_is_not_good_enough(ffmpeg, monkeypatch):
    complete, real = lossless._complete.__wrapped__, lossless._ffmpeg  # 不走缓存，免得影响别的测试
    assert complete(ffmpeg)

    # 剪映自带的那个就没有 x264：换成一个谁都没有的编码器，报的是同一种错
    monkeypatch.setattr(lossless, "_ffmpeg", lambda program, *arguments: real(program, *("nobody_has_this" if one == "libx264" else one for one in arguments)))
    assert not complete(ffmpeg)


def test_where_ffmpeg_is_looked_for(monkeypatch, tmp_path):
    lacking = []  # 老版本的，别的软件自己带的：找到了，但是缺要用的那几样
    monkeypatch.setattr(lossless, "_complete", lambda program: program not in lacking)
    name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    named, on_path = tmp_path / "mine" / name, tmp_path / "bin" / name
    for program in (named, on_path):
        program.parent.mkdir()
        program.write_bytes(b"")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", SimpleNamespace(get_ffmpeg_exe=lambda: "Python 包里的那个"))

    monkeypatch.setenv("FFMPEG", str(named))
    assert find_ffmpeg() == str(named)
    lacking.append(str(named))  # 不能用的，接着往下找
    assert Path(find_ffmpeg()) == on_path
    lacking.clear()
    named.unlink()  # 写错了地方，或者后来删了：也接着往下找
    assert Path(find_ffmpeg()) == on_path
    on_path.unlink()
    assert find_ffmpeg() == "Python 包里的那个"
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)  # 没装这个包
    assert find_ffmpeg() is None


# ---- 接成一条：没有 ffmpeg 时整条重写 ----


def test_clips_are_joined_in_order_at_the_size_and_frame_rate_of_the_first(no_ffmpeg, tmp_path):
    first = write_clip(tmp_path / "a.mp4", scene(WARM), frames=10, fps=10)  # 1 秒
    second = write_clip(tmp_path / "b.mp4", scene(COLD, size=(240, 240)), frames=10, fps=20)  # 0.5 秒，方的

    film = assemble([first, second], tmp_path / "film.mp4")

    assert (film["parts"], film["width"], film["height"], film["fps"]) == (2, 320, 240, 10.0)
    assert (film["frames"], film["seconds"]) == (15, 1.5)  # 第二段按时间算是 0.5 秒，在每秒 10 帧的成片里占 5 帧
    assert (film["resized_parts"], film["retimed_parts"], film["has_audio"]) == ([2], [2], False)
    written = frames_of(tmp_path / "film.mp4")
    assert len(written) == 15 and written[0].shape[:2] == (240, 320)
    blue, green, red = written[2][120, 160].astype(int)
    assert red > blue  # 前面是暖色的那一段
    late = written[13]
    assert late[120, 5].max() < 40 and late[120, 315].max() < 40  # 方的那段放进宽画面，左右补了黑边
    blue, green, red = late[120, 160].astype(int)
    assert blue > red  # 中间是冷色的那一段，没有被拉伸成满屏
    assert not list(tmp_path.glob("*.part*"))  # 没留下写到一半的文件
    assert film["copied_frames"] == 0 and "全都重新编码过" in film["words"]


def test_without_ffmpeg_a_replaced_first_part_follows_the_original_too(no_ffmpeg, tmp_path):
    original = write_clip(tmp_path / "a.mp4", scene(WARM), frames=10, fps=10)
    new = write_clip(tmp_path / "b.mp4", scene(COLD, size=(240, 240)), frames=10, fps=20)

    film = assemble([Piece(new), Piece(original, 5, 10)], tmp_path / "film.mp4", like=original)

    assert (film["width"], film["height"], film["fps"], film["frames"]) == (320, 240, 10.0, 10)
    assert (film["resized_parts"], film["retimed_parts"]) == ([1], [1])


def test_an_odd_sized_first_clip_loses_one_pixel_and_is_not_reported_as_resized(no_ffmpeg, tmp_path):
    first = write_clip(tmp_path / "a.mp4", scene(WARM, size=(321, 241)), frames=4, fps=10)
    second = write_clip(tmp_path / "b.mp4", scene(WARM, size=(321, 241)), frames=4, fps=10)

    film = assemble([first, second], tmp_path / "film.mp4")

    assert (film["width"], film["height"], film["frames"]) == (320, 240, 8)
    assert film["resized_parts"] == [] and film["retimed_parts"] == []


def test_one_clip_is_not_a_film_and_a_broken_clip_leaves_nothing_behind(tmp_path):
    good = write_clip(tmp_path / "a.mp4", scene(WARM), frames=4, fps=10)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")

    with pytest.raises(FilmError, match="至少要有两段"):
        assemble([good], tmp_path / "film.mp4")
    with pytest.raises(FilmError, match="broken.mp4"):
        assemble([good, broken], tmp_path / "film.mp4")
    assert not (tmp_path / "film.mp4").exists() and not list(tmp_path.glob("*.part*"))


def test_a_file_with_sound_but_no_picture_is_refused_before_a_frame_is_asked_for(tmp_path, monkeypatch):
    class SoundOnly:
        """只有声音的 mp4 在 Windows 上的样子：说打得开，宽是 0，帧数是 -1，一去取帧就再也不回来。"""

        def __init__(self, path):
            self.facts = {cv2.CAP_PROP_FRAME_COUNT: -1.0, cv2.CAP_PROP_FPS: 1.0}

        def isOpened(self):
            return True

        def get(self, what):
            return self.facts.get(what, 0.0)

        def read(self):
            raise AssertionError("去取帧了，真的文件会卡在这里")

        grab, release = read, lambda self: None

    monkeypatch.setattr(cv2, "VideoCapture", SoundOnly)
    for look in (read_ends, read_clip, lambda path: split_at_cuts(path, tmp_path / "shots")):
        with pytest.raises((FilmError, MediaReadError), match="没有画面：song.mp4"):
            look(tmp_path / "song.mp4")


def test_a_recording_that_does_not_say_how_long_it_is_still_opens(ffmpeg, tmp_path):
    recording = tmp_path / "recording.webm"  # 浏览器录的屏就是这样：没写长度，OpenCV 报的帧数是个负数
    lossless._ffmpeg(ffmpeg, "-f", "lavfi", "-t", 1, "-i", "testsrc=s=160x120:r=24", "-c:v", "libvpx", "-live", 1, recording)

    assert read_ends(recording).size == (160, 120) and len(read_clip(recording).frames) == 24


def test_reading_the_ends_of_a_clip(tmp_path):
    ends = read_ends(write_clip(tmp_path / "a.mp4", scene(WARM), frames=6, fps=12))

    assert ends.size == (320, 240) and ends.fps == 12.0
    with pytest.raises(FilmError):
        read_ends(tmp_path / "missing.mp4")


# ---- 切：把一条片子按切镜头的位置切开 ----


def write_two_shot_clip(path: Path, first_frames: int, second_frames: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    assert writer.isOpened()
    for frame, count in ((scene(WARM), first_frames), (scene(COLD), second_frames)):
        for _ in range(count):
            writer.write(frame)
    writer.release()
    return path


def test_a_clip_is_split_exactly_where_the_picture_changes(tmp_path):
    video = write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)  # 第 45 帧换画面，是个单数帧

    shots = split_at_cuts(video, tmp_path / "shots")

    assert [(shot["file"], shot["start_frame"], shot["frames"]) for shot in shots] == [("shot_01.mp4", 0, 45), ("shot_02.mp4", 45, 30)]
    assert [(shot["start_seconds"], shot["seconds"]) for shot in shots] == [(0.0, 1.5), (1.5, 1.0)]
    assert len(frames_of(tmp_path / "shots" / "shot_02.mp4")) == 30
    first_frame = cv2.imread(str(tmp_path / "shots" / "shot_02_first.png"))
    blue, green, red = first_frame[120, 160].astype(int)
    assert blue > red  # 第二段的第一帧已经是新画面


def test_split_then_join_gives_back_a_clip_of_the_same_length(tmp_path):
    video = write_two_shot_clip(tmp_path / "two.mp4", first_frames=40, second_frames=20)
    shots = split_at_cuts(video, tmp_path / "shots")

    film = assemble([tmp_path / "shots" / shot["file"] for shot in shots], tmp_path / "again.mp4")

    assert film["frames"] == 60 and film["resized_parts"] == [] and film["retimed_parts"] == []


def test_a_part_is_saved_untouched_with_its_sound_or_not_at_all(ffmpeg, tmp_path):
    two = write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)
    film, one_key = tmp_path / "film.mp4", tmp_path / "one_key.mp4"
    options = ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "0", "-c:a", "aac", "-shortest"]
    lossless._ffmpeg(ffmpeg, "-i", two, "-f", "lavfi", "-i", beep(1.0, 3), *options, "-force_key_frames", "1.5", film)
    lossless._ffmpeg(ffmpeg, "-i", two, "-f", "lavfi", "-i", beep(1.0, 3), *options, "-sc_threshold", "0", "-g", "999", one_key)

    first, second = split_at_cuts(film, tmp_path / "shots")

    assert (first["lossless"], second["lossless"], first["plays_in_browser"], second["why"]) == (True, True, True, "")
    assert same_frames(frames_of(tmp_path / "shots" / "shot_01.mp4") + frames_of(tmp_path / "shots" / "shot_02.mp4"), frames_of(film))
    assert beeps_in(ffmpeg, tmp_path / "shots" / "shot_01.mp4") == pytest.approx([1.0], abs=0.013)
    assert read_spec(ffmpeg, tmp_path / "shots" / "shot_02.mp4").sound is not None

    first, second = split_at_cuts(one_key, tmp_path / "again")  # 整条只有开头一个关键帧，模型出的片子常这样

    assert first["lossless"] and (first["start_frame"], first["frames"]) == (0, 45)
    assert (second["file"], second["lossless"], second["frames"]) == (None, False, 30)
    assert second["why"] == "要从片子中间接起，那一帧不是关键帧（能单独解开的整帧），30 帧全都要重新编码"
    assert not (tmp_path / "again" / "shot_02.mp4").exists()
    assert cv2.imread(str(tmp_path / "again" / "shot_02_first.png")) is not None  # 头尾两帧照样给
    assert np.array_equal(cv2.imread(str(tmp_path / "again" / "shot_02_last.png")), frames_of(one_key)[-1])


def test_without_ffmpeg_every_part_is_redone_and_says_so(no_ffmpeg, tmp_path):
    video = write_two_shot_clip(tmp_path / "two.mp4", first_frames=45, second_frames=30)

    shots = split_at_cuts(video, tmp_path / "shots")

    assert [(shot["file"], shot["lossless"]) for shot in shots] == [("shot_01.mp4", False), ("shot_02.mp4", False)]
    assert all("重新编码" in shot["why"] for shot in shots)


def test_a_clip_with_no_cut_stays_in_one_piece(tmp_path):
    video = write_clip(tmp_path / "one.mp4", scene(WARM), frames=20, fps=30)

    shots = split_at_cuts(video, tmp_path / "shots")

    assert [(shot["shot"], shot["frames"]) for shot in shots] == [(1, 20)]
    with pytest.raises(FilmError):
        split_at_cuts(tmp_path / "missing.mp4", tmp_path / "nothing")
