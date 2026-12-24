"""不重新编码地接视频：用 ffmpeg 把压好的数据原样搬进一个文件（直拷）。

为什么：每重新编码一遍，画面就损失一点。模型出的片子只有一份原片，能不动就不动。

视频文件里，画面和声音都是一包一包压好的数据。几段的规格（编码、尺寸、帧率、像素格式）都一样时，把这些包原样搬到一起就行，
不解开也不重压，画面一帧不改。接完逐帧解开，和原片比指纹，对不上就不给。

有的帧搬不了：
- 规格和成片不一样。成片照第一段的规格；改现成片子的一段时照原片的，不然换掉的正好是第一段，没换的反而全得重压；
- 要从一份素材的中间接起，那一帧却不是关键帧。压好的帧互相参考，只有关键帧是能单独解开的整帧，模型出的片子常常只有开头那一个。
这时不偷偷重压，先用 NeedsRewrite 说清是哪一段、差在哪、有几帧，等人点头。点了头也只重新编码搬不了的那几帧，别的照样原样搬。

声音也原样搬，但要按包对齐。一包声音管一小截（AAC 是 1024 个采样），每段头上还多一两包垫场的，段尾也不会正好和画面齐。
照直连起来，每接一次就错几十毫秒，越接越多；在时间戳里写「这里空一截」也没用，浏览器照样接着往下放（真的试过）。
所以每一段开头都和画面对一次：晚了半包以上就丢掉开头的包，早了半包以上就垫几包静音。最多只错半包，48000 Hz 是 11 毫秒，不会越攒越多。
"""

from __future__ import annotations

import os
import re
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple

IN_MP4 = ("h264", "hevc", "av1", "vp9", "mpeg4")  # mp4 装得下的编码，才谈得上原样搬
PLAYABLE = ("h264", "av1", "vp9")  # 浏览器能直接放的
PLAIN_AAC, PLAIN_AAC_SAMPLES = "aac (LC)", 1024  # 最普通的那种 AAC，一包 1024 个采样。静音包、转过的声音都是这一种，别的种类混不进去
REDRAW_QUALITY = 12  # 非重新编码不可的那几帧，用 x264 的这一档。数字越小越接近原样，18 左右肉眼就很难看出差别了
TIME_SLACK = Fraction(2, 1000)  # 核对时间时容许差多少秒：有的文件只记到毫秒
LONGEST_SECONDS = 600  # 一步做这么久还没完，当成卡死
HIDDEN = 4  # ffmpeg 给「存着但不放出来」的帧记的标记
NO_FFMPEG = "这台机器没找到能用的 ffmpeg，接成一条会重新编码，也没有声音。装上 imageio-ffmpeg（requirements.txt 里有）再重启，就能原样直拷。"


class FilmError(Exception):
    """接不成：原因写给页面上的人看。"""


class NeedsRewrite(FilmError):
    """不重新编码就接不成。会有损失，得人点头才做。reasons 里一条条写着哪一段、为什么、有几帧，说给人听时一条一行。"""

    def __init__(self, reasons: list[tuple[str, str]], advice: str = "") -> None:
        self.reasons = reasons
        lines = [f"{name}：{why}。" for name, why in reasons]
        super().__init__("\n".join(["不重新编码接不上。", *lines, f"重新编码会有损失，得你点头才做。{advice}"]))


@dataclass(frozen=True)
class Piece:
    """成片里的一段：一个文件，或者文件里第 start 帧到第 stop 帧（不含）的那一截。"""

    path: Path
    start: int = 0
    stop: int | None = None
    name: str = ""  # 页面上怎么叫它；不给就叫「第几段」


# ---- 找到 ffmpeg，问它规格 ----


def _ffmpeg(program: str, *arguments: object, say: str = "error") -> subprocess.CompletedProcess[str]:
    """跑一次 ffmpeg，没做成就把它说的最后一句带出来。say 是让它说多少：平时只说错在哪，问规格时才全说。"""
    command = [program, "-hide_banner", "-nostdin", "-y", "-v", say, *map(str, arguments)]
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # Windows 上别闪一下黑框
    try:
        done = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", creationflags=no_window, timeout=LONGEST_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise FilmError(f"ffmpeg 跑不起来：{error}") from error
    if done.returncode:
        raise FilmError(f"ffmpeg 没做成：{(done.stderr.strip().splitlines() or ['它没说原因'])[-1]}")
    return done


@lru_cache
def _complete(program: str) -> bool:
    """真跑一小下，看要用的几样它是不是都有。老版本的，还有别的软件自己带的那种 ffmpeg，常常缺这少那。"""
    clip = ("-f", "lavfi", "-i", "color=s=16x16:d=0.1", "-f", "lavfi", "-i", "anullsrc=d=0.1", "-fps_mode", "passthrough")
    try:
        _ffmpeg(program, *clip, "-c:v", "libx264", "-bsf:v", "noise=drop=0", "-c:a", "aac", "-bsf:a", "setts=ts=PTS", "-f", "null", "-")
    except FilmError:
        return False
    return True


def find_ffmpeg() -> str | None:
    """能用的 ffmpeg 在哪。先看环境变量 FFMPEG（可以写在 .env 里），再看 PATH，最后看 Python 包 imageio_ffmpeg 带的那个。都没有是 None。"""
    for name in filter(None, (os.getenv("FFMPEG", "").strip(), "ffmpeg")):
        found = shutil.which(name)
        if found and _complete(found):
            return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):  # 没装这个包；或者装了，但里面没有这个系统能用的
        return None


class Packet(NamedTuple):
    """压好的一包数据：画面一包是一帧，声音一包是一小截。时间按文件自己的刻度数。"""

    at: int  # 从什么时候开始放
    lasts: int
    key: bool  # 是不是关键帧


class Sound(NamedTuple):
    codec: str
    rate: int
    layout: str

    def __str__(self) -> str:
        return f"{self.codec} {self.rate} Hz {self.layout}"


@dataclass(frozen=True)
class Spec:
    """一段视频的规格，和它每一包数据的时间。"""

    codec: str
    size: tuple[int, int]  # 存的宽和高
    turned: int  # 放的时候要转几度：手机竖着拍的，常常是横着存、标上「转 90 度」
    pixels: str  # 像素格式，比如 yuv420p
    video: tuple[Packet, ...]  # 按存的顺序。和放的顺序不一样：有的帧要等后面的帧先解开
    tick: Fraction  # 画面的时间刻度，一格是几秒
    sound: Sound | None
    audio: tuple[Packet, ...]
    sound_tick: Fraction
    trimmed: bool  # 里面有存着但不放出来的帧（只剪过、没重新编码的片子常这样）
    labelled: bool  # 文件头里有没有「这是 AI 生成的」标识（AIGC 字段，规定要带）

    @property
    def seen_size(self) -> tuple[int, int]:
        """人看到的宽和高：转过来以后的。"""
        return self.size[::-1] if self.turned % 180 else self.size

    @cached_property
    def shown(self) -> list[int]:
        return sorted(packet.at for packet in self.video)

    @cached_property
    def rate(self) -> Fraction:
        """每秒几帧。留着分数：29.97 其实是 30000/1001，取整了会越放越偏。"""
        return len(self.video) / (self.time_of(len(self.video)) - self.time_of(0))

    @property
    def fps(self) -> float:
        return round(float(self.rate), 2)

    def time_of(self, frame: int) -> Fraction:
        """第 frame 帧从第几秒开始放；frame 等于总帧数，就是放完的时候。"""
        if frame < len(self.video):
            return self.shown[frame] * self.tick
        last = max(self.video)
        return (last.at + last.lasts) * self.tick

    @cached_property
    def sound_step(self) -> Fraction:
        """一包声音放多少秒。"""
        return statistics.mode(packet.lasts for packet in self.audio) * self.sound_tick

    @cached_property
    def goes_quiet(self) -> bool:
        """声音比画面早完一包以上：后面再接一段，中间就得垫静音。差不到一包的，下一段开头那一两包垫场填得上。"""
        last = self.audio[-1]
        return self.time_of(len(self.video)) - (last.at + last.lasts) * self.sound_tick > self.sound_step

    def __str__(self) -> str:
        return "{}、{}×{}、每秒 {:g} 帧、{}".format(self.codec, *self.seen_size, self.fps, self.pixels)


VIDEO_FACTS = re.compile(r"Stream #0:0.*?: Video: (\w+).*?, (\w+)[(,].*? (\d+)x(\d+)")
TURN_FACTS = re.compile(r"displaymatrix: rotation of (-?\d+)")
SOUND_FACTS = re.compile(r"Stream #0:1.*?: Audio: (\w+(?: \([\w -]+\))?).*?, (\d+) Hz, ([^,\s]+)")


def read_spec(program: str, path: Path) -> Spec:
    """把规格和每一包的时间问出来。只读包头，不解码，一个文件几十毫秒。"""
    try:
        done = _ffmpeg(program, "-copyts", "-i", path, "-map", "0:V:0", "-map", "0:a:0?", "-c", "copy", "-f", "framecrc", "-", say="info")
    except FilmError as error:
        raise FilmError(f"视频打不开：{path.name}") from error
    facts = done.stderr.rpartition("Output #0")[2]
    picture, turn, sound = VIDEO_FACTS.search(facts), TURN_FACTS.search(facts), SOUND_FACTS.search(facts)
    ticks, packets, trimmed = {"0": Fraction(1), "1": Fraction(1)}, {"0": [], "1": []}, False
    for line in done.stdout.splitlines():
        if line.startswith("#tb "):
            stream, tick = line.removeprefix("#tb ").split(": ")
            ticks[stream] = Fraction(tick)
        elif not line.startswith("#"):
            stream, _, at, lasts, *rest = (cell.strip() for cell in line.split(","))
            flags = next((int(cell[2:], 16) for cell in rest if cell.startswith("F=")), 1)  # 不写标记的就是关键帧
            if stream == "0" and flags & HIDDEN:
                trimmed = True
            else:
                packets[stream].append(Packet(int(at), int(lasts), bool(flags & 1)))
    if picture is None or not packets["0"]:
        raise FilmError(f"视频里一帧都读不出来：{path.name}")
    return Spec(
        codec=picture[1], size=(int(picture[3]), int(picture[4])), turned=int(turn[1]) % 360 if turn else 0, pixels=picture[2],
        video=tuple(packets["0"]), tick=ticks["0"],
        sound=Sound(sound[1], int(sound[2]), sound[3]) if sound and packets["1"] else None,
        audio=tuple(packets["1"]), sound_tick=ticks["1"], trimmed=trimmed, labelled=re.search(r"^\s+AIGC\s*:", facts, re.MULTILINE) is not None,
    )


# ---- 哪些帧能原样搬，哪些不能 ----


class Chunk(NamedTuple):
    """成片里的一小截画面：第 run 份素材的第 start 帧到第 stop 帧，是原样搬还是重新编码。"""

    run: int
    start: int
    stop: int
    copied: bool

    @property
    def frames(self) -> int:
        return self.stop - self.start


def _runs(pieces: list[Piece]) -> list[Piece]:
    """同一个文件里首尾挨着的几段并成一份素材：中间那一刀不用真切，也就没有切不切得开的问题。"""
    runs: list[Piece] = []
    for number, piece in enumerate(pieces, start=1):
        name = piece.name or f"第 {number} 段"
        if runs and runs[-1].path == piece.path and runs[-1].stop == piece.start:
            runs[-1] = replace(runs[-1], stop=piece.stop, name=f"{runs[-1].name.partition('到')[0]}到{name}")
        else:
            runs.append(replace(piece, name=name))
    return runs


def _differences(spec: Spec, target: Spec) -> list[str]:
    """和要接成的规格比，哪几项不一样。都一样，压好的数据才能搬到一起。"""
    items = (("编码", spec.codec, target.codec), ("尺寸", "{}×{}".format(*spec.seen_size), "{}×{}".format(*target.seen_size)),
             ("旋转标记", f"{spec.turned} 度", f"{target.turned} 度"), ("帧率", f"{spec.fps:g}", f"{target.fps:g}"), ("像素格式", spec.pixels, target.pixels))
    return [f"{item} {mine}，要 {wanted}" for item, mine, wanted in items if mine != wanted]


def _copy_range(spec: Spec, start: int, stop: int) -> tuple[int, int]:
    """第 start 帧到第 stop 帧里，能原样搬的是从哪一帧到哪一帧。一帧都搬不了就是 (stop, stop)。

    开头必须是关键帧，不然解不开；放的时候它也得排第一：有的关键帧前面还插着几帧，要靠上一截才解得开。
    结尾要停在「前面存的正好就是前面放的」那种地方，不然会多带或者少带几帧。
    """
    if spec.trimmed:  # 不放出来的帧搬过去会冒出来
        return stop, stop
    order = {at: rank for rank, at in enumerate(spec.shown)}
    seams, highest = [0], -1
    for count, packet in enumerate(spec.video, start=1):
        highest = max(highest, order[packet.at])
        if highest == count - 1:
            seams.append(count)
    first = next((seam for seam in seams if start <= seam < stop and spec.video[seam].key and order[spec.video[seam].at] == seam), stop)
    return first, max((seam for seam in seams if first <= seam <= stop), default=stop)


def _chunks(number: int, run: Piece, spec: Spec, target: Spec) -> list[Chunk]:
    stop = len(spec.video) if run.stop is None else min(run.stop, len(spec.video))
    same = spec.codec in IN_MP4 and not _differences(spec, target)
    first, last = _copy_range(spec, run.start, stop) if same else (stop, stop)
    parts = ((run.start, first, False), (first, last, True), (last, stop, False))
    return [Chunk(number, begin, end, copied) for begin, end, copied in parts if begin < end]


def _plan_pictures(runs: list[Piece], specs: dict[Path, Spec], lead: Spec) -> tuple[Spec, list[Chunk]]:
    """定下成片的画面规格，再把每一份素材拆成能原样搬的和不能的。lead 是要照着来的那一份规格。

    都能搬，就照 lead。只要有一帧得重新编码，成片就得是能往里写的 H.264，而且是正着存的：lead 本来就是的话，规格不变。
    """
    width, height = lead.seen_size
    even = (width - width % 2, height - height % 2)  # H.264 只收偶数的宽高
    writable = lead if lead.codec == "h264" and not lead.turned else replace(lead, codec="h264", pixels="yuv420p", size=even, turned=0)
    target, chunks = lead, []
    for target in (lead, writable):
        chunks = [chunk for number, run in enumerate(runs) for chunk in _chunks(number, run, specs[run.path], target)]
        if all(chunk.copied for chunk in chunks):
            break
    return target, chunks


def _plan_sound(runs: list[Piece], specs: dict[Path, Spec], lead: Spec) -> Sound | None:
    """成片的声音照 lead 来，它没声音就照第一个有声音的段。几段一模一样就原样搬；有不一样的得转，有没声音的、早完的得垫静音，这两样只有普通 AAC 做得了。"""
    sounds = [specs[run.path].sound for run in runs]
    first = lead.sound or next(filter(None, sounds), None)
    if first and (set(sounds) != {first} or not first.codec.startswith("aac") or any(specs[run.path].goes_quiet for run in runs[:-1])):
        return first._replace(codec=PLAIN_AAC)
    return first


def _reasons(
    runs: list[Piece], specs: dict[Path, Spec], target: Spec, chunks: list[Chunk], sound: Sound | None
) -> list[tuple[str, str]]:
    """不重新编码就接不上的是哪几段，各是为什么、有几帧。都能原样搬就是空的。"""
    reasons = []
    for number, run in enumerate(runs):
        spec, mine = specs[run.path], [chunk for chunk in chunks if chunk.run == number]
        if spec.codec == "gif":  # 本机演示画的动图，不是哪家模型出的片子，转成视频不用问
            continue
        redrawn, total = sum(chunk.frames for chunk in mine if not chunk.copied), sum(chunk.frames for chunk in mine)
        if redrawn:
            differences = _differences(spec, target)
            if differences:
                why = f"规格不一样（{'；'.join(differences)}）"
            elif not mine[0].copied:
                why = "要从片子中间接起，那一帧不是关键帧（能单独解开的整帧）"
            else:
                why = "要在片子中间断开，断口那几帧得靠后面的帧才解得开"
            reasons.append((run.name, f"{why}，{total} 帧{'全都' if redrawn == total else f'里有 {redrawn} 帧'}要重新编码"))
        if spec.sound not in (None, sound):
            reasons.append((run.name, f"声音是 {spec.sound}，要转成 {sound}"))
    return reasons


# ---- 接 ----


class Part(NamedTuple):
    """写好的一截画面或声音，等着接。"""

    path: Path
    seconds: Fraction
    count: int  # 画面是几帧，声音是几包


class Track(NamedTuple):
    """排好的一条声音。"""

    parts: list[Part]
    size: Fraction  # 一包放多少秒
    opening: Fraction  # 第一包从第几秒放起；垫场的那一两包在 0 秒之前
    worst: float  # 和画面最多错开几秒


def _write_picture(program: str, path: Path, spec: Spec, chunk: Chunk, target: Spec, output: Path) -> Part:
    """把一截画面单独写成文件，从第 0 秒放起。能搬的一包不改；不能搬的重新编码，尺寸不一样就等比缩放、四周补黑边。"""
    count, seconds = chunk.frames, spec.time_of(chunk.stop) - spec.time_of(chunk.start)
    if chunk.copied:
        how = ["-c", "copy", "-bsf:v", f"noise=drop='lt(n,{chunk.start})+gte(n,{chunk.stop})'"]  # 这个滤镜名叫噪声，这里只用它丢包
        if spec.codec == "hevc":  # 每段自己的解码参数写进画面数据里，不然只剩第一段的，后面的解不开。H.264 接的时候会自动这么做
            how[-1] += ",hevc_mp4toannexb"
    else:
        width, height = target.size
        steps = [f"trim=start_frame={chunk.start}:end_frame={chunk.stop}"]
        if spec.fps != target.fps:
            steps.append(f"fps={target.rate.limit_denominator(100000)}")  # 要排在缩放前面，不然会少最后一帧
        if spec.seen_size != target.size:  # 解开的时候 ffmpeg 已经把画面转正了
            steps += [f"scale={width}:{height}:force_original_aspect_ratio=decrease", f"pad={width}:{height}:-1:-1", "setsar=1"]
        how = ["-vf", ",".join(steps), "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", REDRAW_QUALITY, "-pix_fmt", target.pixels]
    # 时间刻度统一成第一段的，不然刻度不一样的那一段接上去会变快变慢
    _ffmpeg(program, "-copyts", "-itsoffset", f"{-float(spec.time_of(chunk.start)):.6f}", "-i", path, "-map", "0:V:0", *how,
            "-video_track_timescale", target.tick.denominator, output)
    if spec.fps != target.fps:  # 帧率改过，有几帧得现数
        count = len(read_spec(program, output).video)
        seconds = count / target.rate
    return Part(output, seconds, count)


def _convert_sound(program: str, path: Path, sound: Sound, output: Path) -> Spec:
    """声音规格和成片不一样的那一段，把声音转成一样的；画面原样带着，时间不变。"""
    _ffmpeg(program, "-copyts", "-i", path, "-map", "0:V:0", "-map", "0:a:0", "-c:v", "copy",
            "-af", f"aformat=sample_rates={sound.rate}:channel_layouts={sound.layout}", "-c:a", "aac", "-b:a", "256k", output)
    return read_spec(program, output)


def _lay_sound(program: str, runs: list[Piece], specs: dict[Path, Spec], sound: Sound, marks: list[Fraction], folder: Path) -> Track:
    """把几段的声音排成一条，每段开头和画面对一次（为什么这么排，写在文件开头）。marks 是每一段在成片里从第几秒到第几秒。"""
    size = Fraction(PLAIN_AAC_SAMPLES, sound.rate) if sound.codec == PLAIN_AAC else specs[runs[0].path].sound_step
    parts: list[Part] = []
    cursor: Fraction | None = None  # 声音已经排到第几秒
    opening = worst = Fraction(0)
    for number, (run, start, end) in enumerate(zip(runs, marks, marks[1:])):
        path, spec = run.path, specs[run.path]
        if spec.sound not in (None, sound):
            path = folder / f"converted_{number:03d}.mp4"
            spec = _convert_sound(program, run.path, sound, path)
        times = [start - spec.time_of(run.start) + packet.at * spec.sound_tick for packet in spec.audio]  # 每一包该在成片的第几秒放
        wanted = [n for n, time in enumerate(times) if time + size / 2 < end and (not run.start or time + size / 2 >= start)]
        if cursor is None:
            cursor = opening = times[wanted[0]] if wanted else Fraction(0)
        while wanted and cursor - times[wanted[0]] > size / 2:  # 晚了半包以上：丢掉开头的一包
            del wanted[0]
        quiet = round(((times[wanted[0]] if wanted else end) - cursor) / size)  # 早了几包，就垫几包静音
        if quiet > 0 and sound.codec == PLAIN_AAC:  # 别的种类要垫的，_plan_sound 已经改成转成普通 AAC 了
            output = folder / f"quiet_{number:03d}.mp4"
            _ffmpeg(program, "-f", "lavfi", "-i", f"anullsrc=r={sound.rate}:cl={sound.layout}", "-t", float((quiet + 1) * size), "-c:a", "aac",
                    "-bsf:a", f"noise=drop='gte(n,{quiet})'", output)  # 编码器收尾时会多吐一包，所以数着要
            parts.append(Part(output, quiet * size, quiet))
            cursor += quiet * size
        if wanted:
            output = folder / f"sound_{number:03d}.mp4"
            _ffmpeg(program, "-copyts", "-i", path, "-map", "0:a:0", "-c", "copy",
                    "-bsf:a", f"noise=drop='lt(n,{wanted[0]})+gt(n,{wanted[-1]})'", output)
            parts.append(Part(output, len(wanted) * size, len(wanted)))
            worst = max(worst, abs(cursor - times[wanted[0]]))
            cursor += len(wanted) * size
    return Track(parts, size, opening, float(worst))


def _write_list(path: Path, parts: list[Part]) -> Path:
    """写给 ffmpeg 的清单：按什么顺序接、每一截占多久。按累计的时间取整，接得再多误差也不会攒起来。"""
    lines, start = ["ffconcat version 1.0"], Fraction(0)
    for part in parts:
        end = start + part.seconds
        lines += [f"file '{part.path.name}'", f"duration {round(end * 10**6) - round(start * 10**6)}us"]
        start = end
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _put_together(program: str, pictures: list[Part], track: Track | None, sound: Sound | None, labelled: Path, folder: Path, output: Path) -> None:
    """画面一条、声音一条，原样装进一个 mp4。labelled 只借它文件头里的说明，主要是「这是 AI 生成的」标识。"""
    inputs, maps = ["-f", "concat", "-i", _write_list(folder / "pictures.txt", pictures)], ["-map", "0:v"]
    if track and sound:
        inputs += ["-f", "concat", "-i", _write_list(folder / "sounds.txt", track.parts)]
        maps += ["-map", "1:a", "-bsf:a", f"setts=ts=N*{round(track.size * sound.rate)}{round(track.opening * sound.rate):+d}"]
    _ffmpeg(program, "-copyts", *inputs, "-i", labelled, *maps, "-map_metadata", 2 if track else 1, "-c", "copy",
            "-movflags", "+faststart+use_metadata_tags", output)


def _fingerprints(program: str, path: Path) -> list[str]:
    """逐帧解开，每帧算一个指纹。两边指纹一样，画面就一个像素都没变。"""
    raw = ("-reinit_filter", 0)  # 几段的颜色标记不一样时，ffmpeg 会先把后面的换算成第一段那种再给，这里要没换算过的
    done = _ffmpeg(program, *raw, "-i", path, "-map", "0:V:0", "-fps_mode", "passthrough", "-f", "framehash", "-hash", "murmur3", "-")
    return [line.rpartition(",")[2].strip() for line in done.stdout.splitlines() if not line.startswith("#")]


def _check(
    program: str, runs: list[Piece], chunks: list[Chunk], pictures: list[Part], track: Track | None, output: Path, originals: dict[Path, list[str]]
) -> Spec:
    """接完当场核对，返回成片的规格。原样搬的帧解开以后要和原片一模一样，每一截开头的时间、总帧数、声音的包数都要对。差一点都不算接成。"""
    film, shown = read_spec(program, output), _fingerprints(program, output)
    at, start = 0, Fraction(0)
    for chunk, part in zip(chunks, pictures):
        run = runs[chunk.run]
        if chunk.copied:
            if run.path not in originals:
                originals[run.path] = _fingerprints(program, run.path)
            if shown[at:at + part.count] != originals[run.path][chunk.start:chunk.stop]:
                raise FilmError(f"{run.name}原样搬过去以后，画面和原片对不上，没有存")
        if at >= len(film.video) or abs(film.time_of(at) - start) > TIME_SLACK:
            raise FilmError(f"{run.name}接上去的时间不对，没有存")
        at += part.count
        start += part.seconds
    if at != len(shown) or len(film.audio) != sum(part.count for part in (track.parts if track else [])):
        raise FilmError("接出来的帧数或者声音长度不对，没有存")
    return film


def join(program: str, pieces: list[Piece], output: Path, rewrite: bool = False, originals: dict[Path, list[str]] | None = None, like: Path | None = None) -> dict:
    """把几段接成一条，返回这条片子的基本情况。有哪一帧非重新编码不可、又没人点头（rewrite），就不接，把原因说出来。

    like 是几段里的哪个文件，成片的规格照它来；不给就照第一段。
    originals 存着算过的原片指纹：同一份原片要切好几段时传同一个进来，不用每次重算。
    """
    runs = _runs(pieces)
    specs = {run.path: read_spec(program, run.path) for run in runs}
    lead = specs[like or runs[0].path]
    target, chunks = _plan_pictures(runs, specs, lead)
    sound = _plan_sound(runs, specs, lead)
    reasons = _reasons(runs, specs, target, chunks, sound)
    if reasons and not rewrite:
        odd = any(_differences(specs[run.path], lead) for run in runs)
        raise NeedsRewrite(reasons, f"想一点都不损失，就照成片的规格（{target}）重出不一样的那段。" if odd else "")

    originals = {} if originals is None else originals
    with tempfile.TemporaryDirectory(prefix="joining_", dir=output.parent, ignore_cleanup_errors=True) as work:
        folder, pictures, marks = Path(work), [], [Fraction(0)]
        for number, chunk in enumerate(chunks):
            path = runs[chunk.run].path
            pictures.append(_write_picture(program, path, specs[path], chunk, target, folder / f"picture_{number:03d}.mp4"))
        for number in range(len(runs)):
            marks.append(marks[-1] + sum(part.seconds for chunk, part in zip(chunks, pictures) if chunk.run == number))
        track = _lay_sound(program, runs, specs, sound, marks, folder) if sound else None
        labelled = next((run.path for run in runs if specs[run.path].labelled), runs[0].path)  # 有一段是 AI 生成的，成片就得带上标识
        _put_together(program, pictures, track, sound, labelled, folder, output)

    film = _check(program, runs, chunks, pictures, track, output, originals)
    total, copied = len(film.video), sum(chunk.frames for chunk in chunks if chunk.copied)
    words = [f"{copied} 帧画面是原样搬过来的，逐帧和原片比过，一模一样" if copied else "", f"{total - copied} 帧重新编码过" if total > copied else "",
             f"声音也接上了，和画面最多错开 {track.worst * 1000:.0f} 毫秒" if track else "这几段都没有声音"]
    return {
        "parts": len(pieces),
        "frames": total,
        "copied_frames": copied,  # 原样搬过来的有几帧；剩下的重新编码过
        "seconds": round(float(marks[-1]), 2),
        "fps": target.fps,
        "width": film.seen_size[0],
        "height": film.seen_size[1],
        "codec": film.codec,
        "plays_in_browser": film.codec in PLAYABLE,
        "has_audio": film.sound is not None,
        "resized_parts": [number for number, piece in enumerate(pieces, start=1) if specs[piece.path].seen_size != target.seen_size],
        "retimed_parts": [number for number, piece in enumerate(pieces, start=1) if specs[piece.path].fps != target.fps],
        "words": "；".join(filter(None, words)) + "。",
    }
