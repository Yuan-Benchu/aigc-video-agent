"""拿手头的真实视频验「接成一条」：画面有没有被动过，声音对不对得上，该先问的有没有先问。全程在本机做，不调模型。

    python scripts/validate_film.py run data/files    量一遍，每一种接法的明细存进 docs/film/joins.json（几分钟，要有 ffmpeg）
    python scripts/validate_film.py show              只读 docs/film/joins.json，重新算一遍，打出成绩

两种做法在同一批片子上量：
- 新的：用 ffmpeg 把压好的数据原样搬过去（app/storyboard/lossless.py）。
- 旧的：用 OpenCV 一帧一帧解开，再重新编码一遍（没有 ffmpeg 时还走这条路）。

量四样：
1. 接：几条视频两两相接，自己接自己也算（7 条就是 49 种接法）。规格同不同，用 OpenCV 另外读一遍尺寸和帧率来定。
   规格一样的应该直接接成。成片和原片都逐帧解开来比，数一个像素都没变的有几帧；变了的，量差多少（PSNR，单位是分贝，越大越像）。
   规格不一样的应该先停下来问，而且说对差在哪几项。点了头再接一遍，看第一段是不是还一帧没动。
2. 声音：带声音的片子自己接 6 遍，拿原片的声音去成片里找，看每一段错开了几毫秒。另外和 ffmpeg 自带的拼接（concat）比。
3. 改中间一段：切开、换一段、接回去，没换的那些帧还有几帧和原片一模一样。
4. 文件里「AI 生成」的标识（AIGC 字段）和声音还在不在。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from itertools import product
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.benchmark.score import luck  # noqa: E402
from app.config import PROJECT_ROOT  # noqa: E402
from app.storyboard import film as film_tools  # noqa: E402
from app.storyboard.film import CODECS, assemble, split_at_cuts  # noqa: E402
from app.storyboard.lossless import NeedsRewrite, Piece, _ffmpeg, find_ffmpeg, read_spec  # noqa: E402

RESULTS = PROJECT_ROOT / "docs" / "film" / "joins.json"
REPEATS = 6  # 量声音时，一条片子自己接自己几遍
SEARCH_SECONDS = 0.4  # 在该在的位置前后多远以内找那段声音
# 改中间一段的四道题：手里现成的片子是哪几条接成的，换掉第几段，换成哪一条。
# 前两道每一段开头都是关键帧。第二道换上去的尺寸、帧率都和片子不一样，应该先问，而且只有换上去的那段要重新编码。
# 后两道是模型自己在中途切了镜头的那条，第二段开头不是关键帧；最后一道换掉的是前一段，没换的第二段得从片子中间接起，应该先问
THREE = ("91f98463", "2cb696e2", "9eff3cd0")
RECUTS = ((THREE, 1, "9eff3cd0"), (THREE, 1, "2cb696e2"), (("ef4201a3",), 2, "ef4201a3"), (("ef4201a3",), 1, "ef4201a3"))


# ---- 量具。成片里的每一帧该是哪一帧，这里另算一遍、另比一遍，不用 lossless.py 自己的核对，免得自己考自己 ----


def shape_of(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    try:
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return {"尺寸": f"{width}×{height}", "帧率": round(capture.get(cv2.CAP_PROP_FPS), 2)}
    finally:
        capture.release()


def frames_of(program: str, path: Path) -> np.ndarray:
    """逐帧解开，一行是一帧，要没换算过颜色的原始数据（YUV）。

    不用 OpenCV 读：它给的是换算成 RGB 以后的。前后两段的颜色标记不一样时，它会拿后一段的标记去换算前一段的最后两帧，
    数据一点没动，读出来却不一样。
    """
    output = path.with_suffix(".yuv")
    _ffmpeg(program, "-reinit_filter", 0, "-i", path, "-map", "0:V:0", "-fps_mode", "passthrough", "-f", "rawvideo", output)
    frames = np.fromfile(output, np.uint8).reshape(len(read_spec(program, path).video), -1)
    output.unlink()
    return frames


def compare(originals: np.ndarray, written: np.ndarray) -> dict:
    """成片的每一帧和它该是的那张原片比。多出来的、少了的，都算不一样。"""
    same, likeness = 0, []
    for original, mine in zip(originals, written):
        error = float(np.mean((original.astype(np.float32) - mine.astype(np.float32)) ** 2))
        same += error == 0
        if error:
            likeness.append(10 * np.log10(255**2 / error))
    return {"frames": max(len(originals), len(written)), "same": same, "psnr": round(float(statistics.median(likeness)), 1) if likeness else None}


def label_of(program: str, path: Path) -> str:
    """文件头里「AI 生成」的标识。没有就是空的。"""
    lines = _ffmpeg(program, "-i", path, "-f", "ffmetadata", "-").stdout.splitlines()
    return next((line for line in lines if line.startswith("AIGC=")), "")


def sound_of(program: str, path: Path, rate: int) -> np.ndarray:
    """把声音从头到尾连着解开，浏览器就是这么放的。"""
    output = path.with_suffix(".pcm")
    _ffmpeg(program, "-i", path, "-map", "0:a:0", "-ac", 1, "-ar", rate, "-f", "s16le", output)
    return np.fromfile(output, np.int16).astype(np.float64)


def offset_of(film: np.ndarray, clip: np.ndarray, expected: int, rate: int) -> tuple[float, float]:
    """拿原片中间的一大截声音去成片里找最像的地方：比该在的位置晚了几毫秒（早了是负的），有多像（1 是一样）。"""
    middle, reach = clip[rate // 2:len(clip) - rate // 2], int(SEARCH_SECONDS * rate)
    start = max(0, expected + rate // 2 - reach)
    window = film[start:expected + rate // 2 + len(middle) + reach]
    size = 1 << (len(window) + len(middle) - 1).bit_length()
    scores = np.fft.irfft(np.fft.rfft(window, size) * np.conj(np.fft.rfft(middle, size)), size)[:len(window) - len(middle) + 1]
    best = int(np.argmax(scores))
    alike = float(np.corrcoef(window[best:best + len(middle)], middle)[0, 1])
    return round((start + best - expected - rate // 2) / rate * 1000, 1), round(alike, 3)


# ---- 每一样怎么量 ----


def try_join(program: str, before: Path, after: Path, output: Path) -> dict:
    shapes, label = (shape_of(before), shape_of(after)), label_of(program, before)
    differs = [item for item in shapes[0] if shapes[0][item] != shapes[1][item]]
    first = frames_of(program, before)
    both = first if differs else np.concatenate([first, frames_of(program, after)])

    def extras() -> dict:
        return {"label_kept": bool(label) and label_of(program, output) == label, "has_sound": read_spec(program, output).sound is not None}

    row = {"before": before.stem, "after": after.stem, "differs": differs,
           "should_have_sound": any(read_spec(program, path).sound for path in (before, after)), "asked": []}
    try:
        assemble([before, after], output)
        row["new"] = {**compare(both, frames_of(program, output)), **extras()}
    except NeedsRewrite as error:
        row["asked"] = [f"{name}：{why}" for name, why in error.reasons]
        assemble([before, after], output, rewrite=True)
        row["agreed"] = {**compare(first, frames_of(program, output)[:len(first)]), **extras()}  # 只比第一段
    old = assemble([before, after], output, CODECS)
    row["old"] = {**({"frames": old["frames"]} if differs else compare(both, frames_of(program, output))), **extras()}
    return row


def try_sound(program: str, clip: Path) -> list[dict]:
    spec = read_spec(program, clip)
    rate, seconds = spec.sound.rate, float(spec.time_of(len(spec.video)) - spec.time_of(0))
    names, ours, plain = clip.with_suffix(".txt"), clip.with_suffix(".ours.mp4"), clip.with_suffix(".plain.mp4")
    names.write_text(f"file '{clip.name}'\n" * REPEATS, encoding="utf-8")
    assemble([clip] * REPEATS, ours)
    _ffmpeg(program, "-f", "concat", "-i", names, "-c", "copy", plain)
    original, rows = sound_of(program, clip, rate), []
    for way, film in (("新的", ours), ("ffmpeg 自带的拼接", plain)):
        sound = sound_of(program, film, rate)
        found = [offset_of(sound, original, round(number * seconds * rate), rate) for number in range(REPEATS)]
        rows.append({"clip": clip.stem, "way": way, "picture_seconds": round(seconds * REPEATS, 3), "sound_seconds": round(len(sound) / rate, 3),
                     "off_ms": [off for off, _ in found], "alike": [alike for _, alike in found]})
    return rows


def recut_old(source: Path, number: int, replacement: Path, folder: Path, output: Path) -> None:
    """以前的做法：每一段先重写成单独的文件，接的时候再重写一遍。"""
    kept, film_tools.find_ffmpeg = film_tools.find_ffmpeg, lambda: None
    try:
        parts = [replacement if shot["shot"] == number else folder / shot["file"] for shot in split_at_cuts(source, folder, CODECS)]
        assemble(parts, output, CODECS)
    finally:
        film_tools.find_ffmpeg = kept


def try_recut(program: str, clips: dict[str, Path], members: tuple[str, ...], number: int, replacement: Path, folder: Path) -> dict:
    source, new, old = folder / "source.mp4", folder / "new.mp4", folder / "old.mp4"
    if len(members) > 1:
        assemble([clips[name] for name in members], source, rewrite=True)
    else:
        source.write_bytes(clips[members[0]].read_bytes())
    shots = split_at_cuts(source, folder / "new_parts")
    # 现在的做法：没换的直接从原片里拿
    pieces = [Piece(replacement) if shot["shot"] == number else Piece(source, shot["start_frame"], shot["start_frame"] + shot["frames"]) for shot in shots]
    asked: list[str] = []
    try:
        assemble(pieces, new, like=source)
    except NeedsRewrite as error:
        asked = [why for _, why in error.reasons]
        assemble(pieces, new, rewrite=True, like=source)
    recut_old(source, number, replacement, folder / "old_parts", old)
    before = frames_of(program, source)

    def kept(frames: np.ndarray) -> np.ndarray:
        moved, parts = len(frames) - len(before), []  # 换上去的那段长几帧，它后面的就往后挪几帧
        for shot in shots:
            start = shot["start_frame"] + (moved if shot["shot"] > number else 0)
            if shot["shot"] != number:
                parts.append(frames[start:start + shot["frames"]])
        return np.concatenate(parts)

    row = {"film": "＋".join(members), "cuts": [shot["start_frame"] for shot in shots[1:]], "replaced": number, "by": replacement.stem, "asked": asked,
           "should_have_sound": read_spec(program, source).sound is not None}
    for way, film in (("new", new), ("old", old)):
        # 尺寸、帧率都变了的，没有一帧还对得上，也没法比差多少
        match = compare(kept(before), kept(frames_of(program, film))) if shape_of(film) == shape_of(source) else {"frames": len(kept(before)), "same": 0, "psnr": None}
        row[way] = {**match, "has_sound": read_spec(program, film).sound is not None}
    return row


def run(folder: Path) -> None:
    program = find_ffmpeg()
    if program is None:
        sys.exit("没找到 ffmpeg，量不了。装上 imageio-ffmpeg（requirements.txt 里有）再跑")
    result: dict[str, list] = {"videos": [], "joins": [], "sound": [], "recuts": []}

    def save(words: str) -> None:  # 量完一样就存一次，中途停了不白跑
        RESULTS.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(words, flush=True)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        clips = {}
        for path in sorted(folder.glob("*.mp4")):
            if "_film" not in path.name:  # 平台自己接成的不算。只动拷出来的，原片不碰
                clips[path.stem[:8]] = Path(work, f"{path.stem[:8]}.mp4")
                clips[path.stem[:8]].write_bytes(path.read_bytes())
        for name, path in clips.items():
            spec = read_spec(program, path)
            result["videos"].append({"name": name, **shape_of(path), "frames": len(spec.video), "sound": spec.sound and str(spec.sound),
                                     "keyframes": sum(packet.key for packet in spec.video), "labelled": bool(label_of(program, path))})
        for before, after in product(clips.values(), repeat=2):
            result["joins"].append(try_join(program, before, after, Path(work, "joined.mp4")))
            save(f"接好 {len(result['joins'])} 种")
        for video in result["videos"]:
            if video["sound"]:
                result["sound"] += try_sound(program, clips[video["name"]])
                save(f"量好 {video['name']} 的声音")
        for order, (members, number, replacement) in enumerate(RECUTS):
            place = Path(work, f"recut_{order}")
            place.mkdir()
            result["recuts"].append(try_recut(program, clips, members, number, clips[replacement], place))
            save(f"改好第 {order + 1} 道题")


# ---- 算成绩 ----


def untouched(frames: dict) -> bool:
    return frames["same"] == frames["frames"]


def named(row: dict) -> set[str]:
    """它说差在哪几项。"""
    return {item for item in ("编码", "尺寸", "帧率", "像素格式") if any(f"{item} " in why.partition("（")[2] for why in row["asked"])}


def show(result: dict) -> None:
    joins = result["joins"]
    same, other = [row for row in joins if not row["differs"]], [row for row in joins if row["differs"]]
    copied = [row for row in same if not row["asked"]]
    print(f"{len(result['videos'])} 条真视频，{len(joins)} 种接法：规格一样的 {len(same)} 种，不一样的 {len(other)} 种")

    good = sum(untouched(row["new"]) for row in copied)
    old_good = sum(untouched(row["old"]) for row in same)
    likeness = [row["old"]["psnr"] for row in same if row["old"]["psnr"]]
    print(f"规格一样的：新的直接接成 {len(copied)} 种，{sum(row['new']['frames'] for row in copied)} 帧里 {sum(row['new']['same'] for row in copied)} 帧和原片一模一样；"
          f"旧的 {sum(row['old']['frames'] for row in same)} 帧里 {sum(row['old']['same'] for row in same)} 帧，变了的差多少，中位数 {statistics.median(likeness)} 分贝，最低 {min(likeness)}")
    print(f"  一帧都没变的接法：新的 {good} 种，旧的 {old_good} 种；新的多对 {good - old_good} 种，靠运气的可能 {luck(good, old_good)}")

    agreed = [row["agreed"] for row in other if row["asked"]]
    right = sum(named(row) == set(row["differs"]) for row in other)
    print(f"规格不一样的：新的先停下来问 {len(agreed)} 种，差在哪几项说对 {right} 种；旧的一种都不问，全部重新编码")
    print(f"  点了头以后，第一段 {sum(row['frames'] for row in agreed)} 帧里 {sum(row['same'] for row in agreed)} 帧还是一模一样")

    needed = [row["should_have_sound"] for row in joins]
    for way, films in (("新的", [row.get("new") or row["agreed"] for row in joins]), ("旧的", [row["old"] for row in joins])):
        print(f"{way}：该有声音的 {sum(needed)} 种里 {sum(film['has_sound'] for film, need in zip(films, needed) if need)} 种有；"
              f"「AI 生成」的标识，{len(joins)} 种里 {sum(film['label_kept'] for film in films)} 种还在")

    for row in result["sound"]:
        print(f"声音 {row['clip']} 自己接 {len(row['off_ms'])} 遍，{row['way']}：每段错开 {row['off_ms']} 毫秒，"
              f"声音总长 {row['sound_seconds']} 秒，画面 {row['picture_seconds']} 秒，和原来的声音像 {min(row['alike'])} 以上")
    for row in result["recuts"]:
        new, old = row["new"], row["old"]
        print(f"改一段：{row['film']} 在第 {row['cuts']} 帧切开，第 {row['replaced']} 段换成 {row['by']}。没换的 {new['frames']} 帧里和原片一模一样的，"
              f"新的 {new['same']} 帧，旧的 {old['same']} 帧；变了的差多少，新的 {new['psnr']} 分贝，旧的 {old['psnr']} 分贝"
              + (f"；声音新的{'在' if new['has_sound'] else '没了'}，旧的{'在' if old['has_sound'] else '没了'}" if row["should_have_sound"] else "")
              + (f"。新的先问了：{'；'.join(row['asked'])}" if row["asked"] else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="量一遍，存下明细").add_argument("folder", type=Path)
    commands.add_parser("show", help="只读存下的明细，重新算一遍")
    args = parser.parse_args()
    if args.command == "run":
        run(args.folder)
    show(json.loads(RESULTS.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
