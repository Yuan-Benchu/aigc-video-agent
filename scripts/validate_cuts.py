"""拿手头的真实视频验两样东西：找切点准不准，相邻两段接不接得上的数落在哪。全程在本机做，不调模型。

    python scripts/validate_cuts.py 放视频的文件夹 [--known 文件名开头=秒 ...] [--json 结果.json]

做法：把文件夹里的视频两两接成一条（N 条就有 N×(N−1) 种接法），接的地方就是位置已知的切点。
某条片子自己中途切过镜头的，用 --known 说出来（比如 --known ef4201a3=0.67），也算进已知切点。
然后让找切点的程序去找，数找到几个、漏了几个、多报几个；同时量每个接点两边的色调相似度和亮度差。

README 里「找切点准不准」和「相邻两镜接不接得上」两张表的数就是这么来的。
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.media import VIDEO_EXTENSIONS, read_clip  # noqa: E402
from app.evaluation.shots import find_cuts_in_file  # noqa: E402
from app.storyboard.film import PLAIN_CODECS, assemble, check_joins, read_ends  # noqa: E402


def seconds_of(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    try:
        return capture.get(cv2.CAP_PROP_FRAME_COUNT) / (capture.get(cv2.CAP_PROP_FPS) or 1.0)
    finally:
        capture.release()


def known_cuts_of(path: Path, known: dict[str, list[float]]) -> list[float]:
    return [second for prefix, seconds in known.items() if path.name.startswith(prefix) for second in seconds]


def validate(videos: list[Path], known: dict[str, list[float]]) -> list[dict]:
    lengths = {path: seconds_of(path) for path in videos}
    ends = {path: read_ends(path) for path in videos}
    rows = []
    with tempfile.TemporaryDirectory() as work:
        joined = Path(work) / "joined.mp4"
        for before, after in itertools.permutations(videos, 2):
            assemble([before, after], joined, PLAIN_CODECS)
            clip = read_clip(joined)
            found = [round(clip.time_of(cut.first_after), 2) for cut in find_cuts_in_file(joined, clip)]
            join_at = round(lengths[before], 2)
            expected = known_cuts_of(before, known) + [join_at] + [round(lengths[before] + second, 2) for second in known_cuts_of(after, known)]
            # 找到的切点时间是评测抽到的那一帧的时间，和真实位置最多差一个多取样间隔
            tolerance = clip.sample_interval_seconds * 1.5 + 0.05
            hit = [second for second in expected if any(abs(second - time) <= tolerance for time in found)]
            join = check_joins([(1, ends[before]), (2, ends[after])])[0]
            rows.append({
                "before": before.name,
                "after": after.name,
                "expected": expected,
                "found": found,
                "join_found": join_at in hit,
                "missed": [second for second in expected if second not in hit],
                "extra": [time for time in found if not any(abs(second - time) <= tolerance for second in expected)],
                "tone_similarity": join["tone_similarity"],
                "brightness_jump": join["brightness_jump"],
                "join_passed": join["passed"],
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--known", action="append", default=[], metavar="文件名开头=秒", help="这条片子自己在第几秒切过镜头，可以写多次")
    parser.add_argument("--json", type=Path, help="把每一种接法的明细存成 JSON")
    args = parser.parse_args()

    known: dict[str, list[float]] = {}
    for item in args.known:
        prefix, _, second = item.partition("=")
        known.setdefault(prefix, []).append(float(second))
    videos = sorted(path for path in args.folder.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS - {".gif"} and "_film" not in path.name)
    if len(videos) < 2:
        sys.exit("文件夹里至少要有两条视频")

    rows = validate(videos, known)
    expected = sum(len(row["expected"]) for row in rows)
    print(f"{len(videos)} 条视频，{len(rows)} 种接法")
    print(f"找切点：接的地方找到 {sum(row['join_found'] for row in rows)} / {len(rows)}；"
          f"全部已知切点找到 {expected - sum(len(row['missed']) for row in rows)} / {expected}；多报 {sum(len(row['extra']) for row in rows)} 个")
    for row in rows:
        if row["missed"] or row["extra"]:
            print(f"  {row['before'][:8]} 接 {row['after'][:8]}：应该有 {row['expected']}，找到 {row['found']}")
    print(f"接不接得上：色调相似度中位数 {statistics.median(row['tone_similarity'] for row in rows):.2f}，"
          f"亮度差中位数 {statistics.median(row['brightness_jump'] for row in rows):.2f}，判成接得上的 {sum(row['join_passed'] for row in rows)} 种")
    for row in rows:
        if row["join_passed"]:
            print(f"  {row['before'][:8]} 接 {row['after'][:8]}：色调相似度 {row['tone_similarity']}，亮度差 {row['brightness_jump']}")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
