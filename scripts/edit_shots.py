"""改一条现成片子中间的一段：先切开，换掉一段，再接回去，看接不接得上。全程在本机做，不调模型。

    python scripts/edit_shots.py split 片子.mp4 输出文件夹
        按切镜头的位置把片子切成几段：shot_01.mp4、shot_02.mp4……每段的第一帧另存一张 png。

    python scripts/edit_shots.py join 新片子.mp4 shot_01.mp4 新的第二段.mp4 shot_03.mp4
        按给的顺序接成一条，并说出每个接的地方色调和亮度对不对得上。

中间那一步（换掉一段）用平台来做：拿那一段的第一帧 png 去「图生图」改，再拿改好的图去「图生视频」重新出这一段。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.storyboard.film import PLAIN_CODECS, FilmError, assemble, check_joins, read_ends, split_at_cuts  # noqa: E402


def run_split(args: argparse.Namespace) -> None:
    shots = split_at_cuts(args.video, args.output_dir)
    print(f"切成 {len(shots)} 段，放在 {args.output_dir}")
    for shot in shots:
        print(f"  {shot['file']}  从第 {shot['start_seconds']} 秒开始，长 {shot['seconds']} 秒（{shot['frames']} 帧），第一帧 {shot['first_frame']}")
    (args.output_dir / "shots.json").write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")


def run_join(args: argparse.Namespace) -> None:
    for join in check_joins([(number, read_ends(path)) for number, path in enumerate(args.parts, start=1)]):
        print(join["words"].replace("镜头", "第", 1).replace(" → ", " 段接第 ", 1).replace("：", " 段：", 1))
    film = assemble(args.parts, args.output, PLAIN_CODECS)  # 用播放器看；要在浏览器里直接放，用页面上的「接成一条」
    print(f"接成 {args.output}：{film['parts']} 段，{film['seconds']} 秒，{film['width']}×{film['height']}，没有声音")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    split = commands.add_parser("split", help="按切镜头的位置切成几段")
    split.add_argument("video", type=Path)
    split.add_argument("output_dir", type=Path)
    split.set_defaults(run=run_split)
    join = commands.add_parser("join", help="把几段按顺序接成一条，并检查接的地方")
    join.add_argument("output", type=Path)
    join.add_argument("parts", type=Path, nargs="+")
    join.set_defaults(run=run_join)
    args = parser.parse_args()
    try:
        args.run(args)
    except FilmError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
