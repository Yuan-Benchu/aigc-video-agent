"""改一条现成片子中间的一段：先切开，换掉一段，再接回去，看接不接得上。全程在本机做，不调模型。

    python scripts/edit_shots.py split 片子.mp4 输出文件夹
        按切镜头的位置把片子切成几段，每段的第一帧、最后一帧各存一张 png。能原样切出来的，另存成 shot_01.mp4 这样的文件。

    python scripts/edit_shots.py replace 片子.mp4 2 新的第二段.mp4 新片子.mp4
        把第 2 段换成新的，再接回去。没换的几段直接从原片里拿，画面和声音原样不动；尺寸、帧率照原片来。

    python scripts/edit_shots.py join 新片子.mp4 甲.mp4 乙.mp4 丙.mp4
        按给的顺序接成一条。

接之前都会说出每个接的地方色调和亮度对不对得上。有几帧非重新编码不可时（规格不一样，或者切口不是关键帧），
先不接，说清是哪一段、为什么、有几帧；看过了还要接，就加上 --rewrite。

中间那一步（重新出一段）用平台来做：拿那一段的第一帧 png 去「图生图」改，再拿改好的图去「图生视频」重新出这一段。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.media import read_image  # noqa: E402
from app.storyboard.film import Ends, assemble, check_joins, read_ends, split_at_cuts  # noqa: E402
from app.storyboard.lossless import FilmError, Piece  # noqa: E402


def run_split(args: argparse.Namespace) -> None:
    shots = split_at_cuts(args.video, args.output_dir)
    print(f"切成 {len(shots)} 段，放在 {args.output_dir}")
    for shot in shots:
        print(f"  第 {shot['shot']} 段：从第 {shot['start_seconds']} 秒开始，长 {shot['seconds']} 秒（{shot['frames']} 帧），第一帧 {shot['first_frame']}，"
              + (shot["file"] or f"没有单独存成文件：{shot['why']}"))
    (args.output_dir / "shots.json").write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")


def join(pieces: list[Path | Piece], ends: list[Ends], args: argparse.Namespace, like: Path | None = None) -> None:
    for place in check_joins(list(enumerate(ends, start=1))):
        print(place["words"].replace("镜头", "第", 1).replace(" → ", " 段接第 ", 1).replace("：", " 段：", 1))
    film = assemble(pieces, args.output, rewrite=args.rewrite, like=like)
    print(f"接成 {args.output}：{film['parts']} 段，{film['seconds']} 秒，{film['width']}×{film['height']}。{film['words']}")


def run_replace(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory() as folder:
        shots = split_at_cuts(args.video, Path(folder))
        if not 1 <= args.number <= len(shots):
            raise FilmError(f"这条片子切成了 {len(shots)} 段，没有第 {args.number} 段")
        ends = [Ends(read_image(Path(folder, shot["first_frame"])), read_image(Path(folder, shot["last_frame"])), shot["fps"]) for shot in shots]
    pieces = [Piece(args.video, shot["start_frame"], shot["start_frame"] + shot["frames"], f"第 {shot['shot']} 段") for shot in shots]
    pieces[args.number - 1], ends[args.number - 1] = Piece(args.part, name=f"第 {args.number} 段"), read_ends(args.part)
    join(pieces, ends, args, like=args.video)


def run_join(args: argparse.Namespace) -> None:
    join(args.parts, [read_ends(path) for path in args.parts], args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    split = commands.add_parser("split", help="按切镜头的位置切成几段")
    split.add_argument("video", type=Path)
    split.add_argument("output_dir", type=Path)
    split.set_defaults(run=run_split)
    replace = commands.add_parser("replace", help="把其中一段换成新的，再接回去，没换的原样不动")
    replace.add_argument("video", type=Path)
    replace.add_argument("number", type=int, help="换掉第几段")
    replace.add_argument("part", type=Path, help="新的那一段")
    replace.add_argument("output", type=Path)
    replace.set_defaults(run=run_replace)
    in_order = commands.add_parser("join", help="把几段按顺序接成一条，并检查接的地方")
    in_order.add_argument("output", type=Path)
    in_order.add_argument("parts", type=Path, nargs="+")
    in_order.set_defaults(run=run_join)
    for command in (replace, in_order):
        command.add_argument("--rewrite", action="store_true", help="非重新编码不可的那几帧，重新编码也要接")
    args = parser.parse_args()
    try:
        args.run(args)
    except FilmError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
