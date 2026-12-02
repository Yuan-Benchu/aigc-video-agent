"""命令行评测。

评一个文件：
  python scripts/evaluate.py one data/files/xxx.mp4 --input-image data/files/xxx_input.jpg --text 江东周瑜 --text "火烧赤壁 208"
比一批结果的多样性（同一句提示词、不同 seed 生成的几个文件）：
  python scripts/evaluate.py diversity a.png b.png c.png
加上指令遵循度（要调看图模型，会花一点钱，所以必须自己写上 --prompt 才会跑）：
  python scripts/evaluate.py one xxx.png --prompt "一只橘猫趴在窗台上" --ask "猫是不是橘色的" --ask "是不是在窗台上"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.evaluation.adherence import measure_adherence  # noqa: E402
from app.evaluation.diversity import measure_diversity  # noqa: E402
from app.evaluation.media import read_clip  # noqa: E402
from app.evaluation.runner import evaluate_media  # noqa: E402


def run_one(args: argparse.Namespace) -> dict:
    judge = None
    if args.prompt:
        api_key = load_settings().siliconflow_api_key
        if not api_key:
            raise SystemExit("要测指令遵循度，得先在 .env 里填 SILICONFLOW_API_KEY")

        def judge(clip):
            return measure_adherence(clip, args.prompt, api_key=api_key, checklist=args.ask)

    report = evaluate_media(
        args.file,
        input_image_path=args.input_image,
        expected_texts=args.text,
        rigid_subject=args.rigid,
        read_text=not args.no_text,
        adherence_judge=judge,
    )
    print(f"{report['file']}：{report['kind']}，用了 {report['frames_used']}/{report['total_frames']} 帧")
    for check in report["checks"]:
        mark = "过  " if check["passed"] else "不过"
        sign = "≥" if check["keep"] == "at_least" else "≤"
        print(f"  [{mark}] {check['label']}：{check['value']}（线 {sign} {check['line']}）")
    for target in (report["metrics"].get("text") or {}).get("targets", []):
        seen = " → ".join(dict.fromkeys(step["observed"] or "（没读到）" for step in target["trace"]))
        print(f"  「{target['target']}」逐帧读到的是：{seen}")
    print("结论：", "全部过线" if report["passed"] else "有 %d 项没过" % len(report["problems"]))
    return report


def run_diversity(args: argparse.Namespace) -> dict:
    report = measure_diversity({path.name: read_clip(path) for path in args.files})
    print(f"一共 {report['count']} 个结果")
    print(f"  两两平均距离：{report['pairwise_distance_mean']}（0 是全一样，越大越不像）")
    print(f"  最像的一对：{report['most_alike_pair']}，距离 {report['most_alike_distance']}")
    print(f"  Vendi 分数：{report['vendi_score']}（相当于 {report['vendi_score']} 种不同的结果，占 {report['vendi_ratio']}）")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="评测生成的图片或视频")
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("one", help="评一个文件")
    one.add_argument("file", type=Path)
    one.add_argument("--input-image", type=Path, help="图生图/图生视频时给模型的那张图")
    one.add_argument("--text", action="append", default=[], help="画面里应该出现的字，可以写多次")
    one.add_argument("--rigid", action="store_true", help="主体是商品、招牌这类硬物时加上，会多查一条形状线")
    one.add_argument("--no-text", action="store_true", help="不跑认字")
    one.add_argument("--prompt", help="生成时用的提示词；写了才会测指令遵循度（要花钱）")
    one.add_argument("--ask", action="append", default=[], help="额外的是/否小问题，可以写多次")
    one.add_argument("--json", type=Path, help="把完整结果存成 JSON 文件")
    one.set_defaults(run=run_one)

    diversity = commands.add_parser("diversity", help="比一批结果互相像不像")
    diversity.add_argument("files", type=Path, nargs="+")
    diversity.add_argument("--json", type=Path)
    diversity.set_defaults(run=run_diversity)

    args = parser.parse_args()
    report = args.run(args)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
