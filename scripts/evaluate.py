"""命令行评测。

评一个文件：
  python scripts/evaluate.py one data/files/xxx.mp4 --input-image data/files/xxx_input.jpg --text 江东周瑜 --text "火烧赤壁 208"
比一批结果的多样性（同一句提示词、不同 seed 生成的几个文件）：
  python scripts/evaluate.py diversity a.png b.png c.png
指标或及格线改了以后，把评过的任务照原来的条件整批重评一遍（在本机算，只用 CPU）：
  python scripts/evaluate.py refresh
打印成绩表（按型号汇总；有人工判定的话，再列出评测和人对不对得上）：
  python scripts/evaluate.py summary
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
from app.evaluation.adherence import look_with_model  # noqa: E402
from app.evaluation.diversity import measure_diversity  # noqa: E402
from app.evaluation.media import read_clip  # noqa: E402
from app.evaluation.human import measure_agreement, suggest_lines  # noqa: E402
from app.evaluation.records import (  # noqa: E402
    collect,
    evaluate_task_result,
    inputs_of,
    judged_before,
    read_json,
    write_json,
)
from app.evaluation.runner import evaluate_media  # noqa: E402
from app.evaluation.summary import DIMENSIONS, summarize  # noqa: E402
from app.evaluation.text import build_rapidocr_engine  # noqa: E402
from app.providers.catalog import build_model_listings  # noqa: E402
from app.tasks.store import TaskStore  # noqa: E402


def run_one(args: argparse.Namespace) -> dict:
    judge = None
    if args.prompt:
        api_key = load_settings().siliconflow_api_key
        if not api_key:
            raise SystemExit("要让看图模型来判，得先在 .env 里填 SILICONFLOW_API_KEY")

        def judge(clip):
            return look_with_model(clip, args.prompt, api_key=api_key, checklist=args.ask, read_text=bool(args.text))

    report = evaluate_media(
        args.file,
        input_image_path=args.input_image,
        expected_texts=args.text,
        rigid_subject=args.rigid,
        read_text=not args.no_text,
        model_judge=judge,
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


def run_refresh(args: argparse.Namespace) -> dict:
    settings = load_settings()
    store = TaskStore(settings.database_path)
    engine = build_rapidocr_engine()
    changed = {}
    for path in sorted(settings.evaluations_dir.glob("*.json")):
        task = store.get(path.stem)
        if task is None or not task.result_path or not Path(task.result_path).is_file():
            print(f"  跳过 {path.stem[:8]}：任务或结果文件已经不在了")
            continue
        before = read_json(path)
        # 看图模型上次的回答原样带过来，重评不会再花钱
        after = evaluate_task_result(task, **inputs_of(before), ocr_engine=engine, model_judge=judged_before(before))
        write_json(path, after)
        changed[task.id] = {"before": before.get("problems", []), "after": after["problems"]}
        note = "结论没变" if before.get("problems", []) == after["problems"] else "结论变了"
        print(f"  {task.id[:8]} {task.provider}：{len(after['problems'])} 项没过（{note}）")
        for problem in after["problems"]:
            print(f"      {problem}")
    store.close()
    print(f"重评了 {len(changed)} 条")
    return changed


def run_summary(args: argparse.Namespace) -> dict:
    settings = load_settings()
    store = TaskStore(settings.database_path)
    labels = {listing.provider.name: listing.provider.label for listing in build_model_listings(settings)}
    entries, pairs = collect(settings.evaluations_dir, settings.verdicts_dir, store.get, labels)
    store.close()
    rows = summarize(entries)
    titles = ["型号", "评过", "全部过线"] + [label for _, label, _ in DIMENSIONS] + ["文字总分"]
    print("| " + " | ".join(titles) + " |")
    print("|" + "---|" * len(titles))
    for row in rows:
        cells = [row["group"], str(row["samples"]), str(row["all_passed"])]
        for key, _, _ in DIMENSIONS:
            counted = row["dimensions"].get(key)
            cells.append(f"{counted['passed']}/{counted['checked']}" if counted else "—")
        cells.append("—" if row["text_v_score_mean"] is None else str(row["text_v_score_mean"]))
        print("| " + " | ".join(cells) + " |")
    agreement = measure_agreement(pairs) if pairs else None
    if agreement is None:
        print("还没有人工判定，没法说评测准不准。")
    else:
        overall = agreement["overall"]
        print(
            f"和人工判定对比：{overall['samples']} 条里 {overall['agreed']} 条一致，"
            f"误报 {len(overall['false_alarms'])} 条，漏报 {len(overall['missed'])} 条。"
        )
        for item in agreement["dimensions"].values():
            print(
                f"  {item['label']}：{item['agreed']}/{item['samples']} 条一致，"
                f"误报 {len(item['false_alarms'])}，漏报 {len(item['missed'])}"
            )
    suggestions = suggest_lines(pairs)
    for item in suggestions:
        print(
            f"  调线建议 {item['metric']}：现在 {item['current_line']}（一致 {item['current_agreement']}），"
            f"挪到 {item['suggested_line']}（一致 {item['suggested_agreement']}，{item['samples']} 条样本）"
        )
    return {"models": rows, "agreement": agreement, "line_suggestions": suggestions}


def main() -> None:
    parser = argparse.ArgumentParser(description="评测生成的图片或视频")
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("one", help="评一个文件")
    one.add_argument("file", type=Path)
    one.add_argument("--input-image", type=Path, help="图生图/图生视频时给模型的那张图")
    one.add_argument("--text", action="append", default=[], help="画面里应该出现的字，可以写多次")
    one.add_argument("--rigid", action="store_true", help="主体是商品、招牌这类硬物时加上，会多查一条形状线")
    one.add_argument("--no-text", action="store_true", help="不跑认字")
    one.add_argument("--prompt", help="生成时用的提示词；写了才会让看图模型判照没照做、有没有画坏（要花钱）")
    one.add_argument("--ask", action="append", default=[], help="额外的是/否小问题，可以写多次")
    one.add_argument("--json", type=Path, help="把完整结果存成 JSON 文件")
    one.set_defaults(run=run_one)

    diversity = commands.add_parser("diversity", help="比一批结果互相像不像")
    diversity.add_argument("files", type=Path, nargs="+")
    diversity.add_argument("--json", type=Path)
    diversity.set_defaults(run=run_diversity)

    refresh = commands.add_parser("refresh", help="把评过的任务照原来的条件整批重评")
    refresh.add_argument("--json", type=Path)
    refresh.set_defaults(run=run_refresh)

    summary = commands.add_parser("summary", help="按型号汇总的成绩表")
    summary.add_argument("--json", type=Path)
    summary.set_defaults(run=run_summary)

    args = parser.parse_args()
    report = args.run(args)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
