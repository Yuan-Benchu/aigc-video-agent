"""写法考：同一个视频型号，同一张首帧、同一个 seed，只换提示词，看写得细值不值。

    python scripts/compare_video_prompts.py generate --budget 16   一句话那一组出视频（调收费接口；先算总价，超过 --budget 元就不开始）
    python scripts/compare_video_prompts.py review                 两组每一段都打分：本机量画面和字，看图模型照检查单看三遍，取多数（收费）
    python scripts/compare_video_prompts.py compare                同一道题两段左右盲比，左右各换一次（收费）
    python scripts/compare_video_prompts.py publish                汇总成 docs/benchmark/video_writing.json 和对照图（不调接口）

要答的是：片子没出好，是型号不行，还是提示词没写好。两组只差提示词：
- line    一句话。就是题库里的 motion，八九十个字，把动作说清楚
- detail  写细了。docs/benchmark/video_prompts/<题号>.txt 的第一部分，五六千字：画面、动作、时间、不许出现的都写齐
         这一组是 run_video_benchmark.py 考型号时出的，这里直接拿来用，不重出
尺子、检查单、改判的规矩和考型号时一样。每道题每组只出一次，第一次成功返回的就是成绩，不挑片。
裁判看的「要求」两组都是那一句话，它不知道哪一段的提示词写得细。

量法在出片之前定好：先比能直接用的各几段，再逐题看谁多对、谁少对；盲比两次都选同一段才算赢。都用符号检验算像不像运气。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np

from app.benchmark.score import luck, usable
from app.benchmark.store import DOCS, BenchmarkStore, load_checked
from app.config import load_settings
from app.evaluation.media import read_image
from app.evaluation.records import read_json, write_json
from app.intent.choose import fit_params
from app.intent.claude import IntentError, build_client
from app.intent.scoring import cost_usd, interval
from scripts import run_video_benchmark as exam
from scripts.run_benchmark import JUDGE, SEED, ask_judge, file_path, fitted, picture, sample_id

MODEL, RESOLUTION, SCENE = "siliconflow-minimax-h3", "480p", "ecommerce_ad"
ARMS = {"line": "一句话", "detail": "写细了"}
RESULT_PATH, SHEET_PATH = DOCS / "video_writing.json", DOCS / "video_writing.jpg"


def store_of(settings) -> BenchmarkStore:
    """一句话那一组单独存一份，不和考型号的成绩混在一起。"""
    return BenchmarkStore(settings.data_dir / "benchmark" / "video_writing")


def items_of(bank: dict) -> list[dict]:
    return bank["scenes"][SCENE]


def clips(settings) -> dict[str, dict[str, dict]]:
    """{题号: {组: 样本}}。写细了的那一组从考型号的结果里拿，要确认交的真是长提示词的第一部分。"""
    bank = exam.load_bank()
    detailed, lines = BenchmarkStore(settings.data_dir / "benchmark").samples(), store_of(settings).samples()
    frames, found = exam.ready_frames(settings, bank), {}

    def usable_now(item: dict, sample: dict) -> bool:
        """出成了，而且用的就是现在这张首帧：首帧重出过的，照旧首帧出的那段不能拿来比。"""
        return sample["status"] == "succeeded" and sample["frame"] == frames.get(item["id"], {}).get("file")

    for item in items_of(bank):
        key, pair = sample_id(item["id"], MODEL), {}
        first_part = exam.long_prompt(item).split(exam.DETAILS_FROM)[0].strip()
        if (sample := detailed.get(key)) and sample["sent"] == exam.digest(first_part) and usable_now(item, sample):
            pair["detail"] = sample
        if (sample := lines.get(key)) and sample["sent"] == exam.digest(item["prompt"]) and usable_now(item, sample):
            pair["line"] = sample
        found[item["id"]] = pair
    return found


def generate(settings, port: int, budget: float) -> None:
    bank, store = exam.load_bank(), store_of(settings)
    frames, have = exam.ready_frames(settings, bank), clips(settings)
    if lacking := [name for name, pair in have.items() if "detail" not in pair]:
        sys.exit(f"这几道题还没有写细了的那一段，先跑 run_video_benchmark.py generate：{'、'.join(lacking)}")
    todo = [item for item in items_of(bank) if "line" not in have[item["id"]]]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as client:
        listing = next(model for model in client.get("/api/meta").json()["models"] if model["id"] == MODEL)
        yuan = listing["yuan_per_second"][RESOLUTION] * bank["seconds"]
        print(f"要出 {len(todo)} 段，按价目表约 {yuan * len(todo):.2f} 元")
        if yuan * len(todo) > budget:
            sys.exit(f"超过了 {budget} 元的上限，没有开始")

        def one(item: dict) -> None:
            before = store.samples().get(sample_id(item["id"], MODEL))
            attempt = exam.next_attempt(before) or 1
            frame = frames[item["id"]]
            first = cv2.imencode(".jpg", exam.cut_to(read_image(file_path(settings, frame)), item["aspect"]), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            params = json.dumps({**fit_params(listing, "i2v", bank["seconds"], item["aspect"]), "resolution": RESOLUTION})
            task = exam.finished(client, {
                "model": MODEL, "capability": "i2v", "prompt": item["prompt"], "seed": str(SEED), "scene": SCENE, "params": params,
                "request_id": exam.request_number("writing", bank["version"], item["prompt"], MODEL, SEED, params, frame["file"], attempt),
            }, files={"image": ("first.jpg", first, "image/jpeg")})
            ok = task["status"] == "succeeded"
            store.save_sample({
                "id": sample_id(item["id"], MODEL), "scene": SCENE, "capability": "i2v", "prompt_id": item["id"], "model": MODEL, "seed": SEED,
                "prompt": item["prompt"], "sent": exam.digest(item["prompt"]), "characters": len(item["prompt"]), "frame": frame["file"],
                "resolution": RESOLUTION, "duration": bank["seconds"], "attempt": attempt, "task_id": task["id"], "status": task["status"],
                "error": task["error_message"] or "", "error_kind": task["error_kind"], "file": Path(task["result_url"]).name if ok else "",
                "seconds": task["elapsed_seconds"], "yuan": yuan if ok else 0.0, "dimensions": {}, "usable": False,
            })
            print(f"{item['id']}：{task['status']} {task['elapsed_seconds']} 秒 {(task['error_message'] or '')[:120]}", flush=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(one, todo))


def review(settings, port: int) -> None:
    """尺子就是考型号的那一把：把「现在有哪些片子」换成这一组，别的一行不改。写细了的那一组考型号时已经评过。"""
    store, own = store_of(settings), exam.current_samples
    exam.BenchmarkStore, exam.current_samples = (lambda folder: store), (lambda settings, store_, bank: store.samples())
    try:
        exam.review(settings, port)
    finally:
        exam.BenchmarkStore, exam.current_samples = BenchmarkStore, own


def duels_path(settings) -> Path:
    return settings.data_dir / "benchmark" / "video_writing" / "duels.json"


def compare(settings) -> None:
    client, bank, path = build_client(settings.anthropic_api_key), exam.load_bank(), duels_path(settings)
    duels, lock = read_json(path) if path.is_file() else {}, threading.Lock()

    def one(item: dict) -> None:
        pair = clips(settings)[item["id"]]
        key = f"{item['id']}/{pair['line']['file']}/{pair['detail']['file']}"
        if key in duels:
            return
        rounds = []
        for order in (("line", "detail"), ("detail", "line")):  # 各当一次 A：有的裁判偏爱排在前面的
            content = [{"type": "text", "text": f"要求：{item['prompt']}\n\nA："}, picture(exam.film_strip(settings, pair[order[0]])),
                       {"type": "text", "text": "B："}, picture(exam.film_strip(settings, pair[order[1]]))]
            try:
                verdict, usage = ask_judge(client, exam.COMPARE_INSTRUCTIONS, content, exam.COMPARE_SCHEMA)
            except IntentError as error:  # 这一对没比成，别的照比。再跑一次只补这一对
                print(f"{item['id']} 没比成：{error}", flush=True)
                return
            rounds.append({"winner": {"A": order[0], "B": order[1]}.get(verdict["better"], ""), "why": verdict["why"], "usage": usage})
        same = rounds[0]["winner"] if rounds[0]["winner"] == rounds[1]["winner"] else ""
        with lock:  # 比完一对存一对，中途断了不白花钱
            duels[key] = {"prompt_id": item["id"], "rounds": rounds, "winner": same}
            write_json(path, duels)
        print(f"{item['id']}：{ARMS.get(same, '平')}", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, items_of(bank)))


def publish(settings) -> None:
    bank, checked, pairs = exam.load_bank(), load_checked(), clips(settings)
    duels = {duel["prompt_id"]: duel for duel in read_json(duels_path(settings)).values()}
    rows, sheet, usages = [], [], []
    for item in items_of(bank):
        row = {"id": item["id"], "topic": item["topic"], "level": item["level"], "arms": {}, "winner": duels[item["id"]]["winner"], "why": [r["why"] for r in duels[item["id"]]["rounds"]]}
        cells = []
        for arm in ARMS:
            sample = pairs[item["id"]][arm]
            fix = checked.get(f"{sample['id']}#{arm}", {})  # 两组的样本编号一样，改判的名字后面加上是哪一组
            initial = exam.dimensions_of(item, sample["review"])
            dimensions = {**initial, **fix.get("dimensions", {})}
            judged = usable(SCENE, initial, capability="i2v", expected_texts=item["expected_texts"])
            passed = usable(SCENE, dimensions, capability="i2v", expected_texts=item["expected_texts"])
            row["arms"][arm] = {
                "characters": sample["characters"], "usable": passed, "dimensions": dimensions, "seconds": sample["seconds"], "yuan": sample["yuan"],
                "answers": [sum(votes["answers"][index] for votes in sample["review"]["rounds"]) for index in range(len(item["checklist"]))],
                "problems": sample["review"]["problems"], "judged": judged, "checked": fix.get("why", ""),
            }
            usages += [votes["usage"] for votes in sample["review"]["rounds"]]
            cell = np.hstack([fitted(frame, 169, 300) for frame in exam.six_frames(settings, sample)])
            cv2.rectangle(cell, (0, 0), (cell.shape[1] - 1, 299), (110, 170, 60) if row["arms"][arm]["usable"] else (60, 60, 200), 6)
            cells.append(cell)
        rows.append(row)
        sheet.append(np.hstack(cells))
    good = {arm: sum(row["arms"][arm]["usable"] for row in rows) for arm in ARMS}
    only = {arm: [row["id"] for row in rows if row["arms"][arm]["usable"] and not row["arms"][other]["usable"]] for arm, other in (("line", "detail"), ("detail", "line"))}
    wins = {arm: sum(row["winner"] == arm for row in rows) for arm in ARMS}
    usages += [r["usage"] for duel in duels.values() for r in duel["rounds"]]
    result = {
        "model": MODEL, "resolution": RESOLUTION, "seconds": bank["seconds"], "seed": SEED, "version": bank["version"], "judge_model": JUDGE, "arms": ARMS,
        "summary": {arm: {"clips": len(rows), "usable": good[arm], "range": [round(edge, 3) for edge in interval(good[arm], len(rows))],
                          "characters": [min(row["arms"][arm]["characters"] for row in rows), max(row["arms"][arm]["characters"] for row in rows)],
                          "passed": {name: sum(row["arms"][arm]["dimensions"].get(name, False) for row in rows) for name in rows[0]["arms"][arm]["dimensions"]}} for arm in ARMS},
        "only": only, "usable_luck": luck(len(only["detail"]), len(only["line"])),
        "blind": {**wins, "same": len(rows) - sum(wins.values()), "luck": luck(wins["detail"], wins["line"])},
        "yuan": round(sum(row["arms"][arm]["yuan"] for row in rows for arm in ARMS), 2), "judge_usd": round(sum(cost_usd(JUDGE, usage) or 0 for usage in usages), 2), "rows": rows,
    }
    write_json(RESULT_PATH, result)
    SHEET_PATH.write_bytes(cv2.imencode(".jpg", np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    print(json.dumps({key: result[key] for key in ("summary", "only", "usable_luck", "blind", "yuan", "judge_usd")}, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="同一个视频型号，写得细和一句话哪个好")
    parser.add_argument("step", choices=["generate", "review", "compare", "publish"])
    parser.add_argument("--port", type=int, default=8765, help="平台现在开在哪个端口")
    parser.add_argument("--budget", type=float, default=0.0, help="出视频最多花多少元，超过就不开始")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    settings = load_settings()
    if args.step == "generate":
        generate(settings, args.port, args.budget)
    elif args.step == "review":
        review(settings, args.port)
    elif args.step == "compare":
        compare(settings)
    else:
        publish(settings)


if __name__ == "__main__":
    main()
