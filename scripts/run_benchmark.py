"""按业务场景考生图型号：同一套题，几个型号各出一张，照检查单打分，再两两盲比。

    python scripts/run_benchmark.py generate --budget 7   出图（调收费接口；先算总价，超过 --budget 元就不开始）
        加 --redo <型号>：平台给这个型号的参数改过以后，它的图全部重出，旧的不算数
    python scripts/run_benchmark.py review                每张图：本机认字，加看图模型照检查单看三遍，取多数（收费）
    python scripts/run_benchmark.py compare               每个型号和基准两两盲比，左右各换一次（收费）
    python scripts/run_benchmark.py publish               汇总成 docs/benchmark 里的成绩、对比图和说明（不调接口）
    python scripts/run_benchmark.py people                人在「生成记录」里标过二十张以后，数裁判和人对上几张（不调接口）

出图走的是正在运行的平台（和页面同一套接口），所以每张图都是平台里的一条任务，断了可以重跑，不会重复出、重复收钱。
规矩：题目先冻结再出图；第一次成功返回的就是成绩，不挑片；失败的也算一条，记成不可用。
「能直接用」：字全对（海报）、没画坏，这两样错一样就不能用；检查单至少对上七成五。画幅取这个型号最接近题目要求的一档。
裁判说画坏了的、三遍说法不一样的、两种认字对不上的，放大原图再看一眼，结论和理由记在 docs/benchmark/checked.json，以它为准。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np

from app.benchmark.pairs import tally_rows
from app.benchmark.people import agreement, pick
from app.benchmark.score import judge_dimensions, scoreboard, usable
from app.benchmark.store import DOCS, SCOREBOARD_PATH, BenchmarkStore, load_checked, load_prompts, load_scoreboard, still_asked
from app.config import load_settings
from app.evaluation.records import read_folder, write_json
from app.intent.choose import fit_params
from app.intent.claude import IntentError, ask, build_client, usage_of
from app.intent.scenes import label_of
from app.intent.scoring import cost_usd

MODELS = (
    "siliconflow-kolors", "siliconflow-z-image-turbo", "bailian-qwen-image-2", "bailian-wan27-image",
    "openai-gpt-image-2-low", "openai-gpt-image-2-medium",
)
# 基准＝测之前平台在这个场景会推荐的那个型号。别的型号都和它比
BASELINES = {"promo_poster": "openai-gpt-image-2-medium", "short_drama": "openai-gpt-image-2-low"}
SEED = 20261223  # 每个型号用同一个 seed（接口不收 seed 的型号除外）
JUDGE = "claude-sonnet-5-5"  # 出图的型号里没有 Claude，不会偏心自家
DONE = ("succeeded", "failed", "timeout", "submit_unknown")
POLL_SECONDS = 2
VIEW_SIZE = 1536  # 几个人碰杯那种图，手很小，缩太狠就看不清画没画坏
LOOKS = 3  # 每张图看三遍取多数：只看一遍，画没画坏这一条忽左忽右

REVIEW_INSTRUCTIONS = """你是素材审核员，判断一张 AI 生成的图能不能直接拿去用。只说看得见的，不替它找理由。
角落里淡淡的「AI 生成」是平台盖的角标，当它不存在：不抄，不算字，也不影响任何一条。
- answers：检查单一条对一个 true 或 false，顺序和检查单一样。
- broken：有没有画坏的地方：多出来或融在一起的手指、断掉的手臂、扭曲的脸、长错位置的肢体、断开或互相穿过的物体。
  不算画坏的：小瑕疵；被别的东西挡住、虚化看不清；要求里本来就这么安排的东西（比如要求给狗撑把伞，没写谁来撑）。
- broken_what：画坏在哪，没有就写空字符串。
- texts：图上看得清的每一行字，照着抄，一个字都不改。写错的字照错的抄。没有字就是空列表。"""
COMPARE_INSTRUCTIONS = """你是素材审核员。两张图是照同一个要求做的，第一张叫 A，第二张叫 B。哪张更能直接拿去用？
先看有没有硬伤（字写错、人画坏、要求里的东西没画），再看画面。两张差不多就选 same，不要硬分。
角落里淡淡的「AI 生成」是平台盖的角标，当它不存在。"""


def file_path(settings, sample: dict) -> Path:
    return settings.files_dir / sample["file"]


def all_prompts() -> list[tuple[str, dict]]:
    return [(scene, item) for scene, items in load_prompts()["scenes"].items() for item in items]


def sample_id(prompt_id: str, model: str) -> str:
    return f"{prompt_id}/{model}/{SEED}"


def current_samples(store: BenchmarkStore) -> dict[str, dict]:
    return still_asked(store.samples(), load_prompts())


def has_review(sample: dict, item: dict) -> bool:
    """这张图照现在的检查单评过没有。早先评的没记检查单，那时到现在没改过。"""
    return "review" in sample and sample["review"].get("checklist", item["checklist"]) == item["checklist"]


# ---- 出图 ----

def generate(settings, port: int, budget: float, redo: str = "") -> None:
    store = BenchmarkStore(settings.data_dir / "benchmark")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as client:
        listing = {model["id"]: model for model in client.get("/api/meta").json()["models"]}
        prices = {model_id: model["yuan_per_image"] or 0.0 for model_id, model in listing.items()}
        done = {key for key, sample in current_samples(store).items() if sample["status"] == "succeeded" and sample["model"] != redo}
        todo = [(scene, item, model) for scene, item in all_prompts() for model in MODELS if sample_id(item["id"], model) not in done]
        total = sum(prices[model] for _, _, model in todo)
        print(f"要出 {len(todo)} 张，按价目表一共约 {total:.2f} 元")
        if total > budget:
            sys.exit(f"超过了 {budget} 元的上限，没有开始")

        def one(job: tuple[str, dict, str]) -> dict:
            scene, item, model = job
            params = json.dumps(fit_params(listing[model], "t2i", 0, item["aspect"]))
            # 参数也算进编号：平台给型号加了画幅以后，同一道题要当成新的一次请求
            request_id = "bench-" + hashlib.sha1(f"{load_prompts()['version']}|{item['prompt']}|{model}|{SEED}|{params}".encode()).hexdigest()[:24]
            response = client.post("/api/tasks", data={
                "model": model, "capability": "t2i", "prompt": item["prompt"], "seed": str(SEED), "request_id": request_id, "scene": scene,
                "params": params,
            })
            response.raise_for_status()
            task = response.json()["task"]
            while task["status"] not in DONE:
                time.sleep(POLL_SECONDS)
                task = client.get(f"/api/tasks/{task['id']}").json()["task"]
            ok = task["status"] == "succeeded"
            return {
                "id": sample_id(item["id"], model), "scene": scene, "capability": "t2i", "prompt_id": item["id"], "model": model,
                "seed": SEED, "prompt": item["prompt"], "task_id": task["id"], "status": task["status"], "error": task["error_message"] or "",
                "file": Path(task["result_url"]).name if ok else "", "seconds": task["elapsed_seconds"], "yuan": prices[model] if ok else 0.0,
                "dimensions": {}, "usable": False,
            }

        def lane(jobs: list) -> None:
            for job in jobs:
                sample = one(job)
                store.save_sample(sample)
                print(f"{sample['id']}：{sample['status']} {sample['seconds']} 秒 {sample['error'][:80]}", flush=True)

        if stale := [key for key in load_checked() if key in {sample_id(item["id"], model) for _, item, model in todo}]:
            print(f"checked.json 里这几张的结论是看旧图写的，出完要重看或者删掉：{'、'.join(stale)}")
        # 每个型号一条队，几条队一起走；同一个型号不同时出两张，免得被限流
        with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
            list(pool.map(lane, [[job for job in todo if job[2] == model] for model in MODELS]))


# ---- 打分 ----

def picture(path: Path) -> dict:
    """读一张图，缩到长边 1024，转成接口要的样子。"""
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    scale = VIEW_SIZE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def ask_judge(client, instructions: str, content: list, schema: dict) -> tuple[dict, dict]:
    response, _ = ask(client, JUDGE, {
        "model": JUDGE, "max_tokens": 2048, "system": instructions, "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
    })
    return json.loads(next(block.text for block in response.content if block.type == "text")), usage_of(response.usage)


def review(settings, port: int) -> None:
    store, client = BenchmarkStore(settings.data_dir / "benchmark"), build_client(settings.anthropic_api_key)
    items = {item["id"]: item for _, item in all_prompts()}
    waiting = [sample for sample in current_samples(store).values() if sample["status"] == "succeeded" and not has_review(sample, items[sample["prompt_id"]])]

    def look(sample: dict, content: list, schema: dict) -> dict:
        seen, usage = ask_judge(client, REVIEW_INSTRUCTIONS, content, schema)
        size = len(items[sample["prompt_id"]]["checklist"])
        return {**seen, "answers": (seen["answers"] + [False] * size)[:size], "usage": usage}

    def one(sample: dict) -> None:
        item = items[sample["prompt_id"]]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300) as platform:
            report = platform.post(f"/api/tasks/{sample['task_id']}/evaluation", data={"expected_text": "\n".join(item["expected_texts"])}).json()["evaluation"]
        schema = {
            "type": "object", "additionalProperties": False, "required": ["answers", "broken", "broken_what", "texts"],
            "properties": {
                "answers": {"type": "array", "items": {"type": "boolean"}}, "broken": {"type": "boolean"},
                "broken_what": {"type": "string"}, "texts": {"type": "array", "items": {"type": "string"}},
            },
        }
        questions = "\n".join(f"{number}. {question}" for number, question in enumerate(item["checklist"], start=1))
        content = [picture(file_path(settings, sample)), {"type": "text", "text": f"检查单：\n{questions}"}]
        try:
            rounds = [look(sample, content, schema) for _ in range(LOOKS)]
        except IntentError as error:
            print(f"{sample['id']} 没评成：{error}")
            return
        checks = [(check["metric"], check["passed"]) for check in report["checks"]]  # 一张图有几处字，同一个指标就有几条，不能拿指标名当键
        quality_checks = [ok for metric, ok in checks if metric.startswith("quality.")]
        quality = all(quality_checks) if quality_checks else None
        text_checks = [ok for metric, ok in checks if metric.startswith("text.")]
        reviewed = {**sample, "review": {"judge": JUDGE, "checklist": item["checklist"], "rounds": rounds, "quality": quality, "ocr_passed": all(text_checks) if text_checks else None}}
        store.save_sample(reviewed)
        dimensions = judge_dimensions(item, rounds, quality)
        passed = usable(sample["scene"], dimensions, capability="t2i", expected_texts=item["expected_texts"])
        print(f"{sample['id']}：{'能用' if passed else '不能用'} {dimensions} 画坏 {[votes['broken'] for votes in rounds]}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, waiting))


def judged(samples: dict[str, dict], checked: dict[str, dict] | None = None) -> dict[str, dict]:
    """把三遍的票合成每一项过没过，再用放大看过的结论盖上去。每次汇总都重算，算法改了不用重新问裁判。
    checked 传空的，看的就是裁判自己怎么说，没有改判。"""
    items, checked = {item["id"]: item for _, item in all_prompts()}, load_checked() if checked is None else checked
    result = {}
    for key, sample in samples.items():
        if "review" in sample and not has_review(sample, items[sample["prompt_id"]]):
            sample = {key: value for key, value in sample.items() if key != "review"}  # 检查单换过，等重新评
        if "review" in sample:
            seen = sample["review"]
            item = items[sample["prompt_id"]]
            dimensions = {**judge_dimensions(item, seen["rounds"], seen.get("quality")), **checked.get(key, {}).get("dimensions", {})}
            passed = usable(sample["scene"], dimensions, capability="t2i", expected_texts=item["expected_texts"])
            sample = {**sample, "dimensions": dimensions, "usable": passed}
        result[key] = sample
    return result


# ---- 两两盲比 ----

def duel_key(rival: dict, base: dict) -> str:
    """文件名里有任务号：哪一边的图重出过，就得重新比。"""
    return f"{rival['prompt_id']}/{rival['model']}/{base['model']}/{rival['file']}/{base['file']}"


def compare(settings) -> None:
    store, client = BenchmarkStore(settings.data_dir / "benchmark"), build_client(settings.anthropic_api_key)
    samples = current_samples(store)
    path = settings.data_dir / "benchmark" / "duels.json"
    duels = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    schema = {
        "type": "object", "additionalProperties": False, "required": ["why", "better"],
        "properties": {"why": {"type": "string"}, "better": {"type": "string", "enum": ["A", "B", "same"]}},
    }
    jobs = []
    for scene, item in all_prompts():
        base = samples.get(sample_id(item["id"], BASELINES[scene]))
        for model in MODELS:
            rival = samples.get(sample_id(item["id"], model))
            if model != BASELINES[scene] and base and rival and base["status"] == rival["status"] == "succeeded":
                jobs.append((scene, item, rival, base))

    def one(job) -> None:
        scene, item, rival, base = job
        key = duel_key(rival, base)
        if key in duels:
            return
        results = []
        for first, second in ((rival, base), (base, rival)):  # 各当一次 A：有的裁判偏爱排在前面的
            try:
                verdict, usage = ask_judge(client, COMPARE_INSTRUCTIONS, [
                    {"type": "text", "text": f"要求：{item['prompt']}\n\nA："}, picture(file_path(settings, first)),
                    {"type": "text", "text": "B："}, picture(file_path(settings, second)),
                ], schema)
            except IntentError as error:
                print(f"{key} 没比成：{error}")
                return
            winner = {"A": first, "B": second}.get(verdict["better"])
            results.append({"winner": winner["model"] if winner else "", "why": verdict["why"], "usage": usage})
        # 换了左右还选同一张才算赢，不然记平
        same_winner = results[0]["winner"] if results[0]["winner"] == results[1]["winner"] else ""
        duels[key] = {
            "scene": scene, "prompt_id": item["id"], "challenger": rival["model"], "baseline": base["model"], "rounds": results,
            "result": "same" if not same_winner else "good" if same_winner == rival["model"] else "bad",
        }
        print(f"{key}：{duels[key]['result']}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, jobs))
    write_json(path, duels)


# ---- 汇总 ----

def fitted(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """整张图缩进一个格子里，不裁，四周留浅灰。"""
    scale = min(width / image.shape[1], height / image.shape[0])
    small = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    cell = np.full((height, width, 3), 245, np.uint8)
    top, left = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    cell[top:top + small.shape[0], left:left + small.shape[1]] = small
    return cell


def contact_sheet(settings, scene: str, items: list[dict], samples: dict[str, dict], width: int = 300) -> Path:
    """一行一道题，一列一个型号，拼成一张图。绿框能直接用，红框不能。列的顺序写在说明里。"""
    rows = []
    for item in items:
        across, down = (int(part) for part in item["aspect"].split(":"))
        height = min(round(width * down / across), 440) if down > across else 220
        cells = []
        for model in MODELS:
            sample = samples.get(sample_id(item["id"], model))
            cell = np.full((height, width, 3), 245, np.uint8)
            if sample and sample["file"]:
                cell = fitted(cv2.imdecode(np.fromfile(file_path(settings, sample), np.uint8), cv2.IMREAD_COLOR), width, height)
                cv2.rectangle(cell, (0, 0), (width - 1, height - 1), (110, 170, 60) if sample["usable"] else (60, 60, 200), 6)
            cells.append(cell)
        rows.append(np.hstack(cells))
    path = DOCS / f"{scene}.jpg"
    path.write_bytes(cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    return path


def publish(settings) -> None:
    store = BenchmarkStore(settings.data_dir / "benchmark")
    samples, prompts, checked = judged(current_samples(store)), load_prompts(), load_checked()
    for sample in samples.values():  # 页面上的盲评读的是同一份明细
        store.save_sample(sample)
    duels_path = settings.data_dir / "benchmark" / "duels.json"
    stored = json.loads(duels_path.read_text(encoding="utf-8")) if duels_path.is_file() else {}
    wanted = {
        duel_key(sample, base) for sample in samples.values()
        if (base := samples.get(sample_id(sample["prompt_id"], BASELINES[sample["scene"]]))) and base["file"] and sample["model"] != base["model"]
    }
    duels = {key: duel for key, duel in stored.items() if key in wanted}
    reviewed = [sample for sample in samples.values() if sample["status"] != "succeeded" or "review" in sample]
    usages = [votes["usage"] for sample in reviewed if "review" in sample for votes in sample["review"]["rounds"]] + [r["usage"] for d in duels.values() for r in d["rounds"]]
    board = {
        "version": prompts["version"], "updated": date.today().isoformat(), "seed": SEED, "judge_model": JUDGE, "baselines": BASELINES,
        "models": list(MODELS), "rows": scoreboard(reviewed), "judge": tally_rows(duels.values()), "checked": len(checked),
        "yuan": round(sum(sample["yuan"] for sample in reviewed), 2), "judge_usd": round(sum(cost_usd(JUDGE, usage) or 0 for usage in usages), 2),
        "details": [
            {key: sample[key] for key in ("scene", "prompt_id", "model", "status", "usable", "dimensions", "seconds", "yuan")}
            | {"broken_votes": [votes["broken"] for votes in sample["review"]["rounds"]],
               "answers": [[votes["answers"][index] for votes in sample["review"]["rounds"]].count(True) for index in range(len(sample["review"]["rounds"][0]["answers"]))],
               "texts": sample["review"]["rounds"][0]["texts"], "ocr_passed": sample["review"]["ocr_passed"], "checked": checked.get(sample["id"], {}).get("why", "")}
            if "review" in sample else
            {key: sample[key] for key in ("scene", "prompt_id", "model", "status", "usable", "dimensions", "seconds", "yuan")}
            for sample in sorted(reviewed, key=lambda item: item["id"])
        ],
    }
    # 视频的成绩也在这份文件里（run_video_benchmark.py 写进来的）：这里只换生图的，它的原样留着
    old = load_scoreboard(SCOREBOARD_PATH)
    video = {name: [row for row in old.get(name, []) if row.get("capability") == "i2v"] for name in ("rows", "judge", "details")}
    kept = {"video": old["video"]} if "video" in old else {}
    write_json(SCOREBOARD_PATH, {
        **board, **{name: board[name] + rows for name, rows in video.items()}, "baselines": {**old.get("baselines", {}), **BASELINES}, **kept,
    })
    for scene, items in prompts["scenes"].items():
        contact_sheet(settings, scene, items, samples)
    for row in board["rows"]:
        print(label_of(row["scene"]), row["model"], f"{row['usable']}/{row['samples']}", row["dimensions"], row["yuan_per_usable"])
    for row in board["judge"]:
        print(label_of(row["scene"]), row["model"], "对", row["baseline"], row["good"], row["same"], row["bad"], row["gsb"], row["luck"])
    print(f"出图 {board['yuan']} 元，裁判 {board['judge_usd']} 美元")


def people(settings) -> None:
    """抽二十张请人标「能不能直接用」，标完数裁判和人对上几张。没标完就说还差哪几张，不说裁判是怎么判的。"""
    samples = current_samples(BenchmarkStore(settings.data_dir / "benchmark"))
    judge, final = ({key: sample["usable"] for key, sample in judged(samples, checked).items() if "review" in sample} for checked in ({}, None))
    verdicts, chosen = read_folder(settings.verdicts_dir), pick(judge)
    marked = {key: verdicts[samples[key]["task_id"]]["good"] for key in chosen if samples[key]["task_id"] in verdicts}
    print(f"抽了 {len(chosen)} 张，标了 {len(marked)} 张。")
    if waiting := [key for key in chosen if key not in marked]:
        print("还没标的（创作台的「生成记录」里点「人工判定」）：")
        for key in waiting:
            print(f"  {label_of(samples[key]['scene'])} {samples[key]['prompt_id']} {samples[key]['model']}")
    if marked:
        first, then = agreement(judge, marked), agreement(final, marked)
        print(f"裁判和人说得一样：{first['same']} / {first['marked']}。人说不能用、裁判放过去的 {first['let_through']} 张；人说能用、裁判说不能用的 {first['wronged']} 张。")
        print(f"改判以后的成绩和人一样：{then['same']} / {then['marked']}。")


def main() -> None:
    parser = argparse.ArgumentParser(description="按业务场景考生图型号")
    parser.add_argument("step", choices=["generate", "review", "compare", "publish", "people"])
    parser.add_argument("--port", type=int, default=8765, help="平台现在开在哪个端口")
    parser.add_argument("--budget", type=float, default=0.0, help="这次出图最多花多少元，超过就不开始")
    parser.add_argument("--redo", default="", choices=["", *MODELS], help="这个型号的图全部重出")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    settings = load_settings()
    if args.step == "generate":
        generate(settings, args.port, args.budget, args.redo)
    elif args.step == "review":
        review(settings, args.port)
    elif args.step == "compare":
        compare(settings)
    elif args.step == "people":
        people(settings)
    else:
        publish(settings)


if __name__ == "__main__":
    main()
