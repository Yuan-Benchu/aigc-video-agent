"""按业务场景考视频型号：同一张首帧、同一个动作，几个型号各出一段，照检查单打分，再两两盲比。

    python scripts/run_video_benchmark.py frames                  每道题出一张首帧，几个型号共用（GPT Image 2 低档，一张约 0.04 元）
        加 --redo <题号>：这张首帧不好，重出一张。从旧首帧出的视频跟着作废，下次 generate 会重出
    python scripts/run_video_benchmark.py generate --budget 34    出视频（调收费接口；先算总价，超过 --budget 元就不开始）
    python scripts/run_video_benchmark.py review                  每段视频：本机量画面和字，看图模型照检查单看三遍，取多数（收费）
        重跑只重量本机那几项，看图模型看过的不再问。尺子改过以后跑一遍，不用重出视频
    python scripts/run_video_benchmark.py compare                 每个型号和基准两两盲比，左右各换一次（收费）
    python scripts/run_video_benchmark.py publish                 把成绩并进 docs/benchmark，只换视频的那几行（不调接口）

办法和考生图型号的 run_benchmark.py 一样：题目先冻结，第一次成功返回的就是成绩，不挑片，失败的也算一条，记成不可用。
视频多出来的几条规矩：
- 考的是出视频这一步，所以几个型号从同一张首帧开始动。首帧上的字写错了，几家都跟着错，出视频之前先把首帧看一遍。
- 交给型号的，是 docs/benchmark/video_prompts/<题号>.txt 那份长提示词。它分两部分：第一部分自己就是一份完整的提示词，
  画面、动作、时间、不许出现的都写齐了；后面是补充细则，把看得见的东西再往下写一层。
  收得下全文的交全文；收不下的（H3 最多 7,000 字）交完整的第一部分，不从中间截断；连第一部分都收不下的，交题库里短的那句。
  出之前会写明每家交的是哪一种。清晰度都是 480P 那一档。裁判看的都是短的那句，检查单也是照它出的。
- 字要从头到尾都对：本机抽 16 帧认字，那几条线都要过；看图模型抽 6 帧，每一帧抄下来的都要对。
- 它自己没生成出来、被审核拦下的，就是它的成绩。余额不够、限流、断网不是它的错：先记成失败，重跑 generate 时再交一次。
  提交到一半断了、不知道对方收没收到的，不自动再交，怕收两次钱。
  去对方后台看过确实没有，再把 data/benchmark/samples.json 里它的 status 改成 failed，重跑就会补
视频原样留在平台里，这里只读画面，不改文件。样本和 run_benchmark.py 存在同一个文件里，两个脚本别同时跑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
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
from app.benchmark.score import judge_dimensions, scoreboard, usable, written
from app.benchmark.store import DOCS, SCOREBOARD_PATH, BenchmarkStore, load_checked, load_prompts, load_scoreboard, still_asked
from app.config import load_settings
from app.evaluation.media import pick_evenly, read_clip, read_image
from app.evaluation.records import read_json, write_json
from app.evaluation.summary import dimension_results
from app.evaluation.text import build_rapidocr_engine
from app.intent.choose import fit_params
from app.intent.claude import IntentError, build_client
from app.intent.scenes import label_of
from app.intent.scoring import cost_usd
from scripts.run_benchmark import (
    DONE, JUDGE, LOOKS, POLL_SECONDS, SEED, VIEW_SIZE, ask_judge, duel_key, file_path, fitted, has_review, picture, sample_id,
)

PROMPTS_PATH = DOCS / "video_prompts.json"
LONG_PROMPTS = DOCS / "video_prompts"
LONG_ENOUGH = 10_000  # 长提示词至少写这么多字
DETAILS_FROM = "——以下是补充细则——"  # 这一行前面是完整的第一部分
MODELS = {"bailian-wan3-video": "480P", "bailian-happywan": "480P", "siliconflow-minimax-h3": "480p"}  # 型号：考哪一档清晰度。都取最便宜的一档，大小写照各家的写法
# 基准＝测之前平台在这个场景会推荐的那个型号。12-25 用 choose_model 算的：不给场景成绩，画风 realistic，需求 product 和 text，选出来是万相 wan3.0。
# 靠的是本机的成绩表：「前后稳定」这一项，万相评过 5 条过了 3 条，别的都不够数。
# 换一台没评过的机器会选 H3：几家的优缺点对这句话差不多，只能看图生视频盲测榜，H3 第 7，万相第 16
BASELINES = {"ecommerce_ad": "bailian-wan3-video"}
PAINTER = "openai-gpt-image-2-low"  # 首帧用它画：考生图那一轮，12 张全能直接用，也最便宜
ROOM = "出图以后四边会裁掉一点，字和商品都离边缘远一些。"  # 它最窄只出 2:3，左右各裁掉一点才是 9:16
FRAMES = 6  # 一段视频抽几帧给看图模型看
FRAME_KEYS = [f"frame{number}" for number in range(1, FRAMES + 1)]
GAP = 4  # 拼图时每一帧四周的白边，免得两帧的画面连在一起
ITS_OWN_FAULT = ("prompt", "model_limit")  # 平台给失败分的类里，算在型号头上的两类：被审核拦下，自己没生成出来

REVIEW_INSTRUCTIONS = """你是素材审核员，判断一段 AI 生成的视频能不能直接拿去用。这张图是从视频里均匀抽出来的 6 帧，从左到右、从上到下，按时间先后排。只说看得见的，不替它找理由。
角落里淡淡的「AI 生成」是平台盖的角标，当它不存在：不抄，不算字，也不影响任何一条。
- answers：检查单一条对一个 true 或 false，顺序和检查单一样。问动作的，前后几帧对着看。
- broken：有没有哪一帧画坏了：商品变形、换了样子、断开或互相穿过；多出来或融在一起的手指，断掉的手臂，扭曲的脸。
  不算画坏的：小瑕疵；动得快带出来的虚影；被别的东西挡住、转过去看不到；要求里本来就这么安排的东西。
- broken_what：第几帧、画坏在哪，没有就写空字符串。
- texts：6 帧一帧一帧分开抄，frame1 是第一帧。这一帧上看得清的每一行字，照着抄，一个字都不改；写错的字照错的抄，不要拿别的帧来补。这一帧没有字就是空列表。"""
REVIEW_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answers", "broken", "broken_what", "texts"],
    "properties": {
        "answers": {"type": "array", "items": {"type": "boolean"}}, "broken": {"type": "boolean"}, "broken_what": {"type": "string"},
        # 一帧一格，每格都得填。写成一个长列表的话，它会把几帧里一样的字并成一份，看不出是哪一帧写错
        "texts": {"type": "object", "additionalProperties": False, "required": FRAME_KEYS,
                  "properties": {key: {"type": "array", "items": {"type": "string"}} for key in FRAME_KEYS}},
    },
}
COMPARE_INSTRUCTIONS = """你是素材审核员。两段视频是从同一张首帧、照同一个要求做的，各抽 6 帧拼成一张图，从左到右、从上到下按时间先后排。第一张图是 A，第二张图是 B。哪段更能直接拿去用？
先看有没有硬伤（商品变样、字写错或花掉、要求的动作没做出来），再看画面。两段差不多就选 same，不要硬分。
角落里淡淡的「AI 生成」是平台盖的角标，当它不存在。"""
COMPARE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["why", "better"],
    "properties": {"why": {"type": "string"}, "better": {"type": "string", "enum": ["A", "B", "same"]}},
}


# ---- 题和首帧 ----

def load_bank() -> dict:
    """题库里「首帧怎么画」和「怎么动」是两段话。考的是后一段，记成 prompt，和生图的题一个样子，现成的代码才接得上。"""
    bank = load_prompts(PROMPTS_PATH)
    return {**bank, "scenes": {scene: [{**item, "prompt": item["motion"]} for item in items] for scene, items in bank["scenes"].items()}}


def questions(bank: dict) -> list[tuple[str, dict]]:
    return [(scene, item) for scene, items in bank["scenes"].items() for item in items]


def long_prompt(item: dict) -> str:
    """这道题写好的长提示词，没写是空的。"""
    path = LONG_PROMPTS / f"{item['id']}.txt"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def prompt_for(item: dict, limit: int) -> str:
    """真的交给型号的那段话。limit 是它最多收多少字，0 是没说有上限。"""
    written_out = long_prompt(item)
    whole_ones = (written_out, written_out.split(DETAILS_FROM)[0].strip(), item["prompt"])  # 从长到短，每一份自己都是完整的
    return next(text for text in whole_ones if text and (not limit or len(text) <= limit))


def digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def request_number(kind: str, *parts) -> str:
    """请求编号由内容算出来：同样的内容再交一次，平台认得是同一条任务，不会再收一次钱。"""
    return f"{kind}-" + hashlib.sha1("|".join(str(part) for part in parts).encode()).hexdigest()[:24]


def finished(client: httpx.Client, data: dict, files: dict | None = None) -> dict:
    """交一条任务给平台，等到有结果。"""
    response = client.post("/api/tasks", data=data, files=files)
    if response.is_error:  # 多半是密钥没填。平台会说清原因，原样给人看
        sys.exit(f"平台没收下：{response.text}")
    task = response.json()["task"]
    if task["status"] in ("timeout", "submit_unknown"):  # 上次等太久先放下了，或者断在半路。再问一次、再去找一遍，都不收费
        task = client.post(f"/api/tasks/{task['id']}/requery").json()["task"]
    while task["status"] not in DONE:
        time.sleep(POLL_SECONDS)
        task = client.get(f"/api/tasks/{task['id']}").json()["task"]
    return task


def cut_to(image: np.ndarray, aspect: str) -> np.ndarray:
    """照题目要的画幅裁，只裁多出来的那两边。给了首帧，几家出的视频都跟着首帧的画幅走，所以要在这里裁准。"""
    across, down = (int(part) for part in aspect.split(":"))
    height, width = image.shape[:2]
    kept_width, kept_height = min(width, round(height * across / down)), min(height, round(width * down / across))
    left, top = (width - kept_width) // 2, (height - kept_height) // 2
    return image[top:top + kept_height, left:left + kept_width]


def frames_path(settings) -> Path:
    return settings.data_dir / "benchmark" / "video_frames.json"


def ready_frames(settings, bank: dict) -> dict[str, dict]:
    """{题号: 首帧}。出成了、而且是照现在这版题画的，才算数。"""
    kept = read_json(frames_path(settings)) if frames_path(settings).is_file() else {}
    return {
        item["id"]: kept[item["id"]] for _, item in questions(bank)
        if item["id"] in kept and kept[item["id"]]["status"] == "succeeded" and kept[item["id"]]["prompt"] == item["first_frame"]
    }


def draw_frames(settings, port: int, redo: str = "") -> None:
    bank, path, lock = load_bank(), frames_path(settings), threading.Lock()
    items = [item for _, item in questions(bank)]
    if redo and redo not in [item["id"] for item in items]:
        sys.exit(f"题库里没有 {redo} 这道题")
    kept = read_json(path) if path.is_file() else {}
    ready = ready_frames(settings, bank)
    todo = [item for item in items if item["id"] not in ready or item["id"] == redo]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as client:
        listing = next(model for model in client.get("/api/meta").json()["models"] if model["id"] == PAINTER)
        print(f"要出 {len(todo)} 张首帧，按价目表约 {len(todo) * listing['yuan_per_image']:.2f} 元")

        def one(item: dict) -> None:
            before = kept.get(item["id"], {"attempt": 0, "status": ""})
            # 出过一次再来，就是要一张新的：换个编号，平台才会真的重出。上次没等到回音的还用原来的编号，不收两次钱
            waiting = before["status"] in ("timeout", "submit_unknown") and before["prompt"] == item["first_frame"] and item["id"] != redo
            attempt = before["attempt"] + (0 if waiting else 1)
            params = json.dumps(fit_params(listing, "t2i", 0, item["aspect"]))
            task = finished(client, {
                "model": PAINTER, "capability": "t2i", "prompt": item["first_frame"] + ROOM, "params": params,
                "request_id": request_number("frame", bank["version"], item["first_frame"], params, attempt),
            })
            ok = task["status"] == "succeeded"
            with lock:
                kept[item["id"]] = {
                    "prompt": item["first_frame"], "attempt": attempt, "task_id": task["id"], "status": task["status"], "error": task["error_message"] or "",
                    "file": Path(task["result_url"]).name if ok else "", "yuan": listing["yuan_per_image"] if ok else 0.0,
                }
                write_json(path, kept)
            print(f"{item['id']}：{task['status']} {(task['error_message'] or '')[:80]}", flush=True)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(one, todo))

    # 出视频比出首帧贵几十倍，所以先在这里把一道关：本机认一遍字，再拼成一张给人看
    ready, read, sheet = ready_frames(settings, bank), build_rapidocr_engine(), []
    for item in items:
        if item["id"] not in ready:
            lost = read_json(path).get(item["id"], {}).get("status") in ("timeout", "submit_unknown")
            print(f"{item['id']} " + (f"交出去了没等到回音，可能已经收过钱。要再出一张就加 --redo {item['id']}" if lost else "还没有首帧，再跑一次 frames"))
            continue
        frame = cut_to(read_image(file_path(settings, ready[item["id"]])), item["aspect"])
        lines = [box.text for box in read(frame)]
        if unread := [text for text in item["expected_texts"] if not written(text, lines)]:
            print(f"{item['id']} 的首帧上没认出：{'、'.join(unread)}。放大看一眼，真写错了就加 --redo {item['id']}")
        sheet.append(fitted(frame, 360, 640))
    if sheet:
        path.with_suffix(".jpg").write_bytes(cv2.imencode(".jpg", np.hstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        print(f"首帧拼在 {path.with_suffix('.jpg')}，出视频之前先看一遍：字对不对，商品画坏没有")


# ---- 出视频 ----

def current_samples(settings, store: BenchmarkStore, bank: dict) -> dict[str, dict]:
    """只留照现在的题、现在的提示词、现在的首帧、现在的清晰度和时长出的视频。"""
    ready = ready_frames(settings, bank)
    sent = {item["id"]: {digest(text) for text in (item["prompt"], long_prompt(item), long_prompt(item).split(DETAILS_FROM)[0].strip()) if text} for _, item in questions(bank)}
    return {
        key: sample for key, sample in still_asked(store.samples(), bank).items()
        if sample["capability"] == "i2v" and sample["frame"] == ready.get(sample["prompt_id"], {}).get("file")
        and (sample["resolution"], sample["duration"]) == (MODELS.get(sample["model"]), bank["seconds"])
        and sample["sent"] in sent[sample["prompt_id"]]
    }


def next_attempt(sample: dict | None) -> int:
    """这一段接下来是第几次交，0 是不用再交。"""
    if sample is None:
        return 1
    if sample["status"] == "failed" and sample["error_kind"] not in ITS_OWN_FAULT:
        return sample["attempt"] + 1
    # 超时的、提交结果不明的，还用原来的编号：平台只会再去问一次、找一遍，不会重新生成，也就不会收两次钱
    return sample["attempt"] if sample["status"] in ("timeout", "submit_unknown") else 0


def generate(settings, port: int, budget: float) -> None:
    """budget 是最多花多少元。"""
    store, bank = BenchmarkStore(settings.data_dir / "benchmark"), load_bank()
    ready, have = ready_frames(settings, bank), current_samples(settings, store, bank)
    if lacking := [item["id"] for _, item in questions(bank) if item["id"] not in ready]:
        sys.exit(f"这几道题还没有首帧，先跑 frames：{'、'.join(lacking)}")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as client:
        listing = {model["id"]: model for model in client.get("/api/meta").json()["models"]}
        if waiting := [listing[model]["label"] for model in MODELS if not listing[model]["available"]]:
            sys.exit(f"这几个型号现在用不了，先在 .env 里填好密钥：{'、'.join(waiting)}")
        todo = []
        for scene, item in questions(bank):
            for model, resolution in MODELS.items():
                if attempt := next_attempt(have.get(sample_id(item["id"], model))):
                    params = {**fit_params(listing[model], "i2v", bank["seconds"], item["aspect"]), "resolution": resolution}
                    todo.append({
                        "scene": scene, "item": item, "model": model, "attempt": attempt, "params": params,
                        "prompt": prompt_for(item, listing[model]["prompt_limit"]),
                        "yuan": listing[model]["yuan_per_second"][resolution] * params["duration"],
                    })
        lanes = [[job for job in todo if job["model"] == model] for model in MODELS]
        total = round(sum(job["yuan"] for job in todo), 2)
        print(f"要出 {len(todo)} 段，按价目表一共约 {total:.2f} 元")
        for model, jobs in zip(MODELS, lanes):  # 几家是不同的账户，余额要分开看
            print(f"  {model}：{len(jobs)} 段，{sum(job['yuan'] for job in jobs):.2f} 元")
            for part, picked in (("完整的第一部分", lambda job: job["prompt"] != job["item"]["prompt"]), ("题库里短的那句", lambda job: job["prompt"] == job["item"]["prompt"])):
                if shorter := [job["item"]["id"] for job in jobs if long_prompt(job["item"]) not in ("", job["prompt"]) and picked(job)]:
                    print(f"    它最多收 {listing[model]['prompt_limit']:,} 字，全文交不了，这几道交{part}：{'、'.join(shorter)}")
        if total > budget:
            sys.exit(f"超过了 {budget} 元的上限，没有开始")

        def one(job: dict) -> dict:
            item, model, frame = job["item"], job["model"], ready[job["item"]["id"]]
            # 存成高质量的 jpg 再传：png 要大三四倍，传得慢
            first = cv2.imencode(".jpg", cut_to(read_image(file_path(settings, frame)), item["aspect"]), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            params = json.dumps(job["params"])
            task = finished(client, {
                "model": model, "capability": "i2v", "prompt": job["prompt"], "seed": str(SEED), "scene": job["scene"], "params": params,
                "request_id": request_number("video", bank["version"], job["prompt"], model, SEED, params, frame["file"], job["attempt"]),
            }, files={"image": ("first.jpg", first, "image/jpeg")})
            ok = task["status"] == "succeeded"
            return {
                "id": sample_id(item["id"], model), "scene": job["scene"], "capability": "i2v", "prompt_id": item["id"], "model": model,
                "seed": SEED, "prompt": item["prompt"], "sent": digest(job["prompt"]), "characters": len(job["prompt"]),
                "frame": frame["file"], "resolution": job["params"]["resolution"], "duration": bank["seconds"],
                "attempt": job["attempt"], "task_id": task["id"], "status": task["status"], "error": task["error_message"] or "", "error_kind": task["error_kind"],
                "file": Path(task["result_url"]).name if ok else "", "seconds": task["elapsed_seconds"], "yuan": job["yuan"] if ok else 0.0,
                "dimensions": {}, "usable": False,
            }

        def lane(jobs: list[dict]) -> None:
            for job in jobs:
                sample = one(job)
                store.save_sample(sample)
                print(f"{sample['id']}：{sample['status']} {sample['seconds']} 秒 {sample['error'][:80]}", flush=True)

        # 每个型号一条队，几条队一起走；同一个型号不同时出两段，免得被限流
        with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
            list(pool.map(lane, lanes))
    if unlucky := not_its_fault(current_samples(settings, store, bank)):
        print(f"这几段没出成，但不是型号的错，照上面写的原因处理好，再重跑 generate：{'、'.join(unlucky)}")


def not_its_fault(samples: dict[str, dict]) -> list[str]:
    return [key for key, sample in samples.items() if sample["status"] != "succeeded" and sample["error_kind"] not in ITS_OWN_FAULT]


# ---- 打分 ----

def six_frames(settings, sample: dict) -> list[np.ndarray]:
    """均匀抽 6 帧，含头尾。片子太短抽不够，就拿最后一帧补齐。"""
    clip = read_clip(file_path(settings, sample))
    frames = [clip.frames[position] for position in pick_evenly(len(clip.frames), FRAMES)]
    return frames + frames[-1:] * (FRAMES - len(frames))


def film_strip(settings, sample: dict) -> Path:
    """6 帧按先后拼成一张，存下来。看图模型看的是它，人要放大核对的时候也看它。"""
    path = settings.data_dir / "benchmark" / "video_strips" / f"{Path(sample['file']).stem}.jpg"
    if not path.is_file():
        frames = six_frames(settings, sample)
        height, width = frames[0].shape[:2]
        columns = 2 if width > height else 3  # 横片一排放两帧，竖片放三帧，这样每一帧都最大
        scale = min(1.0, VIEW_SIZE / (columns * width), VIEW_SIZE / (FRAMES // columns * height))
        cells = [
            cv2.copyMakeBorder(fitted(frame, int(width * scale) - 2 * GAP, int(height * scale) - 2 * GAP), GAP, GAP, GAP, GAP, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for frame in frames
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet = np.vstack([np.hstack(cells[start:start + columns]) for start in range(0, FRAMES, columns)])
        path.write_bytes(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    return path


def is_scored(sample: dict, item: dict) -> bool:
    """看图模型照现在的检查单看过，本机也照现在要写的字量过。"""
    return has_review(sample, item) and sample["review"]["expected_texts"] == item["expected_texts"]


def dimensions_of(item: dict, seen: dict) -> dict[str, bool]:
    """每一项过没过。画质、前后稳定、和输入图是本机量的；照没照做、画坏没有是看图模型看的；字要两边都说对。

    题目自己要求的变化不算毛病：要灯亮起来，画面本来就该突然变亮、变色。题库里用 expected_changes 写明哪几条线不查。
    看图模型 6 帧各抄了一份字，就当成 6 张图各判一次，全都过了才算过。
    """
    own = dimension_results({"checks": [check for check in seen["checks"] if check["metric"] not in item.get("expected_changes", [])]})
    by_frame = [
        judge_dimensions(item, [{**votes, "texts": votes["texts"][index]} for votes in seen["rounds"]], own.get("quality")) for index in range(FRAMES)
    ]
    dimensions = {**own, **{key: all(frame[key] for frame in by_frame) for key in by_frame[0]}}
    if item["expected_texts"]:
        if "text" in own and "text" in by_frame[0]:
            dimensions["text"] = dimensions["text"] and own["text"]
        else:
            dimensions.pop("text", None)  # 指定的字缺一边检查，保留缺评状态
    return dimensions


def review(settings, port: int) -> None:
    store, bank, client = BenchmarkStore(settings.data_dir / "benchmark"), load_bank(), build_client(settings.anthropic_api_key)
    items = {item["id"]: item for _, item in questions(bank)}

    def look(content: list, size: int) -> dict:
        seen, usage = ask_judge(client, REVIEW_INSTRUCTIONS, content, REVIEW_SCHEMA)
        return {**seen, "answers": (seen["answers"] + [False] * size)[:size], "texts": [seen["texts"][key] for key in FRAME_KEYS], "usage": usage}

    def one(sample: dict) -> None:
        item = items[sample["prompt_id"]]
        # 本机量的不收费，每次都重量一遍：尺子改了，成绩就跟着变。平台一次只评一段，后面的要排队，所以等得久一点
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=900) as platform:
            response = platform.post(f"/api/tasks/{sample['task_id']}/evaluation", data={"expected_text": "\n".join(item["expected_texts"])})
        response.raise_for_status()
        report = response.json()["evaluation"]
        checklist = "\n".join(f"{number}. {question}" for number, question in enumerate(item["checklist"], start=1))
        content = [picture(film_strip(settings, sample)), {"type": "text", "text": f"要求：{item['prompt']}\n\n检查单：\n{checklist}"}]
        try:  # 看图模型要花钱，照同一份检查单看过的不再问
            rounds = sample["review"]["rounds"] if has_review(sample, item) else [look(content, len(item["checklist"])) for _ in range(LOOKS)]
        except IntentError as error:
            print(f"{sample['id']} 没评成：{error}")
            return
        seen = {
            "judge": JUDGE, "checklist": item["checklist"], "expected_texts": item["expected_texts"], "rounds": rounds,
            "checks": [{"metric": check["metric"], "passed": check["passed"]} for check in report["checks"]], "problems": report["problems"],
        }
        store.save_sample({**sample, "review": seen})
        dimensions = dimensions_of(item, seen)
        passed = usable(sample["scene"], dimensions, capability="i2v", expected_texts=item["expected_texts"])
        print(f"{sample['id']}：{'能用' if passed else '不能用'} {dimensions} 画坏 {[votes['broken'] for votes in rounds]}", flush=True)
        for problem in report["problems"]:
            print(f"    本机：{problem}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, [sample for sample in current_samples(settings, store, bank).values() if sample["status"] == "succeeded"]))


def judged(samples: dict[str, dict], bank: dict) -> dict[str, dict]:
    """把几遍的票合成每一项过没过，再用放大看过的结论盖上去。每次汇总都重算，算法改了不用重新问裁判。"""
    items, checked, result = {item["id"]: item for _, item in questions(bank)}, load_checked(), {}
    for key, sample in samples.items():
        item = items[sample["prompt_id"]]
        if is_scored(sample, item):
            dimensions = {**dimensions_of(item, sample["review"]), **checked.get(key, {}).get("dimensions", {})}
            passed = usable(sample["scene"], dimensions, capability="i2v", expected_texts=item["expected_texts"])
            sample = {**sample, "dimensions": dimensions, "usable": passed}
        result[key] = sample
    return result


# ---- 两两盲比 ----

def matches(samples: dict[str, dict], bank: dict) -> list[tuple[str, dict, dict, dict]]:
    """要比的每一对：（场景，题，挑战者，基准）。两边都出成了才比得了。"""
    found = []
    for scene, item in questions(bank):
        base = samples.get(sample_id(item["id"], BASELINES[scene]))
        for model in MODELS:
            rival = samples.get(sample_id(item["id"], model))
            if model != BASELINES[scene] and base and rival and base["status"] == rival["status"] == "succeeded":
                found.append((scene, item, rival, base))
    return found


def duels_path(settings) -> Path:
    return settings.data_dir / "benchmark" / "video_duels.json"


def compare(settings) -> None:
    store, bank, client = BenchmarkStore(settings.data_dir / "benchmark"), load_bank(), build_client(settings.anthropic_api_key)
    path, lock = duels_path(settings), threading.Lock()
    duels = read_json(path) if path.is_file() else {}

    def one(match: tuple[str, dict, dict, dict]) -> None:
        scene, item, rival, base = match
        key, results = duel_key(rival, base), []
        if key in duels:
            return
        for first, second in ((rival, base), (base, rival)):  # 各当一次 A：有的裁判偏爱排在前面的
            try:
                verdict, usage = ask_judge(client, COMPARE_INSTRUCTIONS, [
                    {"type": "text", "text": f"要求：{item['prompt']}\n\nA："}, picture(film_strip(settings, first)),
                    {"type": "text", "text": "B："}, picture(film_strip(settings, second)),
                ], COMPARE_SCHEMA)
            except IntentError as error:
                print(f"{key} 没比成：{error}")
                return
            winner = {"A": first, "B": second}.get(verdict["better"])
            results.append({"winner": winner["model"] if winner else "", "why": verdict["why"], "usage": usage})
        # 换了左右还选同一段才算赢，不然记平
        same_winner = results[0]["winner"] if results[0]["winner"] == results[1]["winner"] else ""
        with lock:
            duels[key] = {
                "scene": scene, "prompt_id": item["id"], "challenger": rival["model"], "baseline": base["model"], "rounds": results,
                "result": "same" if not same_winner else "good" if same_winner == rival["model"] else "bad",
            }
            write_json(path, duels)  # 比一对存一对，断了重跑不用再问
        print(f"{key}：{duels[key]['result']}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, matches(current_samples(settings, store, bank), bank)))


# ---- 汇总 ----

def contact_sheet(settings, items: list[dict], samples: dict[str, dict], height: int = 300) -> np.ndarray:
    """一行一道题，一列一个型号，每格从左到右是先后 6 帧。绿框能直接用，红框不能，没出成的是灰的。"""
    rows = []
    for item in items:
        across, down = (int(part) for part in item["aspect"].split(":"))
        width, cells = round(height * across / down), []
        for model in MODELS:
            sample = samples[sample_id(item["id"], model)]
            cell = np.full((height, width * FRAMES, 3), 245, np.uint8)
            if sample["file"]:
                cell = np.hstack([fitted(frame, width, height) for frame in six_frames(settings, sample)])
                cv2.rectangle(cell, (0, 0), (cell.shape[1] - 1, height - 1), (110, 170, 60) if sample["usable"] else (60, 60, 200), 6)
            cells.append(cell)
        rows.append(np.hstack(cells))
    return np.vstack(rows)


def publish(settings) -> None:
    store, bank, checked = BenchmarkStore(settings.data_dir / "benchmark"), load_bank(), load_checked()
    items = {item["id"]: item for _, item in questions(bank)}
    samples = judged(current_samples(settings, store, bank), bank)
    stored = read_json(duels_path(settings)) if duels_path(settings).is_file() else {}
    # 平台选型号直接读这份成绩，缺一半就发出去会选错，所以先核一遍该有的都有了没有
    missing = [key for item in items.values() for model in MODELS if (key := sample_id(item["id"], model)) not in samples]
    unseen = [key for key, sample in samples.items() if sample["status"] == "succeeded" and not is_scored(sample, items[sample["prompt_id"]])]
    wanted = [duel_key(rival, base) for _, _, rival, base in matches(samples, bank)]
    if missing or unseen or not set(wanted) <= stored.keys():
        sys.exit(f"还不能发布：{len(missing)} 段没出，{len(unseen)} 段没评，{len(set(wanted) - stored.keys())} 对没比")
    if unlucky := not_its_fault(samples):
        print(f"注意：这几段没出成不是型号的错，照样记成了不可用，成绩会偏低：{'、'.join(unlucky)}")
    for sample in samples.values():
        store.save_sample(sample)

    duels = [stored[key] for key in wanted]
    reviews = {key: sample["review"] for key, sample in samples.items() if sample["status"] == "succeeded"}
    usages = [votes["usage"] for seen in reviews.values() for votes in seen["rounds"]] + [r["usage"] for duel in duels for r in duel["rounds"]]
    details = []
    for key, sample in sorted(samples.items()):
        row = {name: sample[name] for name in ("scene", "capability", "prompt_id", "model", "status", "usable", "dimensions", "seconds", "yuan", "characters")}
        if seen := reviews.get(key):
            row |= {
                "broken_votes": [votes["broken"] for votes in seen["rounds"]],
                "answers": [sum(votes["answers"][index] for votes in seen["rounds"]) for index in range(len(seen["checklist"]))],
                "texts": seen["rounds"][0]["texts"], "ocr_passed": dimension_results(seen).get("text"), "problems": seen["problems"],
                "checked": checked.get(key, {}).get("why", ""),
            }
        details.append(row)
    fresh = {"rows": scoreboard(samples.values()), "judge": [{**row, "capability": "i2v"} for row in tally_rows(duels)], "details": details}

    # 生图的成绩在同一份文件里：它的每一行、顶上的版本和花费都不动，只把视频的那几行换掉
    board = load_scoreboard(SCOREBOARD_PATH)
    for name, rows in fresh.items():
        board[name] = [row for row in board.get(name, []) if row.get("capability") != "i2v"] + rows
    board["baselines"] = {**board.get("baselines", {}), **BASELINES}
    board["video"] = {
        "version": bank["version"], "updated": date.today().isoformat(), "seed": SEED, "seconds": bank["seconds"], "models": MODELS, "judge_model": JUDGE,
        "checked": len(checked.keys() & samples.keys()), "yuan": round(sum(sample["yuan"] for sample in samples.values()), 2),
        # 每个型号交上去的提示词有多长。收不下全文的，比的时候要把这个差别算上
        "characters": {model: max(sample["characters"] for sample in samples.values() if sample["model"] == model) for model in MODELS},
        "frames_yuan": round(sum(frame["yuan"] for frame in ready_frames(settings, bank).values()), 2),
        "judge_usd": round(sum(cost_usd(JUDGE, usage) or 0 for usage in usages), 2),
    }
    write_json(SCOREBOARD_PATH, board)
    for scene, group in bank["scenes"].items():
        (DOCS / f"{scene}.jpg").write_bytes(cv2.imencode(".jpg", contact_sheet(settings, group, samples), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    for row in fresh["rows"]:
        print(label_of(row["scene"]), row["model"], f"{row['usable']}/{row['samples']}", row["dimensions"], row["yuan_per_usable"])
    for row in fresh["judge"]:
        print(label_of(row["scene"]), row["model"], "对", row["baseline"], row["good"], row["same"], row["bad"], row["gsb"], row["luck"])
    print(f"出视频 {board['video']['yuan']} 元，首帧 {board['video']['frames_yuan']} 元，裁判 {board['video']['judge_usd']} 美元")


def main() -> None:
    parser = argparse.ArgumentParser(description="按业务场景考视频型号")
    parser.add_argument("step", choices=["frames", "generate", "review", "compare", "publish"])
    parser.add_argument("--port", type=int, default=8765, help="平台现在开在哪个端口")
    parser.add_argument("--budget", type=float, default=0.0, help="这次出视频最多花多少元，超过就不开始")
    parser.add_argument("--redo", default="", help="frames 用：这道题的首帧重出一张")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    settings = load_settings()
    if not questions(load_bank()):
        sys.exit(f"还没有题库：{PROMPTS_PATH}")
    if args.step == "frames":
        draw_frames(settings, args.port, args.redo)
    elif args.step == "generate":
        generate(settings, args.port, args.budget)
    elif args.step == "review":
        review(settings, args.port)
    elif args.step == "compare":
        compare(settings)
    else:
        publish(settings)


if __name__ == "__main__":
    main()
