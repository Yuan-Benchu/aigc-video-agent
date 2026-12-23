"""从一张好图反推提示词，准几成？不准怎么补？

做法：场景评测里 GPT Image 2 低档出的 12 张图，原来的提示词我们都有，正好拿来当标准答案。
  原词重出    用原来的提示词再出一张。同一段话每次画出来也不一样，这一组是上限
  反推一遍    看图大模型只看图，写出提示词，再照着出一张
  对照补一遍  把原图和刚出的那张摆在一起，让它找出差在哪、改提示词，再出一张
每张都和原图比六样：主体、动作、场景、构图、光线色调、图上的字。裁判看三遍取多数。

    python scripts/reverse_prompts.py --port 8765    出图走正在运行的平台（收费，36 张），结果写进 docs/benchmark/reverse.json 和 reverse.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np

from app.benchmark.score import most
from app.benchmark.store import DOCS, BenchmarkStore, load_prompts
from app.config import load_settings
from app.evaluation.records import read_json, write_json
from app.intent.choose import fit_params
from app.intent.claude import ask, build_client, usage_of
from app.intent.scoring import cost_usd
from scripts.run_benchmark import DONE, JUDGE, LOOKS, POLL_SECONDS, ask_judge, file_path, fitted, picture, sample_id

MODEL = "openai-gpt-image-2-low"  # 场景评测里 12 张都能直接用，拿它当「好图」
READER = "claude-opus-5-5"  # 反推用的看图模型，和裁判不是同一个
ASPECTS = ("主体", "动作", "场景", "构图", "光线色调", "图上的字")
WAYS = {"again": "原词重出", "once": "反推一遍", "twice": "对照补一遍"}

REVERSE = """看这张图，写一段中文提示词，让别人照着能重新画出它。
写清六样：主体（数量、长相、衣着、材质、颜色）、动作和表情、场景和道具、构图（画幅、景别、谁在哪边、占多大）、光线和色调、图上的字。
图上的字一个不漏，照抄进双引号，写清在哪、多大、什么颜色；图上没有字就写「画面里没有文字」。只写看得见的，写成一段话，200 到 350 字。"""
REVISE = """第一张是原图，第二张是照下面这段提示词画出来的。找出第二张和第一张差在哪，把提示词改到能画出第一张。
只改差的地方，已经对的不动。漏了的补上，写错的改对，写得含糊的写具体。改完还是一段话，400 字以内。"""
COMPARE = """两张图，第一张是原图，第二张是照提示词重画的。逐项看第二张和第一张是不是一回事：细小的差别不算，换了东西、换了位置、换了气氛才算不一样。
顺序是：主体、动作、场景、构图、光线色调、图上的字。每项一个 true（一样）或 false（不一样）。图上都没有字，「图上的字」算一样；角落里淡淡的「AI 生成」不算字。"""


def read_picture(client, instructions: str, content: list, key: str) -> tuple[str, dict]:
    schema = {"type": "object", "additionalProperties": False, "required": [key], "properties": {key: {"type": "string"}}}
    response, _ = ask(client, READER, {
        "model": READER, "max_tokens": 3000, "system": instructions, "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
    })
    return json.loads(next(block.text for block in response.content if block.type == "text"))[key].strip(), usage_of(response.usage)


def draw(client: httpx.Client, listing: dict, item: dict, way: str, prompt: str) -> str:
    params = json.dumps(fit_params(listing, "t2i", 0, item["aspect"]))
    request_id = "reverse-" + hashlib.sha1(f"{way}|{item['id']}|{prompt}|{params}".encode()).hexdigest()[:24]
    response = client.post("/api/tasks", data={"model": MODEL, "capability": "t2i", "prompt": prompt, "seed": "1", "request_id": request_id, "params": params})
    response.raise_for_status()
    task = response.json()["task"]
    while task["status"] not in DONE:
        time.sleep(POLL_SECONDS)
        task = client.get(f"/api/tasks/{task['id']}").json()["task"]
    if task["status"] != "succeeded":
        raise RuntimeError(f"{item['id']} {way} 没出成：{task['error_message']}")
    return Path(task["result_url"]).name


def main() -> None:
    parser = argparse.ArgumentParser(description="反推提示词准几成，对照补一遍能救回多少")
    parser.add_argument("--port", type=int, default=8765, help="平台现在开在哪个端口")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    settings, prompts = load_settings(), load_prompts()
    claude = build_client(settings.anthropic_api_key)
    samples = BenchmarkStore(settings.data_dir / "benchmark").samples()
    items = [(scene, item) for scene, group in prompts["scenes"].items() for item in group]
    kept_path = settings.data_dir / "benchmark" / "reverse.json"
    kept = read_json(kept_path) if kept_path.is_file() else {}  # 断了重跑，做过的不再花钱
    lock = threading.Lock()
    client = httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180)
    listing = next(model for model in client.get("/api/meta").json()["models"] if model["id"] == MODEL)

    def one(pair: tuple[str, dict]) -> dict:
        scene, item = pair
        row = kept.get(item["id"], {"scene": scene, "prompts": {}, "files": {}, "same": {}, "usage": []})
        original = {"file": samples[sample_id(item["id"], MODEL)]["file"]}
        seen = picture(file_path(settings, original))

        def finish(way: str, prompt: str) -> None:
            row["prompts"][way] = prompt
            if way not in row["files"]:
                row["files"][way] = draw(client, listing, item, way, prompt)
            if way not in row["same"]:
                schema = {"type": "object", "additionalProperties": False, "required": ["same"], "properties": {"same": {"type": "array", "items": {"type": "boolean"}}}}
                looks = []
                for _ in range(LOOKS):
                    answer, usage = ask_judge(claude, COMPARE, [
                        {"type": "text", "text": "第一张："}, seen, {"type": "text", "text": "第二张："}, picture(file_path(settings, {"file": row["files"][way]})),
                    ], schema)
                    looks.append((answer["same"] + [False] * len(ASPECTS))[: len(ASPECTS)])
                    row["usage"].append([JUDGE, usage])
                row["same"][way] = [most([look[index] for look in looks]) for index in range(len(ASPECTS))]

        finish("again", item["prompt"])
        if "once" not in row["prompts"]:
            row["prompts"]["once"], usage = read_picture(claude, REVERSE, [seen], "prompt")
            row["usage"].append([READER, usage])
        finish("once", row["prompts"]["once"])
        if "twice" not in row["prompts"]:
            row["prompts"]["twice"], usage = read_picture(claude, REVISE, [
                {"type": "text", "text": "第一张（原图）："}, seen,
                {"type": "text", "text": "第二张："}, picture(file_path(settings, {"file": row["files"]["once"]})),
                {"type": "text", "text": f"提示词：{row['prompts']['once']}"},
            ], "prompt")
            row["usage"].append([READER, usage])
        finish("twice", row["prompts"]["twice"])
        with lock:
            kept[item["id"]] = row
            write_json(kept_path, kept)
        print(item["id"], {WAYS[way]: sum(row["same"][way]) for way in WAYS}, flush=True)
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = dict(zip([item["id"] for _, item in items], pool.map(one, items)))

    summary = {
        way: {"label": label, "same": sum(sum(row["same"][way]) for row in rows.values()), "checked": len(rows) * len(ASPECTS),
              "by_aspect": {name: sum(row["same"][way][index] for row in rows.values()) for index, name in enumerate(ASPECTS)}}
        for way, label in WAYS.items()
    }
    spent = round(sum(cost_usd(model, usage) or 0 for row in rows.values() for model, usage in row["usage"]), 2)
    (DOCS / "reverse.json").write_text(json.dumps({
        "model": MODEL, "reader": READER, "judge": JUDGE, "images": len(rows), "summary": summary, "usd": spent,
        "rows": [{"prompt_id": key, "scene": row["scene"], "same": row["same"], "prompts": row["prompts"]} for key, row in rows.items()],
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sheet = []
    for scene, item in items:
        files = [samples[sample_id(item["id"], MODEL)]["file"], *(rows[item["id"]]["files"][way] for way in WAYS)]
        sheet.append(np.hstack([fitted(cv2.imdecode(np.fromfile(file_path(settings, {"file": name}), np.uint8), cv2.IMREAD_COLOR), 260, 260) for name in files]))
    half = len(sheet) // 2
    (DOCS / "reverse.jpg").write_bytes(cv2.imencode(".jpg", np.hstack([np.vstack(sheet[:half]), np.full((260 * half, 24, 3), 255, np.uint8), np.vstack(sheet[half:])]), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    for way in WAYS:
        print(summary[way])
    print(f"看图模型 {spent} 美元，出图 {len(rows) * len(WAYS)} 张")


if __name__ == "__main__":
    main()
