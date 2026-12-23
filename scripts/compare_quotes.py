"""同一个型号、同一套海报题，只换一处写法：要写的字用「」括，还是用双引号括。看它会不会把括号也画到海报上。

    python scripts/compare_quotes.py --port 8765

题目是 docs/benchmark/prompts.json 里那 6 道促销海报，场景评测时用的是「」。这里只改括号，别的一个字不动，seed 也一样。
出图走正在运行的平台（收费，6 张）；读字用场景评测的同一个裁判。结果写进 docs/benchmark/quotes.json 和 quotes.jpg。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np

from app.benchmark.score import most, written
from app.benchmark.store import DOCS, BenchmarkStore, load_prompts
from app.config import load_settings
from app.intent.choose import fit_params
from app.intent.claude import build_client
from scripts.run_benchmark import DONE, LOOKS, POLL_SECONDS, REVIEW_INSTRUCTIONS, SEED, ask_judge, file_path, fitted, picture, sample_id

MODEL = "bailian-qwen-image-2"
SCENE = "promo_poster"
READ = {"type": "object", "additionalProperties": False, "required": ["texts"], "properties": {"texts": {"type": "array", "items": {"type": "string"}}}}
MARKS = "「」『』“”\""


def quoted(prompt: str) -> str:
    return prompt.replace("「", "“").replace("」", "”")


def generate(client: httpx.Client, listing: dict, item: dict) -> dict:
    prompt, params = quoted(item["prompt"]), json.dumps(fit_params(listing, "t2i", 0, item["aspect"]))
    request_id = "quotes-" + hashlib.sha1(f"{prompt}|{MODEL}|{SEED}|{params}".encode()).hexdigest()[:24]
    response = client.post("/api/tasks", data={
        "model": MODEL, "capability": "t2i", "prompt": prompt, "seed": str(SEED), "request_id": request_id, "scene": SCENE, "params": params,
    })
    response.raise_for_status()
    task = response.json()["task"]
    while task["status"] not in DONE:
        time.sleep(POLL_SECONDS)
        task = client.get(f"/api/tasks/{task['id']}").json()["task"]
    if task["status"] != "succeeded":
        sys.exit(f"{item['id']} 没出成：{task['error_message']}")
    return {"file": Path(task["result_url"]).name}


def read(judge, settings, sample: dict, item: dict) -> dict:
    """同一张图读几遍，取多数：括号有没有画上去、字写对没有。"""
    looks = [ask_judge(judge, REVIEW_INSTRUCTIONS + "\n这次只要 texts 一项。括号和引号画在图上的，也照着抄。", [picture(file_path(settings, sample))], READ)[0]["texts"] for _ in range(LOOKS)]
    return {
        "marks_drawn": most([any(mark in line for line in lines for mark in MARKS) for lines in looks]),
        "text_right": all(most([written(text, lines) for lines in looks]) for text in item["expected_texts"]),
        "texts": looks[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="海报题只换括号的写法，看会不会把括号画上去")
    parser.add_argument("--port", type=int, default=8765, help="平台现在开在哪个端口")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    settings, items = load_settings(), load_prompts()["scenes"][SCENE]
    judge, samples = build_client(settings.anthropic_api_key), BenchmarkStore(settings.data_dir / "benchmark").samples()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=120) as client:
        listing = next(model for model in client.get("/api/meta").json()["models"] if model["id"] == MODEL)
        with ThreadPoolExecutor(max_workers=2) as pool:
            fresh = list(pool.map(lambda item: generate(client, listing, item), items))
    pairs = [(item, version, sample) for item, new in zip(items, fresh) for version, sample in (("corner", samples[sample_id(item["id"], MODEL)]), ("double", new))]
    with ThreadPoolExecutor(max_workers=6) as pool:
        seen = list(pool.map(lambda pair: read(judge, settings, pair[2], pair[0]), pairs))
    rows = [{"prompt_id": item["id"], "version": version, **result} for (item, version, _), result in zip(pairs, seen)]
    summary = {
        version: {"images": len(items), "marks_drawn": sum(row["marks_drawn"] for row in rows if row["version"] == version),
                  "text_right": sum(row["text_right"] for row in rows if row["version"] == version)}
        for version in ("corner", "double")
    }
    (DOCS / "quotes.json").write_text(json.dumps({"model": MODEL, "seed": SEED, "summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sheet = [
        np.hstack([fitted(cv2.imdecode(np.fromfile(file_path(settings, sample), np.uint8), cv2.IMREAD_COLOR), 240, 420) for _, version, sample in pairs if version == wanted])
        for wanted in ("corner", "double")
    ]
    (DOCS / "quotes.jpg").write_bytes(cv2.imencode(".jpg", np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    print(summary)


if __name__ == "__main__":
    main()
