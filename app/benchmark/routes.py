"""场景评测的接口。

  GET  /api/benchmark         每个场景：各型号的成绩、盲评的结果
  GET  /api/benchmark/pair    盲评的下一对：同一道题、两个型号各出的一张。不露型号名
  POST /api/benchmark/votes   投一票：左边好、右边好、差不多
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request

from app.benchmark.pairs import CHOICES, make_pairs, tally
from app.benchmark.store import for_page, load_prompts, page_scoreboard, still_asked
from app.evaluation.summary import DIMENSION_LABELS
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of

router = APIRouter(prefix="/api/benchmark")


def _pairs(request: Request) -> list[dict]:
    files_dir: Path = request.app.state.files_dir
    samples = {
        key: sample for key, sample in still_asked(for_page(request.app.state.benchmark_store.samples), load_prompts()).items()
        if sample["file"] and (files_dir / sample["file"]).is_file()
    }
    return make_pairs(samples, page_scoreboard().get("baselines", {}))


def _number(pair: dict) -> str:
    """给页面用的编号。原来的编号里带着型号名，不能露出去；用「列表里第几个」也不行，评到一半加了新图，票会记到别的图上。"""
    return hashlib.sha256(pair["id"].encode()).hexdigest()[:16]


@router.get("")
def read_benchmark(request: Request) -> dict:
    board, prompts = page_scoreboard(), load_prompts()
    labels = {listing.provider.name: listing.provider.label for listing in request.app.state.model_listings}
    pairs, votes = _pairs(request), for_page(request.app.state.benchmark_store.votes)
    scenes = []
    for scene_id in dict.fromkeys(row["scene"] for row in board["rows"]):
        scenes.append({
            "id": scene_id, "label": label_of(scene_id), "cares": SCENE_BY_ID[scene_id].cares,
            "must_pass": list(SCENE_BY_ID[scene_id].must_pass),
            "prompts": max(row["samples"] for row in board["rows"] if row["scene"] == scene_id),  # 每个型号每道题答一次。视频的题在另一份题库里，不从题库数
            "rows": [{**row, "label": labels.get(row["model"], row["model"])} for row in board["rows"] if row["scene"] == scene_id],
            "judge": [{**row, "label": labels.get(row["model"], row["model"])} for row in board.get("judge", []) if row["scene"] == scene_id],
            "people": [{**row, "label": labels.get(row["model"], row["model"])} for row in tally(pairs, votes) if row["scene"] == scene_id],
            "baseline": labels.get(board.get("baselines", {}).get(scene_id, ""), ""),
        })
    return {
        "version": board.get("version", ""), "updated": board.get("updated", ""), "scenes": scenes,
        "dimension_labels": DIMENSION_LABELS,  # 每一项叫什么，和上面那张成绩表用同一套
        "pairs": len(pairs), "voted": sum(pair["id"] in votes for pair in pairs),
    }


@router.get("/pair")
def next_pair(request: Request) -> dict:
    pairs, votes = _pairs(request), for_page(request.app.state.benchmark_store.votes)
    waiting = [pair for pair in pairs if pair["id"] not in votes]
    progress = {"total": len(pairs), "done": len(pairs) - len(waiting)}
    if not waiting:
        return {"pair": None, **progress}
    pair = waiting[0]
    return {
        "pair": {
            "number": _number(pair), "scene_label": label_of(pair["scene"]), "cares": SCENE_BY_ID[pair["scene"]].cares,
            "prompt": pair["prompt"], "left": f"/files/{pair['left']}", "right": f"/files/{pair['right']}",
        },
        **progress,
    }


@router.post("/votes")
def save_vote(request: Request, number: str = Form(...), choice: str = Form(...)) -> dict:
    pair = next((pair for pair in _pairs(request) if _number(pair) == number), None)
    if choice not in CHOICES or pair is None:
        raise HTTPException(status_code=400, detail="这一票填得不对")
    try:
        request.app.state.benchmark_store.save_vote(pair["id"], {"choice": choice, "at": time.time()})
    except ValueError as error:  # 旧票的文件坏了：不能拿新的一票把它盖掉
        raise HTTPException(status_code=500, detail="这一票没记上：存票的文件 data/benchmark/votes.json 坏了，修好或者挪走再投。") from error
    return next_pair(request)
