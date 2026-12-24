"""把几步串起来：拆每一条素材、过及格线、对着每一群人排名次。页面的接口和考它的脚本走的是同一条路。

一条素材只拆一次，存下来：换一群人、换几条一起比，都不用重看。比的那一步问得快，每次重来。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from app.creative import features, gate
from app.creative.ask import QUICK, SENIOR, Meter
from app.creative.judge import Entry, compare
from app.creative.ranking import most_matches, rank, reasons
from app.evaluation.media import MediaReadError, read_clip
from app.evaluation.records import read_json, write_json
from app.evaluation.text import OcrEngine
from app.intent.brains import Brain

LOOK_AT_ONCE = 4  # 同时请看图模型看几条
FEWEST, MOST = 2, 10


@dataclass(frozen=True)
class Creative:
    """一条素材。given 是评测时人填过的「该有的字」，input_image 是图生视频时给模型的那张图。"""

    id: str
    path: Path
    prompt: str = ""
    given: tuple[str, ...] = ()
    input_image: Path | None = None


@dataclass
class Bench:
    """挑片要用的家伙：谁来看、认字程序、拆好的存在哪、记账的、几件吃 CPU 的事排队用的锁。"""

    brains: list[Brain]
    engine: OcrEngine
    folder: Path
    meter: Meter = field(default_factory=Meter)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    note: Callable[[dict], None] = lambda progress: None
    compared: dict[str, dict] = field(default_factory=dict)  # 比过的对。中途停下再接着挑时带进来，不用重问


def _version(creative: Creative) -> str:
    """看法改了、该有的字改了，以前拆的就不算数。"""
    basis = [features.INSTRUCTIONS, gate.CHECK_INSTRUCTIONS, features.CELLS, features.SHEET_SIDE, QUICK, SENIOR, creative.prompt, creative.given, str(creative.input_image)]
    return hashlib.sha256(json.dumps(basis, ensure_ascii=False).encode()).hexdigest()[:16]


def _measure(creative: Creative, bench: Bench) -> tuple[dict, bytes]:
    """吃 CPU 的那一半：读片子、数切镜头、认字、本机量的几条线、拼图。查错字时，冤枉没冤枉要问一次看图模型。"""
    clip, reader = read_clip(creative.path), features.Reader(bench.engine)
    spread = features.thinned(clip)
    wanted = gate.expected_texts(creative.prompt, list(creative.given), creative.input_image, reader)
    suspects = gate.suspects(spread, wanted, reader)
    table = features.measure(creative.path, spread, reader)
    sheet, times = features.make_sheet(creative.path, clip, table["cuts"])
    failed, warnings = gate.measured(creative.path, creative.input_image, table["cuts"])
    wrong, doubts = gate.wrong_texts(suspects, reader, sheet, bench.brains, bench.meter)
    return {"table": table, "times": times, "reasons": wrong + failed, "warnings": doubts + warnings}, sheet


async def _examine(creative: Creative, bench: Bench, seats: asyncio.Semaphore) -> tuple[dict, bytes]:
    """拆一条：{features, reasons, warnings, times}，和给看图模型看的那张图。拆过的直接拿。"""
    record_path, sheet_path = bench.folder / f"{creative.id}.json", bench.folder / f"{creative.id}.jpg"
    if record_path.is_file() and sheet_path.is_file() and (saved := read_json(record_path))["version"] == _version(creative):
        return saved, sheet_path.read_bytes()
    async with bench.lock:
        measured, sheet = await asyncio.to_thread(_measure, creative, bench)
    seconds, times = measured["table"]["seconds"], measured["times"]
    async with seats:
        seen = await asyncio.to_thread(features.look, bench.brains, sheet, times, seconds, bench.meter)
        flaws = await asyncio.to_thread(gate.confirmed_flaws, seen.pop("flaws"), sheet, seconds, len(times), bench.brains, bench.meter)
    record = {
        "version": _version(creative), "features": {**measured["table"], **seen}, "times": times,
        "reasons": measured["reasons"] + flaws, "warnings": measured["warnings"],
    }
    bench.folder.mkdir(parents=True, exist_ok=True)
    sheet_path.write_bytes(sheet)
    if not any(gate.UNCHECKED in warning for warning in record["warnings"]):  # 有一处没核成的不算拆完，下次再看
        write_json(record_path, record)
    return record, sheet


async def _all(jobs: list) -> list:
    """都等完再说成没成：先走的话，还在问的那几条照样花钱，人马上再点一次又会重问。"""
    results = await asyncio.gather(*jobs, return_exceptions=True)
    if broken := next((result for result in results if isinstance(result, BaseException)), None):
        raise broken
    return results


async def examine_all(creatives: list[Creative], bench: Bench) -> dict[str, tuple[dict, bytes]]:
    seats, done = asyncio.Semaphore(LOOK_AT_ONCE), 0
    bench.note({"step": "look", "done": 0, "total": len(creatives)})

    async def one(creative: Creative) -> tuple[dict, bytes]:
        nonlocal done
        try:
            result = await _examine(creative, bench, seats)
        except MediaReadError as error:  # 一个坏文件不该拖住别的几条
            result = {"features": None, "times": [], "reasons": [str(error)], "warnings": []}, b""
        done += 1
        bench.note({"step": "look", "done": done, "total": len(creatives)})
        return result

    results = await _all([one(creative) for creative in creatives])
    return {creative.id: result for creative, result in zip(creatives, results)}


async def rank_for(people: list[dict], entries: list[Entry], warnings: dict[str, int], bench: Bench) -> list[dict]:
    """每一群人各排一次：同一批素材，给不同的人看，第一名常常不是同一条。"""
    total, done = most_matches(len(entries)) * len(people), 0
    by_id = {entry.id: entry for entry in entries}
    bench.note({"step": "compare", "done": 0, "total": total})

    def play(person: dict, first: str, second: str, careful: bool) -> dict:
        """比一对，比完就记下来。名次是谁往上走在外面另加的，所以给出去的是另一份。"""
        nonlocal done
        name = hashlib.sha256(json.dumps([person, first, second, careful], ensure_ascii=False).encode()).hexdigest()[:16]
        if name not in bench.compared:
            bench.compared[name] = compare(person, by_id[first], by_id[second], bench.brains, bench.meter, careful)
        done += 1
        bench.note({"step": "compare", "done": done, "total": total})
        return dict(bench.compared[name])

    async def one(person: dict) -> dict:
        ranking = await asyncio.to_thread(rank, list(by_id), lambda first, second, careful: play(person, first, second, careful), warnings)
        return {**ranking, "reasons": {side: reasons(side, ranking["matches"]) for side in ranking["order"][:2]}}

    return await _all([one(person) for person in people])


async def pick(creatives: list[Creative], people: list[dict], bench: Bench, keep: tuple[str, ...] = ()) -> dict:
    """回 {creatives, rankings}。keep 是人说了「不淘汰」的那几条：及格线说得不对时，人说了算。"""
    seen = await examine_all(creatives, bench)
    cards = {side: {key: record[key] for key in ("features", "reasons", "warnings")} for side, (record, _) in seen.items()}
    through = [side for side, card in cards.items() if card["features"] and (not card["reasons"] or side in keep)]
    entries = [Entry(side, cards[side]["features"], seen[side][1], len(seen[side][0]["times"])) for side in through]
    rankings = await rank_for(people, entries, {side: len(cards[side]["warnings"]) for side in through}, bench)
    return {"creatives": cards, "rankings": rankings}
