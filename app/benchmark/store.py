"""场景评测的数据在哪：

- docs/benchmark/prompts.json      题目。出完就冻结，要改就升版本号，免得前后两次的成绩没法比。改过的题，照旧题出的图不算数
- docs/benchmark/video_prompts.json 视频的题：每道题一段「首帧怎么画」、一段「怎么动」
- docs/benchmark/checked.json      放大原图再看一遍以后改过的判断，和理由
- docs/benchmark/scoreboard.json   成绩（跟着仓库走）。选型号读的是它
- data/benchmark/samples.json      每一张、每一段的明细，指向本机生成的文件
- data/benchmark/video_frames.json 视频题的首帧，几个型号共用
- data/benchmark/votes.json        人的盲评
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path

from app.config import PROJECT_ROOT
from app.evaluation.records import read_json, write_json
from app.intent.scenes import BY_ID as SCENE_BY_ID

logger = logging.getLogger(__name__)

DOCS = PROJECT_ROOT / "docs" / "benchmark"
PROMPTS_PATH = DOCS / "prompts.json"
SCOREBOARD_PATH = DOCS / "scoreboard.json"
CHECKED_PATH = DOCS / "checked.json"


def load_prompts(path: Path = PROMPTS_PATH) -> dict:
    """{version, scenes: {场景号: [题, ...]}}"""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"version": "", "scenes": {}}


def still_asked(samples: dict[str, dict], prompts: dict) -> dict[str, dict]:
    """只留照现在这版题目出的。题目改过、删掉以后，旧图还在本机，但不能混进新的成绩和盲评。"""
    now = {item["id"]: item["prompt"] for items in prompts["scenes"].values() for item in items}
    return {key: sample for key, sample in samples.items() if now.get(sample["prompt_id"]) == sample["prompt"]}


def load_checked(path: Path = CHECKED_PATH) -> dict[str, dict]:
    """{样本号: {dimensions: {哪一项: 过没过}, why: 理由}}"""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_scoreboard(path: Path = SCOREBOARD_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"rows": []}


def for_page(read: Callable[[], dict]) -> dict:
    """给页面看的读法：文件坏了（手改错、合并冲突）当成空的，记进日志，不让一个文件拖垮整个页面。
    往回写之前不能这么读，不然会拿空的盖掉旧的。"""
    try:
        found = read()
    except ValueError as error:
        logger.warning("场景评测有个文件坏了，页面先当它是空的：%s", error)
        return {}
    return found if isinstance(found, dict) else {}


def page_scoreboard() -> dict:
    """页面和选型号用的成绩。场景改过名的老成绩认不出来，丢掉。"""
    board = for_page(load_scoreboard)
    return {**board, "rows": [row for row in board.get("rows", []) if row.get("scene") in SCENE_BY_ID]}


def scene_scores(board: dict, scene: str, capability: str) -> dict[str, dict]:
    """这个场景、这种能力里测过的型号：{型号号: 成绩那一行}。"""
    return {row["model"]: row for row in board["rows"] if row["scene"] == scene and row["capability"] == capability}


class BenchmarkStore:
    """本机的样本和盲评。"""

    def __init__(self, directory: Path) -> None:
        self._samples_path = directory / "samples.json"
        self._votes_path = directory / "votes.json"
        self._lock = threading.Lock()  # 先读出来再整个写回去，两处同时来会把前一个盖掉

    def samples(self) -> dict[str, dict]:
        return read_json(self._samples_path) if self._samples_path.is_file() else {}

    def save_sample(self, sample: dict) -> None:
        with self._lock:
            write_json(self._samples_path, {**self.samples(), sample["id"]: sample})

    def votes(self) -> dict[str, dict]:
        return read_json(self._votes_path) if self._votes_path.is_file() else {}

    def save_vote(self, pair_id: str, vote: dict) -> None:
        with self._lock:
            write_json(self._votes_path, {**self.votes(), pair_id: vote})
