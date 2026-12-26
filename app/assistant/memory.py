"""用户的长期习惯：「以后都竖屏」「我不喜欢旁白」。换一次对话也还记得。

存成一个文件，只在本机。大模型用 remember 和 forget 两样工具来记、来忘；页面上也看得到，人能自己删。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from app.evaluation.records import read_json, write_json

MAX_KEPT = 40  # 最多记这么多条。每说一句都要带着，太多了反而看不到重点
MAX_LENGTH = 200


class Memory:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def list(self) -> list[dict]:
        """[{"id", "text", "at"}]，先记的在前。"""
        with self._lock:
            return self._read()

    def add(self, text: str) -> dict:
        text = " ".join(text.split())[:MAX_LENGTH]
        if not text:
            raise ValueError("要记的话是空的")
        with self._lock:
            kept = self._read()
            if same := next((item for item in kept if item["text"] == text), None):
                return same
            item = {"id": max((one["id"] for one in kept), default=0) + 1, "text": text, "at": time.time()}
            self._write([*kept, item][-MAX_KEPT:])
            return item

    def remove(self, item_id: int) -> dict:
        with self._lock:
            kept = self._read()
            gone = next((item for item in kept if item["id"] == item_id), None)
            if gone is None:
                raise KeyError(item_id)
            self._write([item for item in kept if item["id"] != item_id])
            return gone

    def _read(self) -> list[dict]:
        return read_json(self._path)["items"] if self._path.is_file() else []

    def _write(self, items: list[dict]) -> None:
        write_json(self._path, {"items": items})
