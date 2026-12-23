"""平台给过哪些方案、用户怎么改正它。和任务存在同一个 SQLite 文件里，另开两张表。

只记两样别处推不出来的东西：
- plans：每次给出的方案原样留底（用户的话、判成了哪件事、推荐的型号、大纲或提示词的草稿）。
  用户最后用的是哪一版，在任务表和分镜项目里；两边一比，改没改、改了多少就出来了。
- corrections：用户说「判得不对，应该是这一类」。这也是最便宜的标注数据。
「挑了哪张图、重出过几次」这些，分镜项目里本来就有，不重复记。

全部只存在本机，不往外发。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY,
    at REAL NOT NULL,
    text TEXT NOT NULL,
    intent TEXT NOT NULL,
    scene TEXT NOT NULL,
    recommended TEXT NOT NULL,
    draft_kind TEXT NOT NULL,
    draft TEXT NOT NULL,
    result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    plan_id TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    was TEXT NOT NULL,
    should_be TEXT NOT NULL
);
"""


class FeedbackStore:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._connection.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def add_plan(
        self, plan_id: str, *, at: float, text: str, intent: str, scene: str, recommended: dict, draft_kind: str, draft: str, result: dict
    ) -> None:
        """recommended 是推荐的型号：{"image": 型号号, "video": 型号号}，没有的不写。
        draft_kind 是 outline（大纲）、prompt（提示词）或空（这件事不出草稿）。draft 是平台写的那一版，还没写好时是空的。"""
        self._write(
            "INSERT INTO plans (id, at, text, intent, scene, recommended, draft_kind, draft, result) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (plan_id, at, text, intent, scene, json.dumps(recommended), draft_kind, draft, json.dumps(result, ensure_ascii=False)),
        )

    def set_draft(self, plan_id: str, draft: str) -> None:
        """草稿比方案晚几秒写好，写好了再补上。"""
        self._write("UPDATE plans SET draft = ? WHERE id = ?", (draft, plan_id))

    def get_plan(self, plan_id: str) -> dict | None:
        rows = self._read("SELECT * FROM plans WHERE id = ?", (plan_id,))
        return rows[0] if rows else None

    def list_plans(self) -> list[dict]:
        return self._read("SELECT * FROM plans ORDER BY at")

    def add_correction(self, *, at: float, plan_id: str, text: str, was: str, should_be: str) -> None:
        """同一个方案改正两次，以后一次为准。"""
        self._write(
            "INSERT INTO corrections (at, plan_id, text, was, should_be) VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(plan_id) DO UPDATE SET at = excluded.at, should_be = excluded.should_be",
            (at, plan_id, text, was, should_be),
        )

    def list_corrections(self) -> list[dict]:
        return self._read("SELECT * FROM corrections ORDER BY at")

    def _write(self, statement: str, values: tuple) -> None:
        with self._lock, self._connection:  # 没写成就退回去，不然会一直占着库，任务表那边也写不进去
            self._connection.execute(statement, values)

    def _read(self, statement: str, values: tuple = ()) -> list[dict]:
        with self._lock:
            rows = self._connection.execute(statement, values).fetchall()
        return [
            {key: json.loads(row[key]) if key in ("recommended", "result") else row[key] for key in row.keys()}
            for row in rows
        ]
