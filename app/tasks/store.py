"""任务的数据库读写（SQLite，一个文件）。

数据库是唯一的准：页面上看到的、重启后恢复的，都从这里读。
两张表：tasks 存每个任务的当前样子；task_events 存每一次状态变化，
连同发给模型接口的原始请求和对方的原始返回。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from app.tasks.models import Capability, ErrorKind, Task, TaskStatus

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    capability TEXT NOT NULL,
    prompt TEXT NOT NULL,
    seed INTEGER NOT NULL,
    seed_applied INTEGER NOT NULL,
    params TEXT NOT NULL,
    input_image_path TEXT,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    provider_task_id TEXT,
    result_path TEXT,
    error_kind TEXT,
    error_message TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL,
    scene TEXT NOT NULL DEFAULT '',
    plan_id TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    at REAL NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""

# 后来才加的列。老的数据库文件打开时照着补，已有的任务这两列是空的
ADDED_COLUMNS = {"scene": "TEXT NOT NULL DEFAULT ''", "plan_id": "TEXT NOT NULL DEFAULT ''"}
KEEP_CHARACTERS = 100_000  # 记录里一段文字最多存这么长。提示词最长两三万字，够用

UPDATABLE_COLUMNS = {
    "status",
    "provider_task_id",
    "result_path",
    "error_kind",
    "error_message",
    "attempts",
    "updated_at",
    "finished_at",
}


def _without_blobs(value):
    """接口回话里超长的一段（图片的 base64、加密数据）换成一句话。

    GPT Image 的回话后来多了一段几百万字的加密数据，原样存的话一张图能让数据库大 4MB。
    """
    if isinstance(value, dict):
        return {key: _without_blobs(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_blobs(item) for item in value]
    if isinstance(value, str) and len(value) > KEEP_CHARACTERS:
        return f"<{len(value)} 个字，太长没存进记录>"
    return value


def _row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        request_id=row["request_id"],
        capability=Capability(row["capability"]),
        prompt=row["prompt"],
        seed=row["seed"],
        seed_applied=bool(row["seed_applied"]),
        params=json.loads(row["params"]),
        input_image_path=row["input_image_path"],
        provider=row["provider"],
        status=TaskStatus(row["status"]),
        provider_task_id=row["provider_task_id"],
        result_path=row["result_path"],
        error_kind=ErrorKind(row["error_kind"]) if row["error_kind"] else None,
        error_message=row["error_message"],
        attempts=row["attempts"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        finished_at=row["finished_at"],
        scene=row["scene"],
        plan_id=row["plan_id"],
    )


class TaskStore:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        # 后端的请求和后台轮询会在不同线程里用到同一个连接，所以加一把锁
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        # 写库一律用 with 连接：成了就提交，出错就退回去。不退的话，没写完的那次会一直占着库，
        # 任务表和方案表是两个连接，一个卡住，另一个也写不进去，要重启才好
        with self._lock, self._connection:
            self._connection.executescript(SCHEMA)
            if self._missing_columns():
                # 后端和评测脚本可能同时打开一个老库。先占住再看一遍，免得两边都去补同一列
                self._connection.execute("BEGIN IMMEDIATE")
                for name in self._missing_columns():
                    self._connection.execute(f"ALTER TABLE tasks ADD COLUMN {name} {ADDED_COLUMNS[name]}")

    def _missing_columns(self) -> list[str]:
        present = {row["name"] for row in self._connection.execute("PRAGMA table_info(tasks)")}
        return [name for name in ADDED_COLUMNS if name not in present]

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def insert(self, task: Task) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO tasks (id, request_id, capability, prompt, seed, seed_applied,"
                " params, input_image_path, provider, status, attempts, created_at, updated_at, scene, plan_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    task.id,
                    task.request_id,
                    task.capability.value,
                    task.prompt,
                    task.seed,
                    int(task.seed_applied),
                    json.dumps(task.params, ensure_ascii=False),
                    task.input_image_path,
                    task.provider,
                    task.status.value,
                    task.attempts,
                    task.created_at,
                    task.updated_at,
                    task.scene,
                    task.plan_id,
                ),
            )

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
        return _row_to_task(row) if row else None

    def get_by_request_id(self, request_id: str) -> Task | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE request_id = ?", (request_id,)
            ).fetchone()
        return _row_to_task(row) if row else None

    def list_recent(self, limit: int) -> list[Task]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_task(row) for row in rows]

    def list_from_plans(self) -> list[Task]:
        """从对话框的方案里点出来的任务，按时间先后。"""
        with self._lock:
            rows = self._connection.execute("SELECT * FROM tasks WHERE plan_id != '' ORDER BY created_at").fetchall()
        return [_row_to_task(row) for row in rows]

    def list_by_statuses(self, statuses: tuple[TaskStatus, ...]) -> list[Task]:
        placeholders = ",".join("?" for _ in statuses)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM tasks WHERE status IN ({placeholders}) ORDER BY created_at",
                tuple(status.value for status in statuses),
            ).fetchall()
        return [_row_to_task(row) for row in rows]

    def update(self, task_id: str, **changes: object) -> None:
        unknown = set(changes) - UPDATABLE_COLUMNS
        if unknown:
            raise ValueError(f"不允许修改的字段：{sorted(unknown)}")
        normalized = {
            column: (value.value if isinstance(value, (TaskStatus, ErrorKind)) else value)
            for column, value in changes.items()
        }
        assignments = ", ".join(f"{column} = ?" for column in normalized)
        with self._lock, self._connection:
            self._connection.execute(
                f"UPDATE tasks SET {assignments} WHERE id = ?",
                (*normalized.values(), task_id),
            )

    def add_event(self, task_id: str, at: float, status: TaskStatus, detail: dict) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO task_events (task_id, at, status, detail) VALUES (?, ?, ?, ?)",
                (task_id, at, status.value, json.dumps(_without_blobs(detail), ensure_ascii=False)),
            )

    def list_events(self, task_id: str, after_event_id: int = 0) -> list[dict]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM task_events WHERE task_id = ? AND id > ? ORDER BY id",
                (task_id, after_event_id),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "at": row["at"],
                "status": row["status"],
                "detail": json.loads(row["detail"]),
            }
            for row in rows
        ]
