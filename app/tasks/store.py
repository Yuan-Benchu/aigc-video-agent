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
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    at REAL NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""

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
    )


class TaskStore:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        # 后端的请求和后台轮询会在不同线程里用到同一个连接，所以加一把锁
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._connection.executescript(SCHEMA)
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def insert(self, task: Task) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT INTO tasks (id, request_id, capability, prompt, seed, seed_applied,"
                " params, input_image_path, provider, status, attempts, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                ),
            )
            self._connection.commit()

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
        with self._lock:
            self._connection.execute(
                f"UPDATE tasks SET {assignments} WHERE id = ?",
                (*normalized.values(), task_id),
            )
            self._connection.commit()

    def add_event(self, task_id: str, at: float, status: TaskStatus, detail: dict) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT INTO task_events (task_id, at, status, detail) VALUES (?, ?, ?, ?)",
                (task_id, at, status.value, json.dumps(detail, ensure_ascii=False)),
            )
            self._connection.commit()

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
