"""一份授权怎么存在本机：一个 JSON 文件，先写临时文件再改名，读的人看不到写了一半的。

文件才算数，内存里不另留一份。两个泡泡片场（比如 8765 和 8766）指着同一个 CONNECT_DIR 时，
一边连上、续期或者断开，另一边下一次调用就用上了，不会各拿各的。
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypeVar

from app.connect.errors import NotConnected

LOCK_CHECK_SECONDS = 0.1
# 拿着锁最多干 45 秒的活（见 oauth.py 的时限）。比这还旧的锁，是上一个程序没还就退出了
LOCK_STALE_SECONDS = 60.0
BUSY_FILE_TRIES = 20
BUSY_FILE_WAIT_SECONDS = 0.02

T = TypeVar("T")


@dataclass(frozen=True)
class Grant:
    client_id: str
    # repr=False：万一有人把它打印进日志，令牌也不会跟着出来
    access_token: str = field(repr=False)
    refresh_token: str = field(default="", repr=False)
    expires_at: float = 0.0  # 0 是对方没说多久过期，那就等它不认了再续


class GrantFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._changing = asyncio.Lock()

    def read(self) -> Grant | None:
        try:
            saved = json.loads(_patiently(lambda: self.path.read_text(encoding="utf-8")))
            return Grant(saved["client_id"], saved["access_token"], saved["refresh_token"], saved["expires_at"])
        except (OSError, ValueError, KeyError, TypeError):
            return None  # 没连过，或者文件坏了。坏了也当成没连，重新连一次就好

    def write(self, grant: Grant) -> None:
        temporary = self.path.with_suffix(".tmp")
        try:
            # 0o600：在 Mac 和 Linux 上只有自己能读。Windows 不认这个，靠用户文件夹本身的权限
            with open(temporary, "w", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
                json.dump(asdict(grant), file)
            _patiently(lambda: os.replace(temporary, self.path))
        except OSError as error:
            raise NotConnected(f"授权存不进 {self.path}（{error.strerror}）") from error

    def delete(self) -> None:
        _patiently(lambda: self.path.unlink(missing_ok=True))

    @asynccontextmanager
    async def only_me(self) -> AsyncIterator[None]:
        """连上、续期、断开都要改这份授权，一次只许一个来。

        同一把续期令牌被拿去换两次，LibTV 会当成令牌被盗，把整份授权收回。
        本程序里的几个调用靠 asyncio 的锁排队，两个泡泡片场之间靠旁边的锁文件。
        """
        async with self._changing:
            lock = self.path.with_suffix(".lock")
            try:
                await _take(lock)
            except OSError as error:
                raise NotConnected(f"没法在 {lock.parent} 里存授权（{error.strerror}）") from error
            try:
                yield
            finally:
                _patiently(lambda: lock.unlink(missing_ok=True))


async def _take(lock: Path) -> None:
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            _patiently(lambda: os.close(os.open(lock, os.O_CREAT | os.O_EXCL)))  # 已经有这个文件就会报错，所以只有一个能建成
            return
        except FileExistsError:
            if _age(lock) > LOCK_STALE_SECONDS:
                _patiently(lambda: lock.unlink(missing_ok=True))
                continue
        await asyncio.sleep(LOCK_CHECK_SECONDS)


def _age(path: Path) -> float:
    try:
        return abs(time.time() - path.stat().st_mtime)  # 电脑的钟往回拨过，文件会显得来自将来，也算旧
    except FileNotFoundError:
        return 0.0  # 刚好还掉了


def _patiently(action: Callable[[], T]) -> T:
    """Windows 上，文件正被另一个程序读着或者换着，会报「没有权限」。等几十毫秒就好。"""
    for _ in range(BUSY_FILE_TRIES):
        try:
            return action()
        except PermissionError:
            time.sleep(BUSY_FILE_WAIT_SECONDS)
    return action()
