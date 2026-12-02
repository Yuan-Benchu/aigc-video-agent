"""模型接口的统一形状。

后端只认这里定义的几个方法。换一家模型接口，只需要新写一个实现这些方法的文件，
任务系统和页面都不用动。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from app.tasks.models import Capability, ErrorKind


@dataclass(frozen=True)
class GenerationRequest:
    capability: Capability
    prompt: str
    seed: int
    params: dict
    input_image_path: str | None


class RemoteState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class SubmitOutcome:
    """提交后的两种结果。

    同步接口（多数生图）：一次请求就拿到结果，result_bytes 有值。
    异步接口（生视频）：只拿到一个任务号 provider_task_id，结果要之后再查。
    """

    raw_request: dict
    raw_response: dict
    provider_task_id: str | None = None
    result_bytes: bytes | None = None
    result_extension: str | None = None


@dataclass(frozen=True)
class QueryOutcome:
    state: RemoteState
    raw_response: dict = field(default_factory=dict)
    result_bytes: bytes | None = None
    result_extension: str | None = None
    error_kind: ErrorKind | None = None
    error_message: str | None = None


class ProviderError(Exception):
    """模型接口明确告诉我们出错了。retryable 表示等一会儿再试有没有意义。"""

    def __init__(self, kind: ErrorKind, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


class SubmitUncertainError(Exception):
    """提交的请求发出去了，但没等到回音（超时或断线）。

    这时对方可能已经收到并开始生成。不能自动重发：重发可能生成两次、扣两次钱。
    """


class Provider(Protocol):
    name: str

    def supports_seed(self, capability: Capability) -> bool:
        """这个能力的接口能不能指定 seed。不能的话页面要置灰并说明。"""
        ...

    async def submit(self, request: GenerationRequest) -> SubmitOutcome: ...

    async def query(self, provider_task_id: str) -> QueryOutcome: ...
