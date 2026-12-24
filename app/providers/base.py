"""模型接口的统一形状。

后端只认这里定义的几个属性和方法。每个「型号」是一个实现了它们的类，
新接一个型号只需要新写一个类，任务系统和页面都不用动。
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
    task_id: str = ""  # 平台这边的任务号。按积分收的型号拿它当凭证：同一条任务怎么重来，对方都只算一次


@dataclass(frozen=True)
class ParamField:
    """页面上的一个下拉选项，比如清晰度、时长。

    只允许从 options 里选：清晰度和时长直接决定花多少钱，不能让页面随便填。
    """

    name: str
    label: str
    options: tuple[str | int, ...]
    default: str | int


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

    raw_request 会存进数据库并显示在页面上，所以里面不能有密钥。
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


def refuse_long_prompt(prompt: str, limit: int) -> None:
    """提示词超过型号的上限就不交。有的平台会自己悄悄截掉后面的，出来的东西就和写的对不上了。"""
    if len(prompt) > limit:
        raise ProviderError(ErrorKind.PROMPT, f"提示词有 {len(prompt):,} 字，这个型号最多收 {limit:,} 字。没有提交，删短了再来", retryable=False)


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
    name: str  # 型号编号，存进数据库
    label: str  # 页面上显示的名字
    capabilities: frozenset[Capability]
    cost_note: str  # 一句话说明价格
    yuan_per_second: dict[str, float]  # 按清晰度的每秒单价；不按秒收费的型号留空
    yuan_per_image: float  # 每张图的单价；免费或不按张收费的型号是 0
    # 有的型号改图时，传上去的原图另外收钱：这时再写一个 yuan_per_input_image（每张原图多少钱），不收的不用写
    # 下面三个也是有才写，多数型号没有：
    # credits_per_second（按清晰度，每秒几积分）：按积分收的型号写它，上面两个「元」留空。
    #   积分不折成元，也不和元相加：一积分合多少元，要看用户买的是哪一档会员
    # not_ready（一句给人看的话）：光有密钥还不够、要先在页面上连好账号的型号写它，连好了是空的
    # prompt_limit（字数）：提示词有上限的型号写它
    # look_again(平台的任务号)：提交时断了、不知道交没交成的，能去对方那边找回来的型号写它。
    #   只查不交。找到了回 provider_task_id，没找到就抛 ProviderError，说清找过哪里

    def supports_seed(self, capability: Capability) -> bool:
        """这个能力的接口能不能指定 seed。不能的话页面要置灰并说明。"""
        ...

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        """这个能力除了提示词和 seed 以外，还能选哪些参数。"""
        ...

    async def submit(self, request: GenerationRequest) -> SubmitOutcome: ...

    async def query(self, provider_task_id: str) -> QueryOutcome: ...
