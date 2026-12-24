"""任务的数据形状：四种能力、任务状态、失败原因分类。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Capability(str, Enum):
    TEXT_TO_IMAGE = "t2i"
    IMAGE_TO_IMAGE = "i2i"
    TEXT_TO_VIDEO = "t2v"
    IMAGE_TO_VIDEO = "i2v"

    @property
    def needs_input_image(self) -> bool:
        return self in (Capability.IMAGE_TO_IMAGE, Capability.IMAGE_TO_VIDEO)


class TaskStatus(str, Enum):
    CREATED = "created"  # 已写进数据库，还没发给模型接口
    SUBMITTING = "submitting"  # 正在发给模型接口
    QUEUED = "queued"  # 对方收到了，在排队
    RUNNING = "running"  # 对方在生成
    DOWNLOADING = "downloading"  # 生成好了，正在把文件存到本机
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"  # 超过自己定的期限。任务号还在，可以手动再查
    SUBMIT_UNKNOWN = "submit_unknown"  # 提交时断了，不知道对方收没收到


# 还要继续去问模型接口的状态
POLLABLE_STATUSES = (TaskStatus.QUEUED, TaskStatus.RUNNING)

# 到了终点、不会再变的状态
TERMINAL_STATUSES = (
    TaskStatus.SUCCEEDED,
    TaskStatus.FAILED,
    TaskStatus.TIMEOUT,
    TaskStatus.SUBMIT_UNKNOWN,
)


class ErrorKind(str, Enum):
    """失败原因的大类：先分清是程序、提示词还是模型的问题，才知道该改哪儿。"""

    PROGRAM = "program"  # 程序错误：参数错、密钥错、代码问题
    PROMPT = "prompt"  # 提示词问题：被内容审核拦截等
    MODEL_LIMIT = "model_limit"  # 模型能力边界：模型自己生成失败
    PROVIDER = "provider"  # 对方服务的问题：限流、服务器出错、余额不足
    NETWORK = "network"  # 网络问题


@dataclass
class Task:
    id: str
    request_id: str
    capability: Capability
    prompt: str
    seed: int
    seed_applied: bool  # 这个 seed 有没有真的传给模型接口
    params: dict
    input_image_path: str | None
    provider: str
    status: TaskStatus
    provider_task_id: str | None
    result_path: str | None
    error_kind: ErrorKind | None
    error_message: str | None
    attempts: int
    created_at: float
    updated_at: float
    finished_at: float | None
    scene: str = ""  # 哪个业务场景（intent/scenes.py）。直接在表单里生成的没有
    plan_id: str = ""  # 是从对话框的哪个方案点出来的，用来看推荐的型号和提示词有没有被采用

    @property
    def elapsed_seconds(self) -> float | None:
        if self.finished_at is None:
            return None
        return round(self.finished_at - self.created_at, 2)
