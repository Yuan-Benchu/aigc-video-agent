"""每个结果文件旁边放一份「它是怎么生成出来的」：型号、提示词、seed、参数、时间。

为什么要有：结果文件一旦被拷走，就和数据库断了联系，没人知道它是哪个型号、哪句提示词、哪个 seed 出来的，
也就没法照原样再生成一次。ComfyUI 的办法是把整套生成设置写进输出文件自己身上，拖回去就能还原；
这里图片视频都有，就统一放一个同名的 .meta.json，不改结果文件本身。
文件里还标了 ai_generated，说明这是 AI 生成的内容。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.evaluation.records import write_json
from app.tasks.models import Task

SIDECAR_SUFFIX = ".meta.json"


def sidecar_path_for(result_path: Path) -> Path:
    return result_path.with_name(result_path.stem + SIDECAR_SUFFIX)


def write_sidecar(result_path: Path, task: Task, finished_at: float) -> Path:
    record = {
        "ai_generated": True,
        "task_id": task.id,
        "result_file": result_path.name,
        "model": task.provider,
        "capability": task.capability.value,
        "prompt": task.prompt,
        "seed": task.seed,
        "seed_applied": task.seed_applied,
        "params": task.params,
        "scene": task.scene,
        "input_image_file": Path(task.input_image_path).name if task.input_image_path else None,
        "provider_task_id": task.provider_task_id,
        "created_at": _iso(task.created_at),
        "finished_at": _iso(finished_at),
    }
    path = sidecar_path_for(result_path)
    write_json(path, record)
    return path


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="seconds")
