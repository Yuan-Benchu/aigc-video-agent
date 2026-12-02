"""把各项评测串起来，给一个文件出一份报告。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from app.evaluation.consistency import measure_consistency
from app.evaluation.media import Clip, read_clip, read_image
from app.evaluation.quality import measure_sharpness
from app.evaluation.temporal import measure_temporal
from app.evaluation.text import OcrEngine, build_rapidocr_engine, measure_text, read_reference_texts
from app.evaluation.thresholds import Rule, apply_rules, load_rules

AdherenceJudge = Callable[[Clip], dict]


def evaluate_media(
    media_path: Path,
    *,
    input_image_path: Path | None = None,
    expected_texts: list[str] | None = None,
    rigid_subject: bool = False,
    read_text: bool = True,
    ocr_engine: OcrEngine | None = None,
    adherence_judge: AdherenceJudge | None = None,
    rules: list[Rule] | None = None,
) -> dict:
    """
    input_image_path：图生图/图生视频时给模型的那张图，有它才能查「首帧像不像」。
    expected_texts：画面里应该出现的字。不给的话，有输入图就自动读输入图里的字来查。
    rigid_subject：主体是不是硬物（商品、招牌）。是的话才检查「形状保持」那条线。
    adherence_judge：指令遵循度的裁判，要花钱，所以由调用的人决定给不给。
    """
    clip = read_clip(media_path)
    input_image = read_image(input_image_path) if input_image_path else None

    metrics: dict = {
        "sharpness": measure_sharpness(clip),
        "temporal": measure_temporal(clip),
        "consistency": measure_consistency(clip, input_image),
    }
    text_source = "not_checked"
    if read_text:
        engine = ocr_engine or build_rapidocr_engine()
        targets = list(expected_texts or [])
        text_source = "given" if targets else "none"
        if not targets and input_image is not None:
            targets = read_reference_texts(engine, input_image)
            text_source = "input_image" if targets else "none"
        metrics["text"] = measure_text(clip, targets, engine, reference_image=input_image)
    if adherence_judge is not None:
        metrics["adherence"] = adherence_judge(clip)

    checks = apply_rules(metrics, rules if rules is not None else load_rules(), rigid_subject=rigid_subject)
    return {
        "file": media_path.name,
        "kind": "video" if clip.is_video else "image",
        "frames_used": len(clip.frames),
        "total_frames": clip.total_frames,
        "fps": round(clip.fps, 2),
        "duration_seconds": round(clip.duration_seconds, 2),
        "text_targets_from": text_source,
        "metrics": metrics,
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
        "problems": [_describe(check) for check in checks if not check["passed"]],
    }


def _describe(check: dict) -> str:
    wanted = "不能低于" if check["keep"] == "at_least" else "不能高于"
    return f"{check['label']}是 {check['value']}，{wanted} {check['line']}"
