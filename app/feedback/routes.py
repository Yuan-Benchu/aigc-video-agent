"""每个环节的指标，一张表两边看：

  GET /api/pipeline   每个环节：离线考了多少分（考卷、检查单、场景评测），真用的时候用户买不买账
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.feedback.adoption import assistant_adoption
from app.feedback.evidence import evidence
from app.feedback.metrics import MIN_SAMPLES, measure
from app.feedback.offline import offline_scores

router = APIRouter(prefix="/api")


@router.get("/pipeline")
def read_pipeline(request: Request) -> dict:
    state = request.app.state
    projects = state.storyboard_workflow.list_projects()
    rows = measure(
        state.feedback_store.list_plans(), state.feedback_store.list_corrections(), state.task_store.list_from_plans(),
        projects, state.task_store.get, time.time(),
    )
    offline = offline_scores(state)
    if "intent" not in offline:
        for row in rows:
            if row["key"] == "intent":
                row["label"] = "意图识别（当前配置暂无盲测成绩）"
    return {
        "stages": [{**row, "offline": offline.get(row["key"])} for row in rows],
        "min_samples": MIN_SAMPLES,
        "assistant_adoption": assistant_adoption(state.papers, projects),
    }


@router.get("/pipeline/evidence")
def read_evidence() -> dict:
    """从本地归档的试题和答卷离线复算各项成绩。"""
    return evidence()
