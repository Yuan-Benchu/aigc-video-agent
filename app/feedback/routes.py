"""每个环节的指标，一张表两边看：

  GET /api/pipeline   每个环节：离线考了多少分（考卷、检查单、场景评测），真用的时候用户买不买账
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.feedback.metrics import MIN_SAMPLES, measure
from app.feedback.offline import offline_scores

router = APIRouter(prefix="/api")


@router.get("/pipeline")
def read_pipeline(request: Request) -> dict:
    state = request.app.state
    rows = measure(
        state.feedback_store.list_plans(), state.feedback_store.list_corrections(), state.task_store.list_from_plans(),
        state.storyboard_workflow.list_projects(), state.task_store.get, time.time(),
    )
    offline = offline_scores()
    return {"stages": [{**row, "offline": offline.get(row["key"])} for row in rows], "min_samples": MIN_SAMPLES}
