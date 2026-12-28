"""网页上的实验明细取自已保存的正式卷。"""

import json

import pytest
from fastapi.testclient import TestClient

from app.feedback import evidence
from app.main import create_app
from tests.test_intent import settings_for


def test_published_archive_is_recounted_without_private_inputs(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        data = client.get("/api/pipeline/evidence").json()
    intent = data["intent"]
    assert (intent["right"], intent["total"], len(intent["misses"])) == (98, 100, 2)
    assert [(row["correct"], row["expected"], row["predicted"]) for row in intent["classes"]] == [(8, 10, 8), (10, 10, 12)]
    videos = data["videos"]["rows"]
    assert len(videos) == 6 and sum(not row["detail"] for row in videos) == 5
    assert [row["id"] for row in videos if not row["detail"] and row["line"]] == ["ad-video-4"]
    assert videos[4]["winner"] == "detail" and videos[4]["detail"] == ["stability"]
    picks = data["picks"]["rows"]
    for kind, expected in [("video", [7, 8, 4, 1]), ("image", [7, 8, 3, 0])]:
        group = [r for r in picks if r["kind"] == kind]
        assert len(group) == 8
        assert [sum(r[m] == r["expected"] for r in group) for m in evidence.METHODS] == expected
    assert all("calls" not in r and "creatives" not in r for r in picks)


@pytest.mark.parametrize(("name", "part"), [
    ("creative/answers.json", "picks"), ("intent/blind.json", "intent"), ("benchmark/video_writing.json", "videos"),
])
def test_missing_record_suppresses_only_that_result(name, part, monkeypatch):
    real = evidence._read
    doc = json.loads(real(name))
    if part == "picks":
        doc["answers"] = [item for item in doc["answers"] if item["set"] != "exam"]
    elif part == "videos":
        del doc["rows"][0]["arms"]["line"]["dimensions"]["input"]
    else:
        doc[-1] = doc[0]
    monkeypatch.setattr(evidence, "_read", lambda path: json.dumps(doc) if path == name else real(path))
    assert {k for k, v in evidence.evidence().items() if v is None} == {part}
