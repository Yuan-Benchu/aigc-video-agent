"""不用认字的几项：清晰度、前后帧稳定性、形状和颜色保持、多样性、及格线。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.evaluation.consistency import measure_consistency
from app.evaluation.diversity import judge_diversity, measure_diversity, vendi_score
from app.evaluation.media import MediaReadError, pick_evenly, read_clip
from app.evaluation.quality import measure_sharpness
from app.evaluation.temporal import measure_temporal
from app.evaluation.thresholds import Rule, ThresholdsError, apply_rules, load_rules
from tests.evaluation_helpers import clip_of, shifted, textured_frame, wavy

# ---- 读文件 ----


def test_image_file_becomes_a_one_frame_clip(tmp_path):
    path = tmp_path / "中文名.png"  # 路径里有中文也要能读
    cv2.imencode(".png", textured_frame())[1].tofile(str(path))

    clip = read_clip(path)

    assert (len(clip.frames), clip.is_video) == (1, False)


def test_unknown_file_type_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("x", encoding="utf-8")

    with pytest.raises(MediaReadError):
        read_clip(path)


def test_pick_evenly_keeps_first_and_last():
    assert pick_evenly(48, 4) == [0, 16, 31, 47]
    assert pick_evenly(3, 8) == [0, 1, 2]


# ---- 清晰度 ----


def test_blurred_frames_lose_sharpness():
    sharp = textured_frame()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)

    result = measure_sharpness(clip_of([sharp, sharp, blurred]))

    assert result["retention"] < 0.3
    assert result["worst_frame_time"] == round(2 / 24, 2)


def test_single_image_has_no_retention():
    assert measure_sharpness(clip_of([textured_frame()]))["retention"] is None


# ---- 前后帧 ----


def test_still_clip_is_calm():
    result = measure_temporal(clip_of([textured_frame()] * 5))

    assert result["flicker_mean"] == 0.0
    assert result["motion_mean"] == pytest.approx(0.0, abs=1e-4)
    assert result["abrupt_count"] == 0


def test_moving_clip_shows_motion_that_flow_can_explain():
    base = textured_frame()
    moving = measure_temporal(clip_of([shifted(base, 2 * step) for step in range(6)]))

    assert moving["motion_mean"] > 0.002
    # 画面在动，所以逐像素差（闪烁）不小；但按光流挪回去以后能对上，扭曲误差比闪烁小得多
    assert moving["warp_error_mean"] < moving["flicker_mean"] / 2
    assert moving["abrupt_count"] == 0


def test_one_broken_frame_is_reported_as_abrupt():
    base = textured_frame()
    frames = [shifted(base, step) for step in range(8)]
    frames[5] = textured_frame(seed=99)  # 中间突然换成一张不相干的图

    result = measure_temporal(clip_of(frames))

    assert result["abrupt_count"] >= 1
    assert round(5 / 24, 2) in result["abrupt_times"]


def test_image_has_no_temporal_result():
    assert measure_temporal(clip_of([textured_frame()])) is None


# ---- 形状和颜色 ----


def test_rigid_motion_keeps_shape_but_warping_breaks_it():
    base = textured_frame()
    rigid = measure_consistency(clip_of([base, shifted(base, 6), shifted(base, 12)]))
    warped = measure_consistency(clip_of([base, wavy(base, 3.0), wavy(base, 6.0)]))

    assert rigid["rigid_inlier_ratio_min"] > 0.8
    assert warped["rigid_inlier_ratio_min"] < rigid["rigid_inlier_ratio_min"] - 0.2


def test_color_shift_lowers_color_similarity():
    base = textured_frame()
    tinted = base.copy()
    tinted[..., 2] = 255  # 红色通道拉满，整体偏红

    result = measure_consistency(clip_of([base, base, tinted]))

    assert result["color_similarity_min"] < 0.6


def test_first_frame_is_compared_with_the_input_image():
    base = textured_frame()
    faithful = measure_consistency(clip_of([base, shifted(base, 2)]), input_image=base)
    unrelated = np.random.default_rng(1).integers(0, 255, base.shape, dtype=np.uint8)
    unfaithful = measure_consistency(clip_of([unrelated, base]), input_image=base)

    assert faithful["first_frame_ssim"] > 0.95
    assert unfaithful["first_frame_ssim"] < 0.5


def test_single_image_has_no_before_and_after_to_compare():
    # 图生图和原图的关系在 edit.py 里量（见 test_evaluation_picture.py），这里不管
    assert measure_consistency(clip_of([textured_frame(seed=5)]), input_image=textured_frame()) is None


# ---- 多样性 ----


def test_identical_results_count_as_one_kind():
    clip = clip_of([textured_frame()])
    result = measure_diversity({"a": clip, "b": clip, "c": clip})

    assert result["pairwise_distance_mean"] == pytest.approx(0.0, abs=1e-6)
    assert result["vendi_score"] == pytest.approx(1.0, abs=1e-3)


def test_different_results_count_as_several_kinds():
    clips = {name: clip_of([textured_frame(seed)]) for name, seed in (("a", 1), ("b", 2), ("c", 3))}
    result = measure_diversity(clips)

    assert result["vendi_score"] > 2.0
    assert result["vendi_ratio"] > 0.66


def test_most_alike_pair_is_named():
    same = clip_of([textured_frame(1)])
    result = measure_diversity({"a": same, "b": same, "c": clip_of([textured_frame(2)])})

    assert sorted(result["most_alike_pair"]) == ["a", "b"]


def test_vendi_score_bounds():
    assert vendi_score(np.ones((4, 4))) == pytest.approx(1.0)
    assert vendi_score(np.eye(4)) == pytest.approx(4.0)


def test_whether_diversity_is_good_depends_on_what_the_batch_is_for():
    lines = {"explore_min_spread": 0.5, "keep_max_spread": 0.3}
    same = clip_of([textured_frame(1)])
    alike = measure_diversity({"a": same, "b": same, "c": same})
    varied = measure_diversity({name: clip_of([textured_frame(seed)]) for name, seed in (("a", 1), ("b", 2), ("c", 3))})

    assert alike["spread"] == pytest.approx(0.0, abs=1e-3) and varied["spread"] > 0.5
    # 出几张来挑：个个不同是好事，全一个样是白出
    assert judge_diversity(varied, "explore", lines)["passed"] and not judge_diversity(alike, "explore", lines)["passed"]
    # 要接在一起：反过来，全一个样才接得上
    assert judge_diversity(alike, "keep", lines)["passed"] and not judge_diversity(varied, "keep", lines)["passed"]
    assert "比换 seed 管用" in judge_diversity(alike, "explore", lines)["words"]
    with pytest.raises(ValueError):
        judge_diversity(alike, "anything", lines)


def test_diversity_needs_two_results():
    with pytest.raises(ValueError):
        measure_diversity({"a": clip_of([textured_frame()])})


# ---- 及格线 ----

RULES = [
    Rule("sharpness.retention", "清晰度保持", "at_least", 0.5),
    Rule("temporal.abrupt_count", "突变帧数", "at_most", 0),
    Rule("consistency.rigid_inlier_ratio_min", "形状保持", "at_least", 0.5, only_when="rigid_subject"),
    Rule("text.target.char_accuracy", "字符准确率", "at_least", 0.9),
]


def test_rules_pass_fail_and_skip_what_was_not_measured():
    metrics = {"sharpness": {"retention": 0.4}, "temporal": None}
    checks = apply_rules(metrics, RULES, rigid_subject=False)

    assert [(check["metric"], check["passed"]) for check in checks] == [("sharpness.retention", False)]


def test_rigid_rule_only_applies_when_declared():
    metrics = {"consistency": {"rigid_inlier_ratio_min": 0.2}}

    assert apply_rules(metrics, RULES, rigid_subject=False) == []
    assert apply_rules(metrics, RULES, rigid_subject=True)[0]["passed"] is False


def test_text_rules_are_checked_once_per_target():
    targets = [{"target": "赤壁", "char_accuracy": 1.0}, {"target": "周瑜", "char_accuracy": 0.5}]
    checks = apply_rules({"text": {"targets": targets}}, RULES, rigid_subject=False)

    assert [(check["label"], check["passed"]) for check in checks] == [
        ("「赤壁」字符准确率", True),
        ("「周瑜」字符准确率", False),
    ]


def test_shipped_thresholds_file_loads():
    assert len(load_rules()) >= 10


def test_broken_thresholds_file_is_reported(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"rules": [{"metric": "x", "label": "x", "keep": "sideways", "line": 1}]}', encoding="utf-8")

    with pytest.raises(ThresholdsError):
        load_rules(path)
