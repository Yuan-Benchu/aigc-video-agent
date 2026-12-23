"""文字评测：比字的算法，以及「准确率、丢字、稳定度、抖动、多余字、字形」这几个数算得对不对。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.evaluation.glyph import crop_width_for, glyph_similarity, rectify
from app.evaluation.text import OcrBox, measure_text, read_reference_texts, with_edge_retry
from app.evaluation.text_matching import (
    edit_distance,
    normalize,
    string_similarity,
    substring_edit_distance,
    target_similarity,
)
from tests.evaluation_helpers import box, clip_of, numbered_frames, scripted_engine, wavy


def measure(script, targets):
    clip = clip_of(numbered_frames(len(script)))
    return measure_text(clip, targets, scripted_engine(script))


# ---- 比字 ----


def test_normalize_drops_spaces_punctuation_case_and_full_width():
    assert normalize("火烧 赤壁，２０８！ABC") == "火烧赤壁208abc"


def test_edit_distance_counts_changed_missing_and_added_characters():
    assert edit_distance("赤壁", "赤壁") == 0
    assert edit_distance("赤壁", "赤碧") == 1
    assert edit_distance("赤壁", "赤") == 1
    assert edit_distance("赤壁", "火烧赤壁") == 2


def test_substring_distance_ignores_extra_text_around_the_target():
    assert substring_edit_distance("赤壁", "火烧赤壁208") == 0
    assert substring_edit_distance("赤壁", "火烧赤碧208") == 1
    assert substring_edit_distance("赤壁", "") == 2


def test_target_similarity_is_share_of_target_characters_found():
    assert target_similarity("江东周瑜", "江东周瑜") == 1.0
    assert target_similarity("江东周瑜", "江乐周愉") == 0.5
    assert target_similarity("江东周瑜", "") == 0.0


def test_string_similarity_of_two_empty_strings_is_one():
    assert string_similarity("", "") == 1.0
    assert string_similarity("赤壁", "赤碧") == 0.5


# ---- 一串目标字的各项分数 ----


def test_text_that_stays_correct_gets_full_marks():
    result = measure([[box("江东周瑜")]] * 6, ["江东周瑜"])
    target = result["targets"][0]

    assert target["char_accuracy"] == 1.0
    assert target["exact_rate"] == 1.0
    assert target["missing_rate"] == 0.0
    assert target["stability"] == 1.0
    assert target["text_changes"] == 0
    assert target["first_wrong_time"] is None
    assert result["extra_text_ratio"] == 0.0


def test_text_swapped_halfway_lowers_accuracy_and_reports_when():
    script = [[box("江东周瑜")]] * 3 + [[box("江乐周愉")]] * 3
    target = measure(script, ["江东周瑜"])["targets"][0]

    assert target["char_accuracy"] == 0.75  # 三帧全对、三帧对一半
    assert target["exact_rate"] == 0.5
    assert target["text_changes"] == 1
    assert target["first_wrong_time"] == round(3 / 24, 2)
    assert target["missing_rate"] == 0.0


def test_a_price_without_its_point_is_not_the_same_price():
    """比字时不看标点，7.9 元写成 79 元看着全对，所以数字单独查。"""
    target = measure([[box("7.9元")]] * 3 + [[box("79元")]] * 3, ["7.9元"])["targets"][0]
    assert (target["char_accuracy"], target["exact_rate"], target["number_rate"]) == (1.0, 0.5, 0.5)
    assert target["first_wrong_time"] == round(3 / 24, 2)
    assert measure([[box("江东周瑜")]], ["江东周瑜"])["targets"][0]["number_rate"] is None  # 没有数字，这一项不查


def test_stably_wrong_text_is_stable_but_inaccurate():
    """稳定度满分不代表写对了：这就是两个数必须一起看的原因。"""
    target = measure([[box("江乐周愉")]] * 5, ["江东周瑜"])["targets"][0]

    assert target["stability"] == 1.0
    assert target["char_accuracy"] == 0.5


def test_frames_without_the_text_count_as_missing():
    script = [[box("江东周瑜")], [box("江东周瑜")], [], []]
    target = measure(script, ["江东周瑜"])["targets"][0]

    assert target["missing_rate"] == 0.5
    assert target["char_accuracy"] == 0.5


def test_public_formulas_agree_on_text_that_stays_correct():
    target = measure([[box("江东周瑜")]] * 6, ["江东周瑜"])["targets"][0]

    assert (target["tts"], target["temporal_fidelity"], target["text_v_score"]) == (1.0, 1.0, 100.0)


def test_text_that_vanishes_halfway_loses_temporal_fidelity_but_not_stability():
    """稳定度只看两帧都找到字的时候；TextVBench 的时间保真把「有一帧没找到」记 0，所以丢字也会拉低它。"""
    script = [[box("江东周瑜")], [box("江东周瑜")], [], []]
    target = measure(script, ["江东周瑜"])["targets"][0]

    assert target["stability"] == 1.0
    assert target["temporal_fidelity"] == pytest.approx(1 / 3, abs=0.001)  # 三对相邻帧里只有第一对都找到了
    assert target["tts"] == pytest.approx(2 / 3, abs=0.001)  # 第一对一样、第三对都没字也算一样
    assert target["text_v_score"] == pytest.approx(200 * 0.5 * (1 / 3) / (0.5 + 1 / 3), abs=0.1)


def test_text_never_drawn_scores_zero_overall():
    target = measure([[], [], []], ["江东周瑜"])["targets"][0]

    assert target["text_v_score"] == 0.0


def test_single_image_takes_its_accuracy_as_temporal_fidelity():
    target = measure([[box("江东周愉")]], ["江东周瑜"])["targets"][0]

    assert target["tts"] is None
    assert target["temporal_fidelity"] == 0.75
    assert target["text_v_score"] == 75.0


def test_low_confidence_reading_is_treated_as_not_read():
    target = measure([[box("江东周瑜", confidence=0.3)]] * 2, ["江东周瑜"])["targets"][0]

    assert target["missing_rate"] == 1.0
    assert target["stability"] is None


def test_target_split_across_two_boxes_is_joined_in_reading_order():
    script = [[box("周瑜", left=130), box("江东", left=20)]] * 2
    target = measure(script, ["江东周瑜"])["targets"][0]

    assert target["char_accuracy"] == 1.0


def test_unasked_text_counts_as_extra():
    script = [[box("江东周瑜"), box("限时特价", top=120)]] * 2
    result = measure(script, ["江东周瑜"])

    assert result["extra_text_ratio"] == 0.5


def test_without_targets_it_just_lists_what_it_saw():
    result = measure([[box("限时特价")], [box("限时特价")], []], [])

    assert result["targets"] == []
    assert result["text_seen"] == ["限时特价"]


def test_platform_watermark_is_not_counted_as_text_the_model_wrote():
    script = [[box("江东周瑜"), box("AI 生成", top=200)], [box("江东周瑜"), box("生成", top=200)]]
    result = measure(script, ["江东周瑜"])

    assert result["extra_text_ratio"] == 0.0


def test_steady_drift_has_no_jitter_but_shaking_does():
    steady = [[box("江东周瑜", left=20 + 5 * step)] for step in range(6)]
    shaking = [[box("江东周瑜", left=20 + (12 if step % 2 else 0))] for step in range(6)]

    assert measure(steady, ["江东周瑜"])["targets"][0]["jitter"] == pytest.approx(0.0, abs=1e-6)
    assert measure(shaking, ["江东周瑜"])["targets"][0]["jitter"] > 0.03


def test_reference_texts_keep_only_confident_readings_of_two_or_more_characters():
    engine = scripted_engine([[box("江东周瑜", 0.99), box("火烧赤壁", 0.6), box("国", 0.99)]])

    assert read_reference_texts(engine, numbered_frames(1)[0]) == ["江东周瑜"]


# ---- 字形 ----


def lettered_frame() -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((240, 240, 3), 60, dtype=np.uint8)
    cv2.putText(frame, "CHIBI 208", (22, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    corners = np.float32([[16, 28], [200, 28], [200, 70], [16, 70]])
    return frame, corners


def test_glyphs_match_themselves_and_drop_when_warped():
    frame, corners = lettered_frame()
    width = crop_width_for(corners)
    reference = rectify(frame, corners, width)

    same = glyph_similarity(reference, rectify(frame.copy(), corners, width))
    warped = glyph_similarity(reference, rectify(wavy(frame, 6.0), corners, width))

    assert same > 0.98
    assert warped < 0.6


def test_text_metrics_report_glyph_damage_even_when_reading_stays_correct():
    """认字程序还读得对，但字已经扭了：准确率满分，字形分数掉下来。"""
    frame, corners = lettered_frame()
    frames = [frame, frame.copy(), wavy(frame, 6.0), wavy(frame, 6.0)]
    readable = [OcrBox("CHIBI 208", 0.95, tuple(map(tuple, corners.tolist())))]

    def engine(_frame):
        return readable

    target = measure_text(clip_of(frames), ["CHIBI 208"], engine)["targets"][0]

    assert target["char_accuracy"] == 1.0
    assert target["glyph_reference"] == "first_seen_frame"
    assert target["glyph_similarity_min"] < 0.6


# ---- 字顶到画面边缘 ----


def test_text_touching_the_frame_edge_is_read_on_a_second_try_with_a_border():
    sizes_read = []

    def read_only_when_padded(frame: np.ndarray) -> list[OcrBox]:
        sizes_read.append(frame.shape[:2])
        return [] if frame.shape[0] == 100 else [box("赤壁", left=35, top=25)]

    boxes = with_edge_retry(read_only_when_padded)(np.zeros((100, 200, 3), dtype=np.uint8))

    assert sizes_read == [(100, 200), (130, 230)]  # 第二次四周各补了 15 个像素
    assert boxes[0].text == "赤壁"
    assert boxes[0].corners[0] == (20, 10)  # 位置换回了原图里的位置


def test_a_frame_that_reads_fine_is_not_read_twice():
    calls = []

    def read(frame: np.ndarray) -> list[OcrBox]:
        calls.append(1)
        return [box("赤壁")]

    assert with_edge_retry(read)(np.zeros((100, 200, 3), dtype=np.uint8)) == [box("赤壁")]
    assert len(calls) == 1


def test_frames_where_the_frame_edge_cuts_the_text_are_left_out_of_the_glyph_score():
    inside = box("赤壁", left=40, top=40)
    cut_off = box("赤壁", left=40, top=0)  # 字框顶到了画面上边
    result = measure([[inside], [inside], [cut_off]], ["赤壁"])["targets"][0]

    assert result["glyph_frames_cut_by_edge"] == 1
    assert result["glyph_similarity_min"] > 0.9  # 只比了完整的那两帧，画面一样所以接近满分
    assert result["char_accuracy"] == 1.0  # 认字照常算，不受影响
