"""场景评测：可用率、起点怎么被自测的数盖过去、盲评怎么配对和算账。不联网。"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.benchmark import people, routes, score
from app.benchmark.pairs import make_pairs, result_of, tally
from app.benchmark.store import BenchmarkStore
from app.intent import choose
from app.intent.choose import choose_model
from app.intent.scenes import SCENES, scene_of
from app.intent.scoring import cost_usd
from app.main import create_app
from app.providers import catalog
from app.storyboard.script import check_script
from scripts import run_benchmark as run
from scripts.evaluate_intent import relay
from tests.test_intent import settings_for


def sample(model: str, prompt_id: str = "poster-1", usable: bool = True, status: str = "succeeded", yuan: float = 0.2, scene: str = "promo_poster") -> dict:
    return {
        "id": f"{prompt_id}/{model}", "scene": scene, "capability": "t2i", "prompt_id": prompt_id, "model": model, "prompt": "一张海报",
        "status": status, "usable": usable, "dimensions": {"text": usable} if status == "succeeded" else {},
        "yuan": yuan, "seconds": 10.0, "file": f"{prompt_id}-{model}.png",
    }


# ---- 场景 ----

def test_the_same_kind_of_film_is_a_different_scene_for_a_different_purpose():
    assert [scene_of("ad_video", use) for use in ("ecommerce", "game", "brand", "")] == ["ecommerce_ad", "game_ad", "brand_ad", "brand_ad"]
    assert scene_of("short_drama", "story") == "short_drama" and scene_of("poster_image", "ecommerce") == "promo_poster"
    assert scene_of("evaluate") == scene_of("clarify") == ""  # 不生成东西的没有场景
    assert len({scene.id for scene in SCENES}) == len(SCENES) and all(scene.must_pass and scene.cares for scene in SCENES)


# ---- 算法 ----

def test_a_price_with_an_extra_digit_is_a_wrong_price():
    for expected, on_picture in (("9.9元", "19.9元"), ("5折", "8.5折"), ("满100减20", "满100减200"), ("每满200减30", "每满200减300"), ("限时价299", "限时价299.5元")):
        assert not score.written(expected, [on_picture]), on_picture
    # 前后跟着别的字不算错，标题断成几截、横线抄成长横线也不算错
    for expected, lines in (("9.9元", ["今日9.9元起"]), ("5折", ["全场5折"]), ("秋日大闸蟹", ["秋 低至6折 日", "大闸蟹"]), ("低至6折", ["秋 低至6折 日", "大闸蟹"]),
                            ("12.1-12.12", ["12.1—12.12"]), ("12.1-12.12", ["12.1–12.12"])):
        assert score.written(expected, lines), lines


def test_usable_requires_evidence_for_every_mandatory_dimension():
    poster = {"text": True, "adherence": True, "defects": True, "quality": False}
    assert score.usable("promo_poster", poster)  # 画质不是海报必须过的
    assert not score.usable("promo_poster", {**poster, "text": False})
    assert not score.usable("promo_poster", {"text": True, "adherence": True})
    assert not score.usable("promo_poster", {"quality": True})
    assert not score.usable("ecommerce_ad", {"adherence": True})
    ad = dict.fromkeys(("adherence", "defects", "text", "input", "stability"), True)
    assert score.usable("ecommerce_ad", ad)
    for dimension in ad:
        missing = {key: ok for key, ok in ad.items() if key != dimension}
        assert not score.usable("ecommerce_ad", missing, capability="i2v", expected_texts=["每罐4.9元"])
        assert not score.usable("ecommerce_ad", {**ad, dimension: False})


def test_usable_skips_only_dimensions_that_the_task_does_not_have():
    still = {"adherence": True, "defects": True}
    assert score.usable("short_drama", still, capability="t2i")  # 文生分镜图没有前后帧，也没有原图
    assert not score.usable("short_drama", still, capability="i2i")  # 改图要查原图
    assert score.usable("short_drama", {**still, "input": True}, capability="i2i")
    assert not score.usable("short_drama", still, capability="t2v")  # 文生视频要查前后稳定
    assert score.usable("short_drama", {**still, "stability": True}, capability="t2v")
    ad = {**still, "input": True, "stability": True}
    assert not score.usable("ecommerce_ad", ad, capability="i2v")
    assert score.usable("ecommerce_ad", ad, capability="i2v", expected_texts=[])
    assert not score.usable("ecommerce_ad", {**ad, "adherence": False}, capability="i2v", expected_texts=[])


def test_public_opinion_only_sets_the_starting_point():
    starts = score.starting_points({"famous": 5.5, "plain": 0.0})
    assert starts == {"famous": pytest.approx(0.6), "plain": pytest.approx(0.4)}
    assert score.starting_points({"a": 3.0, "b": 3.0}) == {"a": 0.5, "b": 0.5}
    # 起点高的六张里能用一张，起点低的六张全能用：自己测的盖过去
    assert score.estimate(0.6, 1, 6) < score.estimate(0.4, 6, 6)
    assert score.own_weight(0) == 0 and score.own_weight(4) == 0.5 and score.own_weight(6) == 0.6


def test_gsb_and_how_likely_it_is_just_luck():
    assert score.gsb(7, 3, 2) == 0.417 and score.gsb(0, 0, 0) is None
    assert score.luck(7, 2) == 0.18  # 七胜两负看着悬殊，其实靠运气也常见
    assert score.luck(6, 0) == 0.031 and score.luck(5, 0) == 0.062 and score.luck(0, 0) is None


def test_the_scoreboard_counts_failures_and_prices_what_is_usable():
    rows = score.scoreboard([
        sample("cheap", "p1", usable=False, yuan=0.1), sample("cheap", "p2", yuan=0.1),
        sample("good", "p1"), sample("good", "p2", usable=False, status="failed", yuan=0.0),
    ])
    by_model = {row["model"]: row for row in rows}
    assert by_model["cheap"]["usable_rate"] == 0.5 and by_model["cheap"]["yuan_per_usable"] == 0.2  # 两张 0.1 才换来一张能用的
    assert by_model["good"]["failed"] == 1 and by_model["good"]["dimensions"]["text"] == {"checked": 1, "passed": 1}


def test_a_question_asked_after_a_long_break_costs_the_uncached_price():
    # 页面上真问的一句（12-23）：缓存没命中，花了 0.03215 美元。考卷里同样长的一句命中了缓存，两种价要都算得出来
    fresh = {"input_tokens": 31, "output_tokens": 133, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 5873}
    warm = {**fresh, "cache_read_input_tokens": 5873, "cache_creation_input_tokens": 0}
    assert cost_usd("claude-opus-5-5", fresh) == cost_usd("claude-opus-5-5", warm, cold=True) == pytest.approx(0.03215, abs=1e-5)
    assert cost_usd("claude-opus-5-5", warm) < 0.005
    gpt = {"input_tokens": 100, "output_tokens": 0, "cache_read_input_tokens": 900}
    assert cost_usd("gpt-6-luna", gpt, cold=True) == pytest.approx(1000 * 0.10 / 1e6)  # GPT 没有写缓存的加价

    def answers(model: str, *kinds: str) -> dict:
        return {str(n): {"predicted": kind, "expected": "film", "model": model, "usage": warm} for n, kind in enumerate(kinds)}

    team = relay(answers("claude-haiku-5-5", "film", "image"), answers("gpt-6-luna", "film", "film"), answers("claude-opus-5-5", "film", "film"))
    assert (team["correct"], team["asked"]) == (2, 1)
    assert team["senior_usd_cold"] == pytest.approx(0.03215, abs=1e-5) and team["usd_per_call_cold"] > 5 * team["usd_per_call"]


def test_a_model_that_never_delivered_has_no_price_instead_of_a_free_one():
    rows = score.scoreboard([sample("dead", f"p{n}", usable=False, status="failed", yuan=0.0) for n in range(3)]
                            + [sample("half", "p1", yuan=0.2), sample("half", "p2", usable=False, status="failed", yuan=0.0)])
    by_model = {row["model"]: row for row in rows}
    assert by_model["dead"]["yuan_each"] is None and by_model["dead"]["yuan_per_usable"] is None
    assert by_model["half"]["yuan_each"] == 0.2  # 失败的不收钱，出成一张就是两毛，不是一毛


def test_changed_questions_do_not_keep_their_old_scores(tmp_path, monkeypatch):
    """题目改过以后：旧图不进新榜，会重新出；没改的题照旧用，不重复收费。"""
    question = {"expected_texts": [], "checklist": ["有海报吗？"], "aspect": "3:4"}
    before = {"version": "v1", "scenes": {"promo_poster": [{"id": key, "prompt": f"旧题 {key}", **question} for key in ("kept", "changed", "removed")]}}
    after = {"version": "v2", "scenes": {"promo_poster": [{"id": "kept", "prompt": "旧题 kept", **question}, {"id": "changed", "prompt": "新题", **question}]}}
    settings = SimpleNamespace(data_dir=tmp_path / "data", files_dir=tmp_path / "files")
    asked = []

    class Platform:
        def __init__(self, **_): pass
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def get(self, _): return SimpleNamespace(json=lambda: {"models": [{**model(name, 0.1)} for name in run.MODELS]})
        def post(self, _, data):
            asked.append(data["prompt"])
            task = {"id": str(len(asked)), "status": "succeeded", "error_message": None, "result_url": f"/files/{len(asked)}.png", "elapsed_seconds": 3}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"task": task})

    monkeypatch.setattr(run, "httpx", SimpleNamespace(Client=Platform))
    monkeypatch.setattr(run, "contact_sheet", lambda *_: None)
    monkeypatch.setattr(run, "load_checked", dict)
    monkeypatch.setattr(run, "SCOREBOARD_PATH", tmp_path / "scoreboard.json")
    monkeypatch.setattr(run, "load_prompts", lambda: before)
    run.generate(settings, 0, 99)
    store = run.BenchmarkStore(settings.data_dir / "benchmark")
    votes = {"answers": [True], "broken": False, "texts": [], "usage": {}}
    for item in store.samples().values():
        store.save_sample({**item, "review": {"rounds": [votes] * 3, "quality": True, "ocr_passed": None}})
    assert len(asked) == 3 * len(run.MODELS)

    monkeypatch.setattr(run, "load_prompts", lambda: after)
    video = {"scene": "ecommerce_ad", "capability": "i2v", "model": "wan"}  # 视频的成绩在同一份文件里，生图重新发布不能冲掉它
    (tmp_path / "scoreboard.json").write_text(json.dumps({"rows": [video], "judge": [video], "details": [video], "baselines": {"ecommerce_ad": "wan"}, "video": {"yuan": 24}}), encoding="utf-8")
    run.publish(settings)
    board = json.loads((tmp_path / "scoreboard.json").read_text(encoding="utf-8"))
    assert all(video in board[name] for name in ("rows", "judge", "details")) and board["video"] == {"yuan": 24}
    assert board["baselines"] == {"ecommerce_ad": "wan", **run.BASELINES}
    assert {row["samples"] for row in board["rows"] if row["capability"] == "t2i"} == {1}  # 只剩没改的那一道
    asked.clear()
    run.generate(settings, 0, 99)
    assert asked == ["新题"] * len(run.MODELS)
    # 检查单换了，旧的打分也不能接着用
    after["scenes"]["promo_poster"][0]["checklist"] = ["换了一问"]
    assert all(run.has_review(item, after["scenes"]["promo_poster"][0]) for item in store.samples().values() if item["prompt_id"] == "kept")
    stamped = {**store.samples()[run.sample_id("kept", run.MODELS[0])]}
    stamped["review"] = {**stamped["review"], "checklist": ["有海报吗？"]}
    assert not run.has_review(stamped, after["scenes"]["promo_poster"][0])


# ---- 选型号 ----

def model(model_id: str, price: float) -> dict:
    return {"id": model_id, "label": model_id, "available": True, "yuan_per_image": price, "yuan_per_second": None,
            "capabilities": [{"value": "t2i", "params": []}]}


MODELS = [model("fake", 0.0), model("siliconflow-kolors", 0.0), model("bailian-qwen-image-2", 0.2), model("siliconflow-z-image-turbo", 0.1)]


def pick(scores: dict, **options) -> dict:
    return choose_model("poster_image", "t2i", MODELS, options.pop("board", []), needs=["text"], scene_scores=scores, scene_label="促销海报", **options)


def test_the_scene_decides_and_the_cheaper_of_two_equals_wins():
    even = {"bailian-qwen-image-2": {"samples": 6, "usable": 6}, "siliconflow-z-image-turbo": {"samples": 6, "usable": 6},
            "siliconflow-kolors": {"samples": 6, "usable": 0}}
    chosen = pick(even)
    assert chosen["id"] == "siliconflow-z-image-turbo" and chosen["basis"] == "scene"
    assert chosen["headline"] == "在「促销海报」这个场景，同一套 6 道题它有 6 张能直接用，"
    assert chosen["reason"] == "估计可用率 81%（六成看自己测的，四成看公开资料）。bailian-qwen-image-2也差不多，但更贵。"
    told = "\n".join(chosen["why_not"])
    assert "bailian-qwen-image-2：同一套题 6 张里 6 张能用，和它差不多，但更贵。" in told
    assert "siliconflow-kolors：同一套题 6 张里 0 张能用" in told

    clear = {**even, "siliconflow-z-image-turbo": {"samples": 6, "usable": 2}}
    assert pick(clear)["id"] == "bailian-qwen-image-2"  # 差得多的时候，贵也选好的


def test_only_models_tested_in_this_scene_compete_and_poor_ones_are_called_poor():
    # 测过的最好也只有三张能用。千问没测过，公开资料再好也不能靠起点赢
    half = {"siliconflow-z-image-turbo": {"samples": 6, "usable": 3}, "siliconflow-kolors": {"samples": 6, "usable": 1}}
    chosen = pick(half)
    assert chosen["id"] == "siliconflow-z-image-turbo" and "不理想" not in chosen["headline"] + chosen["reason"]
    assert "bailian-qwen-image-2：这个场景还没测过它" in "\n".join(chosen["why_not"])

    poor = pick({**half, "siliconflow-z-image-turbo": {"samples": 6, "usable": 2}})
    assert poor["id"] == "siliconflow-z-image-turbo"  # 不到一半能用也照样选最好的，但要明说
    assert "测过的几个都不理想" in poor["headline"] and "6 道题它有 2 张能直接用" in poor["reason"]

    # 测过的那个现在用不了（密钥没填），就当没测过，按老办法选
    locked = [{**item, "available": item["id"] != "siliconflow-z-image-turbo"} for item in MODELS]
    assert choose_model("poster_image", "t2i", locked, [], needs=["text"], scene_label="促销海报",
                        scene_scores={"siliconflow-z-image-turbo": {"samples": 6, "usable": 6}})["basis"] == "market"


def clip_model(model_id: str, prices: dict[str, float], default: str) -> dict:
    return {"id": model_id, "label": model_id, "available": True, "yuan_per_image": 0.0, "yuan_per_second": prices,
            "capabilities": [{"value": "i2v", "params": [{"name": "resolution", "options": list(prices), "default": default}]}]}


def test_clips_are_priced_by_their_default_resolution_and_counted_as_clips():
    clips = [clip_model("siliconflow-minimax-h3", {"480p": 0.5, "768p": 0.5}, "480p"), clip_model("bailian-wan3-video", {"480P": 0.3, "720P": 0.6}, "480P")]
    # 起点 H3 高、万相低，自测 5/6 对 6/6，估计可用率差不到 5 个点：选便宜的，按默认清晰度比
    scores = {"siliconflow-minimax-h3": {"samples": 6, "usable": 5}, "bailian-wan3-video": {"samples": 6, "usable": 6}}
    chosen = choose_model("video_clip", "i2v", clips, [], scene_scores=scores, scene_label="短剧视频")
    assert chosen["id"] == "bailian-wan3-video" and "6 条能直接用" in chosen["headline"]
    told = chosen["headline"] + chosen["reason"] + "".join(chosen["why_not"])
    assert "张" not in told and "siliconflow-minimax-h3：同一套题 6 条里 5 条能用，和它差不多，但更贵。" in chosen["why_not"]
    dearer = [clips[0], clip_model("bailian-wan3-video", {"480P": 0.3, "720P": 0.6}, "720P")]
    assert choose_model("video_clip", "i2v", dearer, [], scene_scores=scores, scene_label="短剧视频")["id"] == "siliconflow-minimax-h3"


def test_a_choice_made_on_rankings_alone_says_so():
    # 毛茸茸：两个型号都没有资料能比，只有盲测榜的名次
    clips = [clip_model("siliconflow-minimax-h3", {"480p": 0.5}, "480p"), clip_model("bailian-wan3-video", {"480P": 0.3}, "480P")]
    chosen = choose_model("video_clip", "i2v", clips, [], style="fluffy")
    assert chosen["basis"] == "market" and "没有资料能比" in chosen["headline"] and "最对口" not in chosen["headline"]
    # 两边都没有资料：差别只在名次，就说名次
    assert "bailian-wan3-video：画风和需求上和它分不出高低，盲测榜图生视频第 16 名，排在它后面。" in chosen["why_not"]
    # 两边的依据一字不差，也不能说「不如它对口」
    same = choose_model("video_clip", "i2v", clips, [], style="realistic", needs=["text"])
    assert "不止它一个对得上" in same["headline"] and "不如它对口" not in "".join(same["why_not"])


def test_equal_results_go_to_the_cheaper_one_and_every_sentence_agrees():
    clips = [clip_model("siliconflow-minimax-h3", {"480p": 0.5}, "480p"), clip_model("bailian-wan3-video", {"480P": 0.3}, "480P")]
    all_good = {"siliconflow-minimax-h3": {"samples": 6, "usable": 6}, "bailian-wan3-video": {"samples": 6, "usable": 6}}
    chosen = choose_model("video_clip", "i2v", clips, [], style="anime", scene_scores=all_good, scene_label="短剧视频")
    assert chosen["id"] == "bailian-wan3-video"  # 公开分只差 0.25，不值得多花钱
    assert chosen["why_not"][0] == "siliconflow-minimax-h3：同一套题 6 条里 6 条能用，和它差不多，但更贵。"

    posters = [model("bailian-qwen-image-2", 0.2), model("openai-gpt-image-2-medium", 0.38)]
    scores = {"bailian-qwen-image-2": {"samples": 8, "usable": 6}, "openai-gpt-image-2-medium": {"samples": 8, "usable": 6}}
    even = choose_model("poster_image", "t2i", posters, [], style="realistic", needs=["text"], scene_scores=scores, scene_label="促销海报")
    assert even["id"] == "bailian-qwen-image-2"
    assert even["market_best"]["status"] == "平台里能用，成绩差不多，这次选了更便宜的"
    behind = {**scores, "openai-gpt-image-2-medium": {"samples": 8, "usable": 2}}
    worse = choose_model("poster_image", "t2i", posters, [], style="realistic", needs=["text"], scene_scores=behind, scene_label="促销海报")
    assert "成绩排在后面" in worse["market_best"]["status"]


def test_naming_a_model_beats_the_scene_and_an_untested_scene_falls_back():
    scores = {"siliconflow-z-image-turbo": {"samples": 6, "usable": 6}}
    assert pick(scores, named=["qwen-image-2"])["id"] == "bailian-qwen-image-2"
    assert pick({})["basis"] == "market"  # 没测过这个场景，还按老办法
    # 别处已经没过关、这个场景又没测过的，不会因为起点高就被放进来
    board = [{"group": "bailian-qwen-image-2", "dimensions": {"text": {"checked": 9, "passed": 1}}}]
    weak = {"siliconflow-z-image-turbo": {"samples": 6, "usable": 1}}
    assert pick(weak, board=board)["id"] != "bailian-qwen-image-2"


def test_a_new_model_is_picked_up_without_touching_the_choosing_code(tmp_path, monkeypatch):
    """选型号的代码里一个型号编号都不许出现：新接一个，在登记型号的地方给它排个位置就行。"""
    source = Path(choose.__file__).read_text(encoding="utf-8")
    ids = [listing.provider.name for listing in catalog.build_model_listings(settings_for(tmp_path))]
    # 「fake」也是个平常的英文词，变量名里会有，所以只认带引号的；别的编号都带横线，出现在注释里也算写死
    written = [name for name in ids if re.search(rf"[\"']{name}[\"']", source) or ("-" in name and name in source)]
    assert len(ids) > 10 and written == []

    models = [model("siliconflow-kolors", 0.0), model("just-connected", 0.1)]
    assert choose_model("image", "t2i", models, [])["id"] == "siliconflow-kolors"  # 没排进来的，排在后面
    monkeypatch.setitem(catalog.DEFAULT_ORDER, "t2i", ("just-connected", *catalog.DEFAULT_ORDER["t2i"]))
    chosen = choose_model("image", "t2i", models, [])
    assert chosen["id"] == "just-connected" and chosen["basis"] == "default"


# ---- 盲评 ----

def test_pairs_hide_the_model_and_keep_their_sides():
    samples = {item["id"]: item for item in (
        [sample("base", f"p{n}") for n in range(8)] + [sample("rival", f"p{n}") for n in range(8)] + [sample("broken", "p0", status="failed")]
    )}
    pairs = make_pairs(samples, {"promo_poster": "base"})
    assert len(pairs) == 8 and pairs == make_pairs(samples, {"promo_poster": "base"})  # 重开一次，左右不变
    on_left = [pair["left"].endswith("rival.png") for pair in pairs]
    assert True in on_left and False in on_left  # 挑战者有时在左有时在右
    assert make_pairs(samples, {}) == []

    votes = {pair["id"]: {"choice": "left" if left else "right"} for pair, left in zip(pairs, on_left)}  # 每次都选挑战者
    votes[pairs[0]["id"]] = {"choice": "same"}
    row = tally(pairs, votes)[0]
    assert (row["good"], row["same"], row["bad"], row["gsb"]) == (7, 1, 0, 0.875)
    assert result_of(pairs[1], "right" if on_left[1] else "left") == "bad"


def test_voting_through_the_page_never_shows_who_made_it(tmp_path, monkeypatch):
    board = {"rows": [], "baselines": {"promo_poster": "base"}}
    monkeypatch.setattr(routes, "page_scoreboard", lambda: board)
    monkeypatch.setattr(routes, "load_prompts", lambda: {"version": "v1", "scenes": {"promo_poster": [{"id": "poster-1", "prompt": "一张海报"}]}})
    with TestClient(create_app(settings_for(tmp_path))) as client:
        old = {**sample("rival", "poster-9"), "prompt": "后来删掉的题"}  # 换过题以后，旧题的图不再拿来评
        for item in (sample("base"), sample("rival"), old, sample("base", "poster-9")):
            client.app.state.benchmark_store.save_sample(item)
        assert client.get("/api/benchmark/pair").json()["pair"] is None  # 文件不在本机，不拿来评
        for item in (sample("base"), sample("rival"), old, sample("base", "poster-9")):
            (client.app.state.files_dir / item["file"]).write_bytes(b"x")
        shown = client.get("/api/benchmark/pair").json()
        number = shown["pair"]["number"]
        wrong = [client.post("/api/benchmark/votes", data=data).status_code for data in ({"number": number, "choice": "都行"}, {"number": "0", "choice": "left"})]
        # 评到一半又出了新图，列表变了：手上这一票还是记在原来那一对上
        client.app.state.benchmark_store.save_sample(sample("another"))
        (client.app.state.files_dir / sample("another")["file"]).write_bytes(b"x")
        after = client.post("/api/benchmark/votes", data={"number": number, "choice": "left"}).json()
        voted = list(client.app.state.benchmark_store.votes())

    assert shown["total"] == 1 and shown["done"] == 0 and set(shown["pair"]) == {"number", "scene_label", "cares", "prompt", "left", "right"}
    assert "rival" not in number and wrong == [400, 400]
    assert (after["total"], after["done"]) == (2, 1) and after["pair"]["number"] != number
    assert len(voted) == 1 and "rival" in voted[0]


def test_the_drawn_twenty_are_half_good_half_bad_and_always_the_same():
    judge = {f"p{number}": number % 4 != 0 for number in range(72)}  # 裁判说 18 张不能用
    drawn = people.pick(judge)
    assert len(drawn) == 20 and sum(judge[key] for key in drawn) == 10
    assert drawn == people.pick(dict(reversed(judge.items())))  # 换个顺序也是同一批，挑不了自己想要的
    assert [judge[key] for key in drawn] != sorted((judge[key] for key in drawn), reverse=True)  # 好的坏的混着放
    assert len(people.pick({"a": True, "b": False})) == 2  # 不够就有几张标几张


def test_people_are_compared_with_what_the_judge_itself_said(tmp_path, monkeypatch, capsys):
    """对的是裁判自己说的，改判以后的另算一行；没标完时不透露裁判是怎么判的。"""
    question = {"id": "p", "prompt": "一张海报", "expected_texts": [], "checklist": ["有海报吗？"], "aspect": "3:4"}
    monkeypatch.setattr(run, "load_prompts", lambda: {"version": "v1", "scenes": {"promo_poster": [question]}})
    monkeypatch.setattr(run, "load_checked", lambda: {"p/wronged": {"dimensions": {"defects": True}}})  # 复看时改判过一张
    settings = SimpleNamespace(data_dir=tmp_path, verdicts_dir=tmp_path / "verdicts")
    store = BenchmarkStore(tmp_path / "benchmark")
    for name, broken in (("wronged", True), ("let_through", False)):
        votes = {"answers": [True], "broken": broken, "texts": [], "usage": {}}
        store.save_sample({**sample(name, "p"), "task_id": name, "review": {"rounds": [votes] * 3, "quality": True, "ocr_passed": None}})
    run.people(settings)
    words = capsys.readouterr().out
    assert "标了 0 张" in words and "wronged" in words and "裁判和人" not in words

    settings.verdicts_dir.mkdir()
    for name, good in (("wronged", True), ("let_through", False)):  # 人说的正好和裁判反过来
        (settings.verdicts_dir / f"{name}.json").write_text(json.dumps({"task_id": name, "good": good, "problems": []}), encoding="utf-8")
    run.people(settings)
    words = capsys.readouterr().out
    assert "裁判和人说得一样：0 / 2" in words and "放过去的 1 张" in words and "裁判说不能用的 1 张" in words
    assert "改判以后的成绩和人一样：1 / 2" in words


def test_two_votes_at_once_are_both_kept(tmp_path):
    store = BenchmarkStore(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda number: store.save_vote(str(number), {"choice": "same"}), range(40)))
    assert len(store.votes()) == 40


# ---- 分镜脚本 ----

def shot(index: int, scene: str, size: str) -> dict:
    return {"index": index, "scene": scene, "motion": "", "shot_size": size}


def test_script_check_finds_twins_and_unchanged_framing():
    good = check_script([shot(1, "小猫坐在窗台上看着窗外的雨", "远景"), shot(2, "毛线球滚下楼梯，小猫探出头", "中景")])
    assert good["passed"] and good["repeats"] == []
    bad = check_script([shot(1, "小猫坐在窗台上看着窗外的雨", "中景"), shot(2, "小猫坐在窗台上看着外面的雨", "中景")])
    assert not bad["passed"] and bad["repeats"][0]["shots"] == [1, 2] and bad["repeat_rate"] == 1.0
    assert "镜头 1 和 2 都是中景" in bad["words"][1]
    assert check_script([shot(1, "一只猫", "")])["words"] == []
    by_hand = check_script([shot(1, "小猫坐在窗台上看着窗外的雨", ""), shot(2, "毛线球滚下楼梯", "")])
    assert by_hand["words"] == ["画面没有重复。"]  # 没标景别，远近有没有变化看不出来，就不说
