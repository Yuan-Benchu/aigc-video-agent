"""中文更正、排除和并列请求。只调用本机规则，不请求任何真实模型。"""

import pytest

from app.intent.choose import choose_model, parameter_adjustments
from app.intent.market import model_preferences, named_in
from app.intent.routes import recognize


def local(*turns):
    history = [{"role": "user", "text": turn} for turn in turns[:-1]]
    return recognize(turns[-1], "rules", None, "", history)


@pytest.mark.parametrize("message", [
    "画一根香蕉", "画一枚海螺", "给 ChatGPT 发布会做海报", "用GPT的标志设计海报",
    "做张海报，标题「用GPT画图」", "设计 OpenAI 的品牌图", "画一张 FLUX 的宣传图",
])
def test_model_names_in_content_are_not_instructions(message):
    assert named_in(message) == []


def test_explicit_choice_is_updated_and_exclusions_survive_revisions():
    result = local("用 GPT 画一只白猫，写实风", "改成一只黑狗", "换成日式动漫风", "用可图，不要用GPT")
    assert result["named_models"] == ["kolors"]
    assert result["excluded_models"] == ["gpt-image-2"]
    assert result["style"] == "japanese_anime" and result["style_stated"]
    assert "黑狗" in result["prompt"]
    assert all(word not in result["prompt"] for word in ("白猫", "写实", "GPT", "可图"))
    assert model_preferences("不要用 GPT；改用 GPT")[0:2] == (["gpt-image-2"], [])


def test_exclusion_cannot_be_overridden_by_default_or_fallback():
    def model(name):
        return {"id": name, "label": name, "available": True, "capabilities": [{"value": "t2i"}]}
    models = [model("fake"), model("openai-gpt-image-2-medium"), model("openai-gpt-image-2-low")]
    assert choose_model("image", "t2i", models, [], excluded_models=["gpt-image-2"]) is None
    models.append(model("siliconflow-kolors"))
    picked = choose_model("image", "t2i", models, [], named=["gpt-image-2"], excluded_models=["gpt-image-2"])
    assert picked["id"] == "siliconflow-kolors"


def test_a_clear_hold_stops_before_using_a_client():
    """明确喊停的话在本机先拦下，不花接口的钱。client 是 None，真去调就会出错。"""
    result = recognize("先别生成，配色还得改", "gpt", None, "")
    assert result["intent"] == "clarify" and result["question"] and not result["prompt"]
    assert result["method"] == "rules"


def _fake_judge(intent, asked):
    def judge(text, **_):
        asked.append(text)
        return {"intent": intent, "reason": "", "brief": "", "prompt": "", "uses_reference_image": False,
                "question": "先做哪一个？" if intent == "clarify" else "", "duration_seconds": 0, "aspect_ratio": "",
                "style": "", "style_stated": False, "use": "", "needs": []}
    return judge


@pytest.mark.parametrize("message", ["做一张海报和一段视频", "生成图片或视频", "画一只猫，并生成视频"])
def test_two_outputs_are_judged_by_the_chosen_model(message, monkeypatch):
    """选了 Claude 或 GPT，是不是「一次要了两样」由它来判；本机只在它决定反问时补上两个选项按钮。"""
    asked = []
    monkeypatch.setattr("app.intent.routes.classify_with_gpt", _fake_judge("clarify", asked))
    result = recognize(message, "gpt", object(), "some-model")
    assert asked == [message] and result["method"] == "gpt"
    assert result["question"] == "先做哪一个？" and result["choices"] == ["先做图片", "先做视频"]


def test_local_rules_do_not_answer_for_the_chosen_model(monkeypatch):
    """本机规则会把「风格和这段视频一样」当成两件事。选了大模型时，这个误判不能盖过模型的判断。"""
    message = "做一张海报，风格和这段视频一样"
    assert local(message)["intent"] == "clarify"
    asked = []
    monkeypatch.setattr("app.intent.routes.classify_with_gpt", _fake_judge("poster_image", asked))
    result = recognize(message, "gpt", object(), "some-model")
    assert asked == [message] and result["intent"] == "poster_image" and "choices" not in result


def test_changes_update_the_task_and_keep_subject_and_latest_slots():
    assert local("画只狗", "换成猫")["prompt"] == "画猫"
    assert local("画一只写实的猫，改成日漫")["style"] == "japanese_anime"
    result = local("画一只橘猫，横屏", "改成视频，二十秒", "改成五秒，竖版 3:4")
    assert result["intent"] == "video_clip" and "橘猫" in result["brief"]
    assert result["duration_seconds"] == 5 and result["aspect_ratio"] == "3:4"
    assert "long" not in result["needs"]
    back = local("做二十秒的视频，猫在草地上翻滚", "不要视频，改成图片")
    assert back["intent"] == "image" and back["duration_seconds"] == 0
    assert "翻滚" in back["brief"]


def test_static_output_vs_reference_and_negated_requirements():
    assert local("把我上传的图片和文字做成一个视频")["intent"] == "video_clip"
    assert local("把照片做成动画，不要配乐")["intent"] == "video_clip"
    assert local("给视频做封面，标题「海边的一天」")["intent"] == "poster_image"
    assert local("让这张海报的云飘起来")["uses_reference_image"]
    poster = local("做一张海报，标题「五秒看懂写实摄影」", "竖屏，日漫风")
    assert poster["duration_seconds"] == 0 and poster["style"] == "japanese_anime"
    assert "五秒看懂写实摄影" in poster["brief"]
    # 延时只有一个画面，要多长都是单段；日出到夜景是好几个画面，才是成片
    assert local("做三十秒的海边延时视频")["intent"] == "video_clip"
    assert local("三十秒的海边风光片，从日出到夜景")["intent"] == "film"


def test_excluded_duration_and_shape_are_not_targets():
    request = local("帮我做段视频，5 秒，不要 10 秒，竖屏，不要横屏")
    assert (request["aspect_ratio"], request["duration_seconds"]) == ("9:16", 5)
    still = local("我要方形头像，别做成动图")
    assert still["intent"] == "image" and still["aspect_ratio"] == "1:1"


def test_choosing_one_of_two_outputs_does_not_mix_the_subjects():
    first = "做一张小猫海报和一段狗狗视频"
    assert local(first)["choices"] == ["先做图片", "先做视频"]
    poster = local(first, "先做图片")
    assert poster["intent"] == "poster_image" and "小猫" in poster["brief"] and "狗狗" not in poster["brief"]
    video = local(first, "先做视频", "改成竖版")
    assert video["intent"] == "video_clip" and "狗狗" in video["brief"] and "小猫" not in video["brief"]
    assert "夏天" in local("设计一张海报和一段视频，主题是夏天", "图片")["brief"]


def test_bare_scene_is_clarified_and_new_topic_drops_model_preferences():
    description = "一只白猫坐在蓝色窗台上"
    assert local(description)["intent"] == "clarify"
    assert "白猫" in local(description, "先做图片")["brief"]
    assert not local("用 GPT 画只狗", "换个任务，画一只猫")["named_models"]
    assert local("把图里路灯擦掉")["uses_reference_image"]


def test_only_exact_parameters_are_eligible_for_silent_matching():
    assert not parameter_adjustments({"duration": 5, "size": "1280x720"}, 5, "16:9")
    assert not parameter_adjustments({}, 0, "")
    assert len(parameter_adjustments({"duration": 10, "ratio": "1:1"}, 7, "9:16")) == 2
    assert len(parameter_adjustments({}, 4, "3:4")) == 2
