"""听懂用户归大模型，本机不插嘴；大模型都没回来时，本机规则怎么认中文里的更正、排除和并列请求。不请求任何真实模型。"""

import json

import pytest

from app.intent.choose import choose_model, parameter_adjustments
from app.intent.claude import read_judgement, system_prompt
from app.intent.market import MODEL_IDS, model_preferences, named_in
from app.intent.routes import recognize
from tests.test_intent import answer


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


def judged_by(monkeypatch, **fields):
    """冒充 GPT 回一份判断，看平台是不是原样照用。"""
    asked = []

    def judge(text, **sent):
        asked.append((text, sent))
        return read_judgement(json.dumps(answer(**fields)), "GPT", {})

    monkeypatch.setattr("app.intent.routes.classify_with_gpt", judge)
    return asked


@pytest.mark.parametrize(("message", "fields"), [
    # 关键词规则会拦下来、会当成点名、会当成两件事的话，都要问大模型，它怎么说就怎么算
    ("画一块牌子，写「先别生成」", {"intent": "poster_image", "hold": False}),
    ("等会儿，我跟老板对一下再说", {"intent": "clarify", "hold": True, "question": "好，先停着。对完想改哪儿？"}),
    ("用香蕉摆个笑脸，拍一张", {"intent": "image", "models_wanted": []}),
    ("别再给我香蕉那个了，换个会写字的", {"intent": "image", "models_refused": ["nano-banana"]}),
    ("做一张海报，风格和这段视频一样", {"intent": "poster_image"}),
    ("一张海报一段视频都要", {"intent": "clarify", "question": "先做哪一个？", "choices": ["先做海报", "先做视频"]}),
])
def test_the_model_reads_between_the_lines_and_nothing_here_overrules_it(message, fields, monkeypatch):
    asked = judged_by(monkeypatch, **fields)
    result = recognize(message, "gpt", object(), "some-model")
    assert [text for text, _ in asked] == [message] and result["method"] == "gpt"
    expected = answer(**fields)
    assert {cell: result[cell] for cell in ("intent", "hold", "question", "choices")} == {cell: expected[cell] for cell in ("intent", "hold", "question", "choices")}
    assert (result["named_models"], result["excluded_models"]) == (expected["models_wanted"], expected["models_refused"])


def test_a_picture_sent_along_is_used_only_when_the_model_says_so(monkeypatch):
    asked = judged_by(monkeypatch, intent="image", uses_reference_image=False)
    assert recognize("这张先放着，另外画只柴犬", "gpt", object(), "m", None, 1)["uses_reference_image"] is False
    assert asked[0][1]["attachments"] == 1  # 传没传图告诉它了


def test_answers_are_checked_for_shape_only():
    said = read_judgement(json.dumps(answer(
        "image", brief="猫", question="多余的问题", choices=["甲", "乙"], shots_said=True,
        models_wanted=["kolors", "flux"], models_refused=["flux"],
    )), "GPT", {})
    assert said["question"] == "" and said["choices"] == [] and said["shots_said"] is False  # 没反问就没有问题和按钮；没有镜头数，就谈不上谁说的
    assert said["named_models"] == ["kolors"] and said["excluded_models"] == ["flux"]
    asks = read_judgement(json.dumps(answer("clarify", question="要图还是视频？", choices=[" 图 ", "", "图", "视频"])), "GPT", {})
    assert asks["choices"] == ["图", "视频"]
    assert read_judgement(json.dumps(answer("clarify", question="拍什么？", choices=["海边"])), "GPT", {})["choices"] == []  # 只有一个就不用选


def test_every_model_in_the_table_is_shown_to_the_judge():
    prompt = system_prompt(few_shot=False)
    assert all(f"  {model}：" in prompt for model in MODEL_IDS) and "可图 Kolors，出图，也叫 可图" in prompt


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
