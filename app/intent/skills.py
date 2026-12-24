"""skill 卡片：一张卡片是一组写提示词的做法，管一种情况（一类事、一种画风、一项需求、一个型号）。

认出要办哪件事、贴好标签、选好型号以后，从这里挑出对得上的几张，交给第二步的改写（rewrite.py）照着写，
同时在页面上告诉用户这次用了哪几张、每张管什么。

卡片是自己写的短条目。思路的出处写在每张卡片的 source 里；借的是做法，没有照搬原文。
要加一张卡片：在 SKILLS 里加一项，写清它在什么情况下用。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.intent.catalog import FILM_IDS

MAX_SKILLS = 5  # 一次最多用这么多张。再多，改写时顾不过来，互相打架

REPLICATE_IMAGE = "Replicate 的生图提示词指南（prompt-images）"
REPLICATE_VIDEO = "Replicate 的生视频提示词指南（prompt-videos）"


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    does: str  # 一句话：它管什么，给用户看
    rules: tuple[str, ...]  # 写法，改写时照着做
    source: str  # 思路的出处
    # 下面是「什么情况下用」。空着的条件不看；写了的条件都要对上（needs 对上一个就算）
    intents: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    models: tuple[str, ...] = ()  # 型号优缺点表（market.py）里的 id
    alone: bool = False  # 对上了就只用这一张：别的卡片写的字体、留白、机位，会压住这个型号自己的设计


SKILLS: tuple[Skill, ...] = (
    # ---- 按「办哪件事」 ----
    Skill(
        "outline-ad", "广告大纲", "把要卖的东西写成一份看得见的大纲。",
        (
            "开头三秒只放一个画面：要么是用的人正遇到的麻烦，要么是商品最抢眼的样子。",
            "卖点用一件看得见的事演出来（「倒扣过来一滴不漏」），不写「品质卓越」这种评价。用户没给卖点，就拍外观、怎么用、在哪用。",
            "结尾落在商品上，再写一句想让人做的事（到店、点开、下载）。",
            "用户点名要有的画面（开箱、特写、使用场景）都要安排进去。",
        ),
        "自己归纳；广告素材常看的「前三秒留不留得住、卖点清不清楚、有没有行动号召」", intents=("ad_video",),
    ),
    Skill(
        "outline-drama", "短剧大纲", "把一句话写成有头有尾的一件事。",
        (
            "主角一出场就想做成一件具体的小事，看的人才知道该替他担心什么。",
            "拦住他的是一件具体的事或一个具体的人，不是「遇到困难」。",
            "转折要让前面埋下的东西派上用场，不靠突然冒出来的帮手。",
            "结尾是一个画面，不讲道理。",
        ),
        "自己归纳；短剧常用的「目标、阻碍、反转、钩子」四步", intents=("short_drama",),
    ),
    Skill(
        "outline-film", "讲解和记录大纲", "把要讲的东西排出先后。",
        (
            "从一个让人好奇的画面进，不从定义进。",
            "中间每一段只讲一件事，几件事之间有先后或因果。",
            "抽象的东西找一个拍得到的东西来代替。",
        ),
        "自己归纳", intents=("film",),
    ),
    Skill(
        "poster-text", "海报排字", "让图上的字写对、放对地方。",
        (
            "要写的字原样放进双引号里，一个字都不改，不翻译，不加标点。",
            "每一行字都说清放在哪、谁大谁小：主标题最大，其余依次变小。",
            "字体只说大类（粗黑体、宋体、圆体、手写体），不要花哨的艺术字。",
            "字的后面留干净的底色或留白，不压在复杂的图案上。",
            "字的总量要少。小字容易写坏，能不要就不要。",
        ),
        f"{REPLICATE_IMAGE}的「文字」一节；本项目的字号阶梯实验（docs/text_ladder）", intents=("poster_image",),
    ),
    Skill(
        "scene-description", "画面描述", "把一句口语写成一段完整的画面。",
        (
            "写成一段完整的话，按「主体、动作、场景、光线、构图或镜头、画风」的顺序，不要堆关键词。",
            "主体直接叫出来（「穿红外套的女人」），不用「他」「它」。",
            "颜色、材质、光从哪边来，说具体的，不说「好看」「高级」。",
        ),
        f"{REPLICATE_IMAGE}；{REPLICATE_VIDEO}", intents=("image", "video_clip", "poster_image"),
    ),
    Skill(
        "image-to-video", "让图动起来", "图生视频只写「怎么动」，不把图再描述一遍。",
        (
            "图里已经有的人、物、场景不再重复描述。",
            "只写三样：什么在动、怎么动、镜头怎么动。",
            "动作要是这张图接下去几秒里做得到的，不要换场景、不要凭空多出人和物。",
        ),
        "model-adaptation skill 列的常见错误（图生视频时把整张图重描一遍）；MiniMax H3 接入说明", capabilities=("i2v",),
    ),
    Skill(
        "image-edit", "照着图改", "图生图先说留什么，再说改什么。",
        (
            "先写要保持不变的：人物的长相、商品的样子、构图。",
            "再写要改的那一处，说清改成什么样。一次只改一处。",
        ),
        f"{REPLICATE_IMAGE}的「编辑」一节", capabilities=("i2i",),
    ),
    # ---- 按「从哪个画风起手」 ----
    Skill(
        "style-realistic", "写实起手", "按真实拍摄的方式描述画面。",
        (
            "像交代一次拍摄：镜头远近（特写、半身、全景）、焦段感（广角还是长焦）、景深。",
            "光写清楚：什么光源、从哪边来、软还是硬。",
            "皮肤、布料、金属、玻璃这些材质，写出看得见的细节。",
        ),
        f"{REPLICATE_IMAGE}的「摄影语言」一节", styles=("realistic",),
    ),
    Skill(
        "style-anime", "动漫起手", "按二维手绘动画的画法描述画面。",
        (
            "写明是二维手绘动画的画面，线条清楚。",
            "说清上色方式（平涂还是厚涂）和整体色调。",
            "人物的发型、服饰、标志性的配件一样样写出来，这是认出角色的依据。",
        ),
        "自己归纳", styles=("anime",),
    ),
    Skill(
        "style-japanese-anime", "日式动漫起手", "按日本电视动画的画法描述画面。",
        (
            "用画法词来描述：赛璐璐平涂、硬边的两级阴影、干净的细线、背景是手绘美术。",
            "不点名在世的画师和具体作品，用上面这些画法词代替。",
            "光影写成动画里常见的处理：逆光勾边、高光是一块干净的色块。",
        ),
        "自己归纳", styles=("japanese_anime",),
    ),
    Skill(
        "style-anime-3d", "3D 动漫起手", "按三维动画渲染的质感描述画面。",
        (
            "写明是三维建模渲染的动画画面，不是手绘，也不是真人。",
            "材质说清楚：皮肤透光的柔和感、头发成束、衣料和金属各有各的反光。",
            "光用柔和的整体照明加一个主光，角色边缘留一圈轮廓光。",
        ),
        "自己归纳", styles=("anime_3d",),
    ),
    Skill(
        "style-fluffy", "毛茸茸起手", "把毛的质感写出来。",
        (
            "毛写具体：长短、疏密、朝哪边倒，是绒毛、长毛还是毛毡。",
            "用近景或微距，浅景深，背景简单。",
            "光从侧后方来，让毛的边缘透亮。",
        ),
        "自己归纳", styles=("fluffy",),
    ),
    Skill(
        "style-cartoon", "美式卡通起手", "按美式卡通的画法描述画面。",
        (
            "写明粗的轮廓线、平涂的色块、颜色数量少而鲜明。",
            "造型夸张：头身比、表情、动作都往大里写。",
            "不要写实的光影和材质细节。",
        ),
        "自己归纳", styles=("cartoon",),
    ),
    Skill(
        "style-cinematic", "电影起手", "按电影镜头的方式描述画面。",
        (
            "构图按宽画幅来想，主体不一定居中，留出环境。",
            "光要有来处：窗、灯、火、屏幕。整幅画面一个统一的色调。",
            "浅景深，主体清楚、背景虚。",
            "一个镜头只讲一件事。",
        ),
        f"{REPLICATE_VIDEO}的「镜头和摄影」一节", styles=("cinematic",),
    ),
    # ---- 按「需求」 ----
    Skill(
        "need-big-motion", "大动作", "让打斗、舞蹈这类大动作不糊、不乱。",
        (
            "一个镜头只写一个主动作，按「起势、过程、收势」写清楚。",
            "镜头跟着人走，不要同时让镜头做复杂的运动。",
            "写出动作带来的结果：衣角、头发、尘土跟着怎么动。",
        ),
        "MiniMax H3 接入说明（动作要在几秒内做得完）；自己归纳",
        needs=("big_motion",), capabilities=("t2v", "i2v"),
    ),
    Skill(
        "need-camera", "运镜", "把镜头运动说成型号听得懂的话。",
        (
            "用标准的镜头词：推、拉、摇、移、跟、升降、环绕、固定。",
            "一个镜头只用一种运动，说清从哪里开始、到哪里停。",
        ),
        f"{REPLICATE_VIDEO}的「镜头运动」一节", needs=("camera",), capabilities=("t2v", "i2v"),
    ),
    Skill(
        "need-product", "商品质感", "让商品是画面的主角，细节经得起看。",
        (
            "商品放在画面的主体位置，不被手和别的东西挡住。",
            "写商品的材质，以及光打在上面的样子：高光在哪、反光是什么。",
            "背景和道具简单，颜色衬托商品，不抢。",
        ),
        "自己归纳", needs=("product",),
    ),
    Skill(
        "need-audio", "声音", "把要的声音单独交代清楚。",
        (
            "声音单独写一句，不和画面混在一起。",
            "谁说话、说什么（放在双引号里）、什么语气；环境音是什么。",
        ),
        "MiniMax H3 接入说明（提示词里写明声音的意图）", needs=("audio",), capabilities=("t2v", "i2v"),
    ),
    # ---- 按「型号」：这个型号已知的脾气 ----
    Skill(
        "model-wan3", "万相 wan3.0 的写法", "顺着 wan3.0 的脾气写。",
        (
            "它偏向动得少。要大动作，就把幅度和快慢写足、写具体。",
            "画面里要有字时，镜头固定不动，字写大。",
            "图生视频时，景别和画风跟着那张图走，不要写和图不一样的景别。",
        ),
        "本项目的字号阶梯实验（docs/text_ladder）；自己跑过的少量记录", models=("wan3",),
    ),
    Skill(
        "model-minimax-h3", "MiniMax H3 的写法", "顺着 H3 的脾气写。",
        (
            "镜头怎么动写明确，它对运镜的响应好。",
            "不想要的东西改成正面的说法（「背景是纯色」），不写「不要什么」。",
            "要平涂的动漫画面，把画法成组写清（平涂、硬边阴影、没有渐变），它容易往立体光影上偏。",
            "画面里的字用短的、大的。",
        ),
        "MiniMax H3 接入说明；universal-video-prompt-skill 的实测档案", models=("minimax-h3",),
    ),
    Skill(
        "model-qwen-image", "千问生图的写法", "顺着千问生图的脾气写。",
        (
            "中文可以直接写在画面里，每一行字各用一对双引号。",
            "排版说成版式：上中下各放什么，哪行是标题、哪行是小字。",
        ),
        "阿里云百炼的 Qwen-Image 2.0 文档", models=("qwen-image-2", "qwen-image"),
    ),
    Skill(
        "model-gpt-image", "GPT Image 的写法", "顺着 GPT Image 2 的脾气写。",
        (
            "开头先说这张图是什么、拿去干什么（一张促销海报、一张商品主图），再写画面。",
            "按「背景和场景、主体、关键细节、限制」的顺序写。画面里只有一个主角，别的都是陪衬。",
            "材质、形状、质感写具体，说明是照片、水彩还是 3D 渲染。",
            "改图时分三句：改什么、什么保持不变、改完要像真的。",
        ),
        "gpt-image-2-prompting skill（它的出处：PixVerse 的 GPT Image 2 写法指南、wuyoscar/GPT-Image2-Skill）",
        models=("gpt-image-2",),
    ),
    Skill(
        "poster-gpt-image", "GPT Image 的海报写法", "它自己会排版、会配色：原话打底，只把要紧的几句说死。",
        (
            "照这个样子写成一段：一张〔热闹抢眼〕的〔促销海报〕：〔用户的原话，只改错别字、补标点，一个词不换〕。配〔一两样这个主题离不开的图案〕。图上的字：“……”“……”。除了这些字，不编别的价格、优惠、日期、电话、地址和店名；图标、箭头、贴纸这类装饰可以有。",
            "成品和劲头跟着用途走：促销海报热闹抢眼，请柬雅致，表情包有梗，视频封面一眼看懂。画的就是成品本身，不画它贴在墙上、门上，或者拿在手里的样子；形状照他说的，横幅是横着的长条。",
            "要写的字一行一对双引号。价目表、菜单、通知、节目单，标题就是它自己的名字，也写上。",
            "字体、留白、机位、光线、「写实照片」都不写：标题字怎么做、颜色怎么配，留给它设计。写死了，海报就成了一张照片压一行黑体字。<style> 是平台归的类，也不写进去。",
            "全文不超过 150 个字。",
        ),
        "本项目的对照（docs/benchmark/rewrite.json）：海报让它自己排版，盲比赢过把字体、留白写死的",
        intents=("poster_image",), capabilities=("t2i",), models=("gpt-image-2",), alone=True,
    ),
)

BY_ID = {skill.id: skill for skill in SKILLS}


def _fits(skill: Skill, intent_id: str, capability: str, style: str, needs: list[str], model: str) -> bool:
    return (
        (not skill.intents or intent_id in skill.intents)
        and (not skill.capabilities or capability in skill.capabilities)
        and (not skill.styles or style in skill.styles)
        and (not skill.needs or bool(set(skill.needs) & set(needs)))
        and (not skill.models or model in skill.models)
    )


def select_skills(intent_id: str, capability: str = "", style: str = "", needs: list[str] | None = None, model: str = "") -> list[Skill]:
    """挑出这次对得上的卡片，按 SKILLS 里的先后排（先办哪件事，再画风，再需求，最后型号）。

    图生视频、图生图有自己的卡片时，不再用「画面描述」：那张卡片是给从零写画面用的，会让模型把图重描一遍。
    """
    chosen = [skill for skill in SKILLS if _fits(skill, intent_id, capability, style, needs or [], model)]
    if any(skill.id in ("image-to-video", "image-edit") for skill in chosen):
        chosen = [skill for skill in chosen if skill.id != "scene-description"]
    if capability == "i2v":
        chosen = [skill for skill in chosen if not skill.styles]  # 画风已经由那张图定了，不再另起
    if intent_id in FILM_IDS:
        # 这一步只写大纲。画风写进「调子」那一格就够了，构图、光线这些留到拆镜头和出图的时候
        chosen = [skill for skill in chosen if skill.intents == (intent_id,)]
    if alone := [skill for skill in chosen if skill.alone]:
        return alone
    # 超了就从需求那几张里往下减；型号那张留着，它说的是这次真正要用的型号
    for_model = [skill for skill in chosen if skill.models]
    others = [skill for skill in chosen if not skill.models]
    return others[: MAX_SKILLS - len(for_model)] + for_model


def to_json(skill: Skill) -> dict:
    return {"id": skill.id, "name": skill.name, "does": skill.does, "source": skill.source}
