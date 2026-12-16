"""分类标签：认出要办哪件事以后，再给这句话贴三组标签。

- 风格（七选一）：从哪个画风起手。用户说了就照他说的；没说就按内容推荐一个，并标明是推荐的。
- 用途（七选一）：这东西拿去干什么。
- 需求（可以多个）：这件事对型号有什么硬要求。选型号时就是拿这组标签去对型号的长处和短处。

三种识别做法都读这里的表：Claude 把定义写进提示词，关键词规则用每一项后面的词去找。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tag:
    id: str
    label: str  # 给人看的名字
    meaning: str  # 写进提示词给模型看的定义
    words: tuple[str, ...]  # 关键词规则用：句子里有这些词就贴这个标签


STYLES: tuple[Tag, ...] = (
    Tag("realistic", "写实", "真人实拍、商品摄影、纪实照片的质感；也包括按真实比例和光影去画的写实绘画。", ("写实", "真人", "实拍", "照片质感", "摄影", "纪实")),
    Tag("anime", "动漫", "二维手绘动画的画法，国漫、泛二次元，不特指日本。", ("动漫", "国漫", "二次元", "动画风", "古风插画", "水墨", "水彩", "油画")),
    Tag(
        "japanese_anime", "日式动漫",
        "日本电视动画和剧场版的画法：赛璐璐平涂、干净的线、大眼睛。说了日漫、番剧、新海诚、吉卜力就是这一类。",
        ("日漫", "日式", "日系", "番剧", "新海诚", "吉卜力", "宫崎骏", "赛璐璐"),
    ),
    Tag(
        "anime_3d", "3D 动漫",
        "三维建模渲染出来的动画角色和场景：国产 3D 动画、皮克斯式、盲盒手办的质感。",
        ("3d", "三维", "皮克斯", "建模", "手办", "盲盒", "c4d", "粘土"),
    ),
    Tag("fluffy", "毛茸茸", "毛绒、毛毡、长毛质感的萌物和玩偶，看得清一根根毛。", ("毛茸茸", "毛绒", "毛毡", "绒毛", "软萌", "玩偶", "公仔")),
    Tag(
        "cartoon", "美式卡通",
        "美国电视卡通和漫画的画法：粗轮廓线、夸张的造型、平涂色块。",
        ("美式", "美漫", "卡通", "迪士尼", "漫威", "q版"),
    ),
    Tag(
        "cinematic", "电影",
        "电影镜头的质感：宽银幕构图、浅景深、统一的调色、有叙事感的光。",
        ("电影感", "电影质感", "电影级", "大片", "胶片", "宽银幕"),
    ),
)

USES: tuple[Tag, ...] = (
    Tag("ecommerce", "电商带货", "卖具体的商品：主图、详情图、带货视频。", ("带货", "卖", "主图", "促销", "种草", "电商", "买一送一", "折")),
    Tag("brand", "品牌宣传", "讲品牌、活动、门店，不直接卖某一件货。", ("品牌", "宣传", "活动", "讲座", "开业", "招新")),
    Tag("social", "社交内容", "发朋友圈、小红书、抖音的日常内容和配图。", ("朋友圈", "小红书", "抖音", "配图", "表情包", "动图")),
    Tag("character", "角色人物", "画一个人物或角色：头像、立绘、设定图、让角色动起来。", ("头像", "角色", "立绘", "女孩", "少年", "人物", "自拍")),
    Tag("story", "剧情故事", "讲一段有情节的故事。", ("故事", "剧情", "短片", "短剧")),
    Tag("scenery", "风景壁纸", "风景、城市、空镜、壁纸、背景底图。", ("风景", "壁纸", "夜景", "雪山", "云海", "背景", "星空")),
    Tag("other", "其他", "上面都不是。", ()),
)

NEEDS: tuple[Tag, ...] = (
    Tag("text", "字要准", "画面里要出现指定的字，而且不能写错。", ("写上", "写着", "上面写", "标题", "大字", "小字", "广告语", "价目")),
    Tag("identity", "和参考图一致", "人物、商品要和用户给的图长得一样。", ("这张图", "这张照片", "我的照片", "照着", "参考图", "产品图")),
    Tag("big_motion", "动作幅度大", "打斗、舞蹈、奔跑、运动这类大动作。", ("打斗", "打架", "跳舞", "舞蹈", "奔跑", "扣篮", "骑马", "飞过")),
    Tag("multi_shot", "多镜头", "一条里要有好几个镜头，或者要讲完一段叙事。", ("镜头", "分镜", "几幕", "三幕", "脚本")),
    Tag("long", "时长长", "要的长度超过 10 秒。", ("一分钟", "30s", "30 秒", "15 秒", "20 秒", "半分钟")),
    Tag("audio", "要声音", "要有对白、口型、音效或者配乐。", ("说话", "对白", "口型", "音效", "声音", "唱")),
    Tag("camera", "明确运镜", "点名要某种镜头运动：推、拉、摇、移、环绕、延时、慢动作。", ("推镜", "拉镜", "环绕", "运镜", "延时", "慢动作", "航拍")),
    Tag("product", "商品质感", "商品的材质、反光、细节要经得起看。", ("产品图", "商品", "质感", "材质", "香水", "保温杯", "耳机", "气泡水")),
    Tag("draft", "先出草稿", "先便宜、快地出一版看看方向。", ("试一下", "试试", "随便", "草稿", "先看看", "短的就行")),
)

STYLE_IDS: tuple[str, ...] = tuple(tag.id for tag in STYLES)
USE_IDS: tuple[str, ...] = tuple(tag.id for tag in USES)
NEED_IDS: tuple[str, ...] = tuple(tag.id for tag in NEEDS)
STYLE_BY_ID = {tag.id: tag for tag in STYLES}
USE_BY_ID = {tag.id: tag for tag in USES}
NEED_BY_ID = {tag.id: tag for tag in NEEDS}

DEFAULT_STYLE = "realistic"  # 关键词规则一个风格词都没找到时的起手类别
EMPTY_TAGS = {"style": "", "style_stated": False, "use": "", "needs": []}


def describe(tags: tuple[Tag, ...]) -> str:
    """写进 Claude 提示词的那几行定义。"""
    return "\n".join(f"- {tag.id}（{tag.label}）：{tag.meaning}" for tag in tags)


def read_tags(text: str, duration_seconds: int = 0) -> dict:
    """关键词规则贴标签：只认表里的词。风格一个词都没找到，就按用途给一个起手类别并标明是推荐的。"""
    lowered = text.lower()

    def first(tags: tuple[Tag, ...]) -> str:
        return next((tag.id for tag in tags if any(word in lowered for word in tag.words)), "")

    # 同一句里先看更具体的「日式动漫」「3D 动漫」，再看泛称「动漫」。
    stated = first(tuple(tag for tag in STYLES if tag.id != "anime")) or first(STYLES)
    use = first(USES) or "other"
    needs = [tag.id for tag in NEEDS if any(word in lowered for word in tag.words)]
    if duration_seconds > 10 and "long" not in needs:
        needs.append("long")
    suggested = {"character": "anime", "story": "cinematic"}.get(use, DEFAULT_STYLE)
    return {"style": stated or suggested, "style_stated": bool(stated), "use": use, "needs": needs}


def clean_tags(style: str, style_stated: bool, use: str, needs: list) -> dict:
    """把模型回的标签收拾干净：不在表里的丢掉，重复的去掉，顺序按表里的来。"""
    wanted = {str(need) for need in needs or []}
    return {
        "style": style if style in STYLE_IDS else "",
        "style_stated": bool(style_stated) and style in STYLE_IDS,
        "use": use if use in USE_IDS else "",
        "needs": [need for need in NEED_IDS if need in wanted],
    }


def labels_of(tags: dict) -> dict:
    """给页面用的中文名字。"""
    return {
        "style": STYLE_BY_ID[tags["style"]].label if tags.get("style") else "",
        "use": USE_BY_ID[tags["use"]].label if tags.get("use") else "",
        "needs": [NEED_BY_ID[need].label for need in tags.get("needs", [])],
    }
