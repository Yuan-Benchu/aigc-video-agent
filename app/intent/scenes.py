"""业务场景：「要办哪件事」加上「拿去干什么」，合起来就是一个场景。

为什么要有这一层：同样是广告视频，电商广告怕商品变样、价格写错，游戏广告怕动作糊、角色崩。
最在意的东西不一样，该看的指标就不一样，「哪个型号好」的答案也不一样。所以：
- 评测按场景出题、按场景汇总（docs/benchmark）；
- 选型号只在这个场景测过的型号里选，整个场景都没测过才看成绩表和公开资料（choose.py）。

能生成一次就算完的硬条件（一次能出多长、有没有声音）和场景无关，写在型号清单里，不在这里。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    id: str
    label: str
    cares: str  # 这个场景最在意什么，给人看
    intents: tuple[str, ...]
    uses: tuple[str, ...]  # 空着表示「这件事里别的用途都算这个场景」，要排在同一件事的最后
    # 评测的哪几个方面（evaluation/summary.py 的编号）在这个场景里是必须过的。都过了才叫「可用」
    must_pass: tuple[str, ...]


SCENES: tuple[Scene, ...] = (
    Scene("ecommerce_ad", "电商广告视频", "商品前后一个样，包装和价格上的字不写错",
          ("ad_video",), ("ecommerce",), ("adherence", "defects", "text", "input", "stability")),
    Scene("game_ad", "游戏广告视频", "动作不糊，角色不崩，头几秒就有看点",
          ("ad_video",), ("game",), ("adherence", "defects", "stability")),
    Scene("brand_ad", "品牌宣传视频", "画面有质感，品牌名写对",
          ("ad_video",), (), ("adherence", "defects", "text", "quality", "stability")),
    Scene("short_drama", "短剧视频", "几个镜头里是同一个人，表情和动作看得懂",
          ("short_drama",), (), ("adherence", "defects", "input", "stability")),
    Scene("film", "讲解和记录视频", "讲的东西看得清楚",
          ("film",), (), ("adherence", "defects", "stability")),
    Scene("promo_poster", "促销海报", "商品名、价格、活动一个字都不能错",
          ("poster_image",), ("ecommerce", "game"), ("text", "adherence", "defects")),
    Scene("event_poster", "活动和品牌海报", "标题、时间、地点写对，版面有主次",
          ("poster_image",), (), ("text", "adherence", "defects")),
    Scene("product_image", "商品图", "材质和细节经得起看",
          ("image",), ("ecommerce",), ("adherence", "defects", "quality")),
    Scene("character_image", "人物角色图", "长相和服饰照要求来，手和脸不坏",
          ("image",), ("character",), ("adherence", "defects")),
    Scene("other_image", "其他图片", "照着说的画",
          ("image",), (), ("adherence", "defects")),
    Scene("clip", "单段视频", "动得对，画面稳",
          ("video_clip",), (), ("adherence", "defects", "stability")),
)
BY_ID = {scene.id: scene for scene in SCENES}


def scene_of(intent_id: str, use: str = "") -> str:
    """认出来的事加用途标签 → 场景编号。不生成东西的那几类没有场景，回空字符串。"""
    for scene in SCENES:
        if intent_id in scene.intents and (not scene.uses or use in scene.uses):
            return scene.id
    return ""


def label_of(scene_id: str) -> str:
    return BY_ID[scene_id].label if scene_id in BY_ID else ""
