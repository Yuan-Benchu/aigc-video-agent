"""第二双眼睛：认字程序说字不对时，请便宜的看图模型把图上的字照抄一遍，看是不是冤枉。

为什么要它：认字程序快、不收费，可是会冤枉人。标题中间夹一行小字，它念成「秋低至6折日大闸蟹」；很大的标题，它整行没读到。
只听它的，小环会把好图当坏图，白白重出。便宜的看图模型抄一张约两厘钱，比重出一张便宜得多。
没参与调试的 72 张图上（docs/benchmark/repair.json），字写对的 64 张，只听认字程序说错 19 张，加上它说错 6 张；
写错的 8 张，放过的从 1 张变成 3 张：笔画写坏的字，它有时顺着意思抄成对的，所以两遍读得不一样的字要提醒人放大看。

不告诉它该写什么：一说，它就会顺着说对。它只管抄，写没写对由程序拿抄下来的字去比。
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2

from app.evaluation.media import read_image, resize_to_side
from app.intent.brains import Brain, ask_json_usage
from app.intent.claude import IntentError

logger = logging.getLogger("aigc")

READERS = {"deepseek": "deepseek-flash", "claude": "claude-haiku-5-5", "gpt": "gpt-6-luna"}  # 每一家看得了图的型号里最便宜的
SIDE = 1536  # 大图的长边缩到这么多像素再发：再小，海报上的小字就糊了
INSTRUCTIONS = (
    "把图上看得清的每一行字照着抄下来，一个字都不改：写错的字照错的抄，缺的字不要补，认不出来的写「□」。一行一条。"
    "角落里淡淡的「AI 生成」是平台盖的，不抄。没有字就回空列表。"
)
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["texts"],
    "properties": {"texts": {"type": "array", "items": {"type": "string"}}},
}


def _picture_message(brain_id: str, path: Path) -> list[dict]:
    """一条只有图的消息。Claude 和另外两家要的写法不一样。"""
    image = read_image(path)
    small = resize_to_side(image, min(SIDE, max(image.shape[:2])))
    data = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode("ascii")
    if brain_id == "claude":
        return [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}]
    return [{"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}"}]


def copy_texts(brains: list[Brain], path: Path, spent: Callable[[str, dict], None] | None = None) -> list[str] | None:
    """图上的字，一行一条。能用的几家挨个问；都没问成就回 None，照认字程序说的办，不因为少一双眼睛就停下。

    spent 是记账的：（哪个型号，用了多少 token）。
    """
    for brain in brains:
        if brain.id not in READERS:
            continue
        try:
            answer, usage = ask_json_usage(replace(brain, model=READERS[brain.id]), INSTRUCTIONS, _picture_message(brain.id, path), SCHEMA)
        except IntentError as error:
            logger.warning("第二双眼睛没看成：%s", error)
            continue
        if spent:
            spent(READERS[brain.id], usage)
        return answer["texts"]
    return None
