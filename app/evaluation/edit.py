"""改图（图生图）：改了没有，改完还认不认得出原图。

公开的改图评测（GEdit-Bench、ImgEdit、VIEScore）都把改图拆成几件事分开看：照没照指令改、画质、该留的留住没有。
「照没照指令改」要看得懂图的模型来判（见 adherence.py）；「留住没有」可以直接拿原图和结果比，这里做的是这一半。

三个数：

- 改动面积：两张图缩到一样大、稍微抹一下（免得把压缩留下的细碎差别当成改动），
  颜色差得明显的像素占多少。接近 0 说明模型几乎把原图原样还了回来，等于没改。
- 原图认得出的比例：在原图上找一批好认的小点（角、花纹，ORB 特征点），看结果图里还能找到几成。
  光「长得像」不算，还要这些点之间的位置关系没乱（用 RANSAC 挑出服从同一个透视变换的点），
  不然两张毫不相干的图也会碰巧对上几个角。
  换背景、改局部这类改法，没动的地方的点都还在；整张重画的话，几乎一个点也对不上。
- 结构相似度（SSIM）：只报数。

第二个数默认「改图就该留住原图的一部分」。如果本来就是拿原图当个大概的参考、让模型整张重画，这一项不过不算毛病。
"""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluation.alignment import ReferenceMatcher
from app.evaluation.media import resize_to_side
from app.evaluation.similarity import ssim

COMPARE_SIDE = 512
SMOOTH_SIGMA = 2.0  # 比之前先抹掉多细的差别
CLEAR_DIFFERENCE = 30  # 0 到 255 里差这么多才算「改了」


def measure_edit(input_image: np.ndarray, result: np.ndarray) -> dict:
    source = resize_to_side(input_image, COMPARE_SIDE)
    # 模型还回来的图尺寸常常和原图差几个像素，统一缩到原图那么大再比
    edited = cv2.resize(result, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
    difference = np.abs(_smooth(source) - _smooth(edited)).max(axis=2)
    match = ReferenceMatcher(source).match(edited)
    return {
        "changed_share": round(float((difference > CLEAR_DIFFERENCE).mean()), 3),
        "kept_feature_rate": round(match.match_rate * match.inlier_ratio, 3),
        "structure_ssim": round(ssim(input_image, result), 3),
    }


def _smooth(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image.astype(np.float32), (0, 0), SMOOTH_SIGMA)
