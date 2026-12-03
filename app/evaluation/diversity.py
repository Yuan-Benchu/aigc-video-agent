"""多样性：同一句提示词换几个 seed 生成一批，看这批结果是「各不相同」还是「都差不多」。

做法分三步：
1. 给每个结果做一个「指纹」：抽头、中、尾三帧，各缩成 24×24 的灰度小图，接成一串数。
   减掉平均值再把长度归一，这样两个指纹做内积就是它们的相关系数（-1 到 1，1 表示构图一样）。
2. 两两算距离 = 1 − 相关系数，取平均。越大说明这批结果互相越不像。
3. 算 Vendi 分数：把两两相似度排成矩阵 K，取 K/n 的特征值，算香农熵再取指数。
   它的含义是「这批东西相当于几种真正不同的东西」：n 个一模一样的结果得 1，n 个完全不相干的得 n。

专业做法里第 1 步的指纹是神经网络特征（DINO、CLIP），能看懂「内容」是不是不同；
这里的缩略图指纹只能看「构图和明暗」是不是不同，是不用显卡的简化版。

多样性算好还是算坏，没有统一答案，要看这批结果拿来干什么。这里定两种用途：
- 挑（explore）：同一句话出几张，是为了有得挑。几张几乎一样，等于白出，所以差别大是好事。
  前提是每张都照提示词做了：跑题跑出来的「不一样」不算多样，那是没照做，归「照提示词做」那一项管。
- 接（keep）：这几个结果要接在一起，或者拿一个去替换另一个（比如同一个镜头重出一遍）。
  差别大了接不上，所以差别小是好事。
两条线写在 thresholds.json 的 diversity 里，是起步值。
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from app.evaluation.media import Clip, pick_evenly, to_gray
from app.evaluation.thresholds import THRESHOLDS_FILE

THUMBNAIL_SIDE = 24
FRAMES_PER_SIGNATURE = 3
PURPOSES = {"explore": "挑：有得挑才好，差别大是好事", "keep": "接：要接得上，差别小是好事"}


def signature(clip: Clip) -> np.ndarray:
    positions = pick_evenly(len(clip.frames), FRAMES_PER_SIGNATURE)
    if len(positions) < FRAMES_PER_SIGNATURE:  # 图片只有一帧，重复三次，长度和视频的指纹保持一样
        positions = [positions[0]] * FRAMES_PER_SIGNATURE
    parts = []
    for position in positions:
        thumbnail = cv2.resize(
            to_gray(clip.frames[position]), (THUMBNAIL_SIDE, THUMBNAIL_SIDE), interpolation=cv2.INTER_AREA
        )
        parts.append(thumbnail.astype(np.float64).ravel())
    vector = np.concatenate(parts)
    vector -= vector.mean()
    length = np.linalg.norm(vector)
    return vector / length if length > 0 else vector


def vendi_score(similarity: np.ndarray) -> float:
    """exp(−Σ λ log λ)，λ 是 K/n 的特征值（Friedman & Dieng 2022）。"""
    eigenvalues = np.linalg.eigvalsh(similarity / len(similarity))
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(np.exp(-np.sum(eigenvalues * np.log(eigenvalues))))


def measure_diversity(clips: dict[str, Clip]) -> dict:
    """clips 是「名字 → 素材」，至少两个。"""
    if len(clips) < 2:
        raise ValueError("至少要两个结果才谈得上多样性")
    names = list(clips)
    signatures = np.stack([signature(clips[name]) for name in names])
    similarity = signatures @ signatures.T
    distances = {
        (names[i], names[j]): 1 - float(similarity[i, j]) for i, j in combinations(range(len(names)), 2)
    }
    closest = min(distances, key=distances.get)
    effective = vendi_score(similarity)
    return {
        "count": len(names),
        "pairwise_distance_mean": round(float(np.mean(list(distances.values()))), 3),
        "most_alike_pair": list(closest),
        "most_alike_distance": round(distances[closest], 3),
        "vendi_score": round(effective, 3),
        # 相当于几种不同的东西 ÷ 一共几个。1 表示个个不同，接近 1/n 表示全都一个样
        "vendi_ratio": round(effective / len(names), 3),
        # 差别程度：把张数的影响去掉，0 是全都一个样，1 是个个不同。定线用这个数
        "spread": round((effective - 1) / (len(names) - 1), 3),
    }


def load_diversity_lines(path: Path = THRESHOLDS_FILE) -> dict[str, float]:
    lines = json.loads(path.read_text(encoding="utf-8"))["diversity"]
    return {"explore_min_spread": float(lines["explore_min_spread"]), "keep_max_spread": float(lines["keep_max_spread"])}


def judge_diversity(report: dict, purpose: str, lines: dict[str, float] | None = None) -> dict:
    """按用途说这批结果的多样性是好是坏，给页面一句看得懂的话。"""
    if purpose not in PURPOSES:
        raise ValueError(f"用途只能是 {' 或 '.join(PURPOSES)}")
    lines = lines or load_diversity_lines()
    count, kinds, spread = report["count"], report["vendi_score"], report["spread"]
    if purpose == "explore":
        passed, keep, line = spread >= lines["explore_min_spread"], "at_least", lines["explore_min_spread"]
        words = (
            f"这 {count} 个结果相当于 {kinds:.1f} 种不同的画面，有得挑。"
            if passed
            else f"这 {count} 个结果相当于只有 {kinds:.1f} 种，有几张比较像。想要差别更大的，改提示词或者换型号比换 seed 管用。"
        )
    else:
        passed, keep, line = spread <= lines["keep_max_spread"], "at_most", lines["keep_max_spread"]
        words = (
            f"这 {count} 个结果彼此差别小（相当于 {kinds:.1f} 种），接得上。"
            if passed
            else f"这 {count} 个结果彼此差别大（相当于 {kinds:.1f} 种），接在一起会跳。"
        )
    return {
        "purpose": purpose,
        "purpose_label": PURPOSES[purpose],
        "value": spread,
        "keep": keep,
        "line": line,
        "passed": bool(passed),
        "words": words,
    }
