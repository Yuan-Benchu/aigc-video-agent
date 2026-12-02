"""多样性：同一句提示词换几个 seed 生成一批，看这批结果是「各不相同」还是「都差不多」。

做法分三步：
1. 给每个结果做一个「指纹」：抽头、中、尾三帧，各缩成 24×24 的灰度小图，接成一串数。
   减掉平均值再把长度归一，这样两个指纹做内积就是它们的相关系数（-1 到 1，1 表示构图一样）。
2. 两两算距离 = 1 − 相关系数，取平均。越大说明这批结果互相越不像。
3. 算 Vendi 分数：把两两相似度排成矩阵 K，取 K/n 的特征值，算香农熵再取指数。
   它的含义是「这批东西相当于几种真正不同的东西」：n 个一模一样的结果得 1，n 个完全不相干的得 n。

专业做法里第 1 步的指纹是神经网络特征（DINO、CLIP），能看懂「内容」是不是不同；
这里的缩略图指纹只能看「构图和明暗」是不是不同，是不用显卡的简化版。
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from app.evaluation.media import Clip, pick_evenly, to_gray

THUMBNAIL_SIDE = 24
FRAMES_PER_SIGNATURE = 3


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
    }
