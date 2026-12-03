"""切镜头：片子中途是不是换了一个画面。

为什么要管：有的生视频模型会在一条几秒的片子里自己切镜头（实测万相 wan3.0 把一个全身镜头切成了手部特写）。
切过去以后，后面的画面和第一帧不是同一个东西，再拿第一帧去比「糊没糊、偏没偏色」没有意义，
不分段的话，切镜头会被误报成变糊和偏色。所以先把片子按切点分成几段，每一段各自和自己的第一帧比。

怎么找切点：每帧缩成 32×32 的灰度小图，算相邻两帧的相关系数（1 是一模一样）。
同一个镜头里相邻两帧很像：7 条真实视频里最低是 0.90；切镜头那几帧掉到 0.58。线定在 0.75，是起步值。
- 连着几帧都低，是一个画面慢慢换成另一个（叠化），算一次切镜头。
- 闪一下又回到原来的画面（比如白闪）不算：低的那几帧前后的两帧还对得上。
- 小图不像，但两帧之间找得到几何关系（镜头猛推、快摇）也不算：那是同一个画面在动，不是换了画面。
找不到的情况：很慢的叠化，每一步只变一点点，相邻两帧始终很像；同一个场景里换个机位的跳切，两帧之间特征点配得上，会当成镜头在动。

两处容易出错的地方（都是拿 7 条真实视频两两接起来、造出位置已知的切点才查出来的）：
- 「相邻两帧」隔多久，线就得跟着变。评测每条片子最多抽 48 帧，片子一长，抽的两帧之间隔得就远，快速摇镜头的相邻两帧也不像了，
  会被当成切镜头。所以从文件找切点（find_cuts_in_file）时自己按固定的时间间隔取帧，不用评测抽的那些帧。
- 画面四周有黑边（竖片放进横画面）时，缩成小图以后黑边占了大头，中间换了画面也看不出来。所以算小图之前先把纯黑的边去掉。

公开的做法：PySceneDetect 的 ContentDetector 也是比相邻帧的差（它比的是色相、饱和度、亮度的平均差）。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.evaluation.alignment import ANALYSIS_SIDE, ZOOM_LIMITS, ReferenceMatcher
from app.evaluation.media import Clip, MediaReadError, resize_to_side, to_gray

CUT_CORRELATION = 0.75
THUMBNAIL_SIDE = 32
DETECTION_STEP_SECONDS = 0.07  # 从文件找切点时隔多久取一帧。0.75 那条线是按这个间隔定的
BLACK_BORDER = 16  # 一整行或一整列都不比这个亮，就当成黑边


@dataclass(frozen=True)
class Cut:
    last_before: int  # 切之前的最后一帧
    first_after: int  # 新镜头站稳以后的第一帧；两者之间的是过渡帧


def _without_black_border(frame: np.ndarray) -> np.ndarray:
    gray = to_gray(frame)
    rows = np.flatnonzero(gray.max(axis=1) > BLACK_BORDER)
    columns = np.flatnonzero(gray.max(axis=0) > BLACK_BORDER)
    if rows.size == 0 or columns.size == 0:  # 整幅都是黑的
        return frame
    return frame[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def _thumbnail(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(to_gray(_without_black_border(frame)), (THUMBNAIL_SIDE, THUMBNAIL_SIDE), interpolation=cv2.INTER_AREA)
    vector = small.astype(np.float64).ravel()
    vector -= vector.mean()
    length = np.linalg.norm(vector)
    return vector / length if length > 0 else vector


def _alike(first: np.ndarray, second: np.ndarray) -> bool:
    if not first.any() and not second.any():  # 两帧都是一片纯色
        return True
    return float(first @ second) >= CUT_CORRELATION


def _same_picture_moved(first: np.ndarray, second: np.ndarray) -> bool:
    """两帧之间用特征点配对找得到一个说得通的变换，就是同一个画面挪了位置。"""
    first, second = _without_black_border(first), _without_black_border(second)  # 黑边里没有东西可配，还把画面挤小了
    homography = ReferenceMatcher(resize_to_side(first, ANALYSIS_SIDE)).match(
        resize_to_side(second, ANALYSIS_SIDE)
    ).trusted_homography
    if homography is None:
        return False
    zoom = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))
    return ZOOM_LIMITS[0] <= zoom <= ZOOM_LIMITS[1]


def find_cuts(clip: Clip) -> list[Cut]:
    """在已经读进来的那些帧里找。帧和帧之间隔得远的话会把快速运动当成切镜头，读文件时用 find_cuts_in_file。"""
    return _cuts_between([_thumbnail(frame) for frame in clip.frames], lambda position: clip.frames[position])


def find_cuts_in_file(path: Path, clip: Clip) -> list[Cut]:
    """从文件里按固定的时间间隔取帧来找切点，再换算成 clip 里取样帧的位置。clip 是同一个文件读出来的。"""
    if not clip.is_video or len(clip.frames) < 2:
        return []
    sampled, last = list(clip.frame_indexes), len(clip.frames) - 1
    cuts = []
    for frame_before, frame_after in find_cut_frames(path, clip.fps, clip.total_frames):
        before = max(0, bisect_right(sampled, frame_before) - 1)  # 切之前，评测抽到的最后一帧
        after = min(last, bisect_left(sampled, frame_after))  # 新镜头站稳以后，评测抽到的第一帧
        if after <= before:
            after = before + 1
        if after <= last and (not cuts or before >= cuts[-1].first_after):
            cuts.append(Cut(before, after))
    return cuts


def find_cut_frames(path: Path, fps: float, total_frames: int) -> list[tuple[int, int]]:
    """文件里的切点，用原视频的帧号说：（切之前的最后一帧，新镜头的第一帧）。把片子切成几段时用这个。"""
    stride = max(1, round(fps * DETECTION_STEP_SECONDS)) if fps > 0 else 1
    indexes = list(range(0, total_frames, stride))
    thumbnails = [_thumbnail(frame) for frame in _frames_at(path, indexes)]
    indexes = indexes[:len(thumbnails)]  # 文件报的帧数偶尔比真读得出来的多
    found = []
    for cut in _cuts_between(thumbnails, lambda position: next(_frames_at(path, [indexes[position]]))):
        before, after = indexes[cut.last_before], indexes[cut.first_after]
        # 取帧是隔着取的，新镜头真正的第一帧可能在两次取帧之间：往回找到第一张已经像新镜头的
        between = list(range(before + 1, after))
        for index, frame in zip(between, _frames_at(path, between)):
            if _alike(_thumbnail(frame), thumbnails[cut.first_after]):
                after = index
                break
        found.append((before, after))
    return found


def _frames_at(path: Path, indexes: list[int]):
    """按顺序给出文件里第 indexes 帧。一帧一帧往外给，不把整段视频放进内存。"""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise MediaReadError(f"视频打不开：{path}")
        wanted, current = iter(indexes), 0
        target = next(wanted, None)
        while target is not None and capture.grab():  # grab 只往前走一帧，不解码
            if current == target:
                decoded, frame = capture.retrieve()
                if decoded:
                    yield frame
                target = next(wanted, None)
            current += 1
    finally:
        capture.release()


def _cuts_between(thumbnails: list[np.ndarray], frame_at: Callable[[int], np.ndarray]) -> list[Cut]:
    cuts, position, last = [], 0, len(thumbnails) - 1
    while position < last:
        if _alike(thumbnails[position], thumbnails[position + 1]):
            position += 1
            continue
        settled = position + 1  # 往后找到画面重新稳住的那一帧
        while settled < last and not _alike(thumbnails[settled], thumbnails[settled + 1]):
            settled += 1
        # 前后小图还对得上的是闪了一下；找得到几何关系的是镜头在动。两样都不是，才是切镜头
        if not _alike(thumbnails[position], thumbnails[settled]) and not _same_picture_moved(
            frame_at(position), frame_at(settled)
        ):
            cuts.append(Cut(position, settled))
        position = settled
    return cuts


def shot_starts(cuts: list[Cut]) -> list[int]:
    """每个镜头的第一帧。"""
    return [0] + [cut.first_after for cut in cuts]


def transition_frames(cuts: list[Cut]) -> set[int]:
    """正在换画面的那几帧，哪个镜头都不算。"""
    return {position for cut in cuts for position in range(cut.last_before + 1, cut.first_after)}
