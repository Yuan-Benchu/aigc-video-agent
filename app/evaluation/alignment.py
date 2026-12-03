"""对齐：先弄清镜头怎么动，再只拿「两帧都看得到的那一块」来比清晰度和颜色。

为什么要这样：镜头推近时，后面的帧只剩第一帧中间那一小块，画面里的东西变了。
拿整幅画面比，细节少了会被当成「变糊」，颜色成分变了会被当成「偏色」，其实片子没毛病。

公开评测集处理这件事的办法是「比同一个东西」而不是「比同一幅画面」：
VBench 的 subject consistency 比的是主体的特征（DINO），temporal flickering 只在镜头不动的片子上算，
EvalCrafter 的 warping error 先按光流把画面对齐再比。那些做法要神经网络，这里换成 CPU 上能算的版本：
用特征点配对算出第一帧到后面帧的透视变换（单应矩阵 homography），
按这个变换把两帧挪到同一个位置，只在两帧都看得到的范围里比。

两种情况第一帧当不了参考：
- 片子中途切了镜头：切过去以后和第一帧不是同一个画面。所以每一帧只和自己那个镜头的第一帧比。
- 镜头摇得太远：后面的帧里已经没有第一帧的东西了。这时改和上一个抽查帧比（隔零点几秒，还有重叠）。
  连上一个抽查帧也对不上，颜色就不比了；清晰度改用不看内容的量法（两帧各自再抹糊一次看变了多少，再相除）。

清晰度的比法：
- 先各自抹掉最细的一层再求拉普拉斯方差。挪动画面要插值，插值本身会让最细的一层变软，
  不先抹掉就会把「挪动」误当成「变糊」。
- 把共同范围切成小格，每格算「后面帧 ÷ 第一帧」，取中位数。
  个别格子里东西没了（比如字消失）不算变糊，整幅一起掉才算。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.evaluation.media import Clip, pick_evenly, resize_to_side, to_gray
from app.evaluation.quality import reblur_sharpness

ANALYSIS_SIDE = 640
FEATURE_COUNT = 1500
RATIO_TEST = 0.75  # 最像的那个点要比第二像的明显更像，才算配对上
MIN_MATCHES = 12  # 配对太少就不算变换
RANSAC_PIXELS = 4.0
# 两张不相干的图，特征点配对也常常能凑出一个「变换」，不能信。要同时满足两条才算真的对上了：
# 参考图的特征点有这么多在这一帧找得到；找到的里面有这么多服从同一个变换。
# 试出来的（7 条真实视频加人造画面）：真的在动的，猛推 2.2 倍是 0.095 和 0.51；
# 切镜头前后是 0.011；两张不相干的图只有 0.01 服从凑出来的那个变换。
MIN_MATCH_RATE = 0.05
MIN_INLIER_RATIO = 0.45
FRAMES_TO_CHECK = 8

ZOOM_LIMITS = (0.25, 4.0)  # 算出来的缩放超出这个范围，多半是配错了，当成没对上
MIN_SHARED_AREA = 0.1  # 共同范围不到一成，没法比，当成没对上
EDGE_MARGIN = 15  # 共同范围的边上有插值留下的黑边，往里收这么多像素
DETAIL_SIGMA = 2.0  # 比清晰度前先抹掉的那一层有多细
GRID = 6  # 共同范围切成 6×6 格
MIN_BLOCK_COVER = 0.8  # 一格里至少这么大比例在共同范围内才用
FLAT_BLOCK_SHARE = 0.05  # 第一帧里本来就没什么细节的格子（比如一片天）不参加比较
MIN_BLOCKS = 4  # 能用的格子太少就不取中位数，改用整块的比值
OUTLINE_SIGMA = 4.0  # 判断「是不是同一个东西」时，把画面抹到只剩这么粗的轮廓
MIN_BLOCK_MATCH = 0.6  # 一格里两帧轮廓的相关系数到这个数，才算同一个东西
FLAT_OUTLINE = 2.0  # 轮廓的明暗起伏不到这么多（0–255），算一片平的


@dataclass(frozen=True)
class Match:
    homography: np.ndarray | None  # 参考图上的点乘上它，得到这一帧上的位置；没对上就是 None
    inlier_ratio: float  # 配对上的点里，服从同一个变换的占多少
    match_rate: float  # 参考图的特征点里，配对上的占多少

    @property
    def trusted_homography(self) -> np.ndarray | None:
        """信得过的变换；配对太少或者太乱，就当没对上。"""
        if self.match_rate < MIN_MATCH_RATE or self.inlier_ratio < MIN_INLIER_RATIO:
            return None
        return self.homography


class ReferenceMatcher:
    """记住参考图的特征点，后面每一帧都来和它配对。"""

    def __init__(self, reference: np.ndarray):
        self._orb = cv2.ORB_create(nfeatures=FEATURE_COUNT)
        self._points, self._descriptors = self._orb.detectAndCompute(to_gray(reference), None)

    def match(self, frame: np.ndarray) -> Match:
        points, descriptors = self._orb.detectAndCompute(to_gray(frame), None)
        if self._descriptors is None or descriptors is None or len(points) < 2:
            return Match(None, 0.0, 0.0)
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self._descriptors, descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < RATIO_TEST * pair[1].distance]
        match_rate = len(good) / len(self._points)
        if len(good) < MIN_MATCHES:
            return Match(None, 0.0, match_rate)
        source = np.float32([self._points[match.queryIdx].pt for match in good]).reshape(-1, 1, 2)
        target = np.float32([points[match.trainIdx].pt for match in good]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_PIXELS)
        if homography is None or inlier_mask is None:
            return Match(None, 0.0, match_rate)
        return Match(homography, float(inlier_mask.sum()) / len(good), match_rate)


def color_similarity(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None) -> float:
    """比色相和饱和度的直方图。mask 给了就只数 mask 里的像素。"""
    histograms = []
    for image in (first, second):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
        histograms.append(cv2.normalize(histogram, None).flatten())
    return float(cv2.compareHist(histograms[0], histograms[1], cv2.HISTCMP_CORREL))


def measure_shared_region(
    clip: Clip, shot_starts: list[int] | None = None, skip: set[int] | None = None
) -> dict | None:
    """看后面的帧在共同范围里糊了没有、颜色变了没有。图片没有前后可比。

    shot_starts：每个镜头的第一帧。片子中途切了镜头的话，每一帧只和自己那个镜头的第一帧比；
    不给就当整条片子是一个镜头，全都和第一帧比。skip：正在切镜头的过渡帧，不比。
    """
    if len(clip.frames) < 2:
        return None
    starts = sorted(shot_starts or [0])
    references = {start: resize_to_side(clip.frames[start], ANALYSIS_SIDE) for start in starts}
    matchers = {start: ReferenceMatcher(reference) for start, reference in references.items()}
    positions = [
        position
        for position in pick_evenly(len(clip.frames), FRAMES_TO_CHECK)
        if position not in starts and position not in (skip or set())
    ]
    zooms, areas, sharpness, colors, times, stepped = [], [], [], [], [], 0
    previous: tuple[int, np.ndarray] | None = None  # 上一个抽查帧：（它属于哪个镜头，画面）
    for position in positions:
        start = max(start for start in starts if start <= position)
        reference, matcher = references[start], matchers[start]
        frame = resize_to_side(clip.frames[position], ANALYSIS_SIDE)
        view = _shared_view(reference, frame, matcher.match(frame).trusted_homography)
        if view is None and previous is not None and previous[0] == start:
            # 镜头摇得太远，已经看不到这个镜头第一帧里的东西了：改和上一个抽查帧比
            view = _shared_view(previous[1], frame, ReferenceMatcher(previous[1]).match(frame).trusted_homography)
            stepped += view is not None
        previous = (start, frame)
        times.append(clip.time_of(position))
        if view is None:
            # 两样都对不上：这一帧和前面的画面没有共同的东西（镜头甩走了，或者糊得认不出来了）。
            # 颜色没法比：两幅不同的画，颜色成分本来就不一样。
            # 清晰度改用不看内容的量法：两帧各自「再抹糊一次看变了多少」（和画质那一项同一个算法），再相除。
            # 画面换了但一样清楚，比值接近 1；真糊了，比值照样掉下去。
            # 用原始大小的画面算：放大缩小本身会改变「再抹糊」的结果
            before = reblur_sharpness(to_gray(clip.frames[start]))
            sharpness.append(reblur_sharpness(to_gray(clip.frames[position])) / before if before > 0 else 1.0)
            continue
        zooms.append(view.zoom)
        areas.append(view.area)
        sharpness_ratio, color = _compare(view)
        sharpness.append(sharpness_ratio)
        colors.append(color)

    counts = {
        "reference": "first_frame" if len(starts) == 1 else "first_frame_of_each_shot",
        "shots": len(starts),
        "frames_checked": len(positions),
        "frames_aligned": len(colors),
        "frames_compared_to_previous": stepped,  # 对不上镜头第一帧、改和上一个抽查帧比的有几帧
        "frames_unmatched": len(positions) - len(colors),  # 找不到共同的东西的有几帧（只比了清晰度，没比颜色）
    }
    if not positions:  # 每个镜头都只抽到自己的第一帧，没有可比的
        return counts
    worst = int(np.argmin(sharpness))
    if not colors:
        return {**counts, "sharpness_retention_min": round(sharpness[worst], 3), "sharpness_worst_time": round(times[worst], 2)}
    return {
        **counts,
        # 按对齐算出来的缩放，大于 1 是推近。画面里远近都有时它跟的是占画面多的那一层（多半是背景），
        # 只当参考，不拿它给镜头分类（VBench++ 用专门的跟踪模型给镜头分类，论文里最高准确率也只有三成多）
        "zoom_min": round(min(zooms), 2),
        "zoom_max": round(max(zooms), 2),
        "shared_area_min": round(min(areas), 3),
        "sharpness_retention_min": round(sharpness[worst], 3),
        "sharpness_worst_time": round(times[worst], 2),
        "color_similarity_min": round(min(colors), 3),
    }


@dataclass(frozen=True)
class _SharedView:
    reference: np.ndarray  # 参考帧和后面的帧，已经挪到同一个位置
    frame: np.ndarray
    mask: np.ndarray  # 255 的地方两帧都看得到
    zoom: float  # 大于 1 是镜头推近了
    area: float  # 共同范围占画面的比例


def _shared_view(reference: np.ndarray, frame: np.ndarray, homography: np.ndarray | None) -> _SharedView | None:
    if homography is None:
        return None
    zoom = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))
    if not ZOOM_LIMITS[0] <= zoom <= ZOOM_LIMITS[1]:
        return None
    height, width = reference.shape[:2]
    everything = np.full(frame.shape[:2], 255, np.uint8)
    if zoom >= 1:
        # 推近：后面的帧更细。把它缩回第一帧的位置，在第一帧的坐标里比
        flags = cv2.WARP_INVERSE_MAP
        moved = cv2.warpPerspective(frame, homography, (width, height), flags=cv2.INTER_LINEAR | flags)
        mask = cv2.warpPerspective(everything, homography, (width, height), flags=cv2.INTER_NEAREST | flags)
        pair = (reference, moved)
    else:
        # 拉远：第一帧更细。把第一帧缩到后面帧的位置，在后面帧的坐标里比
        size = frame.shape[1::-1]
        moved = cv2.warpPerspective(reference, homography, size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((height, width), 255, np.uint8), homography, size, flags=cv2.INTER_NEAREST)
        pair = (moved, frame)
    area = float((mask > 0).mean())
    if area < MIN_SHARED_AREA:
        return None
    if area < 1.0:
        mask = cv2.erode(mask, np.ones((EDGE_MARGIN, EDGE_MARGIN), np.uint8))
        if not mask.any():
            return None
    return _SharedView(pair[0], pair[1], mask, zoom, area)


def _compare(view: _SharedView) -> tuple[float, float]:
    """返回（清晰度：后面帧 ÷ 参考帧，颜色相似度）。只在确认对上了的格子里比。"""
    inside = view.mask > 0
    blocks = _trusted_blocks(view, inside)
    reference_detail = _detail(view.reference)
    frame_detail = _detail(view.frame)
    whole_reference = float(reference_detail[inside].var())
    if len(blocks) < MIN_BLOCKS:
        # 能确认的格子太少（没对上，或者共同范围太小）：退回去拿整块共同范围比
        sharpness = float(frame_detail[inside].var()) / whole_reference if whole_reference > 0 else 1.0
        return sharpness, color_similarity(view.reference, view.frame, view.mask)

    ratios = []
    trusted = np.zeros_like(view.mask)
    for block in blocks:
        block_inside = inside[block]
        trusted[block][block_inside] = 255
        before = float(reference_detail[block][block_inside].var())
        if before >= FLAT_BLOCK_SHARE * whole_reference and before > 0:
            ratios.append(float(frame_detail[block][block_inside].var()) / before)
    sharpness = float(np.median(ratios)) if ratios else 1.0  # 全是平的格子，谈不上变糊
    return sharpness, color_similarity(view.reference, view.frame, trusted)


def _trusted_blocks(view: _SharedView, inside: np.ndarray) -> list[tuple[slice, slice]]:
    """把画面切成小格，留下「两帧在这一格里确实是同一个东西」的格子。

    一个透视变换只能对齐一个平面。近处的东西和远处的背景挪动的幅度不一样（视差），
    按背景对齐以后，近处的东西会盖到别的格子上，这些格子里两帧内容不同，不能拿来比。
    判断办法：两帧都抹成只剩大轮廓，看这一格的明暗起伏对不对得上（归一化互相关）。
    只看大轮廓，所以画面变糊了也还对得上，不会把「变糊」当成「不是同一个东西」。
    """
    reference_outline = _outline(view.reference)
    frame_outline = _outline(view.frame)
    height, width = inside.shape
    blocks = []
    for row in range(GRID):
        for column in range(GRID):
            block = (
                slice(row * height // GRID, (row + 1) * height // GRID),
                slice(column * width // GRID, (column + 1) * width // GRID),
            )
            block_inside = inside[block]
            if block_inside.mean() < MIN_BLOCK_COVER:
                continue
            if _correlation(reference_outline[block][block_inside], frame_outline[block][block_inside]) >= MIN_BLOCK_MATCH:
                blocks.append(block)
    return blocks


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    first = first - first.mean()
    second = second - second.mean()
    scale = float(np.sqrt((first**2).sum() * (second**2).sum()))
    if scale < 1e-6:
        # 两边都是一片平的：算同一个东西；只有一边平：不是
        return 1.0 if max(float(np.abs(first).max()), float(np.abs(second).max())) < FLAT_OUTLINE else 0.0
    return float((first * second).sum()) / scale


def _outline(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(to_gray(image).astype(np.float32), (0, 0), OUTLINE_SIGMA)


def _detail(image: np.ndarray) -> np.ndarray:
    # 先转成小数再算：留在 0–255 的整数里，抹过的画面会出现一格一格的台阶，
    # 拉普拉斯会把台阶当成细节，糊掉的画面反而显得「有东西」
    softened = cv2.GaussianBlur(to_gray(image).astype(np.float32), (0, 0), DETAIL_SIGMA)
    return cv2.Laplacian(softened, cv2.CV_32F)
