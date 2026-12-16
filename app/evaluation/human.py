"""人工判定，以及评测和人工判定对不对得上。

评测工具自己也得被检验。公开评测集的办法都是拿人的判断来对：VBench 让人两两比较，
算「人选的赢家」和「分数选的赢家」的相关系数；VTR-Bench 请三个人标 100 条视频再算相关系数；
相关系数低的维度（VBench 的 Color 只有约 0.61）就不该当硬指标。
这里样本少，做不了相关系数，用的是更直白的版本：人给每条结果标「好 / 不好，哪方面不好」，
然后数评测和人说的一不一样。评测说不过、人说没毛病是「误报」；评测说过了、人说有毛病是「漏报」。

及格线也从这里来。公开评测集基本只排名、不设线（查到的例外是 VideoPhy：两项人工打分都达标才算过），
所以线得拿自己的样本定：suggest_lines 会把每条线挪一挪，找出和人工判定最一致的位置。
"""

from __future__ import annotations

from collections import defaultdict

from app.evaluation.summary import DIMENSION_LABELS, dimension_of, dimension_results

MIN_SAMPLES_FOR_A_LINE = 6  # 标过的样本不到这么多，不给调线建议：样本太少，凑出来的线没有意义
NOTE_MAX_LENGTH = 500


class InvalidVerdict(ValueError):
    """人工判定填得不对。"""


def make_verdict(task_id: str, *, good: bool, problems: list[str], note: str, at: float) -> dict:
    unknown = sorted(set(problems) - set(DIMENSION_LABELS))
    if unknown:
        raise InvalidVerdict(f"不认识这些方面：{unknown}。能选的是 {list(DIMENSION_LABELS)}")
    if good and problems:
        raise InvalidVerdict("判了「好」就不要再勾哪方面不好")
    if not good and not problems:
        raise InvalidVerdict("判了「不好」要勾出是哪方面不好，不然没法和评测对")
    return {
        "task_id": task_id,
        "good": good,
        "problems": sorted(set(problems)),
        "note": note.strip()[:NOTE_MAX_LENGTH],
        "at": at,
    }


def measure_agreement(pairs: list[tuple[dict, dict]]) -> dict:
    """pairs：同一个任务的（评测结果，人工判定）。"""
    overall = _Tally()
    per_dimension: dict[str, _Tally] = defaultdict(_Tally)
    for report, verdict in pairs:
        task_id = verdict["task_id"]
        overall.add(task_id, machine_bad=not report.get("passed"), human_bad=not verdict["good"])
        for key, passed in dimension_results(report).items():
            per_dimension[key].add(task_id, machine_bad=not passed, human_bad=key in verdict["problems"])
    return {
        "overall": overall.as_dict(),
        "dimensions": {
            key: {"label": DIMENSION_LABELS[key], **tally.as_dict()} for key, tally in per_dimension.items()
        },
    }


def suggest_lines(pairs: list[tuple[dict, dict]]) -> list[dict]:
    """每条及格线挪到哪儿，和人工判定最一致。只对标过足够多、而且好坏两种都有的指标给建议。"""
    samples: dict[str, dict[str, tuple[float, bool]]] = defaultdict(dict)
    rules: dict[str, dict] = {}
    for report, verdict in pairs:
        task_id = verdict["task_id"]
        for check in report.get("checks", []):
            metric = check["metric"]
            key = dimension_of(metric)
            if key is None:
                continue
            # 一条任务只标一次。一个指标查了多串字时，要每串都过，所以取最差的值。
            value = float(check["value"])
            by_task = samples[metric]
            if task_id in by_task:
                worst = min if check["keep"] == "at_least" else max
                value = worst(value, by_task[task_id][0])
            by_task[task_id] = (value, key in verdict["problems"])
            rules[metric] = check
    suggestions = []
    for metric, by_task in samples.items():
        points = list(by_task.values())
        flags = {human_bad for _, human_bad in points}
        if len(points) < MIN_SAMPLES_FOR_A_LINE or len(flags) < 2:
            continue
        rule = rules[metric]
        best_line, best_score = _best_line(points, rule["keep"], rule["line"])
        suggestions.append(
            {
                "metric": metric,
                "keep": rule["keep"],
                "samples": len(points),
                "current_line": rule["line"],
                "current_agreement": round(_line_agreement(points, rule["keep"], rule["line"]), 3),
                "suggested_line": round(best_line, 4),
                "suggested_agreement": round(best_score, 3),
            }
        )
    return sorted(suggestions, key=lambda item: item["metric"])


def _line_agreement(points: list[tuple[float, bool]], keep: str, line: float) -> float:
    def machine_bad(value: float) -> bool:
        return value < line if keep == "at_least" else value > line

    return sum(machine_bad(value) == human_bad for value, human_bad in points) / len(points)


def _best_line(points: list[tuple[float, bool]], keep: str, current: float) -> tuple[float, float]:
    values = sorted({value for value, _ in points})
    # 候选的线：现在的线，加上每两个相邻取值的正中间
    candidates = [current] + [(low + high) / 2 for low, high in zip(values, values[1:])]
    # 一样一致时留在离现在的线最近的位置，不无缘无故挪线
    return max(
        ((line, _line_agreement(points, keep, line)) for line in candidates),
        key=lambda pair: (pair[1], -abs(pair[0] - current)),
    )


class _Tally:
    def __init__(self) -> None:
        self.samples = 0
        self.agreed = 0
        self.false_alarms: list[str] = []  # 评测说不过，人说没毛病
        self.missed: list[str] = []  # 评测说过了，人说有毛病

    def add(self, task_id: str, *, machine_bad: bool, human_bad: bool) -> None:
        self.samples += 1
        if machine_bad == human_bad:
            self.agreed += 1
        elif machine_bad:
            self.false_alarms.append(task_id)
        else:
            self.missed.append(task_id)

    def as_dict(self) -> dict:
        return {
            "samples": self.samples,
            "agreed": self.agreed,
            "agreement": round(self.agreed / self.samples, 3) if self.samples else None,
            "false_alarms": self.false_alarms,
            "missed": self.missed,
        }
