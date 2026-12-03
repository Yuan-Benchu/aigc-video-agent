"""把一批评测结果汇总成一张成绩表：每个型号评了几条、每个方面过了几条。

公开评测集都是这个流程：一条一条算分 → 按方面（维度）分开看 → 按型号汇总成表。
VBench 把 16 个维度分开报再汇总，VideoPhy 报的是「通过率」。这里样本少，所以只数通过的条数，不排名次。
一条结果在某个方面「过」＝这个方面的每条及格线都过了；这个方面一条线都没查（比如图片没有前后帧），就不计入。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

# 每个方面：编号、页面上的名字、哪些指标算它的（按指标名的开头认）
DIMENSIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("quality", "画质", ("quality.",)),  # 糊、太暗、过曝、发灰
    ("defects", "画坏没有", ("defects.",)),  # 多手指、脸扭曲，要看图模型来判
    ("stability", "前后稳定", ("shared_region.", "temporal.", "sharpness.")),  # 视频：变糊、偏色、闪、崩
    ("input", "和输入图", ("consistency.first_frame", "edit.")),  # 图生视频的首帧、图生图留住原图没有
    ("shape", "形状", ("consistency.rigid",)),
    ("text", "文字", ("text.",)),
    ("adherence", "照提示词做", ("adherence.",)),
)
DIMENSION_LABELS = {key: label for key, label, _ in DIMENSIONS}


@dataclass(frozen=True)
class Entry:
    task_id: str
    group: str  # 按什么汇总，一般是型号的名字
    report: dict


def dimension_of(metric: str) -> str | None:
    for key, _, prefixes in DIMENSIONS:
        if metric.startswith(prefixes):
            return key
    return None


def with_dimensions(report: dict) -> dict:
    """给每条线标上它属于哪个方面，页面按方面分组显示时用。存在磁盘上的结果不带这个标记，读出来时现标。"""
    checks = [{**check, "dimension": dimension_of(check["metric"])} for check in report.get("checks", [])]
    return {**report, "checks": checks}


def dimension_results(report: dict) -> dict[str, bool]:
    """这份评测里查过的每个方面过没过。"""
    results: dict[str, bool] = {}
    for check in report.get("checks", []):
        key = dimension_of(check["metric"])
        if key is not None:
            results[key] = results.get(key, True) and check["passed"]
    return results


def summarize(entries: list[Entry]) -> list[dict]:
    groups: dict[str, list[Entry]] = defaultdict(list)
    for entry in entries:
        groups[entry.group].append(entry)
    rows = []
    for group, members in groups.items():
        checked: dict[str, int] = defaultdict(int)
        passed: dict[str, int] = defaultdict(int)
        text_scores = []
        for entry in members:
            for key, ok in dimension_results(entry.report).items():
                checked[key] += 1
                passed[key] += ok
            targets = (entry.report.get("metrics", {}).get("text") or {}).get("targets", [])
            text_scores += [target["text_v_score"] for target in targets if "text_v_score" in target]
        rows.append(
            {
                "group": group,
                "samples": len(members),
                "all_passed": sum(bool(entry.report.get("passed")) for entry in members),
                "dimensions": {
                    key: {"checked": checked[key], "passed": passed[key]} for key, _, _ in DIMENSIONS if checked[key]
                },
                "text_v_score_mean": round(sum(text_scores) / len(text_scores), 1) if text_scores else None,
            }
        )
    return sorted(rows, key=lambda row: (-row["samples"], row["group"]))
