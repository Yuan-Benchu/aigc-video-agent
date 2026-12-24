"""及格线：每个指标到多少算过。线写在同目录的 thresholds.json 里，改线不用改代码。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

THRESHOLDS_FILE = Path(__file__).with_name("thresholds.json")
TEXT_TARGET_PREFIX = "text.target."  # 这类规则对每一串目标字各检查一次


class ThresholdsError(Exception):
    """thresholds.json 写得不对。"""


@dataclass(frozen=True)
class Rule:
    metric: str  # 例如 sharpness.retention；文字类写成 text.target.char_accuracy
    label: str
    keep: str  # at_least：不能低于 line；at_most：不能高于 line
    line: float
    only_when: str | None = None  # rigid_subject：只在声明「主体是硬物」时才检查；one_shot：只在片子本来就该是一个镜头时才检查


def load_rules(path: Path = THRESHOLDS_FILE) -> list[Rule]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rules = [
            Rule(item["metric"], item["label"], item["keep"], float(item["line"]), item.get("only_when"))
            for item in raw["rules"]
        ]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ThresholdsError(f"及格线文件读不了：{path}（{error}）") from error
    for rule in rules:
        if rule.keep not in ("at_least", "at_most"):
            raise ThresholdsError(f"规则 {rule.metric} 的 keep 只能是 at_least 或 at_most")
    return rules


def apply_rules(metrics: dict, rules: list[Rule], *, rigid_subject: bool, one_shot: bool = True) -> list[dict]:
    """逐条规则去 metrics 里找数。找不到（这一项没测）就跳过，不算过也不算不过。"""
    checks = []
    for rule in rules:
        if (rule.only_when == "rigid_subject" and not rigid_subject) or (rule.only_when == "one_shot" and not one_shot):
            continue
        if rule.metric.startswith(TEXT_TARGET_PREFIX):
            field = rule.metric[len(TEXT_TARGET_PREFIX) :]
            for target in (metrics.get("text") or {}).get("targets", []):
                checks.append(_check(rule, target.get(field), f"「{target['target']}」{rule.label}"))
        else:
            checks.append(_check(rule, _dig(metrics, rule.metric), rule.label))
    return [check for check in checks if check is not None]


def _dig(metrics: dict, dotted: str):
    value = metrics
    for part in dotted.split("."):
        if not isinstance(value, dict) or value.get(part) is None:
            return None
        value = value[part]
    return value


def _check(rule: Rule, value, label: str) -> dict | None:
    if value is None:
        return None
    passed = value >= rule.line if rule.keep == "at_least" else value <= rule.line
    return {
        "metric": rule.metric,
        "label": label,
        "value": value,
        "keep": rule.keep,
        "line": rule.line,
        "passed": bool(passed),
    }
