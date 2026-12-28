"""按对话和稿号查首次送工坊的记录。只计现存稿件，未送出不代表放弃。"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

from app.evaluation.records import read_json


@lru_cache(maxsize=4096)
def _history(path: Path, modified: int, size: int) -> tuple:
    """同一个文件没改过就复用摘要。缓存只有作者、时间、关联编号和比较结果，不留稿子原文。"""
    paper = read_json(path)
    if path.stem.split("_", 1)[1] != paper["id"] or paper["type"] != paper["id"].split("-")[0]:
        raise ValueError("稿件编号不匹配")
    history, last_ai = [], None
    for number, version in enumerate(paper["versions"], 1):
        by, content, at = version["by"], version["content"], version["at"]
        if version["n"] != number or by not in ("agent", "user") or not isinstance(at, (int, float)):
            raise ValueError("稿件版本不完整")
        if not isinstance(content, dict) or not isinstance(content.get("script_id", ""), str):
            raise ValueError("稿件内容不完整")
        if by == "agent":
            last_ai = content
        history.append((by, at, content.get("script_id", ""), content == last_ai))
    if not history:
        raise ValueError("缺少初稿")
    return tuple(history)


def _summary(counts: Counter, missing: bool) -> dict:
    sent = counts["unchanged"] + counts["edited"] + counts["unknown"]
    total = sent + counts["unsent"]
    complete = not missing and not counts["unknown"]
    return {
        **{key: counts[key] for key in ("unchanged", "edited", "unsent", "unknown", "manual")},
        "sent": sent, "total": total,
        "keep_rate": round(counts["unchanged"] / total, 3) if complete and total else None,
        "edit_rate": round(counts["edited"] / sent, 3) if complete and sent else None,
        "send_rate": round(sent / total, 3) if not missing and total else None,
    }


def assistant_adoption(papers, projects: list[dict]) -> dict:
    """首次送稿和当时最后一版 AI 稿相比。用户首创另计，旧项目没有快照时只认能追溯的证据。"""
    histories, first, missing = {}, {}, set()
    for path in papers.creation_files():
        key = tuple(path.stem.split("_", 1))
        try:
            stat = path.stat()
            histories[key] = _history(path, stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            missing.add(key)
    kept = {conversation for conversation, _ in (*histories, *missing)}  # 稿子还在的对话。读不出来的也算在

    def sent(key, same):
        if key not in histories:
            missing.add(key)
        status = "unchanged" if same is True else "edited" if same is False else "unknown"
        first.setdefault(key, status)

    for project in sorted(projects, key=lambda p: p["created_at"]):
        ref = project.get("paper")
        if not ref:  # 用户自己在工坊新建的项目，没有稿纸关联
            continue
        if not isinstance(ref, dict) or not all(isinstance(ref.get(k), str) for k in ("conversation", "id")):
            missing.add(project["id"])
            continue
        conversation = ref["conversation"]
        if conversation not in kept:  # 用户删掉了那次对话，稿子跟着没了，工坊里的分镜还在。只计现存稿件，跳过
            continue
        key = conversation, ref["id"]
        if "script" in ref:  # 新记录在送出时已比较过，后续手动存盘不会覆盖当时的结果
            sent(key, ref.get("unchanged"))
            script = ref["script"]
            if isinstance(script, dict) and isinstance(script.get("id"), str):
                sent((conversation, script["id"]), script.get("unchanged"))
            elif script is not None:
                missing.add(project["id"])
            continue

        # 旧记录只存了分镜版本号。连续手改会覆盖同一版，时间晚于送出时不能再倒推。
        history, n = histories.get(key, ()), ref.get("version")
        if isinstance(n, int) and 0 < n <= len(history) and history[n - 1][1] <= project["created_at"]:
            _, _, source, unchanged = history[n - 1]
            sent(key, unchanged)
            if source and project.get("brief", "").startswith("剧本《"):
                sent((conversation, source), None)  # 能确认关联，不能确认当时的剧本版本
        else:
            sent(key, None)
            if project.get("brief", "").startswith("剧本《"):
                missing.add(project["id"])

    counts = {"storyboard": Counter(), "script": Counter()}
    for key, history in histories.items():
        kind = key[1].split("-")[0]
        status = first.get(key, "unsent") if history[0][0] == "agent" else "manual"
        counts[kind][status] += 1
    return {"unreadable": len(missing), **{kind: _summary(count, bool(missing)) for kind, count in counts.items()}}
