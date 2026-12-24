"""每一个环节做得好不好，看用户的动作：不改就往下走，说明这一步做对了。

离线评测（考卷、检查单）回答「照标准看，对不对」；这里回答「真用的时候，人买不买账」。两边都要看：
离线的随时能跑、能比两个版本；线上的才是真话，但要攒够样本。

几个约定：
- 「没往下走」不等于「改了」，单独算一列。只看改没改，会把直接走人的也当成满意。
- 刚给出不到半小时、还没有下一步的，不计入：人可能正在看。
- 一件事只算一次。说一句、改正类别、再换个画风，前后几份方案是同一件事：意图识别看中间有没有改正过，
  大纲和提示词看最后用上的那一版。上一份已经拿去用了，接着说的才算新的一件事。
- 生成失败也是一次：等了，还得重来，不能算「一次就过」。
- 每个比例都带 95% 把握范围；样本少于 MIN_SAMPLES 时标明「还说明不了问题」。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from app.feedback.edits import edited_lines, edit_ratio
from app.intent.catalog import GENERATING_IDS
from app.intent.scoring import interval
from app.providers.fake import FakeProvider
from app.tasks.models import TERMINAL_STATUSES, TaskStatus

STILL_LOOKING_SECONDS = 1800
MIN_SAMPLES = 20
WRITTEN_BY_HAND = "自己写的"  # 镜头不是模型拆的，改不改都不算平台的账
FAKE_PROVIDER = FakeProvider.name


@dataclass(frozen=True)
class Stage:
    key: str
    label: str
    good: str  # 什么样算「做对了」
    not_good: str  # 往下走了、但没做对，在这一步叫什么。页面写成「往下走的里面 40% ××」
    target: float | None  # 要做到几成


STAGES: tuple[Stage, ...] = (
    Stage("intent", "意图识别", "判完用户没有改正类别", "被改正了类别", 0.95),
    Stage("model", "选型号", "用户就用推荐的那个型号生成", "换了别的型号", 0.7),
    Stage("outline", "写大纲", "大纲一字没改就拿去拆镜头", "改过", 0.65),
    Stage("prompt", "改写提示词", "提示词一字没改就拿去生成", "改过", 0.65),
    Stage("script", "拆分镜脚本", "镜头文字一字没改就拿去出图", "改过", 0.65),
    Stage("frame", "出分镜图", "第一批候选图里就挑中了", "第一批没挑中", 0.65),
    Stage("clip", "出视频", "一次就过，没有重出", "重出过", 0.6),
    Stage("film", "接成片", "出过图的项目，最后接成了一条", "没接成", None),
)


def _row(stage: Stage, shown: int, used: int, kept: int, extra: dict | None = None) -> dict:
    """shown 给出过几次，used 其中几次往下走了，kept 其中几次算「做对了」。"""
    low, high = interval(kept, shown)
    return {
        "key": stage.key, "label": stage.label, "good": stage.good, "not_good": stage.not_good, "target": stage.target,
        "shown": shown, "used": used, "kept": kept,
        "keep_rate": round(kept / shown, 3) if shown else None,
        "keep_range": [round(low, 3), round(high, 3)] if shown else None,
        "edit_rate": round((used - kept) / used, 3) if used else None,  # 往下走的里面，没做对的占几成（叫法看 not_good）
        "leave_rate": round((shown - used) / shown, 3) if shown else None,  # 没往下走的占几成
        "enough": shown >= MIN_SAMPLES,
        **(extra or {}),
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _just_now(at: float, now: float) -> bool:
    return now - at <= STILL_LOOKING_SECONDS


def _jobs(plans: list[dict], corrections: list[dict], used_ids: set[str]) -> list[list[dict]]:
    """把方案按「一件事」归到一起，每件事里按时间先后。

    接在哪份后面：改正类别生成的那份，从改正记录里认；换画风、补一句这类，看方案自己记的 follows（上一份的编号）。
    """
    parent = {plan["id"]: plan["result"].get("follows", "") for plan in plans}
    for fix in corrections:
        redone = next((plan for plan in plans if plan["id"] != fix["plan_id"] and plan["at"] >= fix["at"]
                       and plan["intent"] == fix["should_be"] and plan["text"] == fix["text"]), None)
        if redone:
            parent[redone["id"]] = fix["plan_id"]
    job_of: dict[str, list[dict]] = {}
    jobs = []
    for plan in plans:
        before = parent[plan["id"]]
        job = job_of.get(before) if before not in used_ids else None
        if job is None:
            jobs.append(job := [])
        job.append(plan)
        job_of[plan["id"]] = job
    return jobs


def _drafts(jobs: list[list[dict]], kind: str, corrected: set[str], used_ids: set[str], now: float) -> tuple[list[dict], float | None]:
    """每件事留一份草稿：用上的那版，都没用就是最后一版。另回平均写了几版。类别判错的那份不算草稿的账。"""
    shown, versions = [], []
    for job in jobs:
        drafts = [plan for plan in job if plan["draft_kind"] == kind and plan["draft"] and plan["id"] not in corrected]
        final = next((plan for plan in drafts if plan["id"] in used_ids), drafts[-1] if drafts else None)
        if final and (final["id"] in used_ids or not _just_now(job[-1]["at"], now)):
            shown.append(final)
            versions.append(len(drafts))
    return shown, _mean(versions)


def _shots(projects: list[dict]) -> list[tuple[dict, dict]]:
    return [(project, shot) for project in projects for shot in project["shots"]]


def _one_take(project: dict) -> list[str]:
    """「一次出完」交出去的片子：一条就是整部，后面几镜不单独出图、出视频，也不用再接。"""
    return [video["task_id"] for video in project.get("onetake", {}).get("videos", [])]


def _provider(task_id: str, task_of) -> str:
    task = task_of(task_id)
    return task.provider if task else ""


def _real(task_ids: list[str], task_of) -> list[str]:
    """去掉本机演示出的假图、假视频：那是在试流程，挑哪张说明不了问题。"""
    return [task_id for task_id in task_ids if _provider(task_id, task_of) != FAKE_PROVIDER]


def _made_at(task_ids: list[str], task_of) -> float:
    """这几条里最新的一条是什么时候点的。"""
    return max((task.created_at for task_id in task_ids if (task := task_of(task_id))), default=0.0)


def _measure_intent(stage: Stage, jobs: list[list[dict]], corrected: set[str], used_ids: set[str], now: float) -> dict:
    judged = [
        job for job in jobs
        if any(plan["intent"] not in ("clarify", "out_of_scope") or plan["id"] in corrected for plan in job)
        and (any(plan["id"] in used_ids or plan["id"] in corrected for plan in job) or not _just_now(job[-1]["at"], now))
    ]
    # 没改正就算判对，看一眼就走的也在里面，所以这几成要单独写出来。打开成绩表、改片这几类本来就没有下一步，不算走人
    left = sum(
        any(plan["intent"] in GENERATING_IDS for plan in job) and not any(plan["id"] in used_ids or plan["id"] in corrected for plan in job)
        for job in judged
    )
    kept = sum(all(plan["id"] not in corrected for plan in job) for job in judged)
    stayed = len(judged) - left  # 页面写的是「往下走的里面几成被改正」，走了的不能混进来
    return _row(stage, len(judged), len(judged), kept, {
        "leave_rate": round(left / len(judged), 3) if judged else None,
        "edit_rate": round((len(judged) - kept) / stayed, 3) if stayed else None,
    })


def _measure_outline(stage: Stage, drafts: tuple, project_of: dict[str, dict]) -> dict:
    shown, versions = drafts
    pairs = [(plan["draft"], project_of[plan["id"]]["brief"]) for plan in shown if plan["id"] in project_of]
    ratios = [edit_ratio(draft, final) for draft, final in pairs]
    touched = Counter(label for draft, final in pairs for label in edited_lines(draft, final))
    return _row(stage, len(shown), len(pairs), sum(ratio == 0 for ratio in ratios), {
        "edit_size": _mean([ratio for ratio in ratios if ratio]), "rounds": versions,
        "touched": touched.most_common(3),  # 最常被改的几格
    })


def _measure_prompt(stage: Stage, drafts: tuple, tasks_of: dict[str, list]) -> dict:
    shown, versions = drafts
    # 一个方案点了几次生成，只看第一次用的是哪一版
    ratios = [edit_ratio(plan["draft"], tasks_of[plan["id"]][0].prompt) for plan in shown if plan["id"] in tasks_of]
    return _row(stage, len(shown), len(ratios), sum(ratio == 0 for ratio in ratios),
                {"edit_size": _mean([r for r in ratios if r]), "rounds": versions})


def _measure_model(stage: Stage, plans: list[dict], tasks_of: dict[str, list], projects: list[dict], task_of) -> dict:
    """单件的事看任务用的型号；分镜看出图、出视频第一次用的型号。没用上的方案不算，拿本机演示试流程的也不算。"""
    choices: list[bool] = []
    recommended = {plan["id"]: {kind: model for kind, model in plan["recommended"].items() if model != FAKE_PROVIDER} for plan in plans}
    for plan_id, tasks in tasks_of.items():
        wanted = recommended.get(plan_id, {})
        first = next((task.provider for task in tasks if task.provider != FAKE_PROVIDER), "")
        if wanted and first:
            choices.append(first in wanted.values())
    for project in projects:
        wanted = recommended.get(project.get("plan_id", ""), {})
        for kind, field in (("image", "candidates"), ("video", "videos")):
            first = next((_provider(task_id, task_of) for shot in project["shots"] for task_id in _real(shot[field], task_of)), "")
            if wanted.get(kind) and first:
                choices.append(first == wanted[kind])
    return _row(stage, len(choices), len(choices), sum(choices))


def _measure_script(stage: Stage, projects: list[dict], now: float) -> dict:
    shots = [
        shot for project, shot in _shots(projects)
        if project.get("planned_by") != WRITTEN_BY_HAND and "draft" in shot
        and (shot["candidates"] or _one_take(project) or not _just_now(project.get("created_at", 0), now))
    ]
    taken = {id(shot) for project, shot in _shots(projects) if _one_take(project)}  # 整条交出去的，每一镜的文字都用上了
    used = [shot for shot in shots if shot["candidates"] or id(shot) in taken]
    ratios = [
        edit_ratio(shot["draft"]["scene"] + shot["draft"]["motion"], shot["scene"] + shot["motion"]) for shot in used
    ]
    return _row(stage, len(shots), len(used), sum(ratio == 0 for ratio in ratios), {"edit_size": _mean([r for r in ratios if r])})


def _measure_frame(stage: Stage, projects: list[dict], task_of, now: float) -> dict:
    """每一镜：真型号出过几批图，最后挑的那张是不是第一批里的。"""
    shots = []
    for _, shot in _shots(projects):
        recorded = shot.get("batches", [])
        if not recorded:
            continue
        # 分批记录是后来才加的。更早出的那些不知道分几批，但一定在有记录的之前，合起来算第一批
        early = [task_id for task_id in shot["candidates"] if not any(task_id in batch for batch in recorded)]
        batches = [real for batch in [early, *recorded] if (real := _real(batch, task_of))]
        chosen = shot["selected"]
        if batches and (chosen or not _just_now(_made_at(batches[-1], task_of), now)):
            shots.append((batches, chosen))
    picked = [(batches, chosen) for batches, chosen in shots if any(chosen in batch for batch in batches)]
    return _row(stage, len(shots), len(picked), sum(chosen in batches[0] for batches, chosen in picked),
                {"rounds": _mean([len(batches) for batches, _ in shots])})


def _measure_clip(stage: Stage, projects: list[dict], task_of) -> dict:
    """每一镜：出过几次，第一次就成了没有。一次出完的，整条算一镜。还有没出完的，这一镜先不算。"""
    shots = []
    for videos in [*(shot["videos"] for _, shot in _shots(projects)), *map(_one_take, projects)]:
        statuses = [task.status for task_id in _real(videos, task_of) if (task := task_of(task_id))]
        if statuses and all(status in TERMINAL_STATUSES for status in statuses):
            shots.append([status == TaskStatus.SUCCEEDED for status in statuses])
    return _row(stage, len(shots), sum(any(worked) for worked in shots), sum(worked == [True] for worked in shots),
                {"rounds": _mean([len(worked) for worked in shots])})


def _measure_film(stage: Stage, projects: list[dict], task_of, now: float) -> dict:
    def finished(project: dict) -> bool:
        whole = (task_of(task_id) for task_id in _real(_one_take(project), task_of))
        return bool(project.get("film")) or any(task and task.status == TaskStatus.SUCCEEDED for task in whole)

    started = []
    for project in projects:
        ids = [task_id for shot in project["shots"] for task_id in [*shot["candidates"], *shot["videos"]]]
        made = _real([*ids, *_one_take(project)], task_of)
        if made and (finished(project) or not _just_now(_made_at(made, task_of), now)):
            started.append(project)
    done = sum(map(finished, started))
    return _row(stage, len(started), done, done)


def measure(plans: list[dict], corrections: list[dict], tasks: list, projects: list[dict], task_of, now: float) -> list[dict]:
    """按 STAGES 的顺序，每个环节一行。plans 和 tasks 都按时间先后，tasks 是从方案里点出来的任务；task_of 从任务号查任务，查不到回 None。"""
    tasks_of: dict[str, list] = {}
    for task in tasks:
        tasks_of.setdefault(task.plan_id, []).append(task)
    project_of = {project["plan_id"]: project for project in projects if project.get("plan_id")}
    used_ids = {*tasks_of, *project_of}
    corrected = {fix["plan_id"] for fix in corrections}
    jobs = _jobs(plans, corrections, used_ids)
    stages = {stage.key: stage for stage in STAGES}

    def drafts(kind: str, used: dict) -> tuple:
        return _drafts(jobs, kind, corrected, set(used), now)

    rows = {
        "intent": _measure_intent(stages["intent"], jobs, corrected, used_ids, now),
        "model": _measure_model(stages["model"], plans, tasks_of, projects, task_of),
        "outline": _measure_outline(stages["outline"], drafts("outline", project_of), project_of),
        "prompt": _measure_prompt(stages["prompt"], drafts("prompt", tasks_of), tasks_of),
        "script": _measure_script(stages["script"], projects, now),
        "frame": _measure_frame(stages["frame"], projects, task_of, now),
        "clip": _measure_clip(stages["clip"], projects, task_of),
        "film": _measure_film(stages["film"], projects, task_of, now),
    }
    return [rows[stage.key] for stage in STAGES]
