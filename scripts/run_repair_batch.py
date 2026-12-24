"""拿写错字的图考「让它自己改到对」：救回几张、花多少、等多久，几种改法逐张比。

    python scripts/run_repair_batch.py eyes              考眼睛：对错已知的海报，三种看法各冤枉几张、放过几张（收费，几分钱）
    python scripts/run_repair_batch.py list              列清单：手上哪几张真写错了字（旧图要请裁判抄三遍，收费）
    python scripts/run_repair_batch.py run --budget 8    几条路，每张图各跑一次（收费；再跑一次可能超过 --budget 元时就停下）
    python scripts/run_repair_batch.py review            新出的每张图用同一把尺子判（收费）
    python scripts/run_repair_batch.py publish           汇总成 docs/benchmark/repair.json 和对照图 repair.jpg（不调接口）

四条路：
- rule   写死的规矩：字错了，就用原来的提示词换 GPT Image 2 低档重出一张
- first  小环，现在这一版：第一步照规矩换型号，不问大模型；还不对，再让大模型看着结果想
- loop   小环，上一版：没有规矩，每一步都问大模型
- before 小环，最早那一版（提交 dad9e1c）：也是每一步都问，看图只靠认字程序，看不到出错的型号写字考得怎样。
         要考它，把这个脚本和 app/agent/second_look.py 放进那一版的代码里，跑 run --arms before
小环照页面的参数跑：最多再出两张，每张图出图最多花 1 元，大模型用页面默认的那个。--show 可以只让它看到其中几个型号。

规矩在跑之前定好：
- 名单：考型号的图里改判以后「文字」没过的，加上评测时填过该有的字、「文字」没过的旧图。旧图先用尺子判一遍，写对了的不算；
  提示词里没要求写这些字的不算；看着它改过提示词的算练习题，也不算；同一句提示词、同一个型号的，只留最早的一张。
- 尺子：和考型号时是同一把。裁判把图上的字照抄三遍，该有的每一处，过半的遍数一字不差才算写对。每条路只看最后那张图。
  本机认字和裁判说法不一样的，放大看原图定，结论和理由写在 docs/benchmark/repair.checked.json，以它为准。
- 每条路只跑一次，第一次的结果就是成绩。

小环靠眼睛决定停不停，所以眼睛单独考。练习题是考型号的 36 张海报，眼睛是看着它们改的；
考试题是 24 张没看过的旧海报（docs/benchmark/repair.eyes.json），先放大一笔一笔看、标好对错，再让眼睛看，只考一次。

脚本自己单开一份平台，数据放在 data/repair_batch：和页面走同一套接口，又碰不到正在运行的平台。断了可以重跑，跑过的不再跑。
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import date
from pathlib import Path
from statistics import mean
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.agent import repair as loop, routes as agent, second_look
from app.agent.repair import MAX_ROUNDS
from app.benchmark.score import luck, most, written
from app.benchmark.store import DOCS, BenchmarkStore
from app.config import load_settings
from app.evaluation.media import read_image
from app.evaluation.records import inputs_of, read_folder, read_json, write_json
from app.evaluation.summary import dimension_results
from app.evaluation.text_matching import normalize
from app.intent import brains
from app.intent.claude import build_client, usage_of
from app.intent.gpt import usage_of as gpt_usage_of
from app.intent.scoring import cost_usd, interval
from app.main import create_app
from app.providers.openai_images import YUAN_PER_USD
from app.tasks.models import Capability, Task
from app.tasks.store import TaskStore
from scripts.compare_quotes import READ
from scripts.run_benchmark import JUDGE, LOOKS, REVIEW_INSTRUCTIONS, all_prompts, ask_judge, current_samples, fitted, judged, picture

ARMS = {"rule": "写死的规矩", "before": "小环，最早那版", "loop": "小环，每一步都问大模型", "first": "小环，先照规矩再问大模型"}
PAIRS = (("loop", "rule"), ("loop", "before"), ("first", "rule"), ("first", "loop"))  # 逐张比哪几对
SHOWN = ("rule", "loop", "first")  # 对照图上从上到下摆哪几条路
EYES = {  # 三种看法。考的时候看图模型只抄一遍，后两种用同一份抄写，比的只是抄来的字怎么用
    "one": "只有认字程序",
    "two": "现在这一版：认字程序说没写对的，看图模型抄下来是对的，就算写对",
    "picky": "试过、没用：再加一条，认字程序读成了别的字的，抄对了也算没写对",
}
PRACTICE = {"dbb564ec7a414c1f8793408098ae5eca"}  # 这块木牌的过程看过，小环的提示词是照着它改的
RULE_MODEL = "openai-gpt-image-2-low"
YUAN_EACH = 1.0  # 页面上「出图最多花多少钱」默认填的数
POLL_SECONDS = 0.5
RESULT_PATH, SHEET_PATH, CHECKED_PATH, QUESTIONS_PATH = (DOCS / f"repair.{kind}" for kind in ("json", "jpg", "checked.json", "eyes.json"))


# ---- 尺子 ----

def read_aloud(judge, path: Path) -> dict:
    """裁判把图上的字照抄三遍。型号、说明都和考型号时一样，只是不问检查单。"""
    looks = [ask_judge(judge, REVIEW_INSTRUCTIONS + "\n这次只要 texts 一项。", [picture(path)], READ) for _ in range(LOOKS)]
    return {"looks": [answer["texts"] for answer, _ in looks], "judge_usage": [usage for _, usage in looks]}


def spelled(looks: list[list[str]], expected: list[str]) -> bool:
    """该有的每一处字，过半的遍数一字不差，才算写对。"""
    return all(most([written(text, lines) for lines in looks]) for text in expected)


# ---- 单开的一份平台 ----

def folder(settings) -> Path:
    return settings.data_dir / "repair_batch"


def load_batch(settings) -> dict:
    path = folder(settings) / "batch.json"
    return read_json(path) if path.is_file() else {"eyes": {}, "found": [], "runs": {}}


def save_batch(settings, batch: dict) -> None:
    write_json(folder(settings) / "batch.json", batch)


@contextmanager
def platform(settings, task_ids: list[str]) -> Iterator[TestClient]:
    """数据放在自己的文件夹里。原来的图只登记进来，文件不搬不改。"""
    with TestClient(create_app(replace(settings, data_dir=folder(settings)))) as client:
        own, main = client.app.state.task_store, TaskStore(settings.database_path)
        for task in (main.get(task_id) for task_id in task_ids if own.get(task_id) is None):
            own.insert(task)
            own.update(task.id, status=task.status, result_path=task.result_path, finished_at=task.finished_at)
        main.close()
        yield client


def meter(calls: list[dict]) -> None:
    """平台只留大模型的回答，不记用了多少 token。这里把问大模型的两个函数各包一层，每问一次记一笔。"""
    ask, ask_gpt = brains.ask, brains.ask_gpt

    def claude(client, model, request):
        response, seconds = ask(client, model, request)
        calls.append({"model": model, "usage": usage_of(response.usage), "seconds": round(seconds, 2)})
        return response, seconds

    def gpt(client, model, *rest):
        payload, seconds = ask_gpt(client, model, *rest)
        calls.append({"model": model, "usage": gpt_usage_of(payload.get("usage")), "seconds": round(seconds, 2)})
        return payload, seconds

    brains.ask, brains.ask_gpt = claude, gpt


def show_only(names: list[str] | None) -> None:
    """小环挑型号时只看得到这几个，外加出错那张自己的型号。不写就是全部。"""
    choices = agent._choices
    if names:
        agent._choices = lambda state, task: [choice for choice in choices(state, task) if choice.id in (*names, task.provider)]


def three_looks(client: TestClient, task_id: str, expected: list[str], copied: list[str] | None = None) -> dict:
    """同一张图，三种看法各说字写对了没有。看图模型最多抄一遍：以前抄过的（copied）接着用。"""
    state, kept, copy_texts = client.app.state, [copied], agent.copy_texts

    def copy_once(brains_left, path):
        if kept[0] is None:
            kept[0] = copy_texts(brains_left, path)
        return kept[0]

    def look(copier) -> dict[str, str]:
        with patch.object(agent, "copy_texts", copier):
            return client.portal.call(agent._look, state, state.task_store.get(task_id), expected)

    alone, both = look(lambda *_: None), look(copy_once)  # 没抄成，小环就照认字程序说的办
    ways = {"one": not alone["wrong"], "two": not both["wrong"], "picky": not (both["wrong"] or both["doubt"])}
    return {**ways, "heard": alone["read"], "copied": kept[0]}


# ---- 考眼睛 ----

def eye_questions(settings) -> dict[str, dict]:
    """练习题（practice）的对错来自考型号时的结论，考试题（exam）的对错是放大看完标的。"""
    items = {item["id"]: item for _, item in all_prompts()}
    samples = judged(current_samples(BenchmarkStore(settings.data_dir / "benchmark")))
    practice = {
        key: {"set": "practice", "task_id": sample["task_id"], "expected": items[sample["prompt_id"]]["expected_texts"], "right": sample["dimensions"]["text"]}
        for key, sample in sorted(samples.items()) if "text" in sample["dimensions"]
    }
    return practice | {question["id"]: {"set": "exam", **question} for question in read_json(QUESTIONS_PATH)}


def exam_eyes(settings) -> None:
    batch, questions, calls = load_batch(settings), eye_questions(settings), []
    meter(calls)
    with platform(settings, [question["task_id"] for question in questions.values()]) as client:
        for key, question in questions.items():
            row = batch["eyes"].get(key, {})
            if EYES.keys() <= row.keys():
                continue
            looks = three_looks(client, question["task_id"], question["expected"], row.get("copied"))
            batch["eyes"][key] = {name: question[name] for name in ("set", "expected", "right")} | looks
            save_batch(settings, batch)
            print(key, batch["eyes"][key], flush=True)
    for name in ("practice", "exam"):
        print(name, score_eyes(row for row in batch["eyes"].values() if row["set"] == name))
    print(f"抄了 {len(calls)} 张，{sum(cost_usd(call['model'], call['usage']) or 0 for call in calls):.4f} 美元")


def score_eyes(rows) -> dict:
    """冤枉：字写对了，它说不对，小环会白白重出。放过：字写错了，它说对了，小环会停在一张错图上。"""
    rows = list(rows)
    return {
        "pictures": len(rows), "right": sum(row["right"] for row in rows),
        **{eyes: {"wronged": sum(row["right"] and not row[eyes] for row in rows), "let_through": sum(row[eyes] and not row["right"] for row in rows)}
           for eyes in EYES if all(eyes in row for row in rows)},
    }


# ---- 列清单 ----

def asked_for(row: dict) -> bool:
    """提示词里真要求写这些字。考裁判的时候，拿「赤壁」问过一张橘猫的图，那不是写错字。"""
    return all(normalize(text) in normalize(row["prompt"]) for text in row["expected"])


def screen(rows: list[dict]) -> list[dict]:
    """哪几张算数。不算的写明为什么（why），算数的 why 是空的。"""
    kept, result = set(), []
    for row in sorted(rows, key=lambda row: row["at"]):
        same = (row["prompt"], row["model"])
        if not asked_for(row):
            why = "提示词里没要求写这些字"
        elif row["task_id"] in PRACTICE:
            why = "看着它改过提示词，算练习题"
        elif spelled(row["looks"], row["expected"]):
            why = "用尺子判，字都写对了"
        elif same in kept:
            why = "和前面一张同一句提示词、同一个型号"
        else:
            why = ""
            kept.add(same)
        result.append({**row, "why": why})
    return result


def make_list(settings) -> None:
    """评测时填过该有的字、「文字」没过的文生图。考型号的那几张，以改判后的结论为准。"""
    judge, store, batch = build_client(settings.anthropic_api_key), TaskStore(settings.database_path), load_batch(settings)
    read_before = {row["id"]: row for row in batch["found"] if "judge_usage" in row}
    samples = judged(current_samples(BenchmarkStore(settings.data_dir / "benchmark")))
    exam = {sample["task_id"]: sample for sample in samples.values() if "review" in sample}
    rows = []
    for task_id, report in read_folder(settings.evaluations_dir).items():
        task, expected, sample = store.get(task_id), inputs_of(report)["expected_texts"], exam.get(task_id)
        results = sample["dimensions"] if sample else dimension_results(report)
        if task is None or task.capability is not Capability.TEXT_TO_IMAGE or not expected or results.get("text") is not False:
            continue
        row = {
            "id": f"{sample['prompt_id'] if sample else task_id[:8]}/{task.provider}", "task_id": task_id, "source": "exam" if sample else "old",
            "model": task.provider, "prompt": task.prompt, "expected": expected, "at": task.created_at,
        }
        if sample:
            row["looks"] = [votes["texts"] for votes in sample["review"]["rounds"]]
        elif row["id"] in read_before:  # 裁判抄过的不再抄
            row |= {key: read_before[row["id"]][key] for key in ("looks", "judge_usage")}
        elif asked_for(row):
            row |= read_aloud(judge, Path(task.result_path))
        rows.append(row)
    store.close()
    save_batch(settings, {**batch, "found": screen(rows)})
    for row in screen(rows):
        print(row["id"], row["expected"], row.get("looks", [[]])[0], row["why"] or "算数")
    print(Counter(row["why"] or f"算数，{row['model']}" for row in screen(rows)))


# ---- 几条路 ----

def follow_rule(client: TestClient, row: dict) -> dict:
    """写死的规矩。出图用小环的同一个函数，挑尺寸、等结果的办法都一样，只比谁来决定怎么改。"""
    state = client.app.state
    origin: Task = state.task_store.get(row["task_id"])
    task = client.portal.call(agent._make, state, origin, RULE_MODEL, origin.prompt)
    price = next(choice.yuan for choice in agent._choices(state, origin) if choice.id == RULE_MODEL)
    step = {"action": "switch_model", "model": RULE_MODEL, "prompt": origin.prompt, "task_id": task.id, "yuan": price if task.result_path else 0.0}
    return {"ending": task.status.value, "steps": [step]}


def let_it_repair(client: TestClient, row: dict, ask_every_step: bool) -> dict:
    """点「让它自己改到对」，等它改完。ask_every_step 是上一版：没有规矩，每一步都问大模型。"""
    # 平台记得这张图以前谁写错过，不再换成它。每条路都要当成头一次点，别的路留下的过程先拿掉
    (client.app.state.repairs_dir / f"{row['task_id']}.json").unlink(missing_ok=True)
    with patch.object(loop, "by_rule", lambda _: None) if ask_every_step else nullcontext():
        client.post(f"/api/tasks/{row['task_id']}/repair", data={"expected_text": "\n".join(row["expected"]), "budget": YUAN_EACH}).raise_for_status()
        while (record := client.get("/api/repairs").json()["repairs"][row["task_id"]])["status"] == "running":
            time.sleep(POLL_SECONDS)
    return {"ending": record["status"], "error": record["error"], "steps": record["steps"]}


def made(run: dict) -> list[dict]:
    """这条路又出了哪几张。"""
    return [step for step in run["steps"] if step.get("task_id")]


def drawing_yuan(run: dict) -> float:
    return sum(step["yuan"] for step in made(run))


def run_all(settings, budget: float, arms: list[str], show: list[str] | None = None) -> None:
    batch, calls = load_batch(settings), []
    rows = [row for row in batch["found"] if not row["why"]]
    meter(calls)
    show_only(show)
    with platform(settings, [row["task_id"] for row in rows]) as client:
        for row in rows:
            runs = batch["runs"].setdefault(row["id"], {})
            for arm in (arm for arm in arms if arm not in runs):
                spent = sum(drawing_yuan(run) for each in batch["runs"].values() for run in each.values())
                if spent + YUAN_EACH > budget:
                    sys.exit(f"已经花了 {spent:.2f} 元，再跑一次可能超过 {budget} 元，停在 {row['id']} 的「{ARMS[arm]}」")
                calls.clear()
                started = time.perf_counter()
                run = follow_rule(client, row) if arm == "rule" else let_it_repair(client, row, ask_every_step=arm == "loop")
                runs[arm] = {**run, "seconds": round(time.perf_counter() - started, 1), "calls": list(calls), "show": show}
                save_batch(settings, batch)
                print(row["id"], ARMS[arm], run["ending"], [(step["action"], step["model"], step["yuan"]) for step in made(run)], runs[arm]["seconds"], "秒", run.get("error", ""), flush=True)


def review(settings) -> None:
    """新出的每张图：眼睛看一次，裁判抄三遍。"""
    batch, judge = load_batch(settings), build_client(settings.anthropic_api_key)
    rows = {row["id"]: row for row in batch["found"]}
    waiting = [(rows[key], step) for key, runs in batch["runs"].items() for run in runs.values() for step in made(run) if "looks" not in step]
    with platform(settings, []) as client:
        paths = {step["task_id"]: client.app.state.task_store.get(step["task_id"]).result_path for _, step in waiting}
        waiting = [(row, step) for row, step in waiting if paths[step["task_id"]]]  # 没出成的没有图可看
        for row, step in waiting:
            looks = three_looks(client, step["task_id"], row["expected"])
            step["eyes"] = {eyes: looks[eyes] for eyes in EYES}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for (row, step), seen in zip(waiting, pool.map(lambda job: read_aloud(judge, Path(paths[job[1]["task_id"]])), waiting)):
                step |= seen | {"file": Path(paths[step["task_id"]]).name}
                right = spelled(seen["looks"], row["expected"])
                same = {right} == set(step["eyes"].values())
                print(row["id"], step["file"], "对" if right else "错", seen["looks"][0], step["eyes"], "" if same else "← 说法不一样，放大看", flush=True)
    save_batch(settings, batch)


# ---- 汇总 ----

def settle(batch: dict, checked: dict[str, dict]) -> list[dict]:
    """每张图、每条路的定论。放大看过的以放大看到的为准。"""
    rows = []
    for row in (row for row in batch["found"] if not row["why"]):
        arms = {}
        for arm, run in batch["runs"].get(row["id"], {}).items():
            steps = []
            for step in made(run):
                step = {key: value for key, value in step.items() if key not in ("judge_usage", "passed") and not (key == "prompt" and value == row["prompt"])}
                if "looks" in step:
                    step["right"] = checked.get(step["task_id"], {}).get("right", spelled(step["looks"], row["expected"]))
                    step |= {"checked": checked[step["task_id"]]["why"]} if step["task_id"] in checked else {}
                steps.append(step)
            final = next((step for step in reversed(steps) if "right" in step), None)
            thinking = [call for call in run["calls"] if call["model"] not in second_look.READERS.values()]
            arms[arm] = {
                "ending": run["ending"], "right": bool(final and final["right"]), "seconds": run["seconds"], "yuan": round(drawing_yuan(run), 2),
                "think_usd": round(sum(cost_usd(call["model"], call["usage"]) or 0 for call in thinking), 5),
                "look_usd": round(sum(cost_usd(call["model"], call["usage"]) or 0 for call in run["calls"] if call not in thinking), 5),
                "show": run["show"], "steps": steps,
            }
        rows.append({**{key: row[key] for key in ("id", "source", "model", "prompt", "expected")}, "start": row["looks"][0], "arms": arms})
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    """一条路一行：救回几张，问了大模型几张，平均多出几张、多花多少、多等多久，每一步怎么改的。"""
    summary = {}
    for arm in ARMS:
        runs = [(row, row["arms"][arm]) for row in rows if arm in row["arms"]]
        if not runs:
            continue
        rescued = [(row, run) for row, run in runs if run["right"]]
        usd = [run["think_usd"] + run["look_usd"] for _, run in runs]
        summary[arm] = {
            "pictures": len(runs), "rescued": len(rescued), "range": [round(edge, 3) for edge in interval(len(rescued), len(runs))],
            "asked": sum(run["think_usd"] > 0 for _, run in runs),  # 几张图上问过大模型怎么改
            "images_each": round(mean(len(run["steps"]) for _, run in runs), 2),
            "drawing_yuan_each": round(mean(run["yuan"] for _, run in runs), 3), "asking_usd_each": round(mean(usd), 4),
            "yuan_each": round(mean(run["yuan"] for _, run in runs) + mean(usd) * YUAN_PER_USD, 3),  # 出图的钱加上问大模型的钱
            "seconds_each": round(mean(run["seconds"] for _, run in runs), 1),
            "endings": dict(Counter(run["ending"] for _, run in runs)),
            # 它自己说的和尺子说的不一样：字没对，它说改对了；字对了，它说没改对。写死的规矩不看结果，没有这两项
            "claimed_but_wrong": sum(not run["right"] and run["ending"] == "passed" for _, run in runs) if arm != "rule" else None,
            "gave_up_on_a_right_one": sum(run["right"] and run["ending"] != "passed" for _, run in runs) if arm != "rule" else None,
            "moves": [
                {"round": number, "action": action, "model": model, "count": count}
                for (number, action, model), count in sorted(Counter(
                    (number, step["action"], step["model"]) for _, run in runs for number, step in enumerate(run["steps"], start=1)
                ).items())
            ],
            "rescued_without_switching": sum(all(step["model"] == row["model"] for step in run["steps"]) for row, run in rescued),
        }
    return summary


def versus(rows: list[dict], one: str, other: str) -> dict:
    """两条路逐张比：只有一边救回来的各是哪几张，像不像运气。each 是在两边都跑过的这几张上，各自平均花了多少。"""
    both = [row for row in rows if one in row["arms"] and other in row["arms"]]
    only = {arm: [row["id"] for row in both if row["arms"][arm]["right"] and not row["arms"][rival]["right"]] for arm, rival in ((one, other), (other, one))}
    lines = summarize(both)
    each = {arm: {key: lines[arm][key] for key in ("rescued", "images_each", "yuan_each", "seconds_each")} for arm in (one, other)}
    return {"one": one, "other": other, "pictures": len(both), "only": only, "luck": luck(len(only[one]), len(only[other])), "each": each}


def drawn_eyes(rows: list[dict]) -> list[dict]:
    """新出的每张图，当时的眼睛说什么，尺子说什么。"""
    return [{"right": step["right"], **step["eyes"]} for row in rows for run in row["arms"].values() for step in run["steps"] if "right" in step]


def contact_sheet(settings, rows: list[dict], checked: dict[str, dict], width: int = 300, height: int = 330, across: int = 6) -> None:
    """一列一张图，从上到下：原图，然后一条路一格，放它最后的那张（SHOWN 的先后）。绿框字全对，红框没对。
    缩小以后看不出错在哪的（checked 里记了 zoom），右边再加一列，把写坏的那个字放大。"""
    store = TaskStore(settings.database_path)
    task_of = {row["id"]: row["task_id"] for row in load_batch(settings)["found"]}
    blank = np.full((height, width, 3), 255, np.uint8)

    def framed(image: np.ndarray, good: bool) -> np.ndarray:
        image = fitted(image, width, height)
        cv2.rectangle(image, (0, 0), (width - 1, height - 1), (110, 170, 60) if good else (60, 60, 200), 6)
        return image

    def last(run: dict | None) -> list[np.ndarray]:
        """这条路最后那张图，和写坏的那个字。没有就留白。"""
        step = next((step for step in reversed(run["steps"]) if "file" in step), None) if run else None
        if step is None:
            return [blank, blank]
        image = read_image(folder(settings) / "files" / step["file"])
        if "zoom" not in checked.get(step["task_id"], {}):
            return [framed(image, run["right"]), blank]
        left, top, right, bottom = checked[step["task_id"]]["zoom"]
        return [framed(image, run["right"]), framed(cv2.resize(image[top:bottom, left:right], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), False)]

    shown, columns = [arm for arm in SHOWN if any(arm in row["arms"] for row in rows)], []
    for row in rows:
        original = framed(read_image(Path(store.get(task_of[row["id"]]).result_path)), False)
        pictures, words = (np.vstack(cells) for cells in zip([original, blank], *(last(row["arms"].get(arm)) for arm in shown)))
        columns += [pictures] if (words == 255).all() else [pictures, words]
    store.close()
    columns += [np.full_like(columns[0], 255)] * (-len(columns) % across)
    blocks = [np.hstack(columns[start:start + across]) for start in range(0, len(columns), across)]
    gap = np.full((24, blocks[0].shape[1], 3), 255, np.uint8)
    sheet = np.vstack([part for block in blocks for part in (block, gap)][:-1])
    SHEET_PATH.write_bytes(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())


def publish(settings) -> None:
    batch, checked = load_batch(settings), read_json(CHECKED_PATH) if CHECKED_PATH.is_file() else {}
    rows = settle(batch, checked)
    judge = [usage for row in batch["found"] for usage in row.get("judge_usage", [])]
    judge += [usage for runs in batch["runs"].values() for run in runs.values() for step in made(run) for usage in step.get("judge_usage", [])]
    result = {
        "updated": date.today().isoformat(), "judge_model": JUDGE, "looks": LOOKS, "arms": ARMS, "rule_model": RULE_MODEL,
        "brain": next((call["model"] for runs in batch["runs"].values() for run in runs.values() for call in run["calls"] if call["model"] not in second_look.READERS.values()), ""),
        "reader": second_look.READERS["claude"], "rounds": MAX_ROUNDS, "yuan_each_at_most": YUAN_EACH, "yuan_per_usd": YUAN_PER_USD,
        "summary": summarize(rows),
        "versus": [versus(rows, one, other) for one, other in PAIRS if any({one, other} <= row["arms"].keys() for row in rows)],
        "eyes": {
            "ways": EYES, **{name: score_eyes(row for row in batch["eyes"].values() if row["set"] == name) for name in ("practice", "exam")},
            "drawn": score_eyes(drawn_eyes(rows)), "rows": batch["eyes"],
        },
        "spent": {
            "drawing_yuan": round(sum(run["yuan"] for row in rows for run in row["arms"].values()), 2),
            "asking_usd": round(sum(run["think_usd"] + run["look_usd"] for row in rows for run in row["arms"].values()), 3),
            "judge_usd": round(sum(cost_usd(JUDGE, usage) or 0 for usage in judge), 3),
        },
        "found": [{key: row.get(key) for key in ("id", "source", "model", "expected", "looks", "why")} for row in batch["found"]],
        "pictures": rows,
    }
    write_json(RESULT_PATH, result)
    contact_sheet(settings, rows, checked)
    for arm, line in result["summary"].items():
        print(ARMS[arm], {key: value for key, value in line.items() if key != "moves"})
        for move in line["moves"]:
            print("   ", move)
    print(result["versus"], *(f"{name} {result['eyes'][name]}" for name in ("practice", "exam", "drawn")), result["spent"], f"对照图 {SHEET_PATH.stat().st_size // 1024} KB", sep="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="批量考「让它自己改到对」")
    parser.add_argument("step", choices=["eyes", "list", "run", "review", "publish"])
    parser.add_argument("--budget", type=float, default=0.0, help="几条路出图一共最多花多少元（按价目表）")
    parser.add_argument("--arms", default="rule,first", help=f"这次跑哪几条路，逗号隔开：{'、'.join(ARMS)}")
    parser.add_argument("--show", default="", help="小环挑型号时只看得到哪几个，逗号隔开。不写就是全部")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    settings = load_settings()
    if args.step == "run":
        run_all(settings, args.budget, args.arms.split(","), [name for name in args.show.split(",") if name] or None)
    else:
        {"eyes": exam_eyes, "list": make_list, "review": review, "publish": publish}[args.step](settings)


if __name__ == "__main__":
    main()
