"""拿知道答案的片子考「该换哪一段」：标得对不对，说的开始写错的那一秒准不准。全程在本机做，不调模型。

    python scripts/validate_part_texts.py read    接片子、切开、认字，每一帧读到的框存进 docs/text_ladder/parts.json（几分钟，要用 data/ 里的视频和图）
    python scripts/validate_part_texts.py score   拿 parts.json 里存着的框重新判一遍，打出成绩、写回去。改了规矩以后跑它，不用重新认字

片子有两批：
- 海报：场景评测的 36 张促销海报，每张做成 2 秒慢推近的一段，每条片子放 3 张题目和型号都不同的，一共 12 条。
  答案是 docs/benchmark/scoreboard.json 里复核过的「文字」一项。没拿来定过规矩，成绩看它。
- 真视频：data/files 里 7 条，按 (1,2,3)、(2,3,4)…… 接成 7 条片子，每条在开头、中间、结尾各出现一次。该有的字是字号阶梯的 7 串加「赤壁」。
  定规矩的时候逐帧看过，只拿来对「从第几秒开始写错」。答案写在下面的 REAL 里。

旧做法一起量：整条片子评一次（页面上的「评测」），哪串字没过线，它「第一次写错」的那一秒落在哪一段，就当它说该换那一段。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.benchmark.score import luck  # noqa: E402
from app.benchmark.store import load_prompts, load_scoreboard  # noqa: E402
from app.config import PROJECT_ROOT, load_settings  # noqa: E402
from app.evaluation.media import Clip, pick_evenly, read_clip, read_image, resize_to_side  # noqa: E402
from app.evaluation.text import OcrBox, build_rapidocr_engine, check_part, measure_text, read_part  # noqa: E402
from app.evaluation.thresholds import load_rules  # noqa: E402
from app.storyboard.film import PLAIN_CODECS, assemble, split_at_cuts  # noqa: E402
from scripts.make_text_test_clips import FPS, FRAME_COUNT, write_video, zoom  # noqa: E402

READINGS = PROJECT_ROOT / "docs" / "text_ladder" / "parts.json"
REAL_TEXTS = ["净白洗衣液", "深层去渍配方", "天然植物萃取", "一瓶可洗六十次", "请放在儿童拿不到的地方", "今天的衣服真干净", "广告画面仅供参考", "赤壁"]
# 文件名开头 → （该不该换，眼睛看到的，哪串字从第几秒开始写错；说得准的才写）
REAL = {
    "1b05aa54": (False, "画面里没有字", {}),
    "91f98463": (True, "镜头不动。底下那行字幕第 78 帧起换成了「田拉…新手推库」", {"今天的衣服真干净": 2.6}),
    "2cb696e2": (False, "木牌上的「赤壁」一直是对的", {}),
    "785b9ea6": (False, "画面里没有字", {}),
    "9eff3cd0": (True, "镜头环绕。白板淡掉，另立了一块牌子，小字重写成了乱码", {}),
    "ec3794cd": (False, "木牌上竖着写的「赤壁」一直是对的", {}),
    "ef4201a3": (False, "画面里没有字，中途自己切过一次镜头", {}),
}
POSTER_SIDE = 1280
WRITING = ("char_accuracy", "number_rate", "missing_rate")  # 「写对没有」看这三条线


def real_films(files: Path) -> list[dict]:
    paths = {name: next(files.glob(f"{name}*.mp4")) for name in REAL}
    names = list(REAL)
    return [
        {"set": "真视频", "expected": REAL_TEXTS, "members": [{"name": name, "bad": REAL[name][0], "path": paths[name]} for name in (names * 2)[start:start + 3]]}
        for start in range(len(names))
    ]


def poster_films(files: Path, samples: dict, folder: Path) -> list[dict]:
    """第 p 道题配第 p + 错位 个型号：同一条片子里题目和型号都不重样，36 张各用一次。"""
    board, questions = load_scoreboard(), load_prompts()["scenes"]["promo_poster"]
    right = {(row["prompt_id"], row["model"]): row["dimensions"]["text"] for row in board["details"] if row["scene"] == "promo_poster"}
    picture = {(item["prompt_id"], item["model"]): files / item["file"] for item in samples.values() if item["scene"] == "promo_poster"}
    films = []
    for shift in range(len(board["models"])):
        for chosen in ((0, 2, 4), (1, 3, 5)):
            members, expected = [], []
            for number in chosen:
                key = (questions[number]["id"], board["models"][(number + shift) % len(board["models"])])
                frame = resize_to_side(read_image(picture[key]), POSTER_SIDE)
                frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]
                path = folder / f"{'_'.join(key)}.mp4"
                write_video(path, [zoom(frame, step / (FRAME_COUNT - 1)) for step in range(FRAME_COUNT)])
                members.append({"name": "/".join(key), "bad": not right[key], "path": path})
                expected += questions[number]["expected_texts"]
            films.append({"set": "海报", "expected": expected, "members": members})
    return films


def read_film(film: dict, engine, folder: Path) -> dict:
    """接起来、按平台的办法切开、逐段认字；再照旧做法把整条评一次。"""
    whole = folder / "film.mp4"
    fps = assemble([member["path"] for member in film["members"]], whole, PLAIN_CODECS)["fps"]
    seconds, members = 0.0, []
    for member in film["members"]:
        length = read_clip(member["path"], max_frames=2).duration_seconds
        members.append({"name": member["name"], "bad": member["bad"], "start": round(seconds, 2), "end": round(seconds + length, 2)})
        seconds += length
    parts = []
    for shot in split_at_cuts(whole, folder):
        clip, frames = read_part(whole, shot["start_frame"], shot["frames"], fps), []

        def listen(frame):
            boxes = engine(frame)
            frames.append([[box.text, round(box.confidence, 3), [round(value) for corner in box.corners for value in corner]] for box in boxes])
            return boxes

        check_part(clip, film["expected"], listen)
        parts.append({
            "start": shot["start_seconds"], "seconds": shot["seconds"], "fps": clip.fps, "total_frames": clip.total_frames, "size": clip.frames[0].shape[:2],
            "indexes": [clip.frame_indexes[position] for position in pick_evenly(len(clip.frames), len(frames))], "frames": frames,
        })
    targets = measure_text(read_clip(whole), film["expected"], engine)["targets"]
    old = [{key: target[key] for key in ("target", *WRITING, "first_wrong_time")} for target in targets]
    return {"set": film["set"], "expected": film["expected"], "members": members, "parts": parts, "whole_film": old}


def judge_again(part: dict, expected: list[str]) -> dict:
    """拿存下来的框重判一遍，不用再认字。判的时候只用到画面的大小，不看画面。"""
    blank = np.broadcast_to(np.uint8(0), (*part["size"], 3))
    clip = Clip((blank,) * len(part["indexes"]), tuple(part["indexes"]), part["fps"], part["total_frames"], is_video=True)
    readings = iter(part["frames"])
    return check_part(clip, expected, lambda _: [
        OcrBox(text, confidence, tuple(zip(corners[::2], corners[1::2]))) for text, confidence, corners in next(readings)
    ])


def flags_of(film: dict) -> tuple[list[bool], list[bool], list[dict]]:
    """（旧做法说该换的，新做法说该换的，新做法每一段的明细），都按片子里原来的那几段排。"""
    rules = {rule.metric.removeprefix("text.target."): rule for rule in load_rules()}

    def failed(target: dict, key: str) -> bool:
        value, rule = target[key], rules[key]
        return value is not None and (value < rule.line if rule.keep == "at_least" else value > rule.line)

    blamed = [target["first_wrong_time"] for target in film["whole_film"] if any(failed(target, key) for key in WRITING)]
    judged = [(part["start"] + part["seconds"] / 2, judge_again(part, film["expected"])) for part in film["parts"]]
    old, new, details = [], [], []
    for member in film["members"]:
        old.append(any(member["start"] <= time < member["end"] for time in blamed))
        inside = [report for middle, report in judged if member["start"] <= middle < member["end"]]
        texts = [text for report in inside for text in report["texts"]]
        wrong = [text for text in texts if text["wrong_from"] is not None]
        new.append(bool(wrong))
        details.append({"parts": len(inside), "wrong": wrong, "doubtful": [text for text in texts if text["doubt"] and text not in wrong]})
    return old, new, details


def score(films: list[dict]) -> dict:
    summary = {}
    for name in ("真视频", "海报"):
        rows = [(member["bad"], old, new) for film in films if film["set"] == name for member, old, new in zip(film["members"], *flags_of(film)[:2])]
        better = sum(new == bad != old for bad, old, new in rows)
        worse = sum(old == bad != new for bad, old, new in rows)
        summary[name] = {
            "films": sum(film["set"] == name for film in films), "segments": len(rows), "bad": sum(bad for bad, *_ in rows),
            "old": {"found": sum(bad and old for bad, old, _ in rows), "false_alarms": sum(old and not bad for bad, old, _ in rows)},
            "new": {"found": sum(bad and new for bad, _, new in rows), "false_alarms": sum(new and not bad for bad, _, new in rows)},
            "better": better, "worse": worse, "luck": luck(better, worse),
        }
    return summary


def show(films: list[dict]) -> None:
    for name, row in score(films).items():
        good = row["segments"] - row["bad"]
        print(f"{name}：{row['films']} 条片子、{row['segments']} 段，该换的 {row['bad']} 段、不该换的 {good} 段")
        for label, key in (("  整条评一次", "old"), ("  逐段认字  ", "new")):
            print(f"{label}：该换的标出 {row[key]['found']} / {row['bad']}，不该换的误标 {row[key]['false_alarms']} / {good}")
        print(f"  新的比旧的多判对 {row['better']} 段、少判对 {row['worse']} 段，靠运气的可能 {row['luck']}")
    for film in films:
        for member, old, new, detail in zip(film["members"], *flags_of(film)):
            truth = REAL.get(member["name"], (None, "", {}))[2]
            for text in detail["wrong"]:
                known = f"，眼看是第 {truth[text['target']]} 秒" if text["target"] in truth else ""
                print(f"    {member['name']}（{'该换' if member['bad'] else '不该换'}）「{text['target']}」从第 {text['wrong_from']} 秒开始写成「{text['observed']}」{known}")
            for text in detail["doubtful"]:
                print(f"    {member['name']}「{text['target']}」请人看：{text['doubt']}")
            if member["bad"] and not new:
                print(f"    {member['name']}（该换）没标出来")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("read", "score"))
    if parser.parse_args().command == "read":
        settings, engine = load_settings(), build_rapidocr_engine()
        samples = json.loads((settings.data_dir / "benchmark" / "samples.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            films = []
            for film in real_films(settings.files_dir) + poster_films(settings.files_dir, samples, Path(folder)):
                films.append(read_film(film, engine, Path(folder)))
                print(f"{film['set']} {len(films)}：切成 {len(films[-1]['parts'])} 段", flush=True)
    else:
        films = json.loads(READINGS.read_text(encoding="utf-8"))["films"]
    READINGS.write_text(json.dumps({"films": films, "summary": score(films)}, ensure_ascii=False), encoding="utf-8", newline="\n")
    show(json.loads(READINGS.read_text(encoding="utf-8"))["films"])


if __name__ == "__main__":
    main()
