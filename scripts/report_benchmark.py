"""把 docs/benchmark/scoreboard.json 写成 docs/benchmark/README.md。表里的数全从成绩文件来，不手抄。

    python scripts/report_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.benchmark.score import START_MIDDLE, START_SPREAD, START_WORTH, estimate
from app.benchmark.store import DOCS, load_prompts, load_scoreboard
from app.evaluation.summary import DIMENSION_LABELS
from app.intent.catalog import FILM_IDS
from app.intent.scenes import BY_ID as SCENE_BY_ID
from scripts.run_video_benchmark import LONG_ENOUGH

NAMES = {
    "siliconflow-kolors": "Kolors", "siliconflow-z-image-turbo": "Z-Image-Turbo", "bailian-qwen-image-2": "千问 qwen-image-2.0",
    "bailian-wan27-image": "万相 wan2.7-image", "openai-gpt-image-2-low": "GPT Image 2 低档", "openai-gpt-image-2-medium": "GPT Image 2 中档",
    "bailian-wan3-video": "万相 3.0", "bailian-happywan": "HappyWan", "siliconflow-minimax-h3": "MiniMax H3",
    "libtv-kling-4-5": "可灵 4.5 Preview", "libtv-wan-3": "万相 3.0", "libtv-happywan": "HappyWan", "libtv-minimax-h3": "MiniMax H3",
}
CHECKS = ("text", "defects", "adherence", "input", "stability", "quality")  # 表里按这个先后列，叫法和页面用同一套

FILM_SCENES = {scene.id for scene in SCENE_BY_ID.values() if set(scene.intents) & set(FILM_IDS)}  # 成片先出分镜图再出视频，这里考的是前一步

INTRO = """# 按业务场景评测生图型号

公开榜单说的是「大家更爱看谁出的图」，不分场景。做促销海报怕字写错，做短剧分镜怕人画坏，最在意的不一样，合适的型号也不一样。
所以每个场景出一套题，几个型号都答同一套，看各自有几成能直接用。选型号时，测过的场景只在测过的型号里选，公开资料只用来定个起点。

## 怎么评的

1. **出题。** 每个场景 6 道，简单、中等、困难各 2 道。提示词从公开的优秀案例反推：把画面拆成主体、动作、场景、构图、光线、风格、图上的字，再合成一段话，
   品牌、片名、人物身份都换掉。每道题配 4 个是非题当检查单，记下案例地址。题目在 [prompts.json](prompts.json)，出图之前就冻结。
2. **出图。** {models} 个型号各答一遍，每题一张，用同一个 seed（接口不收 seed 的除外），画幅取各型号最接近题目要求的一档。第一次成功返回的就是成绩，不挑片。
3. **打分。** 看图模型（{judge}，不在被考的型号里）把每张图看三遍：照检查单一条一条答，看有没有画坏，把图上的字抄下来，每一条取多数。认字程序在本机另读一遍。
   每张图由大模型再复看一遍；裁判说画坏了的、三遍说法不一样的、两种认字对不上的，放大原图看，改判的写明理由。
4. **能直接用** ＝ 这个场景必须过的几项都过：海报的字一个都不能错；没有画坏；检查单至少对上七成五。
5. **两两盲比。** 每个型号和基准型号（测之前平台在这个场景会选的那个）比同一道题，不告诉裁判是谁出的，左右各换一次，两次都选同一张才算赢。
   GSB ＝（更好 − 更差）÷ 总数，0 是打平。后面的「像不像运气」是符号检验：假设两边一样好，靠运气也能赢到这么悬殊的概率，小于 0.05 才像真有差别。
"""
VIDEO_INTRO = """出视频单独考。每道题先用 GPT Image 2 低档画一张首帧，几个型号都从这张首帧开始动，各出一段 {seconds} 秒，要做的动作也一样，比的是谁动得好。接口收 seed 的用同一个。
题目在 [video_prompts.json](video_prompts.json)，每道题另有一份写足细节的长提示词，在 [video_prompts](video_prompts) 文件夹里。{prompts}
看图模型看的是从视频里均匀抽的 6 帧，照检查单答三遍，每一帧上的字各抄一遍；本机另外量前后稳不稳、第一帧像不像给它的图、字对不对。
能直接用 ＝ 五项都过：字从头到尾都对、没画坏、检查单四条至少对上三条、和首帧对得上、前后稳定。
"""
OUTRO = """## 成绩怎么用到选型号上

估计可用率 ＝（{worth} × 起点 ＋ 能用的张数）÷（{worth} ＋ 测的张数）。起点来自公开资料，最好的给 0.6，最差的给 0.4。
测 {worth} 张时自己的成绩和公开资料各占一半，测得越多，自己的成绩越重。差不到 5 个百分点，或者能用的张数和最高的那个一样多，就当一样好，选便宜的。
没在这个场景测过的型号，名声再好也不参加比较。测过的最好也不到一半能用时，照样选其中最好的，理由里会写明「测过的几个都不理想」。

{example}

## 人来盲评

页面「评测中心」的「场景评测」卡片上有「盲评」按钮：同一道题两张图摆在一起，不写是谁出的，点哪边更能直接用。没有线上流量做 AB 实验时，用它代替。
结果在表里「人盲评」那一列，和看图模型的盲比放在一起，两边说得一不一样一眼看得出来。

## 人标二十张，考裁判

打分的是大模型，它自己也要考。从这一轮的图里抽二十张：裁判说能用的、说不能用的各十张，好的坏的混在一起，每次抽出来都是同一批。
在创作台的「生成记录」里给这二十张点「人工判定」，标准就一句：能不能直接拿去用。标完跑 `python scripts/run_benchmark.py people`，
它数裁判和人说得一样的有几张；不一样的再分两种：坏的放过去了，还是好的冤枉了。

## 怎么重跑

先把平台启动起来，再依次执行：

```
python scripts/run_benchmark.py generate --budget 12    出图，超过这个数就不开始
python scripts/run_benchmark.py review                  照检查单打分
python scripts/run_benchmark.py compare                 两两盲比
python scripts/run_benchmark.py publish                 汇总成绩和对比图
python scripts/run_benchmark.py people                  人标过二十张以后，数裁判和人对上几张
python scripts/report_benchmark.py                      写这份说明
```

出过的图、打过的分都存着，重跑不会重复收费。换题要升 `prompts.json` 里的版本号，照旧题出的图不会混进新成绩，改过的题会重新出图。
"""


def percent(value: float) -> str:
    return f"{value:.0%}"


def scene_section(board: dict, prompts: dict, scene_id: str, models, video: bool = False) -> str:
    scene, unit = SCENE_BY_ID[scene_id], "段" if video else "张"
    rows = [row for row in board["rows"] if row["scene"] == scene_id and (row["capability"] == "i2v") == video]
    duels = {row["model"]: row for row in board["judge"] if row["scene"] == scene_id and (row.get("capability") == "i2v") == video}
    checks = [key for key in CHECKS if any(key in row["dimensions"] for row in rows)]
    paid_in, name, digits = ("credits", "积分", 0) if any("credits_each" in row for row in rows) else ("yuan", "元", 2)  # LibTV 的型号按积分收
    head = ["型号", "能直接用", "95% 把握范围", *(DIMENSION_LABELS[key] for key in checks), f"每{unit}（{name}）", f"一{unit}能用的（{name}）", f"每{unit}等（秒）", "和基准盲比", "像不像运气"]
    lines = [f"### {scene.label}{'（考的是它的分镜图）' if scene_id in FILM_SCENES and not video else ''}", "", f"最在意：{scene.cares}。", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        duel = duels.get(row["model"])
        low, high = row["usable_range"]
        cells = [NAMES.get(row["model"], row["model"]), f"**{row['usable']} / {row['samples']}**", f"{percent(low)} 到 {percent(high)}"]
        for key in checks:
            counted = row["dimensions"].get(key)
            cells.append(f"{counted['passed']}/{counted['checked']}" if counted else "—")
        cells += ["—" if price is None else f"{price:.{digits}f}" for price in (row[f"{paid_in}_each"], row[f"{paid_in}_per_usable"])]
        cells.append(f"{row['seconds_each']:.0f}")
        if duel:
            cells += [f"{duel['gsb']:+.2f}（{duel['good']} 好 {duel['same']} 平 {duel['bad']} 差）", "—" if duel["luck"] is None else f"p = {duel['luck']}"]
        else:  # 没比过的不一定是基准：有的型号一段都没出成，没东西拿来比
            cells += ["基准" if board["baselines"].get(scene_id) == row["model"] else "—", "—"]
        lines.append("| " + " | ".join(cells) + " |")
    order = "、".join(NAMES.get(model, model) for model in models)
    questions = "\n".join(f"{number}. {item['topic']}（{item['level']}）：[案例]({item['source_url']})" for number, item in enumerate(prompts["scenes"][scene_id], start=1))
    each = "每格是先后 6 帧，" if video else ""
    lines += ["", f"对比图一行一道题，从左到右是 {order}。{each}绿框能直接用，红框不能。", "", f"![{scene.label}]({scene_id}.jpg)", "", "题目：", "", questions, ""]
    return "\n".join(lines)


def prompts_sent(video: dict) -> str:
    """哪几个型号交的是长提示词，哪几个只收得下短的。"""
    long = [NAMES[model] for model, count in video["characters"].items() if count >= LONG_ENOUGH]
    short = [f"{NAMES[model]} 收不下那么长，交的是其中自成一份的前半部分（最长 {count:,} 字）" for model, count in video["characters"].items() if count < LONG_ENOUGH]
    parts = [f"{'、'.join(long)} 交的是全文。" if long else "", f"{'；'.join(short)}。" if short else ""]
    return "".join(parts)


def worked_example(board: dict) -> str:
    row = max((row for row in board["rows"] if row["capability"] != "i2v"), key=lambda item: (item["usable_rate"], -(item["yuan_each"] or 0.0)))
    start = START_MIDDLE + START_SPREAD  # 举的是起点最高的那一个：公开资料里它的分最高
    rate = estimate(start, row["usable"], row["samples"])
    return (
        f"例子：{NAMES.get(row['model'], row['model'])} 在「{SCENE_BY_ID[row['scene']].label}」测了 {row['samples']} 张，{row['usable']} 张能用，公开资料里它的分最高，起点 {start}，"
        f"估计可用率 ＝（{START_WORTH} × {start} ＋ {row['usable']}）÷（{START_WORTH} ＋ {row['samples']}）＝ {percent(rate)}。"
    )


def main() -> None:
    board, prompts = load_scoreboard(), load_prompts()
    parts = [
        INTRO.format(models=len(board["models"]), judge=board["judge_model"]),
        f"## 成绩（{board['updated']}，题目 {board['version']}）\n",
        *(scene_section(board, prompts, scene_id, board["models"]) for scene_id in prompts["scenes"]),
        (DOCS / "findings.md").read_text(encoding="utf-8"),
        OUTRO.format(worth=START_WORTH, example=worked_example(board)),
        f"这一轮出图按价目表约 {board['yuan']:.2f} 元，裁判约 {board['judge_usd']:.2f} 美元。\n",
    ]
    if video := board.get("video"):
        bank = load_prompts(DOCS / "video_prompts.json")
        parts[2 + len(prompts["scenes"]):2 + len(prompts["scenes"])] = [
            f"## 视频型号的成绩（{video['updated']}，题目 {video['version']}）\n", VIDEO_INTRO.format(seconds=video["seconds"], prompts=prompts_sent(video)),
            *(scene_section(board, bank, scene_id, video["models"], video=True) for scene_id in bank["scenes"]),
            f"这一轮出视频按价目表约 {video['yuan']:.2f} 元，首帧约 {video['frames_yuan']:.2f} 元，裁判约 {video['judge_usd']:.2f} 美元。\n",
        ]
    (DOCS / "README.md").write_text("\n".join(part for part in parts if part), encoding="utf-8", newline="\n")
    print("写好了", DOCS / "README.md")


if __name__ == "__main__":
    main()
