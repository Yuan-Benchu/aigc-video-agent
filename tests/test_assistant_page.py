"""创作助手页面上几件不开浏览器也能查的事。真浏览器里的走查在 scripts/smoke_assistant.py，这里对它存下来的结果。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import Counter

import pytest

from tests.test_intent import PROJECT_ROOT

WEB = PROJECT_ROOT / "app" / "web"

# 在 node 里跑 talk.js：页面上的东西全用假的顶着（要什么有什么，什么也不做），只看交出去了什么
PAGE = """
const vm = require("vm"), fs = require("fs");
const stub = () => new Proxy(function () {}, {
  get: (kept, key) => (key in kept ? kept[key] : (kept[key] = key === Symbol.toPrimitive ? () => "" : stub())),
  set: (kept, key, value) => { kept[key] = value; return true; },
  apply: () => stub(),
});
const storage = () => { const kept = {}; return { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; } }; };
const sent = [];
let answers = true;
const page = {
  console, setTimeout, clearTimeout, crypto, localStorage: storage(), sessionStorage: storage(), saving: Promise.resolve(), papers: new Map(),
  shownPaper: "", cameFrom: "", usedPlans: new Set(), planCards: [],
  document: { getElementById: () => stub(), querySelector: () => stub(), querySelectorAll: () => [] },
  BroadcastChannel: class { addEventListener() {} postMessage() {} }, ResizeObserver: class { observe() {} }, EventSource: class { close() {} addEventListener() {} },
  addEventListener() {}, el: () => stub(), formBody: (fields) => fields, closeCell() {}, updatePlanCards() {}, drawPaperBar() {}, clearPapers() {},
  fetch: async (path, options) => {
    if (path.endsWith("/say")) sent.push(options.body.request_id);
    if (path.endsWith("/say") && !answers) throw new Error("断了");
    return { ok: true, json: async () => ({ minds: [], libraries: [], items: [], conversations: [] }) };
  },
};
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), page);
const run = (code) => vm.runInContext(code, page);
(async () => {
  await run("conversationReady");
  const say = (text) => run(`say(${JSON.stringify(text)}, { quote: null }).then((ok) => { setBusy(false); return ok; })`);
  const said = [];
  answers = false; said.push(await say("画一只猫"), await say("画一只猫"));
  answers = true; said.push(await say("画一只猫"), await say("画一只猫"));
  answers = false; said.push(await say("画一只狗"));
  run(`drawItems([{ n: 1, type: "?", request_id: ${JSON.stringify(sent[4])} }, { n: 1 }, { n: 2, type: "?" }])`);
  answers = true; said.push(await say("画一只狗"));
  const same = page.localStorage.getItem("conversation-id") === page.sessionStorage.getItem("conversation-id");
  console.log(JSON.stringify({ said, sent, drawn: run("drawnCount"), same }));
})();
"""


@pytest.mark.skipif(not shutil.which("node"), reason="这台电脑没装 node")
def test_the_page_reuses_the_request_id_until_it_hears_back():
    run = subprocess.run(["node", "-e", PAGE, str(WEB / "talk.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert run.returncode == 0, run.stderr
    seen = json.loads(run.stdout)
    first, second, third, fourth, dog, dog_again = seen["sent"]
    assert seen["said"] == [False, False, True, True, False, True] and seen["same"]
    assert first == second == third != fourth  # 没等到回音的，照原样再发是同一个编号；收到了以后再说同样的话，是新的一句
    assert dog != dog_again  # 没等到回音，可是记录里看见它了，说明后端收到过
    assert seen["drawn"] == 2


def test_what_was_said_is_never_put_on_the_page_as_html():
    for name in ("index.html", "ui.js", "talk.js", "papers.js", "plan.js", "studio.js"):
        source = (WEB / name).read_text(encoding="utf-8")
        assert not any(danger in source for danger in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")), name


def test_the_page_loads_the_assistant_scripts_after_what_they_use():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    order = ["ui.js", "tasks.js", "storyboard.js", "form.js", "connect.js", "plan.js", "papers.js", "talk.js", "studio.js"]
    at = [page.index(f'src="{name}"') for name in order]
    assert at == sorted(at) and "ask.js" not in page and "conversation.js" not in page


def test_the_saved_walk_loses_nothing_and_asks_nothing_twice():
    """每种断法要真浏览器才走得了（scripts/smoke_assistant.py --save），这里对它存下来的结果。"""
    saved = json.loads((PROJECT_ROOT / "docs" / "assistant" / "interruptions.json").read_text(encoding="utf-8"))
    broken = [row for row in saved if "rows" in row]
    assert len(broken) == 7
    for row in broken:
        stopped, killed = "停下" in row["case"], "杀掉" in row["case"]
        assert (row["said"], row["papers"], row["rows"]) == ((1, 0, 0) if stopped else (1, 1, 8)), row["case"]
        assert row["asked"] == row["asked_if_nothing_broke"] + killed, row["case"]  # 平台被杀掉时那次没有回音，只好再写一遍


def test_no_two_page_scripts_declare_the_same_name():
    """脚本都在一个全局里，后加载的同名函数会悄悄盖掉前一个：稿纸的核对曾经盖掉了任务列表里的那个。"""
    page = (WEB / "index.html").read_text(encoding="utf-8")
    names = [name for script in re.findall(r'src="([\w.]+\.js)"', page)
             for name in re.findall(r"^(?:async )?(?:function|const|let) (\w+)", (WEB / script).read_text(encoding="utf-8"), re.MULTILINE)]
    assert not [name for name, times in Counter(names).items() if times > 1]
