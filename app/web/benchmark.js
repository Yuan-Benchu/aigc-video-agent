// 场景评测：每个业务场景一套题，几个型号都跑，看各自有几成能直接用。
// 盲评：同一道题两个型号各出的一张摆在一起，不写是谁出的，人只说哪边好。
// 用到的接口：GET /api/benchmark   GET /api/benchmark/pair   POST /api/benchmark/votes

const benchmarkBox = document.getElementById("benchmark");
const voteButton = document.getElementById("benchmark-vote");
// 和下面「模型成绩表」用同一套名字。接口给了 dimension_labels 就用它的
const DIMENSION_NAMES = { text: "文字", adherence: "照提示词做", defects: "画坏没有", quality: "画质", input: "和输入图", stability: "前后稳定", shape: "形状" };

function money(value) {
  if (value === null || value === undefined) return "—";
  return value === 0 ? "免费" : `${value.toFixed(2)} 元`;
}

// 按积分收的写积分，按元收的写元，两样不折算。what 是 each（出一段）或 per_usable（换来一段能用的）
function cost(row, what) {
  const credits = row[`credits_${what}`];
  return credits ? `${Math.round(credits)} 积分` : money(row[`yuan_${what}`]);
}

// 比基准好几张、差几张。后面跟一句像不像运气，免得把三比零当成定论
function versus(row) {
  if (!row) return el("td", { className: "none", text: "—" });
  const lucky = typeof row.luck !== "number" ? "" : row.luck < 0.05 ? "差别不像运气" : "差别可能是运气";
  return el("td", {}, el("strong", { text: `${row.gsb > 0 ? "+" : ""}${row.gsb.toFixed(2)}` }),
    el("span", { className: "hint", text: [`${row.good} 好 ${row.same} 平 ${row.bad} 差`, lucky].filter(Boolean).join("，") }));
}

function passedCell(counted) {
  if (!counted) return el("td", { className: "none", text: "—" });
  return el("td", { className: counted.passed < counted.checked ? "bad" : "", text: `${counted.passed}/${counted.checked}` });
}

// 有哪几列由成绩定：查过几个方面就列几个，这个场景必须过的排在前面
function sceneColumns(scene, names) {
  const checked = [...new Set([...scene.must_pass, ...scene.rows.flatMap((row) => Object.keys(row.dimensions))])]
    .filter((key) => scene.rows.some((row) => row.dimensions[key]));
  const unit = scene.rows[0].capability.endsWith("v") ? "段" : "张"; // 视频论段，图论张
  const against = (list) => (row) => (row.label === scene.baseline
    ? el("td", { className: "none", text: "基准" }) : versus((list || []).find((item) => item.model === row.model)));
  return [
    ["型号", (row) => el("td", { title: row.label, text: row.label.split("（")[0] })],
    ["能直接用", (row) => el("td", {}, el("strong", { text: `${row.usable}/${row.samples}` }))],
    ...checked.map((key) => [names[key] || DIMENSION_NAMES[key] || key, (row) => passedCell(row.dimensions[key])]),
    [`每${unit}`, (row) => el("td", { text: cost(row, "each") })],
    [`一${unit}能用的`, (row) => el("td", { text: cost(row, "per_usable") })],
    ["裁判盲比", against(scene.judge)],
    ["人盲评", against(scene.people)],
  ];
}

function sceneBlock(scene, names = {}) {
  const columns = sceneColumns(scene, names);
  const head = el("tr", {}, ...columns.map(([text]) => el("th", { text })));
  const rows = scene.rows.map((row) => el("tr", {}, ...columns.map(([, cell]) => cell(row))));
  return el("section", { className: "scene" },
    el("h3", { text: scene.label }), el("p", { className: "hint", text: `最在意：${scene.cares}。${scene.prompts} 道题，每个型号都答同一套。` }),
    el("div", { className: "table-scroll" }, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows))));
}

async function refreshBenchmark() {
  try {
    const benchmark = await (await fetch("/api/benchmark")).json();
    const left = benchmark.pairs - benchmark.voted;
    voteButton.hidden = !benchmark.pairs;
    voteButton.disabled = !left;
    voteButton.textContent = left ? `盲评（还有 ${left} 对）` : "盲评完了";
    benchmarkBox.replaceChildren(...(benchmark.scenes.length
      ? benchmark.scenes.map((scene) => sceneBlock(scene, benchmark.dimension_labels))
      : [el("p", { className: "empty", text: "还没有场景成绩。" })]));
  } catch {
    benchmarkBox.replaceChildren(el("p", { className: "task-error", text: "场景成绩读不出来，点「刷新」再试。" }));
  }
}

// 一对接一对地评，关掉窗口就停，下次接着评
voteButton.addEventListener("click", async () => {
  const body = el("div", { className: "vote" });
  const dialog = el("dialog", { className: "dialog vote-dialog", "aria-label": "盲评" }, body);
  dialog.addEventListener("close", () => { dialog.remove(); refreshBenchmark(); }, { once: true });
  const close = (text) => el("button", { type: "button", text, onclick: () => dialog.close() });

  // 接口报错、断网都到这里：不成就回 null，窗口里的按钮照样能点
  async function call(path, options) {
    try {
      const response = await fetch(path, options);
      return response.ok ? await response.json() : null;
    } catch { return null; }
  }

  async function next() {
    const answer = await call("/api/benchmark/pair");
    if (answer) return show(answer);
    body.replaceChildren(el("h2", { text: "盲评" }), el("p", { className: "task-error", role: "alert", text: "题目没取到。" }),
      el("div", { className: "dialog-actions" }, el("button", { className: "primary", type: "button", text: "再试一次", onclick: next }), close("关闭")));
  }

  function show({ pair, total, done }) {
    if (!pair) {
      body.replaceChildren(el("h2", { text: "都评完了" }), el("p", { text: `一共 ${total} 对，结果在「人盲评」那一列。` }), el("div", { className: "dialog-actions" }, close("好")));
      return;
    }
    const problem = el("p", { className: "task-error", role: "alert" });
    const buttons = [["left", "左边好"], ["same", "差不多"], ["right", "右边好"]].map(([choice, text]) =>
      el("button", { type: "button", text, onclick: async ({ currentTarget: pressed }) => {
        problem.textContent = "";
        for (const button of buttons) button.disabled = true;
        const form = new FormData();
        form.append("number", pair.number);
        form.append("choice", choice);
        const answer = await call("/api/benchmark/votes", { method: "POST", body: form });
        if (answer) {
          show(answer);
          body.querySelectorAll(".vote-actions button")[buttons.indexOf(pressed)]?.focus(); // 用键盘评的，接着按就行
          return;
        }
        for (const button of buttons) button.disabled = false;
        problem.textContent = "这一票没记上，再点一次。";
        pressed.focus();
      } }));
    body.replaceChildren(
      el("h2", { text: `${pair.scene_label}，哪边更能直接用？` }),
      el("p", { className: "hint", text: `第 ${done + 1} 对，共 ${total} 对。最在意：${pair.cares}。` }),
      el("div", { className: "vote-sides" },
        ...[["左边", pair.left], ["右边", pair.right]].map(([side, url]) => el("a", { href: url, target: "_blank", title: "点开看原图" }, el("img", { src: url, alt: `${side}的图` })))),
      el("details", {}, el("summary", { text: "看题目" }), el("p", { className: "draft-text", text: pair.prompt })),
      el("div", { className: "vote-actions" }, ...buttons, close("先到这")), problem);
  }

  document.body.append(dialog);
  dialog.showModal();
  next();
});
refreshBenchmark();
