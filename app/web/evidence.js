// 只展示 /api/pipeline/evidence 复算的归档数据。所有题面都以文本渲染。
const evidenceRoot = document.getElementById("evidence");
const evidenceTopics = { intent: "单句意图", videos: "广告写法", picks: "按人群挑片" };
let evidenceTopic = "intent";

function evidenceTable(headers, rows) {
  return el("div", { className: "table-scroll", tabindex: 0 },
    el("table", {},
      el("thead", {}, el("tr", {}, ...headers.map((text) => el("th", { scope: "col", text })))),
      el("tbody", {}, ...rows.map((row) => el("tr", {}, ...row.map((item) =>
        el("td", {}, item)))))));
}

function evidenceMetric(label, value, note) {
  return el("div", { className: "proof-stat" }, el("span", { text: label }), el("strong", { text: value }),
    el("p", { className: "hint", text: note }));
}

function evidenceButtons(group, labels, selected, show) {
  const bar = el("div", { className: "proof-controls", role: "group", "aria-label": group });
  for (const [key, text] of Object.entries(labels)) {
    const button = el("button", { type: "button", text, "aria-pressed": String(key === selected), onclick: () => {
      for (const child of bar.children) child.setAttribute("aria-pressed", String(child === button));
      show(key);
    } });
    bar.append(button);
  }
  return bar;
}

function intentEvidence(data) {
  const [follow, ad] = data.classes;
  return [
    el("div", { className: "proof-metrics" },
      evidenceMetric("DeepSeek 单句分类", `${data.right}/${data.total}`, "答对的句子 ÷ 全部句子"),
      evidenceMetric("该追问时问了几次", `${follow.correct}/${follow.expected}`, "追问召回率，分母是需要先问的句子"),
      evidenceMetric("判作广告的有几次判对", `${ad.correct}/${ad.predicted}`, "广告精确率，分母是被判为广告的句子")),
    el("h3", { text: "从错题判断下一步" }),
    ...data.misses.map((miss) => el("details", {}, el("summary", { text: miss.text }),
      el("p", { text: `存档判断为「${miss.predicted}」，题目标注为「${miss.expected}」。` }))),
    el("p", { className: "hint", text: "点开题目看原判。先区分用户要的成品和题材。这里考的是单句分类，多轮记忆、修改和执行要分别验证。" }),
    el("small", { className: "proof-source", text: "docs/intent/results/deepseek@deepseek-flash+blind.jsonl" }),
  ];
}

function videoEvidence({ model, rows }) {
  const names = { text: "文字", stability: "稳定性", input: "参考图一致性", adherence: "按要求完成", defects: "画面缺陷", quality: "画质" };
  const winners = { line: "短写", detail: "详写", "": "平" };
  const count = (key) => rows.filter((row) => !row[key].length).length;
  const passes = (failures) => el("span", { className: failures.length ? "proof-warn" : "proof-ok",
    text: failures.length ? "未过 · " + failures.map((key) => names[key] || key).join("、") : "通过" });
  const table = el("div", {});
  const draw = (filter) => {
    const subset = rows.filter((row) => filter === "all" ||
      (filter === "change" ? Boolean(row.line.length) !== Boolean(row.detail.length) : row.winner && row[row.winner].length));
    table.replaceChildren(subset.length ? evidenceTable(["题目", "短写", "详写", "盲选更喜欢"],
      subset.map((row) => [`${row.id.split("-").pop()} · ${row.topic}`, passes(row.line), passes(row.detail), winners[row.winner]]))
      : el("p", { className: "hint", text: "没有符合条件的对照题" }));
  };
  draw("all");
  return [
    el("div", { className: "proof-metrics" },
      evidenceMetric("短写可用", `${count("line")}/${rows.length}`, "同一首帧、同一种子"),
      evidenceMetric("详写可用", `${count("detail")}/${rows.length}`, "每题每种写法各一条"),
      evidenceMetric("仅详写通过", rows.filter((row) => row.line.length && !row.detail.length).length, "仅计从未过变成通过的题")),
    evidenceButtons("筛选广告对照", { all: "全部题目", change: "合格结果不同", missed: "盲选赢了仍未过" }, "all", draw), table,
    el("p", { className: "hint", text: `本组模型为 ${model}。盲选比较哪条相对更好，能否交付看必过项。结果仅涵盖这组写法，不含跨模型排名或成交数据。` }),
    el("small", { className: "proof-source", text: "docs/benchmark/video_writing.json" }),
  ];
}

function pickEvidence({ rows }) {
  const view = el("div", {});
  const methods = { ours: "分步挑选", told: "给人群直接挑", blind: "不提供人群", quality: "只看画质" };
  const roles = { a: "为第一群设计", b: "为第二群设计", weak: "卖点较弱", off: "其他卖点", typo: "文字有误" };
  const draw = (kind) => {
    const group = rows.filter((row) => kind === "all" || row.kind === kind);
    const errors = group.filter((row) => row.ours !== row.expected);
    const totals = Object.entries(methods).map(([method, name]) => {
      const right = group.filter((row) => row[method] === row.expected).length;
      return [name, `${right}/${group.length}`, group.length ? (100 * right / group.length).toFixed(1) + "%" : "—"];
    });
    view.replaceChildren(evidenceTable(["选择方式", "选对 / 总题数", "与预设答案相同"], totals),
      el("h3", { text: "分步挑选的错例" }),
      ...errors.map((row) => el("details", {}, el("summary", { text: row.product + " · " + row.who }),
        el("p", { text: `目标候选为「${roles[row.expected]}」，分步法选了「${roles[row.ours]}」。给人群直接挑选了「${roles[row.told]}」。` }))));
  };
  draw("all");
  return [
    el("p", { className: "hint", text: "每件商品有五条候选，针对两群人各选一次。只统计正式卷，同一商品的两题共用素材。成绩衡量与预设受众的匹配，不代表真实订单。" }),
    evidenceButtons("选择素材类别", { all: "全部素材", video: "仅视频", image: "仅图片" }, "all", draw), view,
    el("small", { className: "proof-source", text: "docs/creative/answers.json · exam" }),
  ];
}

function renderEvidence(data) {
  const view = el("div", { className: "proof-body" });
  const switchTo = (key) => {
    evidenceTopic = key;
    const render = { intent: intentEvidence, videos: videoEvidence, picks: pickEvidence }[key];
    if (render && data[key]) view.replaceChildren(...render(data[key]));
    else view.replaceChildren(el("p", { className: "hint", text: "这项实验的题目与答卷未能完整核对，暂不显示分数。" }));
  };
  const buttons = evidenceButtons("切换历史实验", evidenceTopics, evidenceTopic, switchTo);
  evidenceRoot.replaceChildren(buttons, view);
  switchTo(evidenceTopic);
}

async function refreshEvidence() {
  try {
    const response = await fetch("/api/pipeline/evidence");
    if (!response.ok) throw new Error();
    renderEvidence(await response.json());
  } catch {
    evidenceRoot.replaceChildren(el("p", { className: "hint", text: "暂时读不到实验明细。请核对本机服务版本，启动新版后刷新。" }));
  }
}
refreshEvidence();
