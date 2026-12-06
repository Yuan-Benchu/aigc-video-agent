// 评测：点「评测」→ 选要查什么 → 后端打分 → 任务卡片上出一排「方面」，展开能看每条线。
// 用到的接口：
//   GET  /api/evaluations               以前评过的全部结果（刷新页面后还在）
//   GET  /api/evaluations/model-judge   看图模型能不能用、问一次要调几回
//   POST /api/tasks/{id}/evaluation     评一条

const evaluationReports = new Map(); // 任务号 → 评测结果
const evaluationErrors = new Map(); // 任务号 → 出错说明
const evaluationBusy = new Set(); // 正在评测的任务号
const openChecks = new Set(); // 明细展开着的任务号，列表重画后还要保持展开
let dimensions = []; // 评测分哪几个方面：[{key, label}]
let modelJudge = { available: false, calls: 2 };

async function loadEvaluations() {
  const [stored, judge] = await Promise.all([
    fetch("/api/evaluations").then((response) => response.json()),
    fetch("/api/evaluations/model-judge").then((response) => response.json()),
  ]);
  dimensions = stored.dimensions;
  modelJudge = judge;
  for (const [taskId, report] of Object.entries(stored.evaluations)) evaluationReports.set(taskId, report);
}

function renderEvaluationButton(task, redraw) {
  const busy = evaluationBusy.has(task.id);
  const label = busy ? "评测中…" : evaluationReports.has(task.id) ? "重新评测" : "评测";
  return el("button", { type: "button", text: label, disabled: busy, onclick: () => runEvaluation(task, redraw) });
}

// 问清楚这次要查什么。认字和画质在本机算，每次都查；看图模型要调接口，勾了才查。
function askWhatToCheck(task) {
  const isVideo = task.capability.endsWith("v");
  const expected = el("input", { type: "text", id: "ask-expected", placeholder: "比如：赤壁，周瑜" });
  const rigid = checkbox("主体是商品、招牌这类硬东西（多查一条：形状有没有变）");
  const judge = checkbox(
    modelJudge.available
      ? `让看图模型判：照没照提示词做、有没有画坏（调 ${modelJudge.calls} 次接口，一次几厘钱）`
      : "让看图模型判：照没照提示词做、有没有画坏（要先在 .env 里填硅基流动的密钥）",
    { disabled: !modelJudge.available },
  );
  const questions = el("textarea", { id: "ask-questions", rows: 3, placeholder: "比如：人物是不是穿白袍\n背景是不是江面" });
  const questionsField = el("div", { className: "field", hidden: true },
    el("label", { for: "ask-questions", text: "还想逐条问的问题，一行一条（可以不填，每多一条多调 1 次）" }), questions);
  judge.box.addEventListener("change", () => { questionsField.hidden = !judge.box.checked; });

  const body = [
    el("p", { className: "hint", text: "画质、前后稳定、和输入图的关系，每次都会查，不用选。" }),
    el("div", { className: "field" },
      el("label", { for: "ask-expected", text: "画面里应该出现的字（多串用逗号隔开；没有字就留空）" }), expected),
    isVideo ? rigid.label : null,
    judge.label,
    questionsField,
  ];
  setTimeout(() => expected.focus());
  return openDialog({
    title: "评测这条结果",
    body,
    confirmLabel: "开始评测",
    read: () => ({
      expected: expected.value,
      rigid: rigid.box.checked,
      askModel: judge.box.checked,
      questions: judge.box.checked ? questions.value : "",
    }),
  });
}

async function runEvaluation(task, redraw) {
  const answer = await askWhatToCheck(task);
  if (answer === null) return; // 点了取消
  const body = new FormData();
  body.append("expected_text", answer.expected);
  body.append("rigid_subject", answer.rigid);
  body.append("ask_model", answer.askModel);
  body.append("checklist", answer.questions);
  evaluationBusy.add(task.id);
  evaluationErrors.delete(task.id);
  redraw();
  try {
    const response = await fetch(`/api/tasks/${task.id}/evaluation`, { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "评测失败");
    evaluationReports.set(task.id, payload.evaluation);
  } catch (error) {
    evaluationErrors.set(task.id, error.message);
  } finally {
    evaluationBusy.delete(task.id);
    redraw();
    refreshSummary(); // 成绩表跟着多一条
  }
}

// 一排方面：每个方面只说一个结论（过 / 不过 / 没查），和成绩表的列是同一套。
function renderDimensions(taskId) {
  const report = evaluationReports.get(taskId);
  if (!report) return null;
  const passed = new Map();
  for (const check of report.checks) {
    passed.set(check.dimension, (passed.get(check.dimension) ?? true) && check.passed);
  }
  const checked = dimensions.filter((dimension) => passed.has(dimension.key)).map((dimension) => {
    const ok = passed.get(dimension.key);
    return el("span", { className: `dimension ${ok ? "ok" : "bad"}` }, dimension.label, el("b", { text: ok ? "过" : "不过" }));
  });
  // 没查的方面不画成格子，只在后面用小字提一句：没查和没过是两回事，也不该抢眼
  const skipped = dimensions.filter((dimension) => !passed.has(dimension.key)).map((dimension) => dimension.label);
  const note = skipped.length ? el("span", { className: "dimensions-skipped", text: `没查：${skipped.join("、")}` }) : null;
  return el("div", { className: "dimensions", "aria-label": "评测结果" }, ...checked, note);
}

// 明细：每条线量出来是多少、线在哪儿。按方面分组，默认收起；有没过的就默认展开。
function renderChecks(taskId) {
  const problem = evaluationErrors.get(taskId);
  if (problem) return el("p", { className: "task-error task-wide", text: `评测出错：${problem}` });
  const report = evaluationReports.get(taskId);
  if (!report) return null;

  const failed = report.checks.filter((check) => !check.passed).length;
  const summary = el("summary", {
    className: failed ? "bad" : "",
    text: failed ? `${failed} 项没过（共查 ${report.checks.length} 项）` : `${report.checks.length} 项全部过线`,
  });
  const table = el("table", {}, el("tr", {},
    el("th", { text: "查的是什么" }), el("th", { className: "number", text: "量出来" }),
    el("th", { className: "number", text: "及格线" }), el("th", { text: "结论" })));
  for (const dimension of dimensions) {
    const checks = report.checks.filter((check) => check.dimension === dimension.key);
    if (!checks.length) continue;
    table.append(el("tr", {}, el("td", { className: "group", colspan: 4, text: dimension.label })));
    for (const check of checks) {
      table.append(el("tr", { className: check.passed ? "" : "bad" },
        el("td", { text: check.label }),
        el("td", { className: "number", text: check.value }),
        el("td", { className: "number", text: `${check.keep === "at_least" ? "≥" : "≤"} ${check.line}` }),
        el("td", { text: check.passed ? "过" : "不过" })));
    }
  }

  const details = el("details", { className: "checks task-wide", open: failed > 0 || openChecks.has(taskId) },
    summary, el("div", { className: "table-scroll" }, table), ...renderNotes(report));
  details.addEventListener("toggle", () => {
    if (details.open) openChecks.add(taskId); else openChecks.delete(taskId);
  });
  return details;
}

// 表格下面的几行说明：字逐帧读到了什么、看图模型每个问题怎么答的。
function renderNotes(report) {
  const notes = [];
  const text = report.metrics.text;
  for (const target of (text && text.targets) || []) {
    const seen = [...new Set(target.trace.map((step) => step.observed || "（没读到）"))];
    notes.push(`「${target.target}」逐帧读到的是：${seen.join(" → ")}`);
  }
  if (text && text.text_seen && text.text_seen.length) {
    notes.push(`没指定要查的字。画面里读到的字：${text.text_seen.join("、")}`);
  }
  const adherence = report.metrics.adherence;
  for (const item of (adherence && adherence.questions) || []) {
    notes.push(`看图模型：${item.question.split("？")[0]}？回答「${item.yes_rate >= 0.5 ? "是" : "否"}」`);
  }
  if (adherence && adherence.text_read !== undefined) {
    notes.push(`看图模型读到的字：${adherence.text_read || "（没读到）"}。只给人对照，过不过看上面认字那几项`);
  }
  const judged = [adherence, report.metrics.defects].filter(Boolean);
  const calls = judged.reduce((sum, group) => sum + (group.calls || 0), 0);
  if (calls) {
    const tokens = judged.reduce((sum, group) => sum + (group.tokens_in || 0) + (group.tokens_out || 0), 0);
    notes.push(`看图模型（${judged[0].judge_model}）这次调了 ${calls} 次接口，用了 ${tokens} 个 token`);
  }
  return notes.map((note) => el("p", { className: "checks-note", text: note }));
}
