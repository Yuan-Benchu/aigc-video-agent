// 评测面板：点「评测」→ 填画面里应该出现的字 → 后端打分 → 结果表贴在任务下面。
// 用到的接口：POST /api/tasks/{id}/evaluation

// 任务列表每隔几秒整个重画一次，评测结果得存在这里，重画时再贴回去，否则会被冲掉
const evaluationReports = new Map(); // 任务号 → 评测结果
const evaluationErrors = new Map(); // 任务号 → 出错说明
const evaluationBusy = new Set(); // 正在评测的任务号

function renderEvaluationButton(task, redraw) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  button.textContent = evaluationBusy.has(task.id) ? "评测中…" : "评测";
  button.disabled = evaluationBusy.has(task.id);
  button.addEventListener("click", () => runEvaluation(task.id, redraw));
  return button;
}

// 弹一个小窗口问「画面里应该出现哪些字」。点取消或按 Esc 得到 null。
// 不用浏览器自带的 prompt()：有的内嵌浏览器不支持它，点了按钮会没反应。
// 小窗口挂在页面最外层，不在任务列表里，所以列表定时重画时不会把正在填的字冲掉。
function askExpectedText() {
  return new Promise((resolve) => {
    const dialog = document.createElement("dialog");
    dialog.className = "ask";
    const form = document.createElement("form");
    form.method = "dialog";
    const label = document.createElement("label");
    label.textContent = "画面里应该出现哪些字？多串用逗号隔开。"
      + "没有字、或者想让它自动读输入图里的字，就留空直接点「开始评测」。";
    const input = document.createElement("input");
    input.type = "text";
    input.placeholder = "比如：赤壁，周瑜";
    label.append(input);
    const confirm = document.createElement("button");
    confirm.value = "confirm";
    confirm.textContent = "开始评测";
    const cancel = document.createElement("button");
    cancel.value = "cancel";
    cancel.className = "secondary";
    cancel.textContent = "取消";
    form.append(label, confirm, cancel);
    dialog.append(form);
    dialog.addEventListener("close", () => {
      resolve(dialog.returnValue === "confirm" ? input.value : null);
      dialog.remove();
    });
    document.body.append(dialog);
    dialog.showModal();
    input.focus();
  });
}

async function runEvaluation(taskId, redraw) {
  const expected = await askExpectedText();
  if (expected === null) return; // 点了取消
  const body = new FormData();
  body.append("expected_text", expected);
  evaluationBusy.add(taskId);
  evaluationErrors.delete(taskId);
  redraw();
  try {
    const response = await fetch(`/api/tasks/${taskId}/evaluation`, { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "评测失败");
    evaluationReports.set(taskId, payload.evaluation);
  } catch (error) {
    evaluationErrors.set(taskId, error.message);
  } finally {
    evaluationBusy.delete(taskId);
    redraw();
  }
}

function renderEvaluationPanel(taskId) {
  const problem = evaluationErrors.get(taskId);
  const report = evaluationReports.get(taskId);
  if (!problem && !report) return null;

  const panel = document.createElement("div");
  panel.className = "evaluation";
  if (problem) {
    panel.textContent = `评测出错：${problem}`;
    return panel;
  }

  const summary = document.createElement("p");
  summary.className = report.passed ? "status-succeeded" : "status-failed";
  summary.textContent = report.passed
    ? `评测：${report.checks.length} 项全部过线`
    : `评测：${report.problems.length} 项没过（共 ${report.checks.length} 项）`;
  panel.append(summary);

  const table = document.createElement("table");
  for (const check of report.checks) {
    const row = table.insertRow();
    row.className = check.passed ? "" : "failed";
    row.insertCell().textContent = check.passed ? "过" : "不过";
    row.insertCell().textContent = check.label;
    row.insertCell().textContent = check.value;
    row.insertCell().textContent = `${check.keep === "at_least" ? "≥" : "≤"} ${check.line}`;
  }
  panel.append(table);

  const text = report.metrics.text;
  for (const target of (text && text.targets) || []) {
    const line = document.createElement("p");
    line.className = "muted";
    const seen = [...new Set(target.trace.map((step) => step.observed || "（没读到）"))];
    line.textContent = `「${target.target}」逐帧读到的是：${seen.join(" → ")}`;
    panel.append(line);
  }
  if (text && text.text_seen && text.text_seen.length) {
    const line = document.createElement("p");
    line.className = "muted";
    line.textContent = `没指定要查的字。画面里读到的字：${text.text_seen.join("、")}`;
    panel.append(line);
  }
  return panel;
}
