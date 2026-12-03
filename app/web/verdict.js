// 人工判定：人自己看一眼结果，标「好 / 不好，哪方面不好」。
// 有了它才能回答「评测准不准」：成绩表会数评测和人说的一不一样。
// 用到的接口：GET /api/verdicts、POST /api/tasks/{id}/verdict

const verdicts = new Map(); // 任务号 → 人工判定

async function loadVerdicts() {
  const payload = await (await fetch("/api/verdicts")).json();
  verdicts.clear();
  for (const [taskId, verdict] of Object.entries(payload.verdicts)) verdicts.set(taskId, verdict);
}

function renderVerdictButton(task, redraw) {
  const label = verdicts.has(task.id) ? "改人工判定" : "人工判定";
  return el("button", { type: "button", text: label, onclick: () => saveVerdict(task.id, redraw) });
}

function renderVerdictLine(taskId) {
  const verdict = verdicts.get(taskId);
  if (!verdict) return null;
  const labels = verdict.problems.map((key) => (dimensions.find((item) => item.key === key) || {}).label || key);
  const note = verdict.note ? `。备注：${verdict.note}` : "";
  const text = verdict.good ? `你的判定：好${note}` : `你的判定：不好（${labels.join("、")}）${note}`;
  return el("p", { className: "verdict", text });
}

function askVerdict(existing) {
  const boxes = dimensions.map((dimension) => checkbox(dimension.label, {
    value: dimension.key,
    checked: Boolean(existing && existing.problems.includes(dimension.key)),
  }));
  const note = el("input", { type: "text", id: "verdict-note", placeholder: "比如：壁字少了一横", value: existing ? existing.note : "" });
  return openDialog({
    title: "你自己看，这条结果哪方面有毛病？",
    body: [
      el("p", { className: "hint", text: "有毛病的方面就勾上；都没毛病就什么都不勾，直接点「保存」。" }),
      el("div", { className: "field" }, ...boxes.map((item) => item.label)),
      el("div", { className: "field" }, el("label", { for: "verdict-note", text: "备注（可以不填）" }), note),
    ],
    confirmLabel: "保存",
    read: () => ({
      problems: boxes.filter((item) => item.box.checked).map((item) => item.box.value),
      note: note.value,
    }),
  });
}

async function saveVerdict(taskId, redraw) {
  const answer = await askVerdict(verdicts.get(taskId));
  if (answer === null) return; // 点了取消
  const body = new FormData();
  body.append("good", answer.problems.length === 0 ? "true" : "false");
  body.append("problems", answer.problems.join(","));
  body.append("note", answer.note);
  const response = await fetch(`/api/tasks/${taskId}/verdict`, { method: "POST", body });
  const payload = await response.json();
  if (response.ok) verdicts.set(taskId, payload.verdict);
  else evaluationErrors.set(taskId, payload.detail || "人工判定没存上");
  redraw();
  refreshSummary(); // 成绩表里「和人工判定对比」那几行跟着变
}
