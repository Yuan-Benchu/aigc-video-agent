// 让它自己改到对：字没写对的图，先照规矩换个写字考过的型号重出，还不对再让大模型看着结果想。过程一步一步画在那张任务卡片下面。
// 新出的图就是普通任务，会出现在生成记录里；这里只管开始和看过程。
// 用到的接口：
//   POST /api/tasks/{id}/repair   开始改。要给出该有的字、最多花多少钱
//   GET  /api/repairs             每一次的全过程：每一步是谁定的、想了什么、做了什么、看到什么、最后怎样

const REPAIR_POLL_MILLISECONDS = 1500;
const REPAIR_OFFLINE_MILLISECONDS = 10000; // 连不上后端时，隔久一点再问
const REPAIR_ENDINGS = {
  passed: "改对了", stopped: "它停下了，剩下的交给你", limit: "到上限了，字还没全对", failed: "没改完",
};
const repairs = new Map(); // 任务号 → 改的全过程
const foldedRepairs = new Set(); // 过程被人收起来的任务号，列表重画后还要保持收起
let repairRounds = 2; // 最多再出几张，以后端说的为准
let drawnRepairs = ""; // 上次画出来的过程。没变就不重画
let repairTimer = null;

const inQuotes = (texts) => texts.map((text) => `「${text}」`).join("");

// 能让它自己改的：是图，评测时填过该有的字，「文字」这个方面没过。能的话回该有的字，不能就回 null
function textsToRepair(task) {
  const report = evaluationReports.get(task.id);
  if (!["t2i", "i2i"].includes(task.capability) || report?.text_targets_from !== "given") return null;
  if (!report.checks.some((check) => check.dimension === "text" && !check.passed)) return null;
  return report.metrics.text.targets.map((target) => target.target);
}

function renderRepairButton(task) {
  const running = repairs.get(task.id)?.status === "running";
  const texts = textsToRepair(task);
  if (!texts) return null;
  return el("button", {
    type: "button", text: running ? "正在自己改…" : "让它自己改到对", disabled: running, onclick: () => startRepair(task, texts),
  });
}

function askRepair(texts) {
  const budget = el("input", { type: "number", id: "repair-budget", min: 0, step: 0.01, value: 1, required: true });
  return openDialog({
    title: "让它自己改到对",
    body: [
      el("p", { text: `该有的字：${inQuotes(texts)}` }),
      el("p", { className: "hint", text: `先照规矩：有写字考过、张张全对的型号，就换成其中最便宜的重出。没有，或者字还不对，再让大模型看着结果想，换个说法或换个型号。最多再出 ${repairRounds} 张，字对了就停。` }),
      el("div", { className: "field" }, el("label", { for: "repair-budget", text: "出图最多花多少钱（元）" }), budget),
    ],
    confirmLabel: "开始改",
    read: () => budget.value,
  });
}

async function startRepair(task, texts) {
  const budget = await askRepair(texts);
  if (budget === null) return; // 点了取消
  const body = new FormData();
  body.append("expected_text", texts.join("\n"));
  body.append("budget", budget);
  foldedRepairs.delete(task.id);
  try {
    const response = await fetch(`/api/tasks/${task.id}/repair`, { method: "POST", body });
    const payload = await response.json();
    // 409 是别的窗口里已经在改这一张了：不算出错，下面接着看它的过程
    if (!response.ok && response.status !== 409) throw new Error(payload.detail);
    if (response.ok) repairs.set(task.id, payload.repair);
  } catch (error) {
    repairs.set(task.id, { status: "failed", error: error.message, expected: texts, steps: [] });
  }
  redrawTasks();
  refreshRepairs();
}

// 问一次后端改到哪一步了。还有正在改的，过一会儿接着问
async function refreshRepairs() {
  clearTimeout(repairTimer);
  let wait = REPAIR_POLL_MILLISECONDS;
  try {
    const payload = await (await fetch("/api/repairs")).json();
    const latest = JSON.stringify(payload.repairs);
    const opening = drawnRepairs === ""; // 刚打开页面：评测结果由 form.js 读，这里不重复读
    repairRounds = payload.rounds;
    // 页面上写着正在改，后端说没在改（或者换了数据目录，没有这条了）：以后端为准，不然会一直问下去
    const stale = [...repairs].filter(([taskId, record]) => record.status === "running" && payload.repairs[taskId]?.status !== "running");
    for (const [taskId] of stale) repairs.delete(taskId);
    if (latest !== drawnRepairs || stale.length) {
      drawnRepairs = latest;
      for (const [taskId, record] of Object.entries(payload.repairs)) repairs.set(taskId, record);
      if (!opening) {
        await loadEvaluations(); // 新出的图也评过了，结果一起拿来
        refreshSummary();
      }
      if (latestTasks.length) redrawTasks();
    }
    if ([...repairs.values()].some((record) => record.status === "running")) await refreshTasks(); // 新出的图马上进列表
  } catch { wait = REPAIR_OFFLINE_MILLISECONDS; } // 暂时连不上，下一次再问
  if ([...repairs.values()].some((record) => record.status === "running")) {
    repairTimer = setTimeout(refreshRepairs, wait);
  }
}

// 一步：想、做、看，各占一行。照规矩定的，「想」那一行写「规矩」。第一步只有「看」，看的是原来那张
function renderRepairStep(step) {
  const made = latestTasks.find((task) => task.id === step.task_id);
  const rows = [[step.by === "rule" ? "规矩" : "想", step.thought], ["做", step.did], ["看", step.saw]].filter(([, text]) => text);
  return el("dl", {}, ...rows.flatMap(([name, text]) => [
    el("dt", { text: name }),
    el("dd", {}, text, name === "看" && made?.result_url ? el("a", { href: made.result_url, target: "_blank", text: "看这张" }) : null),
  ]));
}

function renderRepair(taskId) {
  const record = repairs.get(taskId);
  if (!record) return null;
  const running = record.status === "running";
  const last = record.steps.at(-1);
  const made = record.steps.filter((step) => step.task_id);
  const yuan = made.reduce((sum, step) => sum + step.yuan, 0);

  let ending = "";
  if (!running) {
    const spent = made.length ? `又出了 ${made.length} 张${yuan ? `，出图花了 ${yuan.toFixed(2)} 元` : ""}。` : "";
    const fine = record.status === "passed" && !made.length; // 看图模型抄下来是对的：是认字程序看错了，没有重出
    ending = fine ? "这张的字本来就对，没有重出。" : `${REPAIR_ENDINGS[record.status]}${record.error ? `：${record.error}` : "。"}${spent}`;
  } else if (!last) ending = "正在看图上的字…";
  else ending = last.did && !last.saw ? "正在出图…" : "正在想怎么改…";

  const details = el("details", { className: "checks repair task-wide", open: !foldedRepairs.has(taskId) },
    el("summary", { text: `自己改字：${inQuotes(record.expected)}` }),
    ...record.steps.map(renderRepairStep),
    el("p", { className: `repair-end ${running ? "" : record.status === "passed" ? "ok" : "bad"}`, text: ending }));
  details.addEventListener("toggle", () => {
    if (details.open) foldedRepairs.delete(taskId); else foldedRepairs.add(taskId);
  });
  return details;
}

refreshRepairs();
