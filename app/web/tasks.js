// 任务列表：每条任务一张卡片（结果、状态、参数、评测、人工判定），定时向后端问最新状态。
// 用到的接口：
//   GET  /api/tasks               任务列表（定时查询用）
//   GET  /api/tasks/{id}          单个任务和它的状态记录
//   POST /api/tasks/{id}/requery  超时的、提交结果不明的，再查一次
//   GET  /api/tasks/{id}/stream   SSE：后端把状态变化一条条推过来

const CAPABILITY_LABELS = { t2i: "文生图", i2i: "图生图", t2v: "文生视频", i2v: "图生视频" };
const STATUS_LABELS = {
  created: "已创建", submitting: "提交中", queued: "排队中", running: "生成中",
  downloading: "下载中", succeeded: "成功", failed: "失败", timeout: "超时",
  submit_unknown: "提交结果不明",
};
const ERROR_KIND_LABELS = {
  program: "程序错误", prompt: "提示词问题", model_limit: "模型能力边界",
  provider: "模型服务的问题", network: "网络问题",
};
const TERMINAL_STATUSES = ["succeeded", "failed", "timeout", "submit_unknown"];
const LIST_POLL_MILLISECONDS = 2000;
const VIDEO_EXTENSIONS = ["mp4", "webm", "mov"];

const taskList = document.getElementById("task-list");
const taskFilter = document.getElementById("task-filter");
taskFilter.addEventListener("change", () => drawTasks(true));
const liveStatus = document.getElementById("live-status");

let models = []; // form.js 读到型号清单后填进来，卡片上要用型号的名字
let usualModels = {}; // 每种能力先选好哪个型号：{ t2i: 型号编号, … }，后端照场景评测的成绩定
let latestTasks = [];
let drawnSignature = ""; // 上次画出来的内容。没变就不重画，正在播的视频才不会被打断
let cutOffTasks = ""; // 因为 LibTV 断开了、没成或者没结果的任务，上次看到的是哪几条
const openEvents = new Map(); // 展开着「原始记录」的任务号 → 记录文字

async function refreshTasks() {
  const response = await fetch("/api/tasks");
  if (!response.ok) throw new Error("无法读取生成记录");
  latestTasks = (await response.json()).tasks;
  // LibTV 的授权可能半路没了。又多一条因为它没成的，型号清单就跟着更新一次，下拉框旁边的「连接 LibTV」才会露出来
  const cutOff = latestTasks.filter((task) => task.error_message?.includes("先连接 LibTV")).map((task) => task.id).join();
  if (cutOff && cutOff !== cutOffTasks) refreshModels().catch(() => {});
  cutOffTasks = cutOff;
  if (liveStatus.dataset.offline) {
    delete liveStatus.dataset.offline;
    liveStatus.textContent = "";
  }
  drawTasks();
  document.dispatchEvent(new Event("taskschange")); // 聊天里的方案卡也接着显示进度
  return latestTasks;
}

// 评测、人工判定这些页面自己的状态变了，也要重画：force 传 true。
function drawTasks(force = false) {
  const signature = JSON.stringify(latestTasks);
  if (!force && signature === drawnSignature) return;
  drawnSignature = signature;
  const visible = latestTasks.filter((task) => {
    switch (taskFilter.value) {
      case "image": return ["t2i", "i2i"].includes(task.capability);
      case "video": return ["t2v", "i2v"].includes(task.capability);
      case "busy": return !TERMINAL_STATUSES.includes(task.status);
      case "error": return task.status !== "succeeded" && TERMINAL_STATUSES.includes(task.status);
      default: return true;
    }
  });
  taskList.replaceChildren(...visible.map(renderTask));
  document.getElementById("task-count").textContent = visible.length;
  const empty = document.getElementById("task-empty");
  empty.hidden = visible.length > 0;
  empty.textContent = taskFilter.value === "any" ? "还没有作品，选一张灵感卡开始吧。" : "没有符合筛选条件的任务。";
}
const redrawTasks = () => drawTasks(true);

function renderTask(task) {
  return el("li", { className: "task", "data-task-id": task.id },
    renderPickBox(task), // 正在「挑最好的一条」时才有
    renderMedia(task),
    renderBody(task),
    renderChecks(task.id),
    renderRepair(task.id),
    openEvents.has(task.id) ? el("pre", { className: "events task-wide", text: openEvents.get(task.id) }) : null);
}

function renderMedia(task) {
  const media = el("div", { className: "task-media" });
  if (!task.result_url) {
    media.append(el("div", { className: "task-placeholder", text: STATUS_LABELS[task.status] || task.status }));
  } else if (VIDEO_EXTENSIONS.includes(task.result_url.split(".").pop().toLowerCase())) {
    // 地址后面的 #t=0.1 让浏览器先把开头那一帧显示出来，不然没点播放前是一块黑
    media.append(el("video", { src: `${task.result_url}#t=0.1`, controls: true, muted: true, preload: "metadata" }));
  } else {
    media.append(el("a", { href: task.result_url, target: "_blank", title: "点开看原图" },
      el("img", { src: task.result_url, alt: task.prompt, loading: "lazy" })));
  }
  if (task.input_image_url) {
    // 图生图、图生视频：给模型的那张图放在结果下面，方便前后对着看
    media.append(el("a", { className: "task-source", href: task.input_image_url, target: "_blank" },
      el("img", { src: task.input_image_url, alt: "给模型的参考图", loading: "lazy" }), "参考图"));
  }
  return media;
}

function statusBadge(task) {
  const tone = task.status === "succeeded" ? "ok" : TERMINAL_STATUSES.includes(task.status) ? "bad" : "";
  return el("span", { className: `badge ${tone}`, text: STATUS_LABELS[task.status] || task.status });
}

// 参数一样样写出来。时长带上「秒」，不然「480p · 5」看不懂
const paramWords = (params) => Object.entries(params).map(([name, value]) => (name === "duration" ? `${value} 秒` : value));

function renderBody(task) {
  const usedModel = models.find((model) => model.id === task.provider);
  const modelName = usedModel ? usedModel.label.split("（")[0] : task.provider;
  const facts = [
    ...paramWords(task.params),
    task.seed_applied ? `seed ${task.seed}` : "seed 未生效",
    task.elapsed_seconds === null ? null : `耗时 ${task.elapsed_seconds} 秒`,
    task.attempts > 1 ? `提交了 ${task.attempts} 次` : null,
    task.status === "succeeded" ? creditsLabel(usedModel, task.params) || null : null, // 按积分收的，写上这一条大约用了多少
  ].filter((fact) => fact !== null);

  const body = el("div", { className: "task-body" },
    el("div", { className: "task-head" },
      statusBadge(task),
      el("span", { className: "task-kind", text: `${CAPABILITY_LABELS[task.capability]} · ${modelName}` }),
      el("time", { className: "task-time", text: new Date(task.created_at * 1000).toLocaleString("zh-CN", { hour12: false }) })),
    el("p", { className: "task-prompt", title: task.prompt, text: task.prompt }),
    el("p", { className: "task-meta", text: facts.join(" · ") }));
  if (task.error_message) {
    // 还没到终点的，写的是「还没拿到结果，会接着问」，不算出错，不分类
    const kind = TERMINAL_STATUSES.includes(task.status) ? `${ERROR_KIND_LABELS[task.error_kind] || "出错"}：` : "";
    body.append(el("p", { className: "task-error", text: kind + task.error_message }));
  }
  // 没评测过、没判定过的时候前几样是空的，空的不能往里放
  body.append(...[renderDimensions(task.id), renderFirstWrong(task.id), renderVerdictLine(task.id), renderActions(task)].filter(Boolean));
  return body;
}

// 视频里的字没写对：直接说第几秒第一次写错，不用展开明细去找
function renderFirstWrong(taskId) {
  const wrong = evaluationReports.get(taskId)?.wrong_texts || [];
  if (!wrong.length) return null;
  return el("p", { className: "task-error", text: wrong.map(({ target, time }) =>
    (time ? `「${target}」第 ${time} 秒第一次写错。` : `「${target}」一开始就没写对。`)).join("") });
}

function renderActions(task) {
  const actions = el("div", { className: "task-actions" });
  if (task.result_url) {
    actions.append(...[
      renderEvaluationButton(task, redrawTasks),
      renderRepairButton(task), // 字没写对的图才有，没有时是空的
      renderVerdictButton(task, redrawTasks),
      el("a", { href: task.result_url, download: "", text: "下载" }),
    ].filter(Boolean));
    // 这条结果是怎么生成出来的：型号、提示词、seed、参数，照着它能再生成一次
    if (task.meta_url) actions.append(el("a", { href: task.meta_url, target: "_blank", text: "生成参数" }));
  }
  const requery = renderRequeryButton(task, async () => { await refreshTasks(); redrawTasks(); });
  if (requery) actions.append(requery);
  actions.append(el("button", {
    type: "button", className: "link",
    text: openEvents.has(task.id) ? "收起原始记录" : "原始请求和返回",
    onclick: () => toggleEvents(task.id),
  }));
  return actions;
}

// 只查不交，不会再生成一次、再收一次钱。超时的：任务号还在。提交结果不明的：有的型号能去对方那边把它找回来
function renderRequeryButton(task, refresh) {
  const findable = models.find((model) => model.id === task.provider)?.can_look_again;
  if (task.status !== "timeout" && !(task.status === "submit_unknown" && findable)) return null;
  const button = el("button", { type: "button", text: "再查一次", onclick: async () => {
    button.disabled = true;
    button.textContent = "正在查…";
    await fetch(`/api/tasks/${task.id}/requery`, { method: "POST" }).catch(() => null);
    await refresh().catch(() => { button.disabled = false; button.textContent = "再查一次"; }); // 本机的平台没回话
  } });
  return button;
}

async function toggleEvents(taskId) {
  if (openEvents.has(taskId)) {
    openEvents.delete(taskId);
  } else {
    const payload = await (await fetch(`/api/tasks/${taskId}`)).json();
    openEvents.set(taskId, payload.events.map((event) => {
      const time = new Date(event.at * 1000).toLocaleTimeString("zh-CN", { hour12: false });
      return `${time}  ${STATUS_LABELS[event.status] || event.status}\n${JSON.stringify(event.detail, null, 2)}`;
    }).join("\n\n"));
  }
  redrawTasks();
}

function followWithServerSentEvents(taskId) {
  // EventSource 是浏览器自带的 SSE 客户端：断线会自动重连，
  // 并用 Last-Event-ID 告诉后端上次收到第几条。
  const source = new EventSource(`/api/tasks/${taskId}/stream`);
  source.addEventListener("status", (event) => {
    const data = JSON.parse(event.data);
    liveStatus.textContent = `实时推送：最新任务${STATUS_LABELS[data.status] || data.status}`;
    refreshTasks();
  });
  source.addEventListener("done", () => source.close());
}

// 定时查询：只要还有没走完的任务，就每隔两秒问一次后端。
// 这是和 SSE 并列的另一种办法：页面主动问，而不是后端主动推。
async function pollWhileBusy() {
  try {
    const tasks = await refreshTasks();
    const busy = tasks.some((task) => !TERMINAL_STATUSES.includes(task.status));
    setTimeout(pollWhileBusy, busy ? LIST_POLL_MILLISECONDS : LIST_POLL_MILLISECONDS * 5);
  } catch (error) {
    liveStatus.dataset.offline = "true";
    liveStatus.textContent = "暂时连不上本机服务，稍后会自动重试。";
    setTimeout(pollWhileBusy, LIST_POLL_MILLISECONDS * 5);
  }
}
