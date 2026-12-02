// 页面脚本。页面只跟自己的后端说话，一共用到这几个接口：
//   GET  /api/meta               读取四个能力、有哪些型号、每个型号的参数和价格
//   POST /api/tasks              新建任务（唯一会触发生成的请求）
//   GET  /api/tasks              任务列表（定时查询用）
//   GET  /api/tasks/{id}         单个任务和它的状态记录
//   GET  /api/tasks/{id}/stream  SSE：后端把状态变化一条条推过来
// 评测那部分在 evaluation.js 里。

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

const form = document.getElementById("task-form");
const submitButton = document.getElementById("submit-button");
const seedInput = document.getElementById("seed");
const formMessage = document.getElementById("form-message");
const liveStatus = document.getElementById("live-status");
const taskList = document.getElementById("task-list");

const modelSelect = document.getElementById("model");
const paramFields = document.getElementById("param-fields");

let capabilities = [];
let models = [];
let pendingRequestId = null; // 一次点击对应一个编号；提交失败后重试沿用同一个，后端就不会建两条
let openEventsTaskId = null;

async function loadMeta() {
  const meta = await (await fetch("/api/meta")).json();
  capabilities = meta.capabilities;
  models = meta.models;
  document.getElementById("usable-models").textContent = models
    .filter((model) => model.available)
    .map((model) => model.label)
    .join("、");
  const options = document.getElementById("capability-options");
  capabilities.forEach((capability, index) => {
    const label = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "capability";
    radio.value = capability.value;
    radio.checked = index === 0;
    radio.addEventListener("change", applyCapability);
    label.append(radio, " " + CAPABILITY_LABELS[capability.value]);
    options.append(label);
  });
  modelSelect.addEventListener("change", applyModel);
  applyCapability();
}

function selectedCapability() {
  const value = form.querySelector('input[name="capability"]:checked').value;
  return capabilities.find((capability) => capability.value === value);
}

function selectedModel() {
  return models.find((model) => model.id === modelSelect.value);
}

// 选中的型号在选中的能力下的设置：支不支持 seed、能选哪些参数
function selectedModelCapability() {
  return selectedModel().capabilities.find((item) => item.value === selectedCapability().value);
}

// 换了能力：只列出支持这个能力的型号。没填密钥的型号也列出来，但不能选。
function applyCapability() {
  const capability = selectedCapability();
  document.getElementById("image-field").hidden = !capability.needs_input_image;
  const candidates = models.filter((model) =>
    model.capabilities.some((item) => item.value === capability.value));
  modelSelect.replaceChildren(...candidates.map((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.disabled = !model.available;
    option.textContent = model.available
      ? model.label
      : `${model.label}（.env 里还没填 ${model.missing_settings.join("、")}）`;
    return option;
  }));
  modelSelect.value = candidates.find((model) => model.available).id;
  applyModel();
}

// 换了型号：seed 能不能填、有哪些参数可选、怎么收费，都跟着型号变。
function applyModel() {
  const modelCapability = selectedModelCapability();
  seedInput.disabled = !modelCapability.supports_seed;
  document.getElementById("seed-note").textContent = modelCapability.supports_seed
    ? ""
    : "这个型号的接口不支持指定 seed，所以这里不能填。";
  document.getElementById("model-note").textContent = `价格：${selectedModel().cost_note}`;
  paramFields.replaceChildren(...modelCapability.params.flatMap(renderParamField));
  updateCost();
}

function renderParamField(field) {
  const label = document.createElement("label");
  label.htmlFor = `param-${field.name}`;
  label.textContent = field.label;
  const select = document.createElement("select");
  select.id = `param-${field.name}`;
  select.name = field.name;
  field.options.forEach((value) => {
    const option = document.createElement("option");
    option.textContent = value;
    option.selected = value === field.default;
    select.append(option);
  });
  select.addEventListener("change", updateCost);
  return [label, select];
}

// 下拉框里的值都是文字。这里按位置取回接口给的原值，时长这类数字就还是数字。
function collectParams() {
  const params = {};
  selectedModelCapability().params.forEach((field) => {
    const select = document.getElementById(`param-${field.name}`);
    params[field.name] = field.options[select.selectedIndex];
  });
  return params;
}

// 收费的型号：把这一次大约花多少钱直接写在按钮上，点之前就看得到。
// 视频按「每秒单价 × 时长」算，图片按张算。
function updateCost() {
  const model = selectedModel();
  const params = collectParams();
  const yuanPerSecond = model.yuan_per_second[params.resolution];
  let yuan = null;
  if (yuanPerSecond !== undefined) yuan = yuanPerSecond * params.duration;
  else if (model.yuan_per_image > 0) yuan = model.yuan_per_image;
  submitButton.textContent = yuan === null ? "生成" : `生成（约 ${yuan.toFixed(2)} 元）`;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formMessage.textContent = "";
  submitButton.disabled = true;
  pendingRequestId = pendingRequestId || crypto.randomUUID();

  const body = new FormData();
  body.append("model", modelSelect.value);
  body.append("capability", selectedCapability().value);
  body.append("params", JSON.stringify(collectParams()));
  body.append("prompt", document.getElementById("prompt").value);
  body.append("seed", seedInput.disabled ? "" : seedInput.value);
  body.append("request_id", pendingRequestId);
  const imageFile = document.getElementById("image").files[0];
  if (selectedCapability().needs_input_image && imageFile) body.append("image", imageFile);

  try {
    const response = await fetch("/api/tasks", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) {
      formMessage.textContent = payload.detail || "提交失败";
      pendingRequestId = null; // 输入有问题，改完再点算一次新的请求
    } else {
      pendingRequestId = null;
      followWithServerSentEvents(payload.task.id);
      await refreshTasks();
    }
  } catch (error) {
    // 网络断了：保留 pendingRequestId，再点一次用的还是同一个编号
    formMessage.textContent = "没连上后端，请再点一次。不会重复生成。";
  } finally {
    submitButton.disabled = false;
  }
});

function followWithServerSentEvents(taskId) {
  // EventSource 是浏览器自带的 SSE 客户端：断线会自动重连，
  // 并用 Last-Event-ID 告诉后端上次收到第几条。
  const source = new EventSource(`/api/tasks/${taskId}/stream`);
  source.addEventListener("status", (event) => {
    const data = JSON.parse(event.data);
    liveStatus.textContent = `实时推送（SSE）：最新任务 ${STATUS_LABELS[data.status] || data.status}`;
    refreshTasks();
  });
  source.addEventListener("done", () => source.close());
}

async function refreshTasks() {
  const payload = await (await fetch("/api/tasks")).json();
  taskList.replaceChildren(...payload.tasks.map(renderTask));
  if (openEventsTaskId) await showEvents(openEventsTaskId);
  return payload.tasks;
}

function renderTask(task) {
  const item = document.createElement("li");
  item.className = "task";
  item.dataset.taskId = task.id;
  item.append(renderPreview(task), renderDetails(task));
  const evaluationPanel = renderEvaluationPanel(task.id);
  if (evaluationPanel) item.append(evaluationPanel);
  return item;
}

function renderPreview(task) {
  if (!task.result_url) {
    const placeholder = document.createElement("div");
    placeholder.className = "placeholder";
    placeholder.textContent = STATUS_LABELS[task.status] || task.status;
    return placeholder;
  }
  const extension = task.result_url.split(".").pop().toLowerCase();
  if (VIDEO_EXTENSIONS.includes(extension)) {
    const video = document.createElement("video");
    video.src = task.result_url;
    video.controls = true;
    video.muted = true;
    return video;
  }
  const image = document.createElement("img");
  image.src = task.result_url;
  image.alt = task.prompt;
  return image;
}

function renderDetails(task) {
  const details = document.createElement("div");

  const prompt = document.createElement("p");
  prompt.className = "prompt";
  prompt.textContent = task.prompt;

  const facts = document.createElement("p");
  facts.className = "facts";
  const status = document.createElement("span");
  status.className = `status-${task.status}`;
  status.textContent = STATUS_LABELS[task.status] || task.status;
  const seedText = task.seed_applied ? `seed ${task.seed}` : "seed 未生效（接口不支持）";
  const elapsed = task.elapsed_seconds === null ? "" : ` · 耗时 ${task.elapsed_seconds} 秒`;
  const usedModel = models.find((model) => model.id === task.provider);
  const modelText = usedModel ? usedModel.label : task.provider;
  const paramValues = Object.values(task.params);
  const paramsText = paramValues.length ? ` · ${paramValues.join(" / ")}` : "";
  facts.append(status, ` · ${CAPABILITY_LABELS[task.capability]} · ${modelText}${paramsText} · ${seedText}${elapsed} · 提交 ${task.attempts} 次`);

  details.append(prompt, facts);

  if (task.error_message) {
    const error = document.createElement("p");
    error.className = "error";
    error.textContent = `${ERROR_KIND_LABELS[task.error_kind] || "出错"}：${task.error_message}`;
    details.append(error);
  }

  const actions = document.createElement("div");
  actions.className = "actions";
  if (task.result_url) {
    const download = document.createElement("a");
    download.href = task.result_url;
    download.download = "";
    download.textContent = "下载";
    actions.append(download, renderEvaluationButton(task, refreshTasks));
  }
  const eventsButton = document.createElement("button");
  eventsButton.type = "button";
  eventsButton.className = "secondary";
  eventsButton.textContent = "看原始请求和返回";
  eventsButton.addEventListener("click", () => toggleEvents(task.id));
  actions.append(eventsButton);
  if (task.status === "timeout") {
    const requeryButton = document.createElement("button");
    requeryButton.type = "button";
    requeryButton.className = "secondary";
    requeryButton.textContent = "再查一次";
    requeryButton.addEventListener("click", async () => {
      await fetch(`/api/tasks/${task.id}/requery`, { method: "POST" });
      refreshTasks();
    });
    actions.append(requeryButton);
  }
  details.append(actions);
  return details;
}

async function toggleEvents(taskId) {
  openEventsTaskId = openEventsTaskId === taskId ? null : taskId;
  await refreshTasks();
}

async function showEvents(taskId) {
  const item = taskList.querySelector(`[data-task-id="${taskId}"]`);
  if (!item) return;
  const payload = await (await fetch(`/api/tasks/${taskId}`)).json();
  const block = document.createElement("pre");
  block.className = "events";
  block.textContent = payload.events
    .map((event) => {
      const time = new Date(event.at * 1000).toLocaleTimeString();
      return `${time}  ${STATUS_LABELS[event.status] || event.status}\n${JSON.stringify(event.detail, null, 2)}`;
    })
    .join("\n\n");
  item.append(block);
}

// 定时查询：只要还有没走完的任务，就每隔两秒问一次后端。
// 这是和 SSE 并列的另一种办法：页面主动问，而不是后端主动推。
async function pollWhileBusy() {
  try {
    const tasks = await refreshTasks();
    const busy = tasks.some((task) => !TERMINAL_STATUSES.includes(task.status));
    setTimeout(pollWhileBusy, busy ? LIST_POLL_MILLISECONDS : LIST_POLL_MILLISECONDS * 5);
  } catch (error) {
    setTimeout(pollWhileBusy, LIST_POLL_MILLISECONDS * 5);
  }
}

loadMeta().then(pollWhileBusy);
