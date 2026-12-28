// 左边的表单：选能力、选型号、填参数、提交。页面从这个文件的最后一行开始跑。
// 用到的接口：
//   GET  /api/meta    读取四个能力、有哪些型号、每个型号的参数和价格
//   POST /api/tasks   新建任务（唯一会触发生成的请求）

const form = document.getElementById("task-form");
const submitButton = document.getElementById("submit-button");
const seedInput = document.getElementById("seed");
const formMessage = document.getElementById("form-message");
const modelSelect = document.getElementById("model");
const paramFields = document.getElementById("param-fields");
const SEED_HINT = "同一个 seed 加同样的提示词，结果大体能复现。";
const PREVIEW_CHARACTERS = 200; // 确认框里最多摆出这么多字的提示词

let capabilities = [];
const taskImage = document.getElementById("image");
const taskPrompt = document.getElementById("prompt");
// 只在当前页面保留结果未知的请求。改了参数要用新编号，恢复原稿重试仍用旧编号。
const uncertainTasks = new Map();
let lastAcceptedDraft = "";
let taskSubmitting = false;
let taskPlan = null; // 表单里现在填的是哪个方案 { plan_id, scene }。改几个字再交也还算它的，换了创作类型就不算了

function reportTask(message, state = "error") {
  formMessage.dataset.state = state;
  formMessage.textContent = message;
}

function updateSubmitState() {
  submitButton.disabled = taskSubmitting || !selectedModel()?.available;
  form.setAttribute("aria-busy", String(taskSubmitting));
}

async function readModels() {
  const response = await fetch("/api/meta");
  if (!response.ok) throw new Error("型号列表加载失败");
  const meta = await response.json();
  models = meta.models;
  usualModels = meta.usual_models;
  const usable = models.filter((model) => model.available);
  const usableNote = document.getElementById("usable-models");
  usableNote.textContent = `已配置模型 ${usable.length} / ${models.length}`;
  usableNote.title = "仅代表已配置，余额和服务状态需另行核实。\n" + usable.map((model) => model.label).join("\n");
  document.dispatchEvent(new Event("modelschange")); // 「本机模型」窗口要是正开着，跟着更新
  return meta;
}

// 在页面上连上或断开 LibTV 以后调这个，不用刷新页面。选好的型号还能用，就连参数一起留着
async function refreshModels() {
  const chosen = modelSelect.value;
  const params = selectedModelCapability() ? collectParams() : {};
  await readModels();
  storyboardSignature = ""; // 分镜工坊下一轮刷新时，把型号下拉框也重画一遍
  applyCapability();
  if (!models.find((model) => model.id === chosen)?.available) return;
  modelSelect.value = chosen;
  applyModel();
  for (const [name, value] of Object.entries(params)) document.getElementById(`param-${name}`).value = value;
  updateCost();
}

async function loadMeta() {
  capabilities = (await readModels()).capabilities;

  const options = document.getElementById("capability-options");
  capabilities.forEach((capability, index) => {
    const radio = el("input", { type: "radio", name: "capability", value: capability.value, checked: index === 0, onchange: () => {
      taskPlan = null; // 人自己换了创作类型，写的就不是方案里那件事了
      applyCapability();
    } });
    options.append(el("label", {}, radio, CAPABILITY_LABELS[capability.value]));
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
  return selectedModel()?.capabilities.find((item) => item.value === selectedCapability().value);
}

const onLibTV = (model) => model.id.startsWith("libtv-");

// 型号下拉里的选项，创作台和分镜工坊共用。现在用不了的也列出来，但不能选。
// LibTV 的按积分收，单独成一组排在最后，组里就不再每条写一遍 LibTV。还没连的时候，组名是「先连接 LibTV」
function modelOptions(choices, current) {
  const option = (model, text) => el("option", { value: model.id, disabled: !model.available, selected: model.id === current, text });
  const others = choices.filter((model) => !onLibTV(model)).map((model) =>
    option(model, model.available ? model.label : `${model.label}（.env 里还没填 ${model.missing_settings.join("、")}）`));
  const libtv = choices.filter(onLibTV);
  if (!libtv.length) return others;
  return [...others, el("optgroup", { label: libtv[0].not_ready || "LibTV" },
    ...libtv.map((model) => option(model, model.label.replace("LibTV ", ""))))];
}

// 换了能力：只列出支持这个能力的型号。
function applyCapability() {
  const capability = selectedCapability();
  taskImage.required = capability.needs_input_image;
  if (!taskImage.required) taskImage.value = "";
  document.getElementById("image-field").hidden = !capability.needs_input_image;
  const candidates = models.filter((model) =>
    model.capabilities.some((item) => item.value === capability.value));
  document.getElementById("connect-libtv").hidden = !candidates.some((model) => model.not_ready);
  modelSelect.replaceChildren(...modelOptions(candidates));
  modelSelect.value = (candidates.find((model) => model.available && model.id === usualModels[capability.value]) || candidates.find((model) => model.available))?.id || "";
  applyModel();
}

// 换了型号：seed 能不能填、有哪些参数可选、怎么收费，都跟着型号变。
function applyModel() {
  const modelCapability = selectedModelCapability();
  updateSubmitState();
  if (!modelCapability) {
    paramFields.replaceChildren();
    seedInput.disabled = true;
    document.getElementById("seed-note").textContent = "";
    document.getElementById("model-note").textContent = models.some((model) => model.available)
      ? "这一类还没有能用的型号，换一类，或者在 .env 里填上它的密钥。"
      : "还没有能用的型号。在 .env 里填上生图、生视频的密钥，重开平台就好。";
    submitButton.textContent = "暂无可用型号";
    return;
  }
  seedInput.disabled = !modelCapability.supports_seed;
  document.getElementById("seed-note").textContent = modelCapability.supports_seed
    ? SEED_HINT
    : "这个型号的接口不支持指定 seed，所以这里不能填。";
  document.getElementById("model-note").textContent = modelSelect.value === "fake"
    ? "仅演示流程，不调用真实模型。"
    : `价格：${selectedModel().cost_note}`;
  paramFields.replaceChildren(...modelCapability.params.map(renderParamField));
  updateCost();
}

function renderParamField(field) {
  const select = el("select", { id: `param-${field.name}`, name: field.name, onchange: updateCost },
    ...field.options.map((value) => el("option", { text: value, selected: value === field.default })));
  return el("div", { className: "field" }, el("label", { for: select.id, text: field.label }), select);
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
function taskPrice() {
  return estimateYuan(selectedModel(), selectedCapability().value, collectParams());
}

function estimateYuan(model, capability, params) {
  if (!model) return null;
  const rate = model.yuan_per_second?.[params.resolution];
  if (rate > 0 && params.duration > 0) return rate * params.duration;
  if (model.yuan_per_image > 0) {
    return model.yuan_per_image + (capability === "i2i" ? model.yuan_per_input_image || 0 : 0);
  }
  // 只有明确标为免费且没有收费项目时才允许自动提交。缺报价不等于免费。
  if (model.yuan_per_image === 0 && !model.yuan_per_input_image &&
      !Object.values(model.yuan_per_second || {}).some((n) => n > 0) && /^免费/.test(model.cost_note)) return 0;
  return null;
}

function priceLabel(yuan) {
  return yuan === null ? "价格待核实" : yuan === 0 ? "免费" : `约 ${yuan.toFixed(2)} 元`;
}

// LibTV 的型号按积分收。一积分合多少元要看买的是哪一档会员，所以只写积分，不折成元，也不和元相加
function creditsLabel(model, params) {
  const rate = model?.credits_per_second?.[params.resolution];
  return rate > 0 && params.duration > 0 ? `约 ${Math.round(rate * params.duration)} 积分` : "";
}

function updateCost() {
  const label = creditsLabel(selectedModel(), collectParams()) || priceLabel(taskPrice());
  submitButton.textContent = modelSelect.value === "fake" ? "模拟生成（免费）" : `生成（${label}）`;
}

function readTaskDraft() {
  const fields = {
    model: modelSelect.value, capability: selectedCapability().value,
    params: JSON.stringify(collectParams()), prompt: taskPrompt.value.trim(),
    seed: seedInput.disabled ? "" : seedInput.value,
  };
  const image = selectedCapability().needs_input_image ? taskImage.files[0] : null;
  const key = JSON.stringify([fields, image && [image.name, image.size, image.lastModified, image.type]]);
  return { fields, image, key };
}

// 视频的提示词常有一两万字，全摆出来就看不到下面的价钱和按钮了。提交的还是全文
function promptPreview(prompt) {
  const characters = [...prompt];
  return characters.length <= PREVIEW_CHARACTERS ? prompt
    : `${characters.slice(0, PREVIEW_CHARACTERS).join("")}…（共 ${characters.length} 字，全文提交）`;
}

// 配置成功不能证明还有额度。只看这个型号最近一次有结论的任务，不代用户换平台。
function balanceWarning(modelId, tasks) {
  const last = tasks.find((task) => task.provider === modelId && ["failed", "succeeded"].includes(task.status));
  return last?.status === "failed" && /余额不足|账户欠费|额度用完|积分不够|积分不足/.test(last.error_message || "")
    ? "该型号上次因余额或额度不足失败。请先核对账户，或返回选择其他型号。" : "";
}

function confirmGeneration(draft, price, repeat) {
  const warning = balanceWarning(selectedModel().id, latestTasks);
  const credits = creditsLabel(selectedModel(), collectParams());
  const amount = credits ? `本次${credits}` : price === null ? "总价待核实，可能收费" : `本次预计 ${price.toFixed(2)} 元`;
  return openDialog({
    title: repeat ? "相同任务已经提交，再生成一次？" : "确认生成费用",
    body: [
      el("p", { text: selectedModel().label }),
      ...(warning ? [el("p", { className: "task-error", text: warning })] : []),
      el("p", { text: [CAPABILITY_LABELS[draft.fields.capability], ...paramWords(collectParams()), draft.image?.name].filter(Boolean).join(" · ") }),
      el("p", { text: promptPreview(draft.fields.prompt) }),
      el("strong", { text: amount }),
    ],
    confirmLabel: repeat ? "再生成一次" : "确认生成", read: () => true,
  });
}

// 创作台和聊天里的方案卡共用校验、确认和防重逻辑。只有拿到任务号才算提交成功，回 true。
async function submitTask(auto = false) {
  if (taskSubmitting) return false;
  if (!selectedModel()?.available || !selectedModelCapability()) return reportTask("请先选择可用型号。");
  if (!form.reportValidity() || !taskPrompt.value.trim()) {
    reportTask("还没提交，请检查提示词、参考图和随机种子。");
    return;
  }
  const draft = readTaskDraft();
  const length = [...draft.fields.prompt].length;
  const limit = selectedModel().prompt_limit;
  if (limit && length > limit) {
    return reportTask(`还没提交：提示词有 ${length} 字，这个型号最多收 ${limit} 字。换个型号，或者删短再来。`);
  }
  const price = taskPrice();
  const repeat = draft.key === lastAcceptedDraft;
  const retryId = uncertainTasks.get(draft.key);
  const warning = balanceWarning(selectedModel().id, latestTasks);
  if (auto && warning) return reportTask(warning);
  if (auto && (price !== 0 || repeat || retryId)) return;
  taskSubmitting = true;
  updateSubmitState();
  let accepted = false;
  let requestId;
  try {
    if (price !== 0 || repeat || warning) {
      if (!await confirmGeneration(draft, price, repeat)) return reportTask("已取消，未提交。", "idle");
      if (readTaskDraft().key !== draft.key || taskPrice() !== price) return reportTask("内容已变更，请重新确认。");
    }
    const body = new FormData();
    for (const [name, value] of Object.entries(draft.fields)) body.append(name, value);
    if (draft.image) body.append("image", draft.image);
    requestId = retryId || crypto.randomUUID();
    body.append("request_id", requestId);
    const source = taskPlan;
    if (source) for (const name of ["plan_id", "scene"]) body.append(name, source[name]);
    reportTask("正在提交…", "busy");
    const response = await fetch("/api/tasks", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok && [400, 409, 413, 422].includes(response.status)) {
      refreshModels().catch(() => {}); // 可能是型号刚变成用不了（比如在另一个泡泡片场断开了 LibTV），清单跟着更新
      return reportTask(typeof payload.detail === "string" ? payload.detail : "提交被拒绝，请检查表单。");
    }
    if (!response.ok || !payload.task?.id) throw new Error("未收到任务编号");

    accepted = true;
    if (source === taskPlan) taskPlan = null; // 这个方案已经用掉了，同一张表单再点一次不算它的
    uncertainTasks.delete(draft.key);
    lastAcceptedDraft = draft.key;
    const message = payload.created === false ? "已找到原任务，没有重复生成。" : "已提交，请在任务列表查看进度。";
    reportTask(message, "success");
    // 后续操作都是只读。刷新失败不能让用户再次付费提交。
    taskFilter.value = "any";
    drawTasks(true);
    try { followWithServerSentEvents(payload.task.id); } catch { /* 保留列表轮询 */ }
    await refreshTasks();
  } catch {
    if (accepted) {
      reportTask("已提交，任务列表暂时无法刷新。请稍后刷新页面，无需再次生成。", "success");
    } else if (requestId) {
      uncertainTasks.set(draft.key, requestId);
      reportTask("提交结果未知，请先查看任务列表。原内容重试会沿用同一编号。");
    } else {
      reportTask("未提交，请检查浏览器权限或改用本机地址。");
    }
  } finally {
    taskSubmitting = false;
    updateSubmitState();
  }
  return accepted;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitTask();
});

updateSubmitState();
const taskMetaReady = loadMeta().catch(() => {
  reportTask("型号加载失败，请刷新页面重试。");
});
// 先读型号清单、以前的评测和人工判定，再画任务列表和分镜工作流。
const workspaceReady = Promise.all([taskMetaReady, loadEvaluations(), loadVerdicts()]).then(() => {
  // 刷新时正好有一张在自己改字：repair.js 会抢先把列表画出来，那时评测还没读到，这里补画一次
  if (latestTasks.length) redrawTasks();
  pollWhileBusy();
  return initStoryboard();
}).catch(() => {
  liveStatus.textContent = "工作区加载不完整，请刷新重试。";
});
