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

let capabilities = [];
let pendingRequestId = null; // 一次点击对应一个编号；提交失败后重试沿用同一个，后端就不会建两条

async function loadMeta() {
  const meta = await (await fetch("/api/meta")).json();
  capabilities = meta.capabilities;
  models = meta.models;
  const usable = models.filter((model) => model.available);
  const usableNote = document.getElementById("usable-models");
  usableNote.textContent = `能用的型号 ${usable.length} / ${models.length}`;
  usableNote.title = usable.map((model) => model.label).join("\n");

  const options = document.getElementById("capability-options");
  capabilities.forEach((capability, index) => {
    const radio = el("input", { type: "radio", name: "capability", value: capability.value, checked: index === 0, onchange: applyCapability });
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
  return selectedModel().capabilities.find((item) => item.value === selectedCapability().value);
}

// 换了能力：只列出支持这个能力的型号。没填密钥的型号也列出来，但不能选。
function applyCapability() {
  const capability = selectedCapability();
  document.getElementById("image-field").hidden = !capability.needs_input_image;
  const candidates = models.filter((model) =>
    model.capabilities.some((item) => item.value === capability.value));
  modelSelect.replaceChildren(...candidates.map((model) => el("option", {
    value: model.id,
    disabled: !model.available,
    text: model.available ? model.label : `${model.label}（.env 里还没填 ${model.missing_settings.join("、")}）`,
  })));
  modelSelect.value = candidates.find((model) => model.available).id;
  applyModel();
}

// 换了型号：seed 能不能填、有哪些参数可选、怎么收费，都跟着型号变。
function applyModel() {
  const modelCapability = selectedModelCapability();
  seedInput.disabled = !modelCapability.supports_seed;
  document.getElementById("seed-note").textContent = modelCapability.supports_seed
    ? SEED_HINT
    : "这个型号的接口不支持指定 seed，所以这里不能填。";
  document.getElementById("model-note").textContent = `价格：${selectedModel().cost_note}`;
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
      selectTab(document.getElementById("tab-tasks"));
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

// 先读型号清单、以前的评测和人工判定，再画任务列表和分镜工作流：它们都要用到型号清单。
Promise.all([loadMeta(), loadEvaluations(), loadVerdicts()]).then(() => {
  pollWhileBusy();
  initStoryboard();
});
