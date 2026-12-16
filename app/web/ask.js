// 对话框：说想做什么、传一张图、可以连着聊。后端判断这是哪一类事、贴上分类标签（画风、用途、需求），
// 按标签选型号、挑 skill，再照着 skill 把提示词改写好。这里把方案摆出来，并把左边的表单填好。
// 生成那一下有两种走法，都在这一个对话框里：
//   默认     摆出方案，等人点「开始生成」
//   勾了「仅自动生成免费任务」   只提交本页中明确免费、内容未被修改的方案
// 用到的接口：
//   GET  /api/intent/meta   Claude、GPT 哪家能用（决定输入框下面那行说明怎么写；云端可用时同时保留本地规则选项）
//   POST /api/intent        识别：这句话、之前的对话、传了几张图。回方案，提示词先是原话
//   POST /api/intent/rewrite  照着选中的 skill 改写提示词。这一步慢，所以方案先摆出来，提示词随后补上

const askForm = document.getElementById("ask-form");
const askInput = document.getElementById("ask-input");
const askButton = document.getElementById("ask-button");
const askThread = document.getElementById("ask-thread");
const askFile = document.getElementById("ask-file");
const askAttachment = document.getElementById("ask-attachment");
const askAuto = document.getElementById("ask-auto");
const askReset = document.getElementById("ask-reset");
const ASK_TONES = { clarify: "", out_of_scope: "bad" }; // 其余几类都是办得了的，用「过」的颜色
const askBrain = document.getElementById("ask-brain");
const askBrainField = document.getElementById("ask-brain-field");

const BRAIN_KEY = "ask-brain";

let askBrains = []; // 现在能做判断和改写的几家：[{ id, name, model }]，排在前面的先用
let askStyles = []; // 七个画风：[{ id, label, meaning }]
let askTurns = []; // 发给后端的对话：[{ role, text }]。只有点「重新开始」才清空；提交生成后还留着，下一句能接着上一个方案改
let askSubmittedNote = "已按上面的方案提交生成。"; // 提交生成后补进对话的那一句，以后端给的为准
let askBusy = false;
let recognition = null;
let activePlan = null;
let previewUrl = "";
// 自动生成只在本页生效。刷新或重新开始后，恢复手动确认。
askAuto.checked = false;
askAuto.setAttribute("autocomplete", "off");
let attachedFile = null; // 传上来的那张图。它只留在浏览器里，提交生成时才跟着表单发出去

async function initAsk() {
  const meta = await (await fetch("/api/intent/meta")).json();
  askBrains = meta.brains || [];
  askStyles = meta.styles || [];
  askSubmittedNote = meta.submitted_note || askSubmittedNote;
  if (askBrains.length > 0) {
    // 有云端模型时也可以明确指定使用免费的本地规则。
    const automatic = askBrains.filter((brain) => !meta.auto_brains || meta.auto_brains.includes(brain.id));
    askBrain.replaceChildren(
      ...automatic.slice(0, 1).map((brain) => el("option", { value: "auto", text: `自动（先 ${brain.name}）` })),
      el("option", { value: "rules", text: "本地规则" }),
      ...askBrains.map((brain) => el("option", { value: brain.id, text: brain.name })));
    let saved;
    try { saved = localStorage.getItem(BRAIN_KEY); } catch { /* 禁用存储时只在本页使用 */ }
    if (saved && [...askBrain.options].some((option) => option.value === saved)) askBrain.value = saved;
    askBrainField.hidden = false;
  }
  describeBrain();
}

// 输入框下面那行说明：现在是谁在判断
function describeBrain() {
  const note = document.getElementById("ask-note");
  if (!askBrains.length || askBrain.value === "rules") {
    note.title = "本地判断，保留原文，不调用云端识别。";
    note.textContent = "本地识别 · 免费";
    return;
  }
  const picked = askBrains.find((brain) => brain.id === askBrain.value);
  const first = picked || askBrains[0];
  const backup = !picked ? "自动模式可能改用其他已启用的识别模型。" : "";
  note.textContent = "识别与润色可能收费";
  note.title = `使用 ${first.model}，按成绩表和型号特点推荐。${backup}`;
}

askBrain.addEventListener("change", () => {
  describeBrain();
  try { localStorage.setItem(BRAIN_KEY, askBrain.value); } catch { /* 仍可使用当前选择 */ }
});


// ---- 传图 ----

function clearAttachment(next = null) {
  for (const input of [taskImage, document.getElementById("sb-image")]) {
    if (attachedFile && input?.files[0] === attachedFile) input.value = "";
  }
  attachedFile = next;
  if (!next) askFile.value = "";
  showAttachment();
}

function showAttachment() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = attachedFile ? URL.createObjectURL(attachedFile) : "";
  if (!attachedFile) {
    askAttachment.hidden = true;
    askAttachment.replaceChildren();
    return;
  }
  const remove = el("button", { className: "link-button", type: "button", text: "去掉", onclick: () => { retirePlan("参考图已移除，请重新发送需求。"); clearAttachment(); } });
  askAttachment.replaceChildren(
    el("img", { src: previewUrl, alt: "传上来的图" }),
    el("span", { text: attachedFile.name }), remove);
  askAttachment.hidden = false;
}

askFile.addEventListener("change", () => {
  const file = askFile.files[0];
  retirePlan("参考图已变更，请重新发送需求。");
  clearAttachment(file);
});

function copyReference(input) {
  input.value = "";
  if (!attachedFile) return;
  const carrier = new DataTransfer();
  carrier.items.add(attachedFile);
  input.files = carrier.files;
}

// ---- 把识别结果落到左边的表单上 ----

function setParam(name, value) {
  const field = selectedModelCapability().params.find((item) => item.name === name);
  const select = document.getElementById(`param-${name}`);
  if (!field || !select) return false;
  const index = field.options.findIndex((option) => String(option) === String(value));
  if (index >= 0) select.selectedIndex = index;
  return index >= 0;
}

function followRoute(route) {
  if (route.tab === "tasks") {
    const radio = [...form.querySelectorAll('input[name="capability"]')].find((item) => item.value === route.capability);
    if (!radio) throw new Error("暂不支持这种生成方式，请换个描述。");
    radio.checked = true;
    applyCapability();
    const option = route.model && [...modelSelect.options].find((item) => item.value === route.model.id && !item.disabled);
    let matched = Boolean(option);
    if (option) {
      modelSelect.value = route.model.id;
      applyModel();
      for (const [name, value] of Object.entries(route.params || {})) if (!setParam(name, value)) matched = false;
      updateCost();
    }
    taskPrompt.value = route.prompt;
    seedInput.value = "";
    if (selectedCapability().needs_input_image) copyReference(taskImage);
    reportTask("", "idle");
    selectTab(document.getElementById("tab-tasks"));
    return matched;
  } else if (route.tab === "storyboard") {
    recutOpen = route.view === "recut";
    if (route.view === "new") storyboard = null;
    storyboardMessage = "";
    selectTab(document.getElementById("tab-storyboard"));
    drawStoryboard(true);
    if (route.view === "new") {
      document.getElementById("sb-brief").value = route.brief;
      copyReference(document.getElementById("sb-image"));
    }
  } else if (route.tab === "summary") {
    selectTab(document.getElementById("tab-summary"));
    refreshSummary();
  }
}

// ---- 对话区 ----

function addTurn(role, ...children) {
  const item = el("li", { className: `ask-turn ${role}` }, ...children.filter(Boolean));
  askThread.append(item);
  askThread.hidden = false;
  askReset.hidden = false;
  askThread.scrollTop = askThread.scrollHeight;
  return item;
}

// 表单是唯一有效草稿。旧卡片仍可阅读，但不能再操作最新草稿。
function retirePlan(message = "历史方案") {
  if (!activePlan) return;
  for (const button of activePlan.item.querySelectorAll("button")) button.disabled = true;
  if (activePlan.promptNote.textContent.startsWith("正在润色")) activePlan.promptNote.textContent = "";
  activePlan.note.textContent = message;
  activePlan = null;
}

function updateAskState() {
  const locked = askBusy || taskSubmitting;
  askButton.disabled = askFile.disabled = askBrain.disabled = locked;
  askReset.disabled = taskSubmitting;
  askAuto.disabled = locked;
  askForm.setAttribute("aria-busy", String(locked));
  const remove = askAttachment.querySelector("button");
  if (remove) remove.disabled = locked;
  for (const button of activePlan?.item.querySelectorAll("button") || []) button.disabled = locked;
  if (activePlan?.start) activePlan.start.disabled = locked || activePlan.blocked;
}

function stopRecognition() {
  recognition?.abort();
  recognition = null;
  askBusy = taskPlanning = false;
  askButton.textContent = "发送";
  updateSubmitState();
  updateAskState();
}

function resetConversation() {
  retirePlan();
  stopRecognition();
  askTurns = [];
  clearAttachment();
}

askReset.addEventListener("click", () => {
  if (taskSubmitting) return;
  const field = activePlan?.field;
  if (field?.isConnected) field.value = "";
  resetConversation();
  askAuto.checked = false;
  askInput.value = "";
  askInput.setCustomValidity("");
  for (const img of askThread.querySelectorAll("img")) URL.revokeObjectURL(img.src);
  askThread.replaceChildren();
  askThread.hidden = true;
  askReset.hidden = true;
  askInput.focus();
});

// 输入中途改动时保留手填内容，已发出的识别或润色不再回写。
function editedDraft() {
  if (askBusy) {
    stopRecognition();
    if (!activePlan) addTurn("assistant", el("p", { text: "已保留你手动填写的内容。需要新方案时请重新发送。" }));
  }
  retirePlan("已保留你的修改，请在表单中确认。");
}
form.addEventListener("input", editedDraft);
form.addEventListener("change", editedDraft);
storyboardPanel.addEventListener("input", (event) => {
  if (["sb-brief", "sb-image"].includes(event.target.id)) editedDraft();
});
form.addEventListener("taskbusy", updateAskState);
form.addEventListener("tasksettled", ({ detail }) => {
  updateAskState();
  if (activePlan?.start) {
    activePlan.note.textContent = detail.message;
    if (detail.accepted) {
      // 这一张交出去了，但对话不清空：接着说「换成粉色调」时，判断的那一家还记得前面要的是什么
      retirePlan(detail.message);
      stopRecognition();
      clearAttachment();
      if (askTurns.length) askTurns.push({ role: "assistant", text: askSubmittedNote });
    }
  }
});

async function startGeneration(button, auto = false) {
  if (button !== activePlan?.start || button.disabled || taskSubmitting) return;
  if (!activePlan.matches()) return retirePlan("表单已变更，请在表单中确认。");
  const plan = activePlan;
  await submitTask(auto);
  if (activePlan === plan && formMessage.textContent) plan.note.textContent = formMessage.textContent;
}

// 七个画风排成一排，当前的那个标出来。点别的，就当成接着说了一句「画风换成某某」
function stylePicker(result) {
  const chips = askStyles.map((style) => el("button", {
    className: "chip", type: "button", text: style.label, title: style.meaning,
    "aria-pressed": String(style.id === result.style),
    onclick: (event) => { if (style.id !== result.style && activePlan?.item.contains(event.currentTarget)) sendText(`画风换成${style.label}`, false); },
  }));
  const note = result.style_stated ? "你指定的。" : "你没说画风，这是按内容推荐的起手类别。";
  return el("dd", {}, el("span", { className: "chips" }, ...chips), el("span", { className: "hint", text: `${note}点别的可以换。` }));
}

// 市面上几个型号的对比：平时收着，想看再展开
function comparisonTable(model) {
  const body = model.comparison.map((row) => el("tr", { className: row.picked ? "picked" : "" },
    el("td", {}, el("strong", { text: row.name }), el("span", { className: "hint", text: `${row.vendor} · ${row.status}` })),
    el("td", { text: row.why || "没有可用的对比资料。" }),
    el("td", {}, list(row.pros)),
    el("td", {}, list(row.cons))));
  const head = el("tr", {}, ...["型号", "对这句话", "长处", "短处"].map((text) => el("th", { text })));
  return el("details", { className: "checks" },
    el("summary", { text: `看 ${model.comparison.length} 个型号的对比` }),
    el("div", { className: "table-scroll" }, el("table", { className: "compare" }, el("thead", {}, head), el("tbody", {}, ...body))),
    el("p", { className: "hint", text: "长处短处来自厂商文档、提示词教程和公开盲测榜；写着「作者试过」的几条是本平台自己试的，样本很少。出处在 docs/intent/README.md。" }));
}

function list(items) {
  return el("ul", { className: "plain" }, ...(items || []).map((text) => el("li", { text })));
}

// 型号这一格：先说为什么选它，再一类一句说别的为什么没选
function modelCell(model, heading) {
  const cell = el("dd", {}, el("span", { text: heading || model.label }),
    el("span", { className: "hint" }, el("strong", { text: "为什么选它　" }), `${model.headline || ""}${model.reason}`));
  if (model.why_not?.length) {
    cell.append(el("span", { className: "hint" }, el("strong", { text: "为什么没选别的" })),
      el("ul", { className: "plain why-not" }, ...model.why_not.map((text) => el("li", { text }))));
  } else if (model.market_best) {
    cell.append(el("span", { className: "hint", text: `市面上更对口的是 ${model.market_best.name}（${model.market_best.status}）：${model.market_best.why}` }));
  }
  if (model.comparison && model.comparison.length) cell.append(comparisonTable(model));
  return cell;
}

// 把「打算怎么做」摆出来，让人看清了再点。只有走「任务」页的那几类才有「开始生成」
function planFor(result, matched) {
  const route = result.route;
  const rows = [];
  const tags = [result.tag_labels?.use, ...(result.tag_labels?.needs || [])].filter((tag) => tag && tag !== "其他");
  if (tags.length) {
    rows.push(el("dt", { text: "标签" }), el("dd", {}, el("span", { className: "chips" }, ...tags.map((text) => el("span", { className: "chip static", text })))));
  }
  if (result.style) rows.push(el("dt", { text: "画风" }), stylePicker(result));
  if (route.model) rows.push(el("dt", { text: "型号" }), modelCell(route.model));
  if (route.model_advice) rows.push(el("dt", { text: "出视频" }), modelCell(route.model_advice, `建议用 ${route.model_advice.label}`));
  if (result.skills?.length) {
    rows.push(el("dt", { text: "参考技巧" }), el("dd", {}, el("details", {},
      el("summary", { text: result.skills.map((skill) => skill.name).join(" · ") }), el("ul", { className: "plain" },
      ...result.skills.map((skill) => el("li", { title: `出处：${skill.source}` }, el("strong", { text: skill.name }), el("span", { text: `：${skill.does}` })))))));
  }
  const params = Object.entries(route.params || {});
  if (params.length) {
    const names = { duration: "时长", ratio: "比例", image_size: "尺寸", size: "尺寸" };
    rows.push(el("dt", { text: "参数" }),
      el("dd", { text: params.map(([name, value]) => `${names[name] || name} ${value}${name === "duration" ? " 秒" : ""}`).join("，") + "；其余用这个型号的默认值" }));
  }
  if (route.adjustments?.length) {
    rows.push(el("dt", { text: "需确认" }), el("dd", { className: "adjustment", text: route.adjustments.join(" ") }));
  }
  const forTasks = route.tab === "tasks";
  const promptLine = el("span", { text: forTasks ? route.prompt : route.brief });
  const promptNote = el("span", { className: "hint", text: result.rewrite_request ? "正在润色，手动编辑会保留你的修改。" : "" });
  const promptCell = el("dd", {}, promptLine, promptNote);
  rows.push(el("dt", { text: forTasks ? "提示词" : "简介" }), promptCell);
  const plan = el("dl", { className: "ask-plan" }, ...rows);

  const field = forTasks ? taskPrompt : document.getElementById("sb-brief");
  const snapshot = () => forTasks && selectedModelCapability() ? readTaskDraft().key : field.value;
  let expected = snapshot();
  const matches = () => field.isConnected && snapshot() === expected;
  const put = (text) => {
    promptLine.textContent = text;
    field.value = text;
    expected = snapshot();
  };
  const settle = (rewritten, problem) => {
    if (!matches()) return retirePlan("表单已变更，保留你的修改。");
    if (!rewritten) { promptNote.textContent = `${problem}已保留原文。`; return; }
    put(rewritten);
    promptNote.textContent = "已润色，可在表单中继续修改。";
    if (rewritten === result.brief) return;
    let usingOriginal = false;
    const toggle = el("button", { className: "link-button", type: "button", text: "改用我的原话", onclick: () => {
      if (activePlan?.plan !== plan || !matches()) return;
      usingOriginal = !usingOriginal;
      put(usingOriginal ? result.brief : rewritten);
      toggle.textContent = usingOriginal ? "改用润色后的" : "改用我的原话";
    } });
    promptCell.append(toggle);
  };
  if (result.rewritten) settle(forTasks ? route.prompt : route.brief, "");
  const built = { plan, promptNote, note: promptNote, field, matches, settle };
  if (!forTasks) return built;
  const blocked = route.needs_upload || !matched;
  const start = el("button", { className: "primary", type: "button", text: submitButton.textContent.replace(/^生成/, "开始生成"), onclick: () => startGeneration(start) });
  let hint = "";
  if (route.needs_upload) hint = "请上传参考图，再发送「传好了」。";
  else if (!matched) hint = "型号或参数不可用，请在表单中重新选择。";
  else if (route.adjustments?.length) hint = "参数与要求有差异，请核对后手动生成。";
  else if (taskPrice() !== 0) hint = "生成前需确认费用。";
  const note = el("span", { className: "hint", text: hint, role: "status" });
  const actions = el("div", { className: "ask-actions" }, start, note);
  return { ...built, actions, start, blocked, note };
}

function showAnswer(result, matched) {
  const tone = result.intent in ASK_TONES ? ASK_TONES[result.intent] : "ok";
  const facts = [result.reason && `判断依据 · ${result.reason}`, result.method_label].filter(Boolean);
  for (const step of result.steps || []) {
    if (step.usage) facts.push(`${step.step} ${step.seconds} 秒、${step.usage.input_tokens} + ${step.usage.output_tokens} token`);
  }
  const parts = [
    el("p", { className: "ask-line" }, el("span", { className: `badge ${tone}`.trim(), text: result.label }), el("span", { text: result.route.say })),
  ];
  if (result.choices?.length) {
    const options = el("div", { className: "ask-actions" });
    for (const choice of result.choices) {
      options.append(el("button", { type: "button", text: choice, onclick: () => {
        if (askBusy || taskSubmitting) return;
        if (askInput.value.trim()) { askInput.focus(); return; }
        askInput.value = choice;
        askInput.dispatchEvent(new Event("input", { bubbles: true }));
        askInput.focus();
      } }));
    }
    options.append(el("span", { className: "hint", text: "点选后可以补充细节，再发送。" }));
    parts.push(options);
  }
  let built = null;
  if (result.route.tab === "tasks" || (result.route.tab === "storyboard" && result.route.view === "new")) {
    built = planFor(result, matched);
    parts.push(built.plan, built.actions);
  }
  const factsLine = el("p", { className: "hint", text: facts.join(" · ") });
  parts.push(factsLine);
  // 没填密钥这件事输入框下面已经写了，不重复；这里只说「Claude 这次没成」这种临时的情况
  if (result.note && askBrains.length) parts.push(el("p", { className: "hint", text: result.note }));
  const item = addTurn("assistant", ...parts);
  if (built) {
    built.item = item;
    built.factsLine = factsLine;
    activePlan = built;
    updateAskState();
  }
  return built;
}

// 第 4 步：照着选中的 skill 改写。回 {prompt, usage, seconds}；没成抛出原因
async function rewritePrompt(request, signal) {
  const body = new FormData();
  for (const [name, value] of Object.entries(request)) body.append(name, name === "skills" ? JSON.stringify(value) : String(value));
  const response = await fetch("/api/intent/rewrite", { method: "POST", body, signal });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "改写没成。");
  return payload;
}

askInput.addEventListener("input", () => askInput.setCustomValidity(""));
askInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (!event.repeat && !askButton.disabled) askForm.requestSubmit();
});

askForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = askInput.value.trim();
  if (!text) { askInput.focus(); askInput.setCustomValidity("先写下你的创作想法"); askInput.reportValidity(); return; }
  if (askBusy || taskSubmitting) return; // 上一句还在识别：这一句先留在输入框里，等回话了再发
  askInput.value = ""; // 马上清空：等回话的这几秒里，人可以接着打下一句
  sendText(text);
});

// 发一句话给后端。输入框提交和点画风都走这里
async function sendText(text, allowAuto = true) {
  if (askBusy || taskSubmitting || !text.trim()) return;
  retirePlan();
  for (const option of askThread.querySelectorAll(".ask-actions button")) option.disabled = true;
  const controller = new AbortController();
  const { signal } = controller;
  recognition = controller;
  askBusy = taskPlanning = true;
  let auto = allowAuto && askAuto.checked;
  const cancelAuto = () => { auto = false; };
  askInput.addEventListener("input", cancelAuto, { signal });
  updateAskState();
  updateSubmitState();
  askButton.textContent = "识别中…";
  addTurn("user", el("p", { text }),
    attachedFile ? el("img", { src: URL.createObjectURL(attachedFile), alt: "传上来的图" }) : null);
  try {
    const body = new FormData();
    body.append("text", text);
    body.append("history", JSON.stringify(askTurns));
    body.append("attachments", attachedFile ? "1" : "0");
    body.append("rewrite", "later");
    body.append("method", askBrain.value || "rules");
    const response = await fetch("/api/intent", { method: "POST", body, signal });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "识别失败");
    if (payload.route.tab === "tasks") await taskMetaReady;
    if (payload.route.tab === "storyboard") await workspaceReady;
    if (signal.aborted) return;
    if (payload.route.tab === "tasks" && !capabilities.length) throw new Error("型号列表不可用，请刷新重试。");
    const matched = followRoute(payload.route);
    const built = showAnswer(payload, matched);
    if (payload.intent === "out_of_scope") {
      // 办不了的那句话不留在对话里，免得它把下一句也带偏
    } else {
      // 记下的不只是「走哪条流程」，还有定下的画风和合起来的内容（后端拼好的 memo）
      askTurns.push({ role: "user", text }, { role: "assistant", text: payload.memo || payload.route.say });
    }
    if (built && payload.rewrite_request) {
      askButton.textContent = "改写中…";
      try {
        const rewritten = await rewritePrompt(payload.rewrite_request, signal);
        if (signal.aborted) return;
        if (!rewritten.prompt?.trim()) throw new Error("润色结果为空。");
        built.settle(rewritten.prompt, "");
        if (rewritten.usage) built.factsLine.textContent += ` · 改写 ${rewritten.seconds} 秒、${rewritten.usage.input_tokens} + ${rewritten.usage.output_tokens} token`;
      } catch (error) {
        if (signal.aborted) return;
        auto = false;
        built.settle("", error.message || "润色失败。");
      }
    }
    if (activePlan === built && built?.start && !built.blocked && auto && askAuto.checked &&
        !askInput.value.trim() && !payload.question && !payload.ambiguous && !payload.needs_confirmation &&
        ["image", "poster_image", "video_clip"].includes(payload.intent) &&
        (!payload.note || !askBrains.length) && taskPrice() === 0) {
      stopRecognition();
      await startGeneration(built.start, true);
    }
  } catch (error) {
    if (signal.aborted) return;
    addTurn("assistant", el("p", { className: "form-message", text: error.message || "识别失败，请重新发送。" }));
    if (!askInput.value) askInput.value = text;
  } finally {
    if (recognition === controller) stopRecognition();
  }
}

initAsk().catch(() => {
  document.getElementById("ask-note").textContent = "无法读取识别设置，请刷新页面。";
});
