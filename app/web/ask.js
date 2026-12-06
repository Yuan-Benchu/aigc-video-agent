// 对话框：说想做什么、传一张图、可以连着聊。后端判断这是哪一类事、贴上分类标签（画风、用途、需求），
// 按标签选型号、挑 skill，再照着 skill 把提示词改写好。这里把方案摆出来，并把左边的表单填好。
// 生成那一下有两种走法，都在这一个对话框里：
//   默认     摆出方案，等人点「开始生成」
//   勾了「识别完直接开始生成」   识别完就提交，不再问
// 用到的接口：
//   GET  /api/intent/meta   Claude 能不能用（决定输入框下面那行说明怎么写）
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
const AUTO_KEY = "ask-auto-start";

let claudeAvailable = false;
let askStyles = []; // 七个画风：[{ id, label, meaning }]
let askTurns = []; // 发给后端的对话：[{ role, text }]。提交生成、点「重新开始」时清空
let askBusy = false;
let attachedFile = null; // 传上来的那张图。它只留在浏览器里，提交生成时才跟着表单发出去

async function initAsk() {
  const meta = await (await fetch("/api/intent/meta")).json();
  claudeAvailable = meta.claude_available;
  askStyles = meta.styles || [];
  document.getElementById("ask-note").textContent = meta.claude_available
    ? `由 Claude（${meta.model}）判断要办哪件事、贴标签、改写提示词；型号按成绩表和型号优缺点表选。`
    : "现在按关键词规则判断，不会改写提示词；在 .env 里填 ANTHROPIC_API_KEY 后改由 Claude 来做。";
  askAuto.checked = localStorage.getItem(AUTO_KEY) === "1";
}

askAuto.addEventListener("change", () => localStorage.setItem(AUTO_KEY, askAuto.checked ? "1" : "0"));

// ---- 传图 ----

function showAttachment() {
  if (!attachedFile) {
    askAttachment.hidden = true;
    askAttachment.replaceChildren();
    return;
  }
  const remove = el("button", { className: "link-button", type: "button", text: "去掉", onclick: () => { attachedFile = null; askFile.value = ""; showAttachment(); } });
  askAttachment.replaceChildren(
    el("img", { src: URL.createObjectURL(attachedFile), alt: "传上来的图" }),
    el("span", { text: attachedFile.name }), remove);
  askAttachment.hidden = false;
}

askFile.addEventListener("change", () => {
  attachedFile = askFile.files[0] || null;
  showAttachment();
});

// ---- 把识别结果落到左边的表单上 ----

function setParam(name, value) {
  const field = selectedModelCapability().params.find((item) => item.name === name);
  const select = document.getElementById(`param-${name}`);
  if (!field || !select) return;
  const index = field.options.findIndex((option) => String(option) === String(value));
  if (index >= 0) select.selectedIndex = index;
}

function followRoute(route) {
  if (route.tab === "tasks") {
    form.querySelector(`input[name="capability"][value="${route.capability}"]`).checked = true;
    applyCapability();
    const option = route.model && [...modelSelect.options].find((item) => item.value === route.model.id && !item.disabled);
    if (option) {
      modelSelect.value = route.model.id;
      applyModel();
      for (const [name, value] of Object.entries(route.params || {})) setParam(name, value);
      updateCost();
    }
    document.getElementById("prompt").value = route.prompt;
    if (attachedFile && selectedCapability().needs_input_image) {
      const carrier = new DataTransfer(); // 文件选择框不能直接赋值，要这样把图放进去
      carrier.items.add(attachedFile);
      document.getElementById("image").files = carrier.files;
    }
    selectTab(document.getElementById("tab-tasks"));
  } else if (route.tab === "storyboard") {
    recutOpen = route.view === "recut";
    if (route.view === "new") storyboard = null;
    storyboardMessage = "";
    selectTab(document.getElementById("tab-storyboard"));
    drawStoryboard(true);
    if (route.view === "new") document.getElementById("sb-brief").value = route.brief;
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

function resetConversation() {
  askTurns = [];
  attachedFile = null;
  askFile.value = "";
  showAttachment();
}

askReset.addEventListener("click", () => {
  resetConversation();
  askThread.replaceChildren();
  askThread.hidden = true;
  askReset.hidden = true;
  askInput.focus();
});

function startGeneration(button) {
  if (button) button.disabled = true;
  form.requestSubmit(); // 和点左边的「生成」是同一个动作，所以花费、防重复提交都走同一套
  addTurn("assistant", el("p", { className: "hint", text: "已提交。进度在右边「任务」页；提交不了的话，原因写在左边表单的「生成」按钮下面。" }));
  resetConversation(); // 这件事办完了，下一句话当成新的一件事
}

// 七个画风排成一排，当前的那个标出来。点别的，就当成接着说了一句「画风换成某某」
function stylePicker(result) {
  const chips = askStyles.map((style) => el("button", {
    className: "chip", type: "button", text: style.label, title: style.meaning,
    "aria-pressed": String(style.id === result.style),
    onclick: () => { if (style.id !== result.style) sendText(`画风换成${style.label}`); },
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

function modelCell(model, heading) {
  const cell = el("dd", {}, el("span", { text: heading || model.label }), el("span", { className: "hint", text: model.reason }));
  if (model.market_best) {
    cell.append(el("span", { className: "hint", text: `市面上更对口的是 ${model.market_best.name}（${model.market_best.status}）：${model.market_best.why}` }));
  }
  if (model.comparison && model.comparison.length) cell.append(comparisonTable(model));
  return cell;
}

// 把「打算怎么做」摆出来，让人看清了再点。只有走「任务」页的那几类才有「开始生成」
function planFor(result) {
  const route = result.route;
  const rows = [];
  const tags = [result.tag_labels.use, ...result.tag_labels.needs].filter(Boolean);
  if (tags.length) {
    rows.push(el("dt", { text: "标签" }), el("dd", {}, el("span", { className: "chips" }, ...tags.map((text) => el("span", { className: "chip static", text })))));
  }
  if (result.style) rows.push(el("dt", { text: "画风" }), stylePicker(result));
  if (route.model) rows.push(el("dt", { text: "型号" }), modelCell(route.model));
  if (route.model_advice) rows.push(el("dt", { text: "出视频" }), modelCell(route.model_advice, `建议用 ${route.model_advice.label}`));
  if (result.skills.length) {
    rows.push(el("dt", { text: "skill" }), el("dd", {}, el("ul", { className: "plain" },
      ...result.skills.map((skill) => el("li", { title: `出处：${skill.source}` }, el("strong", { text: skill.name }), el("span", { text: `：${skill.does}` }))))));
  }
  const params = Object.entries(route.params || {});
  if (params.length) {
    const names = { duration: "时长", ratio: "比例", image_size: "尺寸", size: "尺寸" };
    rows.push(el("dt", { text: "参数" }),
      el("dd", { text: params.map(([name, value]) => `${names[name] || name} ${value}${name === "duration" ? " 秒" : ""}`).join("，") + "；其余用这个型号的默认值" }));
  }
  const forTasks = route.tab === "tasks";
  const promptLine = el("span", { text: forTasks ? route.prompt : route.brief });
  const promptNote = el("span", { className: "hint", text: result.rewrite_request ? "正在照上面几张 skill 改写，先放的是你的原话…" : "" });
  const promptCell = el("dd", {}, promptLine, promptNote);
  rows.push(el("dt", { text: forTasks ? "提示词" : "简介" }), promptCell);
  const plan = el("dl", { className: "ask-plan" }, ...rows);

  // 改写好了以后把提示词换上去。没成就留着原话，并说明
  const put = (text) => {
    promptLine.textContent = text;
    if (forTasks) document.getElementById("prompt").value = text;
    else if (document.getElementById("sb-brief")) document.getElementById("sb-brief").value = text;
  };
  const settle = (rewritten, problem) => {
    if (!rewritten) { promptNote.textContent = `${problem}提示词用的是你的原话。`; return; }
    put(rewritten);
    promptNote.textContent = "这是照上面几张 skill 改写的，左边表单里还可以再改。";
    if (rewritten === result.brief) return;
    let usingOriginal = false;
    const toggle = el("button", { className: "link-button", type: "button", text: "改用我的原话", onclick: () => {
      usingOriginal = !usingOriginal;
      put(usingOriginal ? result.brief : rewritten);
      toggle.textContent = usingOriginal ? "改用润色后的" : "改用我的原话";
    } });
    promptCell.append(toggle);
  };
  if (result.rewritten) settle(forTasks ? route.prompt : route.brief, "");
  if (!forTasks) return { plan, actions: null, start: null, settle };

  const start = el("button", { className: "primary", type: "button", text: submitButton.textContent.replace("生成", "开始生成"), onclick: () => startGeneration(start) });
  const blocked = route.needs_upload || !route.model;
  start.disabled = blocked || Boolean(result.rewrite_request); // 提示词还在改写时先不让点
  const actions = el("div", { className: "ask-actions" }, start,
    route.needs_upload ? el("span", { className: "hint", text: "先点「＋」把图传上来，再发一句「传好了」。" }) : null);
  return { plan, actions, start, settle: (rewritten, problem) => { settle(rewritten, problem); start.disabled = blocked; } };
}

function showAnswer(result) {
  const tone = result.intent in ASK_TONES ? ASK_TONES[result.intent] : "ok";
  const facts = [`凭什么：${result.reason}`, result.method_label];
  for (const step of result.steps) {
    if (step.usage) facts.push(`${step.step} ${step.seconds} 秒、${step.usage.input_tokens} + ${step.usage.output_tokens} token`);
  }
  const parts = [
    el("p", { className: "ask-line" }, el("span", { className: `badge ${tone}`.trim(), text: result.label }), el("span", { text: result.route.say })),
  ];
  let built = null;
  if (result.route.tab === "tasks" || (result.route.tab === "storyboard" && result.route.view === "new")) {
    built = planFor(result);
    parts.push(built.plan, built.actions);
  }
  const factsLine = el("p", { className: "hint", text: facts.join(" · ") });
  parts.push(factsLine);
  // 没填密钥这件事输入框下面已经写了，不重复；这里只说「Claude 这次没成」这种临时的情况
  if (result.note && claudeAvailable) parts.push(el("p", { className: "hint", text: result.note }));
  addTurn("assistant", ...parts);
  if (built) built.factsLine = factsLine;
  return built;
}

// 第 4 步：照着选中的 skill 改写。回 {prompt, usage, seconds}；没成抛出原因
async function rewritePrompt(request) {
  const body = new FormData();
  for (const [name, value] of Object.entries(request)) body.append(name, name === "skills" ? JSON.stringify(value) : String(value));
  const response = await fetch("/api/intent/rewrite", { method: "POST", body });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "改写没成。");
  return payload;
}

askForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = askInput.value.trim();
  if (!text) { askInput.focus(); return; }
  if (askBusy) return; // 上一句还在识别：这一句先留在输入框里，等回话了再发
  askInput.value = ""; // 马上清空：等回话的这几秒里，人可以接着打下一句
  sendText(text);
});

// 发一句话给后端。输入框提交和点画风都走这里
async function sendText(text) {
  if (askBusy) return;
  askBusy = true;
  askButton.textContent = "识别中…";
  addTurn("user", el("p", { text }),
    attachedFile ? el("img", { src: URL.createObjectURL(attachedFile), alt: "传上来的图" }) : null);
  try {
    const body = new FormData();
    body.append("text", text);
    body.append("history", JSON.stringify(askTurns));
    body.append("attachments", attachedFile ? "1" : "0");
    body.append("rewrite", "later");
    const response = await fetch("/api/intent", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "识别失败");
    followRoute(payload.route);
    const built = showAnswer(payload);
    if (payload.intent === "out_of_scope") {
      // 办不了的那句话不留在对话里，免得它把下一句也带偏
    } else {
      askTurns.push({ role: "user", text }, { role: "assistant", text: payload.route.say });
    }
    if (built && payload.rewrite_request) {
      askButton.textContent = "改写中…";
      try {
        const rewritten = await rewritePrompt(payload.rewrite_request);
        built.settle(rewritten.prompt, "");
        built.factsLine.textContent += ` · 改写 ${rewritten.seconds} 秒、${rewritten.usage.input_tokens} + ${rewritten.usage.output_tokens} token`;
      } catch (error) {
        built.settle("", error.message || "改写没成。");
      }
    }
    if (built && built.start && !built.start.disabled && askAuto.checked) startGeneration(built.start);
  } catch (error) {
    addTurn("assistant", el("p", { className: "form-message", text: error.message || "没连上后端，请再发一次。" }));
    if (!askInput.value) askInput.value = text; // 没发成的那句话放回去，不用重打
  } finally {
    askBusy = false;
    askButton.textContent = "发送";
    askInput.focus({ preventScroll: true });
  }
}

initAsk();
