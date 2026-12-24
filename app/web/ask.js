// 对话框：说想做什么、传一张图、可以连着聊。后端判断这是哪一类事、贴上分类标签（画风、用途、需求），
// 按标签选型号、挑 skill，再照着 skill 把提示词改写好。这里把方案摆出来，并把左边的表单填好。
// 生成那一下有两种走法，都在这一个对话框里：
//   默认     摆出方案，等人点「开始生成」
//   勾了「仅自动生成免费任务」   只提交本页中明确免费、内容未被修改的方案
// 对话存在后端，是一条条编了号的记录。这个文件管画：一条记录画成什么样、怎么填进表单（从 drawItem 看起）。
// 怎么存、怎么等后端办完、断了怎么接上，在 conversation.js。
// 用到的接口：
//   GET  /api/intent/meta   Claude、GPT 哪家能用（决定输入框下面那行说明怎么写、「判断交给」里列哪几家）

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
let askRelay = []; // 自动模式先判的两个便宜型号。空的就是不接力，由排第一的那家判
let askStyles = []; // 七个画风：[{ id, label, meaning }]
let askKinds = []; // 会生成东西的几类：[{ id, label }]。判错了从这里挑对的
const filledText = { tasks: "", storyboard: "" }; // 平台往两张表单里填进去的那一版。和现在框里的一比，就知道人动没动过
const formPlans = { tasks: "", storyboard: "" }; // 两张表单里最近一次填的是哪个方案
let lastTab = ""; // 最近一次填的是哪张表单
let askBusy = false; // 后端正在办一句话：不收下一句，也不让点生成
let sending = null; // 这一页自己发出去、还没办完的那句 { auto: 办完要不要直接生成 }。别的标签页发的、刷新之前发的不算
let lastItem = null; // 画过的最后一条记录
let lastSaid = null; // 用户最后说的那一句
let activePlan = null;
let lastCard = null; // 最后那张方案卡，停用了的也算。retiredWords 是停用以后上面写的那句话
let retiredWords = "";
let heldSplit = null; // 等大纲时锁住的那颗「拆成镜头」
let previewUrl = "";
// 自动生成只在本页生效。刷新或重新开始后，恢复手动确认。
askAuto.checked = false;
askAuto.setAttribute("autocomplete", "off");
let attachedFile = null; // 传上来的那张图。跟着对话在本机存一份，提交生成时才跟着表单发出去

async function initAsk() {
  const meta = await (await fetch("/api/intent/meta")).json();
  askBrains = meta.brains || [];
  askRelay = meta.relay || [];
  askStyles = meta.styles || [];
  askKinds = (meta.intents || []).filter((item) => (meta.generating || []).includes(item.id));
  if (askBrains.length > 0) {
    // 听懂用户归大模型。关键词规则不在这里选：几家都没回来时才由它顶一下，方案里会写明
    const automatic = askBrains.filter((brain) => !meta.auto_brains || meta.auto_brains.includes(brain.id));
    askBrain.replaceChildren(
      ...automatic.slice(0, 1).map((brain) => el("option", { value: "auto", text: askRelay.length ? "自动（便宜的先判）" : `自动（先 ${brain.name}）` })),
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
  if (!askBrains.length) {
    note.title = "在 .env 里填 Claude 或 GPT 的密钥，就由大模型来听懂你要什么。";
    note.textContent = "还没接大模型，先按关键词猜，猜错了可以改";
    return;
  }
  const picked = askBrains.find((brain) => brain.id === askBrain.value);
  const first = picked || askBrains[0];
  note.textContent = "识别与润色可能收费";
  note.title = !picked && askRelay.length
    ? `先由 ${askRelay.join(" 和 ")} 各判一遍，说法一样就用，不一样再问 ${first.model}。润色和写大纲用 ${first.model}。`
    : `使用 ${first.model}，按成绩表和型号特点推荐。${picked ? "" : "自动模式可能改用其他已启用的识别模型。"}`;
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
  const remove = el("button", { className: "link-button", type: "button", text: "去掉", onclick: () => {
    retireByHand("参考图已移除，请重新发送需求。");
    clearAttachment();
    keepAttachment().catch(() => {});
  } });
  askAttachment.replaceChildren(
    el("img", { src: previewUrl, alt: "传上来的图" }),
    el("span", { text: attachedFile.name }), remove);
  askAttachment.hidden = false;
}

askFile.addEventListener("change", () => {
  const file = askFile.files[0];
  retireByHand("参考图已变更，请重新发送需求。");
  clearAttachment(file);
  keepAttachment().catch(() => {});
});

function putFile(input, file) {
  const carrier = new DataTransfer();
  carrier.items.add(file);
  input.files = carrier.files;
}

function copyReference(input) {
  if (restoring && lastSaid.picture?.file !== restoredPicture) return; // 补画以前的：现在附着的这张图，是说完那句以后才换上的
  if (attachedFile) putFile(input, attachedFile);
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

function planField(tab) {
  // 去看老项目时，写了一半的新建表单不在页面上，但还留着（storyboard.js 的 newForm）
  return tab === "tasks" ? taskPrompt : document.getElementById("sb-brief") || newForm?.querySelector("#sb-brief");
}

// 人自己写的那一版，还没交。没动过平台填的就回空
function ownText(tab) {
  const text = planField(tab)?.value || "";
  return text.trim() && text !== filledText[tab] ? text : "";
}

function fillPlan(tab, text) {
  planField(tab).value = text;
  filledText[tab] = planField(tab).value;
}

// keep：只是改正类别，而人已经动手改过内容，就接着用他的那一版
function followRoute(route, keep) {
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
    if (!keep) fillPlan("tasks", route.prompt);
    seedInput.value = "";
    if (selectedCapability().needs_input_image) {
      if (!attachedFile) taskImage.value = "";
      copyReference(taskImage);
    }
    reportTask("", "idle");
    selectTab(document.getElementById("tab-tasks"));
    return matched;
  } else if (route.tab === "storyboard") {
    recutOpen = route.view === "recut";
    if (route.view === "new") {
      storyboard = null;
      if (storyboardBusy) newForm = null; // 那一张正在提交，这个方案另开一张
    }
    storyboardMessage = "";
    selectTab(document.getElementById("tab-storyboard"));
    drawStoryboard(true);
    if (route.view === "new") {
      if (!keep) {
        fillPlan("storyboard", route.brief);
        if (route.shot_count) document.getElementById("sb-count").value = String(route.shot_count);
      }
      copyReference(document.getElementById("sb-image"));
    }
  } else if (route.tab === "summary") {
    selectTab(document.getElementById("tab-summary"));
    refreshScores();
  }
}

// ---- 对话区 ----

function addTurn(role, ...children) {
  const item = el("li", { className: `ask-turn ${role}` }, ...children.filter(Boolean));
  askThread.append(item);
  askThread.hidden = askReset.hidden = askDelete.hidden = false;
  if (!restoring) revealTurn(item); // 补画以前的，都画完了再滚
  return item;
}

// 只在这一页上说一声，不进记录：没发出去、停在半路。下回他再说话、再点时擦掉。
// 说的就是正办着的这件事的（untilNews），来了新记录也擦掉：那句话已经过时了
function sayInPassing(text, { button = null, untilNews = Boolean(button) } = {}) {
  addTurn("assistant", el("p", { className: "form-message", text }), button && el("div", { className: "ask-actions" }, button))
    .dataset.passing = untilNews ? "news" : "act";
}
const clearPassing = (kind = "") => askThread.querySelectorAll(kind ? `[data-passing=${kind}]` : "[data-passing]").forEach((line) => line.remove());

// 平时滚到最底下。方案比对话区还高时停在它的第一行，不然「判得不对？」和提示词要往回翻才看得到
function revealTurn(item) {
  askThread.scrollTop = item.offsetHeight > askThread.clientHeight ? item.offsetTop - askThread.offsetTop : askThread.scrollHeight;
}

// 表单是唯一有效草稿。旧卡片仍可阅读，但不能再操作最新草稿。
function retirePlan(message = "历史方案") {
  if (!activePlan) return;
  for (const button of activePlan.item.querySelectorAll("button")) button.disabled = true;
  if (activePlan.promptNote.textContent.startsWith("正在")) activePlan.promptNote.textContent = "";
  activePlan.note.textContent = retiredWords = message;
  activePlan = null;
}

// 是人自己动了表单、换了图才停用的，记下来：刷新以后它还是停用的
function retireByHand(message) {
  const card = activePlan;
  retirePlan(message);
  if (card) putDesk({ retired: { plan_id: card.result.plan_id, using: card.using(), words: message } }, { keepalive: true }).catch(() => {});
}

function updateAskState() {
  const locked = askBusy || taskSubmitting;
  askButton.disabled = askFile.disabled = askBrain.disabled = locked;
  askReset.disabled = askDelete.disabled = taskSubmitting;
  askAuto.disabled = locked;
  askForm.setAttribute("aria-busy", String(locked));
  const remove = askAttachment.querySelector("button");
  if (remove) remove.disabled = locked;
  for (const button of activePlan?.item.querySelectorAll("button") || []) button.disabled = locked;
  if (activePlan?.start) activePlan.start.disabled = locked || activePlan.blocked;
  // 最后那张卡片上的「判得不对？」。人动手改过表单以后，方案不算当前的了，但类别还能改
  const fixer = [...askThread.querySelectorAll(".kind-fixer")].pop();
  if (fixer) {
    fixer.disabled = taskSubmitting || (askBusy && !activePlan); // 正在写大纲时也能改：改了就不等那一份了
    if (!fixer.disabled) fixer.selectedIndex = 0;
  }
}

// 大纲还在写的那几秒，表单里填的是用户那句原话，这时候拆镜头等于跳过了大纲。先锁住，写好了、没写成、人动手改了，都会放开
function holdSplit(button) {
  if (heldSplit) { heldSplit.disabled = false; heldSplit.textContent = "拆成镜头"; }
  heldSplit = button;
  if (heldSplit) { heldSplit.disabled = true; heldSplit.textContent = "大纲还在写，写好再拆"; }
}

function lockAsk(label) {
  askBusy = taskPlanning = true;
  askButton.textContent = label;
  updateSubmitState();
  updateAskState();
}

function releaseAsk() {
  holdSplit(null);
  askBusy = taskPlanning = false;
  askButton.textContent = "发送";
  updateSubmitState();
  updateAskState();
}

// 这一页清空，两张表单和之前的方案也没关系了
function clearAsk() {
  const field = activePlan?.field;
  if (field?.isConnected) field.value = "";
  retirePlan();
  releaseAsk();
  planSources.tasks = planSources.storyboard = null;
  formPlans.tasks = formPlans.storyboard = lastTab = retiredWords = "";
  sending = lastItem = lastSaid = lastCard = null;
  clearAttachment();
  askAuto.checked = false;
  askThread.replaceChildren();
  askThread.hidden = askReset.hidden = askDelete.hidden = true;
}

askReset.addEventListener("click", (event) => {
  // 连点两次「发送」：第一下发出去以后版面往上挪，第二下正好落在这颗按钮上，不能当成要清空
  if (taskSubmitting || event.detail > 1) return;
  if (askBusy) dropWork();
  leaveConversation();
  askInput.value = "";
  askInput.setCustomValidity("");
  askInput.focus();
});

// 输入中途改动时保留手填内容，已发出的识别或润色不再回写。
function editedDraft() {
  if (askBusy && !restoring) {
    dropWork();
    sending = null;
    releaseAsk();
    if (!activePlan) sayInPassing(EDITED_WHILE_JUDGING, { untilNews: true });
  }
  retireByHand(EDITED_BY_HAND);
}
for (const kind of ["input", "change"]) {
  form.addEventListener(kind, () => {
    editedDraft();
    keepForm("tasks");
  });
}
storyboardPanel.addEventListener("input", (event) => {
  if (["sb-brief", "sb-image"].includes(event.target.id)) editedDraft();
  if (newForm?.contains(event.target)) keepForm("storyboard");
});
form.addEventListener("taskbusy", updateAskState);
form.addEventListener("tasksettled", ({ detail }) => {
  updateAskState();
  if (activePlan?.start) {
    activePlan.note.textContent = detail.message;
    if (detail.accepted) {
      // 这一张交出去了，但对话不清空：接着说「换成粉色调」时，判断的那一家还记得前面要的是什么
      const { plan_id } = activePlan.result;
      retirePlan(detail.message);
      releaseAsk();
      clearAttachment();
      tellConversation("/submitted", { plan_id, message: detail.message }).catch(() => {}); // 没记上也看得出来：任务里带着方案的编号
    }
  }
});

async function startGeneration(button, auto = false) {
  if (button !== activePlan?.start || button.disabled || taskSubmitting) return;
  if (!activePlan.matches()) return retireByHand("表单已变更，请在表单中确认。");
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
  const note = !result.style ? "还没定画风。" : result.style_stated ? "你指定的。" : "你没说画风，这是按内容推荐的起手类别。";
  return el("dd", {}, el("span", { className: "chips" }, ...chips), el("span", { className: "hint", text: `${note}点别的可以换。` }));
}

// 为什么没选别的、市面上几个型号的对比：平时收着，想看再展开。不收的话两个型号就占掉大半张卡片
function comparisonTable(model) {
  const body = model.comparison.map((row) => el("tr", { className: row.picked ? "picked" : "" },
    el("td", {}, el("strong", { text: row.name }), el("span", { className: "hint", text: `${row.vendor} · ${row.status}` })),
    el("td", { text: row.why || "没有可用的对比资料。" }),
    el("td", {}, list(row.pros)),
    el("td", {}, list(row.cons))));
  const head = el("tr", {}, ...["型号", "对这句话", "长处", "短处"].map((text) => el("th", { text })));
  return [
    el("div", { className: "table-scroll" }, el("table", { className: "compare" }, el("thead", {}, head), el("tbody", {}, ...body))),
    el("p", { className: "hint", text: "长处短处来自厂商文档、提示词教程和公开盲测榜；写着「作者试过」的是本平台自己试的，试了几条写在那一句里。出处在 docs/intent/README.md。" }),
  ];
}

function list(items) {
  return el("ul", { className: "plain" }, ...(items || []).map((text) => el("li", { text })));
}

// 型号这一格：先说为什么选它。别的为什么没选，一类一句，和对比表一起收着
function modelCell(model, heading) {
  const cell = el("dd", {}, el("span", { text: heading || model.label }),
    el("span", { className: "hint" }, el("strong", { text: "为什么选它　" }), `${model.headline || ""}${model.reason}`));
  const others = [];
  if (model.why_not?.length) {
    others.push(el("ul", { className: "plain why-not" }, ...model.why_not.map((text) => el("li", { text }))));
  } else if (model.market_best) {
    others.push(el("p", { className: "hint", text: `市面上更对口的是 ${model.market_best.name}（${model.market_best.status}）：${model.market_best.why}` }));
  }
  const compared = model.comparison?.length || 0;
  if (compared) others.push(...comparisonTable(model));
  if (others.length) {
    const title = [model.why_not?.length && "为什么没选别的", compared && `${compared} 个型号的对比`].filter(Boolean).join("，") || "市面上更对口的";
    cell.append(el("details", {}, el("summary", { text: title }), ...others));
  }
  return cell;
}

// 参数这一格。成片的比例和总长是整条片子的，下一页拿比例去对每个型号能选的档位
function paramsText(route) {
  if (route.tab === "storyboard") {
    const film = route.film_params || {};
    return [film.aspect_ratio && `比例 ${film.aspect_ratio}`, film.duration_seconds && `总长 ${film.duration_seconds} 秒`,
      route.shot_count && `${route.shot_count} 个镜头`].filter(Boolean).join("，");
  }
  const names = { duration: "时长", ratio: "比例", image_size: "尺寸", size: "尺寸" };
  const params = Object.entries(route.params || {}).map(([name, value]) => `${names[name] || name} ${value}${name === "duration" ? " 秒" : ""}`);
  return params.length ? `${params.join("，")}；其余用这个型号的默认值` : "";
}

// 大纲写好了，定拆几镜，并在表单里说清为什么是这个数。判断那一步读出了镜头数就用它：用户自己说的，或者照他点名的数出来的。
// 没读出来，点名要拍的多、默认的镜头装不下才加。他已经在表单里改过的不动。written.adjustments 是按新的镜头数重算的「需确认」
function settleShotCount(sheet, result, written) {
  const { route } = result;
  const picker = sheet.querySelector("#sb-count");
  if (picker.value !== String(route.shot_count)) return;
  const usual = route.shot_count;
  if (!result.shot_count) {
    route.shot_count = written.shot_count;
    if (written.adjustments) route.adjustments = written.adjustments;
    picker.value = String(route.shot_count);
  }
  const named = `你点名要拍 ${written.to_shoot.length} 样，`;
  let why = `你没说几镜，先拆 ${usual} 镜。`;
  if (result.shots_said && result.shot_count === usual) why = `照你的话，拆 ${usual} 镜。`;
  else if (result.shots_said) why = `${result.shot_count ? `你要 ${result.shot_count} 镜，这里只能拆 2 到 6 镜` : "没认准你要几镜"}，先拆 ${route.shot_count} 镜。`;
  else if (route.shot_count > usual) why = `${named}${usual} 镜装不下，先拆 ${route.shot_count} 镜。`;
  else if (result.shot_count) why = `${named}先拆 ${usual} 镜。`;
  sheet.querySelector("#sb-count-why").textContent = `${why}可以改。`;
}

// 把「打算怎么做」摆出来，让人看清了再点。只有走创作台的那几类才有「开始生成」。
// own 是人自己改过、还没交的那一版；keep 是要不要接着用它
function planFor(result, matched, own, keep) {
  const route = result.route;
  const forTasks = route.tab === "tasks";
  const term = el("dt");
  const promptLine = el("span", { className: "draft-text" });
  const switches = el("span", { className: "task-actions" });
  const promptNote = el("span", { className: "hint" });
  // 大纲里缺了要紧的，接口给一句要问用户的话。大纲是随后才写好的，这句也跟着它来
  const askTerm = el("dt", { text: "请补充" });
  const askLine = el("dd", { className: "adjustment" });
  const showAsk = (question) => {
    askLine.textContent = question || "";
    askTerm.hidden = askLine.hidden = !question;
  };
  showAsk(route.ask);
  // 用户点名要拍的，写大纲时抄下来的。拆镜头时一样样对，所以摆出来让人看一眼抄全了没有
  const namedTerm = el("dt", { text: "点名要拍" });
  const namedChips = el("span", { className: "chips" });
  const namedCell = el("dd", {}, namedChips);
  const showNamed = (items) => {
    namedChips.replaceChildren(...items.map((text) => el("span", { className: "chip static", text })));
    namedTerm.hidden = namedCell.hidden = !items.length;
  };
  showNamed([]);
  // 镜头数要等大纲写好、数出点了几样才定，这两行跟着它改
  const paramsTerm = el("dt", { text: "参数" });
  const paramsCell = el("dd");
  const adjustTerm = el("dt", { text: "需确认" });
  const adjustCell = el("dd", { className: "adjustment" });
  const showParams = () => {
    paramsCell.textContent = paramsText(route);
    adjustCell.textContent = (route.adjustments || []).join(" ");
    paramsTerm.hidden = paramsCell.hidden = !paramsCell.textContent;
    adjustTerm.hidden = adjustCell.hidden = !adjustCell.textContent;
  };
  showParams();
  const rows = [term, el("dd", {}, promptLine, promptNote, switches), askTerm, askLine, namedTerm, namedCell,
    paramsTerm, paramsCell, adjustTerm, adjustCell];
  const tags = [result.tag_labels?.use, ...(result.tag_labels?.needs || [])].filter((tag) => tag && tag !== "其他");
  if (tags.length) {
    rows.push(el("dt", { text: "标签" }), el("dd", {}, el("span", { className: "chips" }, ...tags.map((text) => el("span", { className: "chip static", text })))));
  }
  rows.push(el("dt", { text: "画风" }), stylePicker(result));
  if (route.model) rows.push(el("dt", { text: "型号" }), modelCell(route.model));
  if (route.model_advice) {
    rows.push(el("dt", { text: "出图" }), modelCell(route.model_advice.image), el("dt", { text: "出视频" }), modelCell(route.model_advice.video));
  }
  if (result.skills?.length) {
    rows.push(el("dt", { text: "参考技巧" }), el("dd", {}, el("details", {},
      el("summary", { text: result.skills.map((skill) => skill.name).join(" · ") }), el("ul", { className: "plain" },
      ...result.skills.map((skill) => el("li", { title: `出处：${skill.source}` }, el("strong", { text: skill.name }), el("span", { text: `：${skill.does}` })))))));
  }
  const plan = el("dl", { className: "ask-plan" }, ...rows);

  const field = planField(route.tab);
  const snapshot = () => forTasks && selectedModelCapability() ? readTaskDraft().key : field.value;
  let expected;
  const matches = () => field.isConnected && snapshot() === expected;
  // 这一格能换的几版。用着其中一版，另外几版各给一个按钮
  const versions = {
    own: { text: own, button: "换回我改过的", title: "大纲" },
    // 平台能拿用户的原话直接当大纲，是因为他已经照格子写好了
    original: { text: result.brief, button: "改用我的原话", title: route.outline_ready && !result.rewritten ? "大纲" : "你的原话" },
    written: { text: "", button: forTasks ? "改用润色后的" : "改用写好的大纲", title: "大纲" },
  };
  let using = "", chosen = ""; // 现在用着哪一版；人自己点着换过的话，是哪一版
  const use = (name) => {
    using = name;
    const { text, title } = versions[name];
    promptLine.textContent = text;
    if (name === "own") field.value = text;
    else fillPlan(route.tab, text);
    expected = snapshot();
    term.textContent = forTasks ? "提示词" : title;
    const others = Object.entries(versions).filter(([, other]) => other.text && other.text !== text);
    switches.replaceChildren(...others.map(([other, { button }]) => el("button", { className: "link-button", type: "button", text: button, onclick: () => {
      if (activePlan?.plan !== plan || !matches()) return;
      choose(other);
      keepForm(route.tab);
    } })));
  };
  const choose = (name) => { chosen = name; use(name); };
  // written 是接口回的那一份：prompt（提示词或大纲）、ask，写大纲时还有点名清单和镜头数。没写成时是空的，problem 说为什么
  const settle = (written, problem = "") => {
    if (!matches()) return retirePlan(field.isConnected ? "表单已变更，保留你的修改。" : "大纲写好时那张表单已经关了，没填进去。要用就再发一次。");
    if (!written) {
      promptNote.replaceChildren(`${problem}${forTasks ? "已保留原文。" : "大纲没写成，用的是你的原话。"}　`, resumeButton("再写一次"));
      return;
    }
    versions.written.text = written.prompt;
    if (written.ask) showAsk(written.ask);
    use("written");
    if (written.named) {
      planSources.storyboard.named = written.named; // 拆镜头时跟着大纲一起交
      showNamed(written.to_shoot);
      settleShotCount(field.form, result, written);
      showParams();
    }
    promptNote.textContent = forTasks ? "已润色，可在表单中继续修改。" : "大纲写好了，在下面的表单里改到满意再拆镜头。";
  };
  use(keep ? "own" : "original");
  if (keep) promptNote.textContent = "只换了类别，内容还是你改过的那一版。";
  else if (result.rewritten) settle({ prompt: forTasks ? route.prompt : route.brief });
  else if (result.rewrite_request) promptNote.textContent = writingNote(forTasks);
  else if (!forTasks && !route.outline_ready) promptNote.textContent = "还没写成大纲，在下面的表单里补几句再拆镜头。";
  const built = { result, tab: route.tab, plan, promptNote, note: promptNote, field, matches, settle, choose, using: () => using, chosen: () => chosen };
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

// 判错了就在这里改。改一次等于标了一条数据：以后算「线上判对几成」就靠它
function kindFixer(result) {
  const others = askKinds.filter((kind) => kind.id !== result.intent);
  if (!result.plan_id || !others.length) return null;
  const picker = el("select", { className: "kind-fixer", "aria-label": "判得不对？选对的类别", onchange: () => {
    const [kind, label] = [picker.value, picker.selectedOptions[0].textContent]; // 先记下：停下来时下拉会复位
    if (askBusy) { // 正在写的那份大纲是按错的类别写的，不等了。后端收到改正，那一份也就不要了
      hangUp();
      releaseAsk();
    }
    correctKind(result.plan_id, kind, label);
  } },
    el("option", { value: "", text: "判得不对？", selected: true, disabled: true }),
    ...others.map((kind) => el("option", { value: kind.id, text: kind.label })));
  // 收着的时候按上下键，浏览器会直接换一项并当成选好了。改成先展开，按回车才算
  picker.addEventListener("keydown", (event) => {
    if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    picker.showPicker();
  });
  return picker;
}

function showAnswer(result, matched, own, keep) {
  const tone = result.intent in ASK_TONES ? ASK_TONES[result.intent] : "ok";
  const facts = [result.reason && `判断依据 · ${result.reason}`, result.method_label].filter(Boolean);
  for (const step of result.steps || []) {
    if (step.usage) facts.push(`${step.step} ${step.seconds} 秒、${step.usage.input_tokens} + ${step.usage.output_tokens} token`);
  }
  const parts = [
    el("p", { className: "ask-line" }, el("span", { className: `badge ${tone}`.trim(), text: result.label }),
      result.scene_label ? el("span", { className: "hint", text: `场景：${result.scene_label}` }) : null,
      el("span", { text: result.route.say }), kindFixer(result)),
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
  if (result.hold && !result.question) parts.push(el("p", { className: "hint", text: "你说先别生成，方案先放着，等你点了才开始。" }));
  let built = null;
  if (result.route.tab === "tasks" || (result.route.tab === "storyboard" && result.route.view === "new")) {
    built = planFor(result, matched, own, keep);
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
    activePlan = lastCard = built;
    retiredWords = "";
    updateAskState();
  }
  return built;
}

askInput.addEventListener("input", () => {
  askInput.setCustomValidity("");
  if (sending) sending.auto = false; // 又打字了，多半还有话要说，写好了也先别替他生成
});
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

// ---- 发出去 ----

// 说一句话。输入框提交和点画风都走这里
function sendText(text, allowAuto = true) {
  if (!text.trim()) return;
  return converse(text, allowAuto, { method: askBrain.value || "auto" });
}

// 改正类别。对话记录里记成用户说的一句话，下一句接着聊时，判断的那一家才知道已经改过
function correctKind(planId, kind, label) {
  // 填着这个方案的那张表单，人要是动手改过，就只换类别，接着用他的那一版
  const keep = Object.keys(planSources).find((tab) => planSources[tab]?.plan_id === planId && ownText(tab)) || "";
  return converse(`应该是${label}`, false, { corrects: planId, intent: kind }, keep);
}

// 先交给后端存好，画面等那条记录回来再画：看得到的，就是存下来的
async function converse(text, allowAuto, fields, keep = "") {
  if (askBusy || taskSubmitting) return;
  lockAsk("识别中…"); // 发之前就锁住，连点两下，第二下进不来
  clearPassing();
  const mine = sending = { auto: allowAuto && askAuto.checked };
  const own = { tasks: ownText("tasks"), storyboard: storyboardBusy ? "" : ownText("storyboard") }; // 正在拆镜头的那张已经交出去了
  const forms = JSON.stringify({ own, using: lastCard?.using() || "", retired: retiredWords, keep });
  try {
    await sayInConversation(text, { ...fields, forms });
    for (const tab of Object.keys(own)) if (own[tab] && !formPlans[tab]) keepForm(tab); // 开始聊之前就自己写了一半的，从现在起也存着
    if (sending === mine) listen();
    else dropWork(); // 就这一会儿，人已经动手改了表单
  } catch (error) {
    if (sending !== mine) return;
    if (error.status === 404) leaveConversation(); // 页面还开着，存着的那份却没了：清空，再发就是新的一次
    sending = null;
    releaseAsk();
    sayInPassing(error.status === 404 ? "这次对话在这台电脑上找不到了，多半已经删掉。再发一次，就另开一份。" : error.message || "没发出去，请重新发送。");
    if (!fields.corrects && !askInput.value) askInput.value = text;
  }
}

// ---- 照着记录画 ----
// 有哪几种记录，写在 app/intent/conversations.py 开头

const EDITED_BY_HAND = "已保留你的修改，请在表单中确认。";
const EDITED_WHILE_JUDGING = "已保留你手动填写的内容。需要新方案时请重新发送。";
const writingNote = (forTasks) => `正在${forTasks ? "润色" : "写大纲"}，手动编辑会保留你的修改。`;
const resumeButton = (text) => el("button", { type: "button", text, onclick: resumeWork });

async function drawItem(item) {
  lastItem = item;
  try {
    if (item.type === "said") drawSaid(item);
    else if (item.type === "plan") await drawPlan(item);
    else if (item.type === "draft") drawDraft(item);
    else if (item.type === "problem") drawProblem(item);
    else if (item.type === "dropped") drawDropped(item);
    else if (item.type === "submitted") drawSubmitted(item);
  } catch (error) {
    sayInPassing(error.message || "这一条没画出来，刷新页面再试。");
  }
}

function drawSaid(item) {
  lastSaid = item;
  if (restoring && item.using) activePlan?.choose(item.using); // 补画的时候，上一张卡片停在他说这句时用着的那一版、写着的那句话上
  retirePlan(item.retired || undefined);
  for (const option of askThread.querySelectorAll(".ask-actions button, .kind-fixer")) option.disabled = true;
  addTurn("user", el("p", { text: item.text }),
    item.picture ? el("img", { src: `/api/intent/conversations/${conversationId}/pictures/${item.picture.file}`, alt: "传上来的图" }) : null);
}

async function drawPlan({ plan: result, kept }) {
  const { tab, view, model_advice: advice } = result.route;
  if (tab === "tasks") await taskMetaReady;
  if (tab === "storyboard") await workspaceReady;
  if (tab === "tasks" && !capabilities.length) throw new Error("型号列表不可用，请刷新重试。");
  const hasForm = tab === "tasks" || view === "new";
  // 人自己写了、还没交的那一版：平时看表单里的，补画以前的时候用当时记下的
  const own = hasForm && !(tab === "storyboard" && storyboardBusy) ? (!restoring && ownText(tab)) || lastSaid.own[tab] || "" : "";
  const keep = kept && Boolean(own);
  const before = planSources[tab];
  const matched = restoring && !hasForm ? false : followRoute(result.route, keep); // 补画的时候，别把人带去成绩表
  if (hasForm) {
    lastTab = tab;
    formPlans[tab] = result.plan_id;
    planSources[tab] = {
      plan_id: result.plan_id, scene: result.scene, kind: result.route.kind || "",
      models: advice ? { image: advice.image.id, video: advice.video.id } : {}, film_params: result.route.film_params || {},
      named: keep ? before?.named || [] : [], // 只换了类别，大纲还是他那一版，点名的也还是那几样
    };
  }
  const built = showAnswer(result, matched, own, keep);
  // 旧下拉停用以后焦点就丢了。人没去点别的，就放到新卡片的下拉上，用键盘的能接着操作
  if (sending && lastSaid.corrects && document.activeElement === document.body) built?.item.querySelector(".kind-fixer")?.focus({ preventScroll: true });
}

function drawDraft({ plan_id, draft, problem }) {
  const built = activePlan;
  if (built?.result.plan_id !== plan_id) return; // 人已经自己动手改了，或者又说了别的
  if (!draft && sending) sending.auto = false;
  built.settle(draft, problem);
  if (draft?.note) built.factsLine.after(el("p", { className: "hint", text: draft.note })); // 贵的那家没写成，换了一家来写
  if (draft?.usage) built.factsLine.textContent += ` · 改写 ${draft.seconds} 秒、${draft.usage.input_tokens} + ${draft.usage.output_tokens} token`;
  updateAskState();
  if (!restoring) revealTurn(built.item); // 大纲比原话长，卡片会长高
}

// 没判成。改正类别的，下拉会还给他；说新的一句的，那句话还给他，改一改或者照原样再发
function drawProblem({ text }) {
  addTurn("assistant", el("p", { className: "form-message", text }));
  if (sending && !lastSaid.corrects && !askInput.value) askInput.value = lastSaid.text;
}

function drawDropped({ step }) {
  retirePlan(EDITED_BY_HAND);
  if (step === "judge") addTurn("assistant", el("p", { text: EDITED_WHILE_JUDGING }));
}

function drawSubmitted({ plan_id, message }) {
  if (activePlan?.result.plan_id === plan_id) retirePlan(message);
  if (planSources.tasks?.plan_id === plan_id) planSources.tasks = null; // 这个方案已经用掉了，和 form.js 里一样
}

// 后端正在办最后那一句：办到哪一步，写在按钮上和卡片上。写大纲的时候，把「拆成镜头」锁住
function showWork() {
  const writing = lastItem?.type === "again" || lastItem?.writes;
  if (!writing) return lockAsk(lastItem?.type === "said" ? "识别中…" : "稍等…");
  const forTasks = activePlan?.tab === "tasks";
  lockAsk(forTasks ? "改写中…" : "写大纲…");
  if (!activePlan) return;
  activePlan.promptNote.textContent = writingNote(forTasks);
  if (!forTasks) holdSplit(activePlan.field.form.querySelector("#sb-split"));
}

// 办完了，放开。cut 是办到一半平台关过：差的那一步没人在办，得人点一下才接着来，因为要花钱
function workEnded(cut) {
  releaseAsk();
  if (!cut) startIfFree();
  else if (lastItem.type === "said") sayInPassing("判断到一半平台关了，这句话还在。", { button: resumeButton("接着判断") });
  else activePlan?.promptNote.replaceChildren(`${activePlan.tab === "tasks" ? "润色" : "大纲"}写到一半平台关了。　`, resumeButton("接着写"));
  sending = null;
}

// 勾了「仅自动生成免费任务」：方案明确、免费、没被动过，写好就直接交。只认这一页自己发的，刷新以后不会自己交
function startIfFree() {
  if (!sending?.auto || !askAuto.checked || askInput.value.trim() || !activePlan?.start || activePlan.blocked) return;
  const { result, start } = activePlan;
  if (result.question || result.hold || result.ambiguous || result.needs_confirmation || (result.note && askBrains.length)) return;
  if (["image", "poster_image", "video_clip"].includes(result.intent) && taskPrice() === 0) startGeneration(start, true);
}

const askReady = initAsk().catch(() => {
  document.getElementById("ask-note").textContent = "无法读取识别设置，请刷新页面。";
});
