// 出图、出一段视频的方案：聊天里的一张卡。型号、提示词、价钱摆出来，人点了「开始生成」才真的交。
// 交的时候把方案填进创作台那张表单，走 form.js 现成的那一套：收费的先弹确认框，同一份不会交两遍。
// 交出去以后，同一张卡接着显示进度和结果：生成记录里 plan_id 对得上的那几条。
// 用到的接口：
//   GET  /api/intent/meta   有哪几种画风、判错了可以改成哪几类

let planStyles = []; // 七个画风：[{ id, label, meaning }]
let planKinds = []; // 会生成东西的几类：[{ id, label }]
const planCards = []; // 这次对话里的方案卡，按先后。只有最后一张能点
const usedPlans = new Set(); // 已经拿去生成的方案
const planPictures = new Map(); // 存着的参考图 → 取回来的文件。同一个文件重交，后端才认得出是同一次

const planMetaReady = fetch("/api/intent/meta").then((response) => response.json()).then((meta) => {
  planStyles = meta.styles;
  planKinds = meta.intents.filter((item) => meta.generating.includes(item.id));
}).catch(() => {}); // 没读到就少一排画风按钮，方案照样能用

// ---- 照方案该用哪个型号、什么参数、多少钱 ----

// 型号现在用不了、参数对不上，回 null
function choiceOf(route) {
  const model = models.find((item) => item.id === route.model?.id);
  const ability = model?.capabilities.find((item) => item.value === route.capability);
  if (!model?.available || !ability) return null;
  const params = {};
  for (const field of ability.params) {
    const wanted = route.params?.[field.name];
    const option = wanted === undefined ? field.default : field.options.find((item) => String(item) === String(wanted));
    if (option === undefined) return null;
    params[field.name] = option;
  }
  return { model, params, yuan: estimateYuan(model, route.capability, params) };
}

const planPrice = (choice) => creditsLabel(choice.model, choice.params) || priceLabel(choice.yuan);

// ---- 填进创作台的表单，再交 ----

function putFile(input, file) {
  const carrier = new DataTransfer();
  carrier.items.add(file);
  input.files = carrier.files;
}

function setParam(name, value) {
  const field = selectedModelCapability().params.find((item) => item.name === name);
  document.getElementById(`param-${name}`).selectedIndex = field.options.findIndex((option) => option === value);
}

function followRoute(route, choice, picture) {
  form.querySelector(`input[name="capability"][value="${route.capability}"]`).checked = true;
  applyCapability();
  modelSelect.value = choice.model.id;
  applyModel();
  for (const [name, value] of Object.entries(choice.params)) setParam(name, value);
  updateCost();
  taskPrompt.value = route.prompt;
  seedInput.value = "";
  if (picture) putFile(taskImage, picture);
  form.dispatchEvent(new Event("input")); // 「复制」那颗按钮要跟着亮
}

async function pictureOf(kept) {
  if (!kept) return null;
  const address = pictureAddress(kept);
  if (!planPictures.has(address)) {
    const response = await fetch(address).catch(() => null);
    if (!response?.ok) throw new Error(`参考图「${kept.name}」没取回来，重新传一次，再说一句「用这张」。`);
    const content = await response.blob();
    planPictures.set(address, new File([content], kept.name, { type: content.type }));
  }
  return planPictures.get(address);
}

// auto 是不等人点、直接交的那一种：不是免费的，form.js 会拦下来
async function startGeneration(card, auto = false) {
  const { plan } = card;
  if (taskSubmitting || card.start.disabled) return;
  const conversation = conversationId;
  card.start.disabled = true;
  let accepted = false;
  try {
    followRoute(plan.route, choiceOf(plan.route), await pictureOf(plan.picture));
    taskPlan = { plan_id: plan.plan_id, scene: plan.scene };
    accepted = await submitTask(auto);
    card.words = accepted ? "" : formMessage.textContent;
  } catch (error) {
    card.words = error.message;
  }
  if (accepted) {
    usedPlans.add(plan.plan_id);
    if (conversation === conversationId) tellConversation("/submitted", { plan_id: plan.plan_id, message: formMessage.textContent }).catch(() => {}); // 没记上也看得出来：任务里带着方案的编号
  }
  updatePlanCards();
}

// ---- 卡片 ----

function stylePicker(plan) {
  if (!planStyles.length) return null;
  const note = !plan.style ? "还没定画风。" : plan.style_stated ? "你指定的。" : "按内容推荐的，点别的可以换。";
  return el("div", { className: "plan-style" },
    el("div", { className: "chips", role: "group", "aria-label": "画风" }, ...planStyles.map((style) => el("button", {
      className: "chip", type: "button", text: style.label, title: style.meaning, "aria-pressed": String(style.id === plan.style),
      onclick: () => { if (style.id !== plan.style) say(`画风换成${style.label}`); },
    }))),
    el("span", { className: "hint", text: note }));
}

// 判错了就在这里改，等于说了一句「应该是某某」
function kindFixer(plan) {
  const picker = el("select", { className: "kind-fixer", "aria-label": "判得不对？选对的类别", onchange: () => {
    const label = picker.selectedOptions[0].textContent;
    picker.selectedIndex = 0;
    say(`应该是${label}`);
  } },
    el("option", { value: "", text: "判得不对？", selected: true, disabled: true }),
    ...planKinds.filter((kind) => kind.id !== plan.intent).map((kind) => el("option", { value: kind.id, text: kind.label })));
  // 收着的时候按上下键，浏览器会直接换一项并当成选好了。改成先展开，按回车才算
  picker.addEventListener("keydown", (event) => {
    if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    picker.showPicker();
  });
  return picker;
}

const list = (items) => el("ul", { className: "plain" }, ...(items || []).map((text) => el("li", { text })));

function comparisonTable(model) {
  const head = el("tr", {}, ...["型号", "对这句话", "长处", "短处"].map((text) => el("th", { text })));
  const body = model.comparison.map((row) => el("tr", { className: row.picked ? "picked" : "" },
    el("td", {}, el("strong", { text: row.name }), el("span", { className: "hint", text: `${row.vendor} · ${row.status}` })),
    el("td", { text: row.why || "没有可用的对比资料。" }), el("td", {}, list(row.pros)), el("td", {}, list(row.cons))));
  return el("div", { className: "table-scroll" }, el("table", { className: "compare" }, el("thead", {}, head), el("tbody", {}, ...body)));
}

// 为什么选它、为什么没选别的：平时收着，想看再展开
function modelCell(model) {
  return el("details", {}, el("summary", { text: "为什么选它" }),
    el("p", { text: `${model.headline || ""}${model.reason}` }),
    model.why_not?.length ? list(model.why_not) : null,
    model.market_best && !model.why_not?.length ? el("p", { text: `市面上更对口的是 ${model.market_best.name}（${model.market_best.status}）：${model.market_best.why}` }) : null,
    model.comparison?.length ? comparisonTable(model) : null);
}

function paramsText(params) {
  return Object.entries(params).map(([name, value]) => (name === "duration" ? `${value} 秒` : value)).join(" · ");
}

function planCard(plan) {
  const { route } = plan;
  const card = { plan, words: "", seen: "" }; // words 是按钮旁边那句话，seen 是上次画出来的结果
  card.start = el("button", { className: "soft", type: "button", onclick: () => startGeneration(card) });
  card.hint = el("span", { className: "hint", role: "status" });
  card.facts = el("p", { className: "hint" });
  card.actions = el("div", { className: "card-actions" }, card.start, card.hint);
  card.results = el("div", { className: "plan-results", hidden: true });
  card.change = el("div", { className: "plan-change" });
  card.node = el("section", { className: "talk-card plan", "aria-label": `${plan.label}的方案` },
    el("div", { className: "card-title" }, el("strong", { text: plan.label })),
    el("p", { className: "draft-text", text: route.prompt }),
    card.facts,
    ...(route.adjustments || []).map((text) => el("p", { className: "adjustment", text })),
    plan.note ? el("p", { className: "adjustment", text: plan.note }) : null,
    route.model ? modelCell(route.model) : null,
    card.change, card.actions, card.results);
  planCards.push(card);
  planMetaReady.then(() => {
    card.change.replaceChildren(...[stylePicker(plan)].filter(Boolean));
    card.node.querySelector(".card-title").append(kindFixer(plan));
    updatePlanCards();
  });
  updatePlanCards();
  return card.node;
}

// 每张卡现在该是什么样：能不能点、按钮上写多少钱、出来了几件
function updatePlanCards() {
  for (const [index, card] of planCards.entries()) {
    const { plan } = card;
    const tasks = latestTasks.filter((task) => task.plan_id === plan.plan_id);
    const used = usedPlans.has(plan.plan_id) || tasks.length > 0;
    const old = index < planCards.length - 1;
    const choice = choiceOf(plan.route);
    card.node.classList.toggle("old", old && !used);
    card.actions.hidden = used;
    card.change.hidden = old;
    for (const control of card.node.querySelectorAll(".chip, .kind-fixer")) control.disabled = old || talkBusy;
    card.facts.textContent = [plan.route.model?.label, choice && paramsText(choice.params), choice && planPrice(choice)].filter(Boolean).join(" · ");
    card.start.textContent = choice ? `开始生成（${planPrice(choice)}）` : "开始生成";
    card.start.disabled = old || talkBusy || taskSubmitting || plan.route.needs_upload || !choice;
    card.hint.textContent = old ? "后面有新的方案了。"
      : plan.route.needs_upload ? "先传一张参考图，再说一句「传好了」。"
        : !choice && models.length ? "这个型号现在用不了，说一句「换个型号」就行。" : card.words;
    drawPlanResults(card, tasks, used);
  }
}

// 进度和结果。没变就不重画，正在放的视频才不会被打断
function drawPlanResults(card, tasks, used) {
  const seen = JSON.stringify([used, tasks.map((task) => [task.id, task.status, task.result_url, task.error_message])]);
  if (seen === card.seen) return;
  card.seen = seen;
  card.results.hidden = !used;
  card.results.replaceChildren(...[
    ...tasks.map((task) => el("div", { className: "plan-result" },
      task.result_url ? renderMedia({ ...task, input_image_url: null }) : null,
      task.status === "succeeded" ? null : el("p", { className: "hint" }, statusBadge(task), task.error_message ? ` ${task.error_message}` : ""))),
    tasks.length ? null : el("p", { className: "hint", text: "已经交去生成了。" }),
    el("button", { className: "link-button", type: "button", text: "去创作台看", onclick: () => showInStudio(tasks[0]?.id) })].filter(Boolean));
}

function showInStudio(taskId) {
  taskFilter.value = "any";
  drawTasks(true);
  selectTab(document.getElementById("tab-tasks"));
  document.querySelector(`[data-task-id="${taskId}"]`)?.scrollIntoView({ block: "center" });
}

for (const news of ["modelschange", "taskschange"]) document.addEventListener(news, updatePlanCards);
