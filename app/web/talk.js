// 创作助手的聊天：说一句、看它一步步办、接着说。
//
// 对话存在后端，是一条条编了号的记录（有哪几种，写在 app/assistant/conversations.py 开头）。这里拿到一条画一条，从 drawItem 看起。
// 现场说的、刷新后补画的、别的标签页里说的，走的是同一段代码，所以画出来一个样。
// 等助手办事用的是 SSE：一个先不结束的 HTTP 回答，办好一样就推过来一样。断了线，浏览器自己会重连，还会报上次收到第几条。
// 推过来三种：item 是一条记录；live 是它正在写的样子，每次都是整份，后一份盖掉前一份；done 是这一轮办完了，收线。
// 稿子在 papers.js，出图的方案在 plan.js。
// 用到的接口：/api/conversations 下面的全部，和 /api/assistant（谁来想、技能库、记住的习惯）

const CONVERSATION_KEY = "conversation-id";
const WHO_KEY = "assistant-who";
const RECONNECT_MILLISECONDS = 3000;
const NEAR_BOTTOM = 40; // 离底下这么近，就算在跟着看

const byName = (id) => document.getElementById(id);
const talkForm = byName("talk-form");
const talkInput = byName("talk-input");
const talkSend = byName("talk-send");
const talkFile = byName("talk-file");
const talkChips = byName("talk-chips");
const talkScroll = byName("talk-scroll");
const talkLatest = byName("talk-latest");
const thread = byName("thread");
const whoSelect = byName("talk-who");

let conversationId = ""; // 这一页在看哪次对话。空的就是还没开始
let drawnCount = 0; // 画到第几条了
let listening = null; // 等后端报信的那条线
let restoring = false; // 正照着以前的记录补画
let talkBusy = false; // 助手正在办：发不出下一句，稿子锁住，方案不能点
let turn = null; // 正在画的那一轮，见 startTurn
let mine = ""; // 这一页刚发出去的那句的请求编号。别的标签页发的、刷新之前发的，不替他自动做事
let following = true; // 在跟着看最底下。人往上翻了就不拽他
let attachedPicture = null; // 要跟着下一句走的图
let quoted = null; // 要跟着下一句走的引用 { paper, row }
let minds = []; // 能用的几家大模型 [{ id, name, model }]
// 交出去没等到回音的那几句 → 当时的请求编号。照原样再发一次沿用同一个，后端认得出是同一句，不会再问一遍大模型
const unansweredSentences = new Map();
const savedPictures = new WeakMap(); // 图片文件 → 存到了哪次对话、存成什么。同一张不传第二遍

// ---- 跟后端说话 ----

const conversationRoot = () => `/api/conversations/${conversationId}`;
const pictureAddress = (picture) => `${conversationRoot()}/pictures/${picture.file}`;

async function conversationCall(path, options) {
  const response = await fetch(conversationRoot() + path, options).catch(() => {
    throw new Error("没等到本机平台的回音。看看它还开着没有，再照原样试一次。");
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(payload.detail || "没办成，过一会儿再试。"), { status: response.status });
  return payload;
}

// 编号由页面起，先记下再发：回音丢了，拿着它也找得回来。
// 记两处：关了浏览器再打开，接的是最近那次；两个标签页各聊各的，刷新时各回各的
function rememberConversation(id) {
  conversationId = id;
  try {
    for (const storage of [localStorage, sessionStorage]) storage.setItem(CONVERSATION_KEY, id);
  } catch { /* 禁用存储时，刷新就接不上了，当前这一页照样能用 */ }
}

// 往记录里添一条。别的标签页也开着这次对话的话，喊一声，那边跟着更新
const otherTabs = new BroadcastChannel("conversation");
async function tellConversation(path, fields = {}) {
  const id = conversationId;
  await conversationCall(path, { method: "POST", body: formBody(fields) });
  otherTabs.postMessage({ id });
}
otherTabs.addEventListener("message", ({ data }) => {
  if (!conversationId || data.id !== conversationId || restoring) return; // 正在读的，读完自己会接上
  if (data.gone) leaveConversation();
  else if (data.paper) readPaper(data.paper).then(drawPapers, () => {});
  else if (!listening) listen();
});

function savePicture(file) {
  const saved = savedPictures.get(file);
  if (saved?.id === conversationId) return saved.picture;
  const picture = conversationCall("/pictures", { method: "POST", body: formBody({ image: file }) });
  savedPictures.set(file, { id: conversationId, picture });
  picture.catch(() => savedPictures.delete(file)); // 这次没存成，下次要用时再存
  return picture;
}

// ---- 说一句、停下、接着办 ----

const viewNow = () => ({ tab: cameFrom || "chat", paper: papers.has(shownPaper) ? shownPaper : "", project: cameFrom === "storyboard" ? storyboard?.id || "" : "" });

// 输入框、现成的答法、换画风、拆成分镜，都走这里。发出去了回 true
async function say(text, { quote = quoted } = {}) {
  if (talkBusy || restoring) return false;
  setBusy(true); // 发之前就锁住，连点两下，第二下进不来
  complain("");
  following = true;
  const picture = attachedPicture;
  try {
    closeCell(true);
    await saving; // 手里正改着的那一格先存好，助手才看得到
    if (!conversationId) rememberConversation(crypto.randomUUID().replaceAll("-", ""));
    const fields = {
      text, who: whoSelect.value || "auto", picture: picture ? JSON.stringify(await savePicture(picture)) : "",
      quote: quote ? JSON.stringify(quote) : "", view: JSON.stringify(viewNow()), drawn: drawnCount,
    };
    const key = JSON.stringify([conversationId, text, fields.picture, fields.quote]);
    if (!unansweredSentences.has(key)) unansweredSentences.set(key, crypto.randomUUID());
    mine = unansweredSentences.get(key);
    await tellConversation("/say", { ...fields, request_id: mine });
    unansweredSentences.delete(key);
    if (attachedPicture === picture) attachPicture(null);
    if (quote === quoted) quoteRow(null);
    cameFrom = "";
    listen();
    return true;
  } catch (error) {
    if (error.status === 404) leaveConversation(); // 页面还开着，存着的那份却没了：清空，再发就是新的一次
    setBusy(false);
    complain(error.status === 404 ? "这次对话在这台电脑上找不到了，多半已经删掉。再发一次，就另开一份。" : error.message);
    return false;
  }
}

async function sendInput() {
  const text = talkInput.value.trim();
  if (!text) return talkInput.focus();
  if (talkBusy || restoring) return;
  talkInput.value = ""; // 马上清空：等回话的时候，人可以接着打下一句
  if (!await say(text) && !talkInput.value) talkInput.value = text;
}

async function stopWork() {
  try {
    await tellConversation("/stop");
  } catch (error) {
    complain(error.message);
  }
}

async function resumeWork() {
  if (talkBusy) return;
  setBusy(true);
  complain("");
  try {
    await tellConversation("/resume");
    listen();
  } catch (error) {
    setBusy(false);
    complain(error.message);
  }
}

// ---- 等后端报信 ----

function hangUp() {
  listening?.close();
  listening = null;
  byName("talk-offline").hidden = true;
}

function listen() {
  hangUp();
  setBusy(true);
  turn?.ending.replaceChildren(); // 上次断在半路的「接着办」，接上了就收走
  const source = listening = new EventSource(`${conversationRoot()}/stream?after=${drawnCount}`);
  source.addEventListener("item", (event) => drawItems([JSON.parse(event.data)]));
  source.addEventListener("live", (event) => drawLive(JSON.parse(event.data)));
  source.addEventListener("done", (event) => {
    hangUp(); // 自己不收线，浏览器会当成断了，一直来重连
    const { cut, gone } = JSON.parse(event.data);
    if (gone) leaveConversation();
    else turnEnded(cut);
  });
  source.onopen = () => { byName("talk-offline").hidden = true; };
  source.onerror = () => {
    if (listening !== source) return;
    byName("talk-offline").hidden = false;
    // 平台没开着的时候，有的浏览器连一次不成就不再连了，替它接着连
    if (source.readyState === EventSource.CLOSED) setTimeout(() => { if (listening === source) listen(); }, RECONNECT_MILLISECONDS);
  };
}

// 办完了，放开。cut 是断在半路：平台关过，差的那几步没人在办。要花钱，所以等人点一下才接着来
function turnEnded(cut) {
  setBusy(false);
  dropDraft();
  if (!turn) return;
  if (cut) closeWork();
  if (cut) turn.ending.replaceChildren(el("p", { className: "hint", text: "办到一半断开了，前面办好的都在。" }), el("button", { type: "button", text: "接着办", onclick: resumeWork }));
  const card = planCards.at(-1);
  if (!cut && turn.mine && card?.plan.start_now && turn.plans.has(card) && choiceOf(card.plan.route)?.yuan === 0) startGeneration(card, true);
  mine = "";
}

function setBusy(busy) {
  talkBusy = busy;
  talkForm.setAttribute("aria-busy", String(busy));
  talkSend.textContent = busy ? "停下" : "发送";
  talkSend.classList.toggle("primary", !busy);
  updatePlanCards();
  drawPaperBar();
}

// ---- 照着记录画 ----

function drawItems(items) {
  for (const item of items) {
    if (item.n <= drawnCount) continue; // 这一条画过了
    drawnCount = item.n;
    // 这一句后端确实收到过。以后再说同样的话，就是新的一句，不能还当成重发
    for (const [key, request] of unansweredSentences) if (request === item.request_id) unansweredSentences.delete(key);
    drawItem(item);
  }
}

// 认不得的记录（以前的对话框留下的）跳过
function drawItem(item) {
  if (item.type === "said") return startTurn(item);
  if (item.type === "decided") return drawDecided(item.proposal_id, item.agreed);
  if (item.type === "submitted") {
    usedPlans.add(item.plan_id);
    return updatePlanCards();
  }
  if (!turn) return;
  if (item.type === "note") addWork(el("li", { className: "told", text: item.text }));
  else if (item.type === "step") drawStep(item);
  else if (item.type === "reply") drawReply(item);
  else if (item.type === "problem") {
    closeWork();
    turn.ending.replaceChildren(el("p", { className: "form-message", text: item.text }), el("button", { type: "button", text: "再试一次", onclick: resumeWork }));
  } else if (item.type === "again") turn.ending.replaceChildren();
  else if (item.type === "dropped") {
    closeWork();
    turn.prose.replaceChildren(...richText(item.text));
    turn.ending.replaceChildren(el("p", { className: "hint", text: "你点了停，停在这里。" }));
  }
}

// 一轮＝用户一句，加上助手办的事、留下的卡片、最后的回话
function startTurn(said) {
  for (const button of thread.querySelectorAll(".choices button, .ending button")) button.disabled = true; // 说了下一句，上面那几个答法就过去了
  if (!byName("talk-title").textContent) setTitle(said.text);
  const where = said.quote ? quoteWords(said.quote) : "";
  thread.append(el("li", { className: "turn user" },
    where ? el("small", { text: `对着${where}` }) : null,
    el("p", { text: said.text }),
    said.picture ? el("a", { href: pictureAddress(said.picture), target: "_blank" }, el("img", { src: pictureAddress(said.picture), alt: said.picture.name || "传上来的图" })) : null));
  const lines = el("ol");
  turn = {
    mine: Boolean(mine) && said.request_id === mine, steps: [], shown: new Map(), plans: new Set(), lines,
    now: el("li", { className: "now", text: "想一想…" }),
    work: el("details", { className: "work live", open: true }, el("summary"), lines),
    cards: el("div", { className: "cards" }), prose: el("div", { className: "prose" }), after: el("div", { className: "after" }), ending: el("div", { className: "ending" }),
  };
  lines.append(turn.now);
  thread.append(el("li", { className: "turn helper" }, turn.work, turn.cards, turn.prose, turn.after, turn.ending));
  byName("welcome").hidden = true;
}

function addWork(line) {
  if (turn.now.isConnected) turn.now.before(line);
  else turn.lines.append(line);
}

// 正在写的样子，整份。正在说的话：接下来要用工具的，是「我先看看……」这种，放进办事那一块；不用工具的就是回话
function drawLive({ text, status, tool, draft }) {
  if (!turn) return;
  if (!turn.now.isConnected) openWork();
  turn.now.textContent = status;
  turn.now.hidden = !status;
  if (tool && text) turn.now.textContent = `${text}　${status}`;
  turn.prose.replaceChildren(...(tool ? [] : richText(text)));
  if (draft) growDraft(draft);
}

function drawStep(step) {
  turn.steps.push(step);
  addWork(el("li", { className: step.ok ? "" : "missed" }, step.label, step.skill ? el("small", { text: ` ${step.skill.library}` }) : null));
  if (step.paper) {
    putCard(step.paper.id, paperCard(step.paper)); // 同一轮里改了几次，只留最后那张
    if (step.paper.title) setTitle(step.paper.title);
    if (!restoring) paperWritten(step.paper);
  }
  if (step.proposal) putCard(`proposal-${step.proposal.paper_id}`, proposalCard(step.proposal));
  if (step.plan) {
    putCard(step.plan.plan_id, planCard(step.plan));
    turn.plans.add(planCards.at(-1));
  }
  if (step.project) putCard(step.project.id, projectCard(step.project));
  if (step.page) {
    putCard(step.page, el("section", { className: "talk-card row" }, el("strong", { text: PAGES[step.page].name }), el("button", { type: "button", className: "soft", text: "打开", onclick: PAGES[step.page].open })));
    if (turn.mine) PAGES[step.page].open();
  }
  if (step.remembered) turn.cards.append(el("p", { className: "hint", text: `记住了：${step.remembered}` }));
  if (["remember", "forget"].includes(step.tool) && !restoring) refreshMemory();
}

function putCard(key, card) {
  const before = turn.shown.get(key);
  if (before) before.replaceWith(card);
  else turn.cards.append(card);
  turn.shown.set(key, card);
}

function paperCard(paper) {
  const { rows, seconds } = paper.facts;
  const unit = SHEETS[paper.type]?.unit;
  const facts = [`第 ${paper.version} 版`, unit && `${rows} ${unit}`, unit && `${seconds} 秒`, lastNote(paper), paper.checks.length ? `核对出 ${paper.checks.length} 处` : ""];
  return el("button", { type: "button", className: "talk-card row paper-card", "aria-label": `打开${PAPER_NAMES[paper.type]}《${paper.title}》`, onclick: () => { showPane("paper"); showPaper(paper.id); } },
    el("span", { className: `paper-icon is-${paper.type}`, "aria-hidden": "true" }),
    el("span", { className: "card-words" }, el("strong", { text: paper.title || PAPER_NAMES[paper.type] }), el("small", { text: facts.filter(Boolean).join(" · ") })));
}

// 他亲手改过的稿子，助手要再改得他点头。点之前稿子一个字没动
const decidedProposals = new Map(); // 改法的编号 → 同意没有
const proposalCards = new Map();
function proposalCard(proposal) {
  const card = el("section", { className: "talk-card" });
  proposalCards.set(proposal.id, { card, proposal });
  drawProposal(proposal.id);
  return card;
}

function drawProposal(id, problem = "") {
  const { card, proposal } = proposalCards.get(id);
  const buttons = decidedProposals.has(id)
    ? el("p", { className: "hint", text: decidedProposals.get(id) ? "你同意了，已经改好。" : "你没同意，稿子没动。" })
    : el("div", { className: "choices" }, el("button", { type: "button", className: "primary", text: "同意修改", onclick: () => decide(id, true) }), el("button", { type: "button", text: "不改", onclick: () => decide(id, false) }));
  card.replaceChildren(...[
    el("strong", { text: `想改你改过的《${proposal.title}》，同意吗？` }), el("ul", {}, ...proposal.changes.map((text) => el("li", { text }))), buttons,
    problem ? el("p", { className: "form-message", text: problem }) : null,
  ].filter(Boolean));
}

function drawDecided(id, agreed) {
  decidedProposals.set(id, agreed);
  if (proposalCards.has(id)) drawProposal(id);
}

async function decide(id, agreed) {
  const { card, proposal } = proposalCards.get(id);
  for (const button of card.querySelectorAll("button")) button.disabled = true;
  try {
    const { paper } = await conversationCall(`/papers/${proposal.paper_id}/proposals/${id}`, { method: "POST", body: formBody({ agreed }) });
    drawDecided(id, agreed);
    otherTabs.postMessage({ id: conversationId });
    if (agreed) await paperWritten(paper);
  } catch (error) {
    drawProposal(id, error.message);
  }
}

function projectCard(project) {
  return el("section", { className: "talk-card row" },
    el("span", { className: "paper-icon is-storyboard", "aria-hidden": "true" }),
    el("span", { className: "card-words" }, el("strong", { text: `《${project.title}》${project.shots} 镜` }), el("small", { text: "已经在分镜工坊" })),
    el("button", { type: "button", className: "soft", text: "去开拍", onclick: () => openProject(project.id).catch((error) => complain(error.message)) }));
}

const PAGES = {
  recut: { name: "改现成的片子", open: () => {
    recutOpen = true;
    storyboardMessage = "";
    selectTab(byName("tab-storyboard"));
    drawStoryboard(true);
  } },
  evaluate: { name: "评测中心", open: () => {
    selectTab(byName("tab-summary"));
    refreshScores();
  } },
};

// 办完了，那几行收成一行：「读了 3 张技能卡，写了剧本 · 62 秒」
const DID = {
  search_skills: "翻了技能库", write_script: "写了剧本", write_storyboard: "写了分镜", write_note: "写了稿子", edit_paper: "改了稿子", read_paper: "翻了稿子",
  prepare_generation: "备好了方案", look_at_result: "看了出来的图", open_workshop: "送进了分镜工坊", open_page: "打开了页面", remember: "记下了", forget: "忘掉了",
};

function workWords(steps, seconds) {
  const done = steps.filter((step) => step.ok);
  const cards = new Set(done.filter((step) => step.skill).map((step) => step.skill.title)).size;
  const did = new Set(done.map((step) => (step.tool === "read_skill" ? `读了 ${cards} 张技能卡` : DID[step.tool])).filter(Boolean));
  return [[...did].join("，") || "试了几下，没办成", seconds ? `${Math.round(seconds)} 秒` : ""].filter(Boolean).join(" · ");
}

// 又在办了：刚说完一句，或者断在半路的接上了
function openWork() {
  turn.work.classList.add("live");
  turn.work.open = true;
  turn.work.hidden = false;
  turn.lines.append(turn.now);
}

function closeWork(seconds = 0) {
  turn.now.remove();
  turn.work.classList.remove("live");
  turn.work.open = false;
  turn.work.hidden = !turn.steps.length;
  turn.work.querySelector("summary").textContent = workWords(turn.steps, seconds);
}

const yuanWords = (yuan) => (typeof yuan !== "number" ? "" : yuan < 0.01 ? "不到 1 分钱" : `约 ${yuan.toFixed(2)} 元`);

function drawReply(reply) {
  closeWork(reply.seconds);
  turn.prose.replaceChildren(...richText(reply.text));
  const facts = [reply.model, reply.model && reply.seconds ? `${Math.round(reply.seconds)} 秒` : "", reply.model && yuanWords(reply.yuan)].filter(Boolean).join(" · ");
  const choices = (reply.choices || []).map((choice) => el("button", { type: "button", text: choice, onclick: async () => {
    if (await say(choice)) talkInput.focus(); // 点完这几颗就不能点了，焦点放回输入框
  } }));
  turn.after.replaceChildren(...[
    choices.length ? el("div", { className: "choices", role: "group", "aria-label": "可以直接点的答法" }, ...choices) : null,
    facts ? el("p", { className: "facts", text: facts }) : null,
    reply.aside ? el("p", { className: "facts", text: reply.aside }) : null].filter(Boolean));
  if (!restoring) byName("talk-said").textContent = `助手说：${reply.text}`;
}

// ---- 滚动：人往上翻着看的时候，新字来了不拽他 ----

const toLatest = () => { talkScroll.scrollTop = talkScroll.scrollHeight; };
talkScroll.addEventListener("scroll", () => {
  following = talkScroll.scrollHeight - talkScroll.scrollTop - talkScroll.clientHeight < NEAR_BOTTOM;
  talkLatest.hidden = following;
});
const growing = new ResizeObserver(() => {
  if (following) toLatest();
  talkLatest.hidden = following || talkScroll.scrollHeight <= talkScroll.clientHeight;
});
growing.observe(thread);
growing.observe(talkScroll);
talkLatest.addEventListener("click", () => {
  following = true;
  toLatest();
  talkInput.focus({ preventScroll: true });
});

// ---- 输入框 ----

const complain = (words) => { byName("talk-problem").textContent = words; };

talkForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendInput();
});
talkSend.addEventListener("click", (event) => {
  if (!talkBusy) return; // 照常提交
  event.preventDefault();
  if (event.detail < 2) stopWork(); // 连点两下「发送」，第二下正好落在「停下」上，不算
});
talkInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return; // 229：中文输入法正在选字
  event.preventDefault();
  if (!event.repeat) sendInput();
});

const quoteWords = ({ paper, row }) => {
  const type = paper.split("-")[0];
  const title = papers.get(paper)?.title;
  return `${title ? `《${title}》` : PAPER_NAMES[type]}${row ? `第 ${row} ${SHEETS[type].unit}` : ""}`;
};

function drawChips() {
  const chip = (words, image, name, drop) => el("span", { className: "talk-chip" }, image, el("span", { text: words }),
    el("button", { type: "button", "aria-label": `去掉${name}`, text: "×", onclick: () => { drop(); talkInput.focus(); } }));
  talkChips.querySelectorAll("img").forEach((image) => URL.revokeObjectURL(image.src));
  talkChips.replaceChildren(...[
    attachedPicture && chip(attachedPicture.name, el("img", { src: URL.createObjectURL(attachedPicture), alt: "" }), "这张图", () => attachPicture(null)),
    quoted && chip(`对着${quoteWords(quoted)}说`, null, "引用", () => quoteRow(null)),
  ].filter(Boolean));
  talkChips.hidden = !talkChips.childElementCount;
}

function attachPicture(file) {
  attachedPicture = file;
  talkFile.value = "";
  drawChips();
}
talkFile.addEventListener("change", () => {
  if (talkFile.files[0]) attachPicture(talkFile.files[0]);
  talkInput.focus();
});

// 稿纸上点了「对它说」
function quoteRow(quote) {
  quoted = quote;
  drawChips();
  if (!quote) return;
  showPane("chat");
  talkInput.focus();
}

// 起手的话、灵感卡：填进输入框，不直接发。里面有他自己写的，先问一声
let lastFilled = "";
async function fillInput(text) {
  const draft = talkInput.value;
  if (draft.trim() && draft !== lastFilled) {
    const agreed = await openDialog({ title: "换掉输入框里的字？", body: [el("p", { text })], confirmLabel: "换掉", read: () => true });
    if (!agreed) return;
  }
  talkInput.value = lastFilled = text;
  talkInput.focus();
}
for (const starter of document.querySelectorAll(".starter")) starter.addEventListener("click", () => fillInput(starter.textContent));

// ---- 窄屏：聊天和稿子轮着看 ----

function showPane(name) {
  byName("panel-chat").dataset.pane = name;
  if (name === "paper") byName("pane-news").hidden = true;
  drawPaneTabs();
}

function drawPaneTabs() {
  const pane = byName("panel-chat").dataset.pane;
  for (const name of ["chat", "paper"]) byName(`pane-${name}`).setAttribute("aria-pressed", String(name === pane));
}

// 稿纸上有新东西，人在看聊天：在「稿子」上亮一个点
function markNews() {
  if (!restoring && byName("panel-chat").dataset.pane === "chat") byName("pane-news").hidden = false;
}
for (const name of ["chat", "paper"]) byName(`pane-${name}`).addEventListener("click", () => showPane(name));

// ---- 小菜单：以前的对话、更多、记住了什么 ----

// 菜单贴着按钮打开，靠近哪边就往里收，不出屏幕
function menuOf(menuId, fill) {
  const menu = byName(menuId);
  const button = document.querySelector(`[popovertarget="${menuId}"]`);
  addEventListener("resize", () => menu.matches(":popover-open") && menu.hidePopover()); // 窗口一变，位置就对不上按钮了
  menu.addEventListener("toggle", async (event) => {
    button.setAttribute("aria-expanded", String(event.newState === "open"));
    if (event.newState !== "open") return;
    await fill(menu);
    const at = button.getBoundingClientRect();
    menu.style.left = `${Math.max(12, Math.min(at.left, innerWidth - menu.offsetWidth - 12))}px`;
    menu.style.top = `${at.bottom + menu.offsetHeight + 12 > innerHeight ? Math.max(12, at.top - menu.offsetHeight - 6) : at.bottom + 6}px`;
    menu.querySelector("button")?.focus();
  });
}

const whenWords = (at) => new Date(at * 1000).toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });

menuOf("past-menu", async (menu) => {
  let found = null;
  try { found = (await (await fetch("/api/conversations")).json()).conversations; } catch { /* 下面写明没读到 */ }
  if (!found?.length) return menu.replaceChildren(el("p", { className: "hint", text: found ? "还没有以前的对话。" : "没读到，过一会儿再点。" }));
  menu.replaceChildren(...found.map((one) => el("button", { type: "button", "aria-current": one.id === conversationId ? "true" : null, onclick: () => {
    menu.hidePopover();
    if (one.id !== conversationId) openConversation(one.id);
  } }, el("span", { className: "past-title", text: one.title }), el("small", { text: `${whenWords(one.at)}${one.papers ? ` · ${one.papers} 份稿子` : ""}` }))));
});

menuOf("more-menu", (menu) => menu.replaceChildren(el("button", { type: "button", text: "删掉这次对话", disabled: !conversationId, onclick: () => {
  menu.hidePopover();
  deleteConversation();
} })));

let memory = [];
async function refreshMemory() {
  try { memory = (await (await fetch("/api/assistant/memory")).json()).items; } catch { return; }
  drawMemory();
}
function drawMemory() {
  byName("talk-memory").textContent = `记住了 ${memory.length} 条`;
  byName("talk-memory").hidden = !memory.length;
}
const fillMemory = (menu) => menu.replaceChildren(...memory.map((item) => el("div", { className: "memory" }, el("span", { text: item.text }),
  el("button", { type: "button", text: "忘掉", "aria-label": `忘掉：${item.text}`, onclick: async () => {
    try { memory = (await (await fetch(`/api/assistant/memory/${item.id}`, { method: "DELETE" })).json()).items || memory; } catch { return; }
    drawMemory();
    if (!memory.length) return menu.hidePopover();
    fillMemory(menu);
    menu.querySelector("button").focus();
  } }))));
menuOf("memory-menu", fillMemory);

// ---- 换一次对话、另开一次、删掉 ----

function setTitle(text) {
  byName("talk-title").textContent = byName("talk-title").title = [...text.split(/\s+/).filter(Boolean).join(" ")].slice(0, 24).join("");
}

// 只是离开，不删：那次对话还存在后端，正在办的也照样办完
function leaveConversation() {
  hangUp();
  try {
    sessionStorage.removeItem(CONVERSATION_KEY);
    if (localStorage.getItem(CONVERSATION_KEY) === conversationId) localStorage.removeItem(CONVERSATION_KEY);
  } catch { /* 本来就没记下 */ }
  conversationId = mine = "";
  drawnCount = planCards.length = 0;
  turn = null;
  following = true;
  setTitle("");
  complain("");
  thread.replaceChildren();
  byName("welcome").hidden = false;
  clearPapers();
  showPane("chat");
  quoteRow(null);
  attachPicture(null);
  setBusy(false);
}

byName("talk-new").addEventListener("click", () => {
  leaveConversation();
  talkInput.focus();
});

async function openConversation(id) {
  leaveConversation();
  rememberConversation(id);
  restoring = true;
  byName("welcome").hidden = true;
  try {
    const saved = await conversationCall("");
    if (id !== conversationId) return;
    for (const plan of saved.used) usedPlans.add(plan);
    setTitle(saved.title || "没有标题");
    const papersReady = loadPapers().catch(() => {}); // 引用里要写稿子的名字，概况先到再画更好；没读到也不耽误聊天
    await papersReady;
    if (id !== conversationId) return;
    drawItems(saved.items);
    restoring = false;
    const last = saved.items.findLast((item) => ["said", "again", "reply", "problem", "dropped"].includes(item.type));
    if (saved.busy || ["said", "again"].includes(last?.type)) listen(); // 还在办，或者断在半路：接上线，后端会说是哪一种
    else setBusy(false);
  } catch (error) {
    leaveConversation();
    if (error.status !== 404) {
      rememberConversation(id); // 没读到不等于没有，刷新还能再试
      complain("上次的对话没读出来，刷新页面再试一次。");
    }
  } finally {
    restoring = false;
    byName("welcome").hidden = Boolean(turn);
  }
}

async function deleteConversation() {
  const agreed = await openDialog({
    title: "删掉这次对话？", confirmLabel: "删掉", read: () => true,
    body: [el("p", { text: "说过的话、写好的稿子、传上来的图会从这台电脑上删掉，找不回来。已经生成的图片、视频，和送进工坊的分镜不受影响。" })],
  });
  if (!agreed) return;
  try {
    await conversationCall("", { method: "DELETE" });
    otherTabs.postMessage({ id: conversationId, gone: true });
    leaveConversation();
    talkInput.focus();
  } catch (error) {
    complain(error.message);
  }
}

// ---- 打开页面 ----

async function readAbout() {
  const about = await (await fetch("/api/assistant")).json();
  minds = about.minds;
  whoSelect.replaceChildren(el("option", { value: "auto", text: "自动" }), ...minds.map((mind) => el("option", { value: mind.id, text: mind.name })));
  let saved = "";
  try { saved = localStorage.getItem(WHO_KEY); } catch { /* 禁用存储时只在本页记着 */ }
  if (minds.some((mind) => mind.id === saved)) whoSelect.value = saved;
  byName("talk-who-field").hidden = !minds.length;
  byName("talk-no-mind").hidden = minds.length > 0;
  const cards = about.libraries.reduce((sum, library) => sum + library.count, 0);
  const note = byName("talk-library");
  note.textContent = cards ? `技能库 ${cards.toLocaleString("zh-CN")} 张` : "";
  note.title = about.libraries.map((library) => `${library.name}：${library.count.toLocaleString("zh-CN")} 张`).join("\n");
}
whoSelect.addEventListener("change", () => {
  try { localStorage.setItem(WHO_KEY, whoSelect.value); } catch { /* 当前这一页照样用选的 */ }
});

const aboutReady = readAbout().catch(() => complain("没读到创作助手的设置，刷新页面再试。"));
refreshMemory();
const conversationReady = (async () => {
  let saved = "";
  try { saved = sessionStorage.getItem(CONVERSATION_KEY) || localStorage.getItem(CONVERSATION_KEY) || ""; } catch { /* 禁用了存储 */ }
  if (saved) await openConversation(saved);
  else setBusy(false);
})();
