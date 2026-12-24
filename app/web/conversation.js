// 对话存在后端，断了接着来：刷新、换个标签页、断网、平台重启，都拿着编号回来，从断的那一条接着画。
//
// 后端把一次对话记成一条条编了号的记录（有哪几种，写在 app/intent/conversations.py 开头）。这里拿到一条就画一条，画法在 ask.js 的 drawItem。
// 现场说的、刷新后补画的、别的标签页里说的，走的是同一段代码，所以画出来一个样。
//
// 等后端办事用的是 SSE：一个先不结束的 HTTP 回答，办好一样就推过来一样。断了线，浏览器自己会重连，还会报上次收到第几条。
// 页面上的规矩只有一条：这条线开着就是有活在办，对话框锁着；它说办完了，就收线、放开。
// 用到的接口都在 /api/intent/conversations/<编号> 下面。

const CONVERSATION_KEY = "conversation-id";
const KEEP_FORM_MILLISECONDS = 400;
const RECONNECT_MILLISECONDS = 3000;
const askDelete = document.getElementById("ask-delete");

let conversationId = ""; // 这一页在看哪次对话。空的就是还没开始
let drawnCount = 0; // 画到第几条了
let listening = null; // 等后端报信的那条线
let restoring = false; // 正照着以前的记录补画
let restoredPicture; // 补画的时候，现在附着的是存着的哪一张
let drawing = Promise.resolve(); // 正在画的那一条
// 交出去没等到回音的那几句 → 当时的请求编号。照原样再发一次沿用同一个，后端认得出是同一句，不会再问一遍大模型
const unansweredSentences = new Map();
const savedPictures = new WeakMap(); // 图片文件 → 存到了哪次对话、存成什么 { file, name }。同一张不传第二遍
const unsavedForms = {}; // 改过、还没存的是哪几张表单：{ 改的时候填的是哪个方案, 等着存的定时器 }
let keptNewForm = null; // 「新建分镜」存过的是哪一张

// 编号由页面起，先记下再发：回音丢了，拿着它也找得回来。
// 记两处：关了浏览器再打开，接的是最近那次；两个标签页各聊各的，刷新时各回各的
function openConversation() {
  conversationId ||= crypto.randomUUID().replaceAll("-", "");
  try {
    for (const storage of [localStorage, sessionStorage]) storage.setItem(CONVERSATION_KEY, conversationId);
  } catch { /* 禁用存储时，刷新就接不上了，当前这一页照样能用 */ }
}

function forgetConversation() {
  try {
    sessionStorage.removeItem(CONVERSATION_KEY);
    if (localStorage.getItem(CONVERSATION_KEY) === conversationId) localStorage.removeItem(CONVERSATION_KEY);
  } catch { /* 本来就没记下 */ }
  conversationId = "";
}

async function conversationCall(path, options) {
  const response = await fetch(`/api/intent/conversations/${conversationId}${path}`, options).catch(() => {
    throw new Error("没等到本机平台的回音。看看它还开着没有，再照原样发一次。");
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(payload.detail || "没办成，过一会儿再试。"), { status: response.status });
  return payload;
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
  else if (!listening) listen();
});

// ---- 说一句、接着办、不等了 ----

async function sayInConversation(text, fields) {
  openConversation();
  const picture = attachedFile ? JSON.stringify(await savePicture(attachedFile)) : "";
  const key = JSON.stringify([conversationId, text, picture, fields.corrects, fields.intent]);
  if (!unansweredSentences.has(key)) unansweredSentences.set(key, crypto.randomUUID());
  await tellConversation("/say", { ...fields, text, picture, drawn: drawnCount, request_id: unansweredSentences.get(key) });
  unansweredSentences.delete(key);
}

async function resumeWork() {
  lockAsk("稍等…"); // 先锁住：连点两下，第二下进不来
  clearPassing();
  try {
    await tellConversation("/resume");
    listen();
  } catch (error) {
    releaseAsk();
    sayInPassing(error.message);
  }
}

async function dropWork() {
  hangUp();
  const id = conversationId;
  try {
    await tellConversation("/drop", { drawn: drawnCount });
    if (id === conversationId) await drawInOrder((await conversationCall("")).items); // 刚说的那句可能还没来得及画，补上
  } catch { /* 没送到，多半是平台没开着，那一份也就写不成 */ }
}

// ---- 等后端报信 ----

function hangUp() {
  listening?.close();
  listening = null;
  describeBrain(); // 断线时在输入框下面写过一句，擦掉
}

function listen() {
  hangUp();
  if (!conversationId) return releaseAsk(); // 还没读完，人就点了「重新开始」
  const source = listening = new EventSource(`/api/intent/conversations/${conversationId}/stream?after=${drawnCount}`);
  showWork();
  source.addEventListener("item", (event) => drawInOrder([JSON.parse(event.data)]));
  source.addEventListener("done", (event) => {
    source.close(); // 自己不收线，浏览器会当成断了，一直来重连
    const { cut, gone } = JSON.parse(event.data);
    inTurn(() => {
      if (listening !== source) return;
      hangUp();
      if (gone) leaveConversation();
      else workEnded(cut);
    });
  });
  source.onopen = describeBrain;
  source.onerror = () => {
    if (listening !== source) return;
    document.getElementById("ask-note").textContent = "和平台断了线，正在重连。写好的不会丢。";
    // 平台没开着的时候，有的浏览器连一次不成就不再连了，替它接着连
    if (source.readyState === EventSource.CLOSED) setTimeout(() => { if (listening === source) listen(); }, RECONNECT_MILLISECONDS);
  };
}

// 一条画完再画下一条：画方案要等型号清单，不排队会画乱。前面那条画坏了，不耽误后面的
const inTurn = (action) => (drawing = drawing.catch(() => {}).then(action));

function drawInOrder(items) {
  const id = conversationId;
  return inTurn(async () => {
    for (const item of items) {
      if (id !== conversationId || item.n <= drawnCount) continue; // 已经换了一次对话，或者这一条画过了
      drawnCount = item.n;
      // 这一句后端确实收到过。以后再说同样的话，就是新的一句，不能还当成重发
      for (const [key, request] of unansweredSentences) if (request === item.request_id) unansweredSentences.delete(key);
      if (!restoring) clearPassing("news");
      await drawItem(item);
      if (listening) showWork();
    }
  });
}

// ---- 图和表单也存一份 ----

function savePicture(file) {
  const saved = savedPictures.get(file);
  if (saved?.id === conversationId) return saved.picture;
  const picture = conversationCall("/pictures", { method: "POST", body: formBody({ image: file }) });
  savedPictures.set(file, { id: conversationId, picture });
  picture.catch(() => savedPictures.delete(file)); // 这次没存成，下次要用时再存
  return picture;
}

// 从后端取回来，变回页面上能用的文件。没存成的、取不回来的，写明要重新传，不能一声不响就没了
async function loadPicture(picture) {
  const response = picture.file && await fetch(`/api/intent/conversations/${conversationId}/pictures/${picture.file}`).catch(() => null);
  if (!response?.ok) {
    sayInPassing(`参考图「${picture.name}」没取回来，要重新传一次。`);
    return null;
  }
  const content = await response.blob();
  const file = new File([content], picture.name, { type: content.type });
  savedPictures.set(file, { id: conversationId, picture: Promise.resolve(picture) });
  return file;
}

const putDesk = (changes, options = {}) =>
  conversationCall("/desk", { method: "PUT", body: formBody({ changes: JSON.stringify(changes), drawn: drawnCount }), ...options });

// 附着的那张图一挑好就存，不等那句话发出去。这一下没存成也不要紧，发那句话之前会再存一次
async function keepAttachment() {
  const file = attachedFile;
  if (file) openConversation();
  if (!conversationId) return;
  const picture = file ? await savePicture(file) : null;
  if (file === attachedFile) await putDesk({ picture });
}

const formOf = (tab) => (tab === "tasks" ? form : newForm);
const pictureIn = (tab) => (tab === "tasks" ? taskImage : newForm.querySelector("#sb-image"));

// 人在表单里改过的也存：刷新以后填回去的是他改过的那一版。停手一小会儿再存，不是每敲一个字存一次
function keepForm(tab, wait = KEEP_FORM_MILLISECONDS) {
  if (restoring || !conversationId) return; // 还没开始聊的，不归这里管
  clearTimeout(unsavedForms[tab]?.timer);
  unsavedForms[tab] = { plan_id: formPlans[tab], timer: setTimeout(() => saveForm(tab), wait) };
}

async function saveForm(tab, leaving = false) {
  const { plan_id } = unsavedForms[tab];
  delete unsavedForms[tab];
  if (!formOf(tab) || formPlans[tab] !== plan_id) return; // 已经拿去拆镜头了，或者又填进了别的方案：他改的那一版跟着那句话存过了（own）
  const card = activePlan?.tab === tab ? activePlan : null;
  const kept = { plan_id, fields: readFields(formOf(tab)), chosen: card?.chosen() || "", linked: Boolean(planSources[tab]), picture: null };
  if (card) delete kept.fields[card.field.id]; // 稿子还是平台写的：记下用哪一版就行。照抄文字的话，大纲一写好它就过时了
  if (tab === "storyboard") keptNewForm = newForm;
  const file = pictureIn(tab).files[0];
  if (file && file !== attachedFile) kept.picture = leaving ? { name: file.name } : await savePicture(file).catch(() => ({ name: file.name }));
  const id = conversationId;
  await putDesk({ [tab]: kept }, { keepalive: leaving }).catch((error) => {
    if (id !== conversationId) return; // 等的时候已经另开了一次
    if (error.status === 404) { // 别处删掉了。人正在写的留在表单里，只是不再往回存
      forgetConversation();
      return sayInPassing("这次对话已经在别处删掉了。表单里写的还在，照样能用，只是不再跟着对话存。");
    }
    if (formPlans[tab] === plan_id && !unsavedForms[tab]) keepForm(tab, RECONNECT_MILLISECONDS); // 正好断线，过一会儿再存
  });
}
// 正要离开页面，还没来得及存的赶紧存。keepalive 是叫浏览器页面关了也把它送到
addEventListener("pagehide", () => {
  for (const tab of Object.keys(unsavedForms)) saveForm(tab, true);
  if (keptNewForm && keptNewForm !== newForm) putDesk({ storyboard: null }, { keepalive: true }).catch(() => {}); // 那一张已经拿去拆了镜头，下次别再摆出来
});

// 一张表单里每一格现在的样子，照页面上的先后
function readFields(node) {
  const fields = {};
  for (const field of node.elements) {
    if (field.type === "radio" ? !field.checked : !field.id || ["file", "button", "submit"].includes(field.type)) continue;
    fields[field.type === "radio" ? field.name : field.id] = field.type === "checkbox" ? field.checked : field.value;
  }
  return fields;
}

// 一格一格填回去。填完喊一声 change，让跟着它变的那几格先变好：换了型号，参数那几格会重画。
// 这一声只有这一格自己听得见（不往外冒），不会被当成人在改
function writeFields(node, fields) {
  for (const [name, value] of Object.entries(fields)) {
    const field = [...node.elements].find((item) => (item.type === "radio" ? item.name === name && item.value === value : item.id === name));
    if (!field || (field.tagName === "SELECT" && ![...field.options].some((option) => option.value === value))) continue; // 这一项现在没有了
    if (field.type === "radio") field.checked = true;
    else if (field.type === "checkbox") field.checked = value;
    else field.value = value;
    field.dispatchEvent(new Event("change"));
  }
}

// ---- 打开页面：把上次的对话画回来 ----

async function restoreConversation() {
  try { conversationId = sessionStorage.getItem(CONVERSATION_KEY) || localStorage.getItem(CONVERSATION_KEY) || ""; } catch { /* 禁用了存储 */ }
  if (!conversationId) return;
  restoring = true;
  lockAsk("读取中…");
  try {
    const [saved] = await Promise.all([conversationCall(""), askReady]);
    if (saved.desk.storyboard || saved.items.some(({ plan }) => plan?.route.tab === "storyboard")) await workspaceReady;
    const project = storyboard; // 分镜工坊打开页面时自己开着的那个项目
    restoredPicture = saved.desk.picture?.file;
    if (restoredPicture) clearAttachment(await loadPicture(saved.desk.picture));
    await drawInOrder(saved.items);
    await putBackForms(saved.desk, saved.used, project);
    restoring = false;
    listen(); // 还有没有活在办、是不是断在半路，后端会说
  } catch (error) {
    restoring = false;
    releaseAsk();
    if (error.status === 404) forgetConversation(); // 已经删掉了
    else sayInPassing("上次的对话没读出来，刷新页面再试一次。");
  }
}

// 记录都画完了，表单里是平台填的那一版。再换成刷新之前的样子
async function putBackForms(desk, used, project) {
  if (used.includes(formPlans.storyboard)) { // 那份大纲已经拿去拆了镜头，表单早就交出去了，回到项目上
    newForm = null;
    storyboard = project;
  } else if (desk.storyboard) newForm ||= renderNewProject(); // 没有方案、自己动手写的那张
  const retired = desk.retired?.plan_id === activePlan?.result.plan_id && desk.retired;
  if (retired) activePlan.choose(retired.using);
  for (const tab of ["tasks", "storyboard"]) {
    if (desk[tab] && formOf(tab) && desk[tab].plan_id === formPlans[tab]) await putBackForm(tab, desk[tab]); // 后来又填进别的方案的，那次改的就不算了
    if (used.includes(formPlans[tab])) planSources[tab] = null; // 这个方案已经用掉了，再交一次不算它的
  }
  if (activePlan?.start && used.includes(activePlan.result.plan_id)) retirePlan("已提交，请在任务列表查看进度。");
  if (retired) retirePlan(retired.words);
  if (lastItem?.type === "problem" && !lastSaid.corrects && !askInput.value) askInput.value = lastSaid.text; // 最后一句没判成，还给他，改一改再发
  if (formPlans.storyboard || desk.storyboard) drawStoryboard(true);
  if (lastTab) selectTab(document.getElementById(`tab-${lastTab}`));
  if (askThread.lastElementChild) revealTurn(askThread.lastElementChild);
}

async function putBackForm(tab, kept) {
  const source = planSources[tab];
  writeFields(formOf(tab), kept.fields);
  planSources[tab] = kept.linked ? source : null; // 填创作类型那一格时，会当成人自己换了类型，把它清掉
  const file = kept.picture && await loadPicture(kept.picture);
  if (file) putFile(pictureIn(tab), file);
  if (activePlan?.tab === tab && kept.chosen) activePlan.choose(kept.chosen);
}

// ---- 另开一次、删掉这次 ----

// 只是离开，不删：那次对话还存在后端
function leaveConversation() {
  hangUp();
  for (const tab of Object.keys(unsavedForms)) {
    clearTimeout(unsavedForms[tab].timer);
    delete unsavedForms[tab];
  }
  forgetConversation();
  drawnCount = 0;
  keptNewForm = null;
  clearAsk();
}

askDelete.addEventListener("click", async (event) => {
  if (event.detail > 1) return; // 和「重新开始」一样，防连点两次「发送」的第二下
  const agreed = await openDialog({
    title: "删掉这次对话？", confirmLabel: "删掉", read: () => true,
    body: [el("p", { text: "说过的话、写好的大纲、传上来的图会从这台电脑上删掉，找不回来。已经生成的图片、视频和分镜不受影响，评测中心算指标用的方案留底也不删。" })],
  });
  if (!agreed) return;
  try {
    await conversationCall("", { method: "DELETE" });
    otherTabs.postMessage({ id: conversationId, gone: true });
    leaveConversation();
  } catch (error) {
    sayInPassing(error.message);
  }
});

const conversationReady = restoreConversation();
