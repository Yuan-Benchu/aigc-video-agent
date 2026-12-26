// 稿纸：聊天右边那一栏。剧本、分镜、文字稿摆在这里看，点哪一格就改哪一格；助手正在写的，一格一格长出来。
// 稿子长什么样、每一格叫什么，写在 app/assistant/paper_shape.py；这里只管画和改。
// 改一格是把整份交回去，带上「照着第几版改的」：助手刚好也改了，后端不收，先看最新的再说。
// 台词、秒数、行号改的是文字（「小周（喘着气）：生日快乐！」），原样交上去，由后端拆回一格一格，页面不另写一份规则。
// 用到的接口（都在 /api/conversations/{对话}/papers 下面）：
//   GET  ""              每份的概况        GET  /{稿子}?version=   一份的全文
//   PUT  /{稿子}         存人改的          POST /{稿子}/restore    换回旧的一版
//   GET  /{稿子}/download 下载             POST /{稿子}/project    送进分镜工坊

const paperPane = document.getElementById("paper-pane");
const paperTabs = document.getElementById("paper-tabs");
const paperBar = document.getElementById("paper-bar");
const paperScroll = document.getElementById("paper-scroll");
const sheet = document.getElementById("sheet");
const DRAFT = "draft"; // 正在写的那一份还没有编号，先用这个占着
const NEAR_END = 60; // 离底下这么近，就算在跟着往下看

const papers = new Map(); // 稿子号 → 后端给的那一份。没点开过的只有概况，没有 content
let shownPaper = ""; // 右边摆着哪一份
let oldVersion = null; // 正在看的是旧的一版，就是那一版的全文
let paperDraft = null; // 助手正在写的 { type, content }，格子可能不全
let editing = null; // 正在改的那一格 { path, box, before }
let saving = Promise.resolve(); // 排着队存的那几格。前一格没存完，后一格不能拿旧的版本号去交

const PAPER_NAMES = { script: "剧本", storyboard: "分镜", note: "文字稿" };
const KIND_NAMES = { short_drama: "短剧", ad_video: "广告", film: "讲解和记录" };
// 每种稿子怎么摆：表头几句、人物几格、一行分几栏。每一格是 [键, 名字]
const SHEETS = {
  script: {
    rows: "beats", unit: "格", head: [["logline", "一句话"], ["audience", "给谁看"], ["style", "画风和调子"]], people: "人物",
    person: [["name", "名字"], ["look", "长相"], ["want", "想要"], ["voice", "说话"]], side: [["seconds", "秒数"]],
    columns: [["画面", [["place", "在哪"], ["picture", "画面"]]], ["台词", [["lines", "台词"]]], ["声音", [["sound", "声音"]]]],
  },
  storyboard: {
    rows: "shots", unit: "镜", head: [["style", "画面风格"]], people: "角色", person: [["name", "名字"], ["look", "长相"]],
    side: [["seconds", "秒数"], ["size", "景别"]],
    columns: [["画面", [["scene", "画面"], ["motion", "怎么动"], ["camera", "镜头"]]], ["台词和声音", [["lines", "台词"], ["sound", "声音"]]],
      ["接上一镜", [["link", "接法"], ["beats", "拍的是"]]]],
  },
};
const LABELED = new Set(["motion", "camera", "want", "voice"]); // 光看内容认不出是什么的，前面写上名字

const objects = (value) => (Array.isArray(value) ? value.filter((item) => item && typeof item === "object") : []); // 写到一半的可能还不是一列
const whoSaid = (line) => `${line.who || ""}${line.manner ? `（${line.manner}）` : ""}`;

async function paperCall(path = "", options = undefined) {
  return conversationCall(`/papers${path}`, options);
}

// ---- 一格 ----

// 这一格改的时候框里是什么字
function wordsOf(name, value) {
  if (name === "lines") return objects(value).map((line) => `${whoSaid(line)}：${line.text || ""}`).join("\n");
  if (Array.isArray(value)) return value.join("、");
  return String(value ?? "");
}

function showValue(name, value) {
  const words = wordsOf(name, value);
  if (!words) return [el("span", { className: "blank", text: "—" })];
  if (name === "seconds") return [`${words} 秒`];
  if (name === "beats") return [`剧本第 ${words} 格`];
  if (name !== "lines") return [words];
  return objects(value).map((line) => el("p", {}, el("b", { text: line.who || "没写是谁" }), line.manner ? el("span", { className: "manner", text: `（${line.manner}）` }) : null, `：${line.text || ""}`));
}

const canEdit = () => !oldVersion && shownPaper !== DRAFT;

// path 是这一格在稿子里的位置，比如 ["beats", 2, "lines"]
function cell(path, label, value, className = "") {
  const name = path.at(-1);
  const node = el("div", { className: `cell ${className}`.trim(), "data-path": path.join("."), "data-label": LABELED.has(name) ? label : null }, ...showValue(name, value));
  if (!canEdit()) return node;
  const open = () => openCell(path, label);
  node.tabIndex = 0;
  node.setAttribute("role", "button");
  node.setAttribute("aria-label", `${typeof path[1] === "number" ? `第 ${path[1] + 1} 行的` : ""}${label}：${wordsOf(name, value) || "空着"}。按回车改`);
  node.addEventListener("click", () => { if (getSelection().isCollapsed) open(); }); // 是在选字想复制，不是要改
  node.addEventListener("keydown", (event) => {
    if (event.target !== node || !["Enter", " "].includes(event.key)) return;
    event.preventDefault();
    open();
  });
  return node;
}

const valueAt = (content, path) => path.reduce((place, step) => place?.[step], content);
const cellAt = (path) => sheet.querySelector(`[data-path="${path.join(".")}"]`);

// 把一格变成能打字的框。words 是上次没存成的那几个字，还给他接着改
function openCell(path, label, words = null, problem = "") {
  if (talkBusy) return sayOnPaper("助手正在写，写完再改。");
  const node = cellAt(path);
  if (!node || editing) return;
  const before = wordsOf(path.at(-1), valueAt(papers.get(shownPaper).content, path));
  const box = el("textarea", { rows: 1, "aria-label": label });
  box.value = words ?? before;
  const holder = el("div", { className: `${node.className} editing`, "data-path": path.join(".") }, box,
    el("span", { className: problem ? "form-message" : "hint", role: problem ? "alert" : null, text: problem || "点别处就存好，Esc 不改了" }));
  node.replaceWith(holder);
  editing = { path, label, box, before, holder };
  box.addEventListener("keydown", (event) => {
    if (event.key === "Escape" || (event.key === "Enter" && (event.ctrlKey || event.metaKey))) {
      event.preventDefault();
      closeCell(event.key !== "Escape", true);
    }
  });
  box.addEventListener("blur", () => closeCell(true));
  box.focus();
}

function closeCell(keep, comeBack = false) {
  if (!editing) return;
  const { path, label, box, before, holder } = editing;
  editing = null; // 先清掉：框一拿走又会触发一次 blur
  const words = box.value;
  if (keep && words.trim() !== before.trim()) {
    const id = shownPaper;
    holder.replaceChildren(el("span", { className: "keeping", text: words })); // 存好之前先照他写的摆着
    saving = saving.then(() => saveCell(id, path, label, words, comeBack));
  } else {
    drawSheet();
    if (comeBack) cellAt(path)?.focus();
  }
}

async function saveCell(id, path, label, words, comeBack) {
  const conversation = conversationId;
  const paper = papers.get(id);
  const content = structuredClone(paper.content);
  valueAt(content, path.slice(0, -1))[path.at(-1)] = words;
  let problem = "";
  try {
    papers.set(id, (await paperCall(`/${id}`, { method: "PUT", body: formBody({ content: JSON.stringify(content), base: paper.revision }) })).paper);
    otherTabs.postMessage({ id: conversation, paper: id });
  } catch (error) {
    if (conversation !== conversationId) return;
    problem = error.message;
    if (error.status === 409) {
      problem = "助手刚改过，先看最新的。你写的还在框里。";
      await readPaper(id).catch(() => {});
    }
  }
  if (conversation !== conversationId || shownPaper !== id) return;
  drawPapers();
  if (problem) openCell(path, label, words, problem);
  else if (comeBack && document.activeElement === document.body) cellAt(path)?.focus();
}

// ---- 一整份 ----

function renderRow(type, row, index, writing) {
  const { rows, unit, side, columns } = SHEETS[type];
  const at = (name) => [rows, index, name];
  const cells = columns.map(([title, fields]) => el("td", { "data-title": title },
    ...fields.map(([name, label]) => cell(at(name), label, row[name], `is-${name}`))));
  const point = canEdit() ? el("button", { type: "button", className: "point", text: "对它说", "aria-label": `对着第 ${index + 1} ${unit}说`,
    onclick: () => quoteRow({ paper: shownPaper, row: index + 1 }) }) : null;
  return el("tr", { "data-row": index + 1 },
    el("th", { scope: "row" }, el("span", { className: "number", text: index + 1 }), ...side.map(([name, label]) => cell(at(name), label, row[name], `is-${name}`)),
      writing ? el("span", { className: "writing", text: "正在写…" }) : point),
    ...cells);
}

function renderScreenplay(type, content, writing) {
  const { rows, unit, head, person, people, columns } = SHEETS[type];
  const written = objects(content[rows]);
  const characters = objects(content.characters);
  const named = objects(content.must_have).filter((item) => item.said);
  const facts = [KIND_NAMES[content.kind], content.seconds ? `${content.seconds} 秒` : "", content.aspect_ratio, written.length ? `${written.length} ${unit}` : ""];
  return [
    el("header", { className: "sheet-head" },
      cell(["title"], "片名", content.title, "is-title"),
      el("p", { className: "hint", text: facts.filter(Boolean).join(" · ") }),
      el("dl", { className: "sheet-about" }, ...head.filter(([name]) => content[name] || !writing)
        .flatMap(([name, label]) => [el("dt", { text: label }), el("dd", {}, cell([name], label, content[name]))]),
        ...(named.length ? [el("dt", { text: "点名要有" }), el("dd", {}, el("span", { className: "chips" }, ...named.map((item) => el("span", { className: "chip static", text: item.said }))))] : []))),
    characters.length ? el("section", { className: "people", "aria-label": people }, ...characters.map((who, index) =>
      el("div", { className: "who" }, ...person.map(([name, label]) => cell(["characters", index, name], label, who[name], `is-${name}`))))) : null,
    written.length ? el("table", { className: `sheet-rows is-${type}` },
      el("thead", {}, el("tr", {}, el("th", { scope: "col", text: unit }), ...columns.map(([title]) => el("th", { scope: "col", text: title })))),
      el("tbody", {}, ...written.map((row, index) => renderRow(type, row, index, writing && index === written.length - 1)))) : null,
  ];
}

// 文字稿照排好的样子看，点一下改的是 Markdown 原文
function renderNote(content) {
  const body = cell(["text"], "正文", "", "prose");
  body.replaceChildren(...richText(content.text || ""));
  if (canEdit()) body.setAttribute("aria-label", "正文，按回车改");
  return [el("header", { className: "sheet-head" }, cell(["title"], "标题", content.title, "is-title")), body];
}

function paperChecks(paper) {
  if (paper.type === "note") return null;
  if (!paper.checks.length) return el("p", { className: "hint", text: "核对过了" });
  return el("details", { className: "paper-checks", open: true }, el("summary", { text: `核对出 ${paper.checks.length} 处` }), el("ul", {}, ...paper.checks.map((text) => el("li", { text }))));
}

// 现在该画的那一份。正在写的、旧的一版、最新的，三选一
const paperNow = () => (shownPaper === DRAFT ? paperDraft : oldVersion || papers.get(shownPaper));

function drawSheet() {
  const paper = paperNow();
  if (editing || !paper?.content) return; // 有一格正在改，先不动它；改完那一格会再画
  const writing = shownPaper === DRAFT;
  const parts = paper.type === "note" ? renderNote(paper.content) : renderScreenplay(paper.type, paper.content, writing);
  const note = writing ? null : oldVersion
    ? el("div", { className: "old-version", role: "status" }, el("span", { text: `这是第 ${paper.version} 版，要用它就点恢复。` }),
      el("button", { type: "button", text: "恢复", onclick: restorePaper }), el("button", { className: "link-button", type: "button", text: "看最新的", onclick: () => showPaper(shownPaper) }))
    : paperChecks(paper);
  const focused = sheet.contains(document.activeElement) && document.activeElement.dataset.path;
  sheet.className = `sheet is-${paper.type}`;
  sheet.setAttribute("aria-busy", String(writing));
  sheet.replaceChildren(...[note, ...parts].filter(Boolean));
  if (focused) cellAt([focused])?.focus({ preventScroll: true }); // 整页重画过，焦点还给刚才那一格
}

const lastNote = (paper) => paper.versions.at(-1).note;
const versionWords = (one) => `第 ${one.n} 版 · ${one.note || (one.by === "user" ? "你改的" : "没写改了什么")}${one.by === "user" && one.note ? "（你）" : ""}`;

function drawPapers() {
  const ids = [...papers.keys(), ...(paperDraft ? [DRAFT] : [])];
  document.body.classList.toggle("with-paper", ids.length > 0);
  paperPane.hidden = !ids.length;
  drawPaneTabs();
  if (!ids.length) return sheet.replaceChildren();
  const label = (id) => (id === DRAFT ? paperDraft.content.title || `新${PAPER_NAMES[paperDraft.type]}` : papers.get(id).title || PAPER_NAMES[papers.get(id).type]);
  const typeOf = (id) => (id === DRAFT ? paperDraft : papers.get(id)).type;
  const focused = paperTabs.contains(document.activeElement);
  paperTabs.replaceChildren(...ids.map((id) => el("button", {
    className: "paper-tab", type: "button", role: "tab", "aria-selected": String(id === shownPaper), "aria-controls": "paper-scroll", tabindex: id === shownPaper ? 0 : -1,
    onclick: () => showPaper(id),
  }, el("span", { className: `paper-icon is-${typeOf(id)}`, "aria-hidden": "true" }), el("span", { className: "paper-name", text: label(id) }), el("small", { text: PAPER_NAMES[typeOf(id)] }))));
  if (focused) paperTabs.querySelector("[aria-selected=true]")?.focus();
  drawPaperBar();
  drawSheet();
}

function drawPaperBar() {
  if (shownPaper === DRAFT) return paperBar.replaceChildren(el("span", { className: "hint", text: "正在写，写完就能改。" }));
  const paper = papers.get(shownPaper);
  if (!paper) return;
  const seen = oldVersion?.version || paper.version;
  const versions = el("select", { "aria-label": "第几版", onchange: (event) => seeVersion(Number(event.target.value)) },
    ...paper.versions.toReversed().map((one) => el("option", { value: one.n, selected: one.n === seen, text: versionWords(one) })));
  const main = paper.type === "script" ? el("button", { type: "button", className: "soft", text: "拆成分镜", disabled: talkBusy, onclick: () => say("照这份剧本拆成分镜", { quote: { paper: paper.id } }) })
    : paper.type === "storyboard" ? el("button", { type: "button", className: "soft", text: "送进分镜工坊", disabled: talkBusy, onclick: sendToWorkshop }) : null;
  paperBar.replaceChildren(...[versions,
    el("button", { type: "button", text: "复制", onclick: copyPaper }),
    el("a", { className: "button", href: `${conversationRoot()}/papers/${paper.id}/download`, download: "", text: "下载" }),
    main, el("span", { id: "paper-note", className: "hint", role: "status", text: talkBusy ? "助手正在写，写完再改" : "" })].filter(Boolean));
}

function sayOnPaper(words) {
  const note = document.getElementById("paper-note");
  if (note) note.textContent = words;
}

paperTabs.addEventListener("keydown", (event) => {
  const all = [...paperTabs.children];
  const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!step) return;
  event.preventDefault();
  all[(all.indexOf(document.activeElement) + step + all.length) % all.length].click();
});

// ---- 读、换、存 ----

async function readPaper(id) {
  const conversation = conversationId;
  const { paper } = await paperCall(`/${id}`);
  if (conversation === conversationId) papers.set(id, paper);
}

// 打开一份。每次都读最新的：剧本改了，照着它写的分镜核对出来的毛病也会跟着变
async function showPaper(id) {
  closeCell(true);
  if (shownPaper !== id) paperScroll.scrollTop = 0;
  shownPaper = id;
  oldVersion = null;
  drawPapers();
  if (id === DRAFT) return;
  try {
    await readPaper(id);
  } catch (error) {
    return sayOnPaper(error.message);
  }
  if (shownPaper === id) drawPapers();
}

async function seeVersion(number) {
  const id = shownPaper;
  if (number === papers.get(id).version) return showPaper(id);
  try {
    const { paper } = await paperCall(`/${id}?version=${number}`);
    if (shownPaper !== id) return;
    oldVersion = paper;
    drawPapers();
    paperBar.querySelector("select").focus(); // 整条重画过，焦点还给刚才那个下拉
  } catch (error) {
    sayOnPaper(error.message);
  }
}

async function restorePaper() {
  const id = shownPaper;
  if (talkBusy) return sayOnPaper("助手正在写，写完再换。");
  try {
    papers.set(id, (await paperCall(`/${id}/restore`, { method: "POST", body: formBody({ version: oldVersion.version }) })).paper);
    otherTabs.postMessage({ id: conversationId, paper: id });
    oldVersion = null;
    drawPapers();
    paperBar.querySelector("select").focus();
  } catch (error) {
    sayOnPaper(error.message);
  }
}

async function copyPaper() {
  try {
    const words = await (await fetch(`${conversationRoot()}/papers/${shownPaper}/download`)).text();
    await navigator.clipboard.writeText(words);
    sayOnPaper("复制好了");
  } catch {
    sayOnPaper("没复制成，点下载吧");
  }
}

async function sendToWorkshop(event) {
  event.target.disabled = true;
  sayOnPaper("正在送过去…");
  try {
    await saving;
    const { project } = await paperCall(`/${shownPaper}/project`, { method: "POST" });
    await openProject(project.id);
    sayOnPaper("");
  } catch (error) {
    sayOnPaper(error.message);
  }
  event.target.disabled = talkBusy;
}

// ---- 助手写的 ----

// 写到哪画到哪。他往上翻着看的时候，不把他拽下去
function growDraft(draft) {
  const starting = !paperDraft;
  const follow = starting || paperScroll.scrollHeight - paperScroll.scrollTop - paperScroll.clientHeight < NEAR_END;
  const renamed = paperDraft?.content.title !== draft.content.title;
  paperDraft = draft;
  if (starting) {
    closeCell(true);
    shownPaper = DRAFT;
    oldVersion = null;
    paperScroll.scrollTop = 0;
    markNews();
  }
  if (starting || renamed) drawPapers();
  else if (shownPaper === DRAFT) drawSheet();
  if (follow && shownPaper === DRAFT) paperScroll.scrollTop = paperScroll.scrollHeight;
}

// 没写成、停下来了：那半份收走，回到原来摆着的
function dropDraft() {
  if (!paperDraft) return;
  paperDraft = null;
  if (shownPaper === DRAFT) shownPaper = [...papers.keys()].at(-1) || "";
  drawPapers();
}

// 助手存好了一版。原来就有的那份，变了的几行亮一下
async function paperWritten(overview) {
  const { id } = overview;
  const before = papers.get(id);
  if (!before) papers.set(id, overview);
  await saving;
  try { await readPaper(id); } catch { return; } // 没读到，点那张卡片会再读一次
  paperDraft = null;
  shownPaper = id;
  oldVersion = null;
  markNews();
  drawPapers();
  if (before?.content && before.version !== overview.version) flashChanges(before.content, papers.get(id));
}

function flashChanges(before, paper) {
  const key = SHEETS[paper.type]?.rows;
  if (!key) return;
  const same = new Set(before[key].map((row) => JSON.stringify(row)));
  const changed = paper.content[key].flatMap((row, index) => (same.has(JSON.stringify(row)) ? [] : [sheet.querySelector(`[data-row="${index + 1}"]`)])).filter(Boolean);
  for (const row of changed) row.classList.add("changed");
  changed[0]?.scrollIntoView({ block: "nearest" });
}

// 打开以前的对话：先有概况，再读最近动过的那一份
async function loadPapers() {
  const conversation = conversationId;
  const listed = (await paperCall()).papers;
  if (conversation !== conversationId) return;
  papers.clear();
  for (const paper of listed.toReversed()) papers.set(paper.id, paper);
  if (listed.length) await showPaper(listed[0].id);
  else drawPapers();
}

function clearPapers() {
  editing = paperDraft = oldVersion = null;
  shownPaper = "";
  papers.clear();
  sheet.replaceChildren();
  drawPapers();
}
