// 挑最好的一条：在生成记录里勾几条，先想清楚卖给谁，再排出名次。
// 三步都在生成记录上面的那张卡片里：先想人（能改）→ 正在挑 → 名次。特征表、每一对怎么比的、投放数据都收着，点开才看。
// 用到的接口：
//   POST /api/creative/people         推出一到两群会买的人
//   POST /api/creative                开始挑
//   GET  /api/creative                以前挑过的每一次；还在跑的，隔一会儿问一次
//   POST /api/creative/{id}/numbers   投出去以后填的展示、点击、下单

const CREATIVE_POLL_MILLISECONDS = 1500;
const CREATIVE_OFFLINE_MILLISECONDS = 8000;
const CREATIVE_CLOSED = "creative-closed"; // 收起来的是哪一次，刷新以后还收着
const creativeCard = document.getElementById("creative");
const creativeStart = document.getElementById("creative-start");
const creativeLast = document.getElementById("creative-last");
const creativeBar = document.getElementById("creative-bar");

const creative = { picking: false, chosen: new Set(), fewest: 2, most: 10, draft: null, picks: [], record: null, shown: "", group: 0, open: new Set() };
let creativeTimer = null;
let drawnCreative = ""; // 上次画出来的内容。没变就不重画，正在看的视频、正在填的数才不会被冲掉

async function creativeCall(path, fields) {
  const body = fields && new FormData();
  for (const [name, value] of Object.entries(fields || {})) body.append(name, value);
  const response = await fetch(`/api/creative${path}`, fields ? { method: "POST", body } : undefined);
  const payload = await response.json();
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "没成，再试一次");
  return payload;
}

// ---- 在生成记录里勾选 ----

// 每张任务卡片上的勾。只有正在挑、而且已经出成的才有
function renderPickBox(task) {
  if (!creative.picking || !task.result_url) return null;
  const box = el("input", { type: "checkbox", checked: creative.chosen.has(task.id), "aria-label": "选这一条来比" });
  box.disabled = !box.checked && creative.chosen.size >= creative.most;
  box.addEventListener("change", () => {
    if (box.checked) creative.chosen.add(task.id); else creative.chosen.delete(task.id);
    redrawTasks();
    drawCreativeBar();
    document.querySelector(`[data-task-id="${task.id}"] .pick-box input`)?.focus();
  });
  return el("label", { className: "pick-box" }, box, el("span", { text: "选它" }));
}

function setPicking(on) {
  creative.picking = on;
  creative.chosen.clear();
  creativeStart.setAttribute("aria-pressed", String(on));
  redrawTasks();
  drawCreativeBar();
}

function drawCreativeBar() {
  const { size } = creative.chosen;
  creativeBar.hidden = !creative.picking;
  creativeBar.replaceChildren(
    el("span", { text: size ? `已选 ${size} 条` : `选 ${creative.fewest} 到 ${creative.most} 条来比` }),
    el("button", { type: "button", text: "取消", onclick: () => setPicking(false) }),
    el("button", { type: "button", className: "primary", text: "下一步", disabled: size < creative.fewest, onclick: startDraft }));
}

creativeStart.addEventListener("click", () => setPicking(!creative.picking));
creativeLast.addEventListener("click", () => {
  localStorage.removeItem(CREATIVE_CLOSED);
  showPick(creative.picks[0]);
  creativeCard.scrollIntoView({ block: "start" });
});

// ---- 小零件 ----

const creativeIcon = (path) => {
  const holder = el("span", { className: "creative-icon", "aria-hidden": "true" });
  holder.innerHTML = `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${path}</svg>`;
  return holder;
};
const HEART = '<path d="M12 20s-7-4.4-9-9a4.8 4.8 0 0 1 9-3 4.8 4.8 0 0 1 9 3c-2 4.6-9 9-9 9Z"/>';
const TROPHY = '<path d="M7 4h10v5a5 5 0 0 1-10 0ZM7 6H4v1a3 3 0 0 0 3 3m10-4h3v1a3 3 0 0 1-3 3m-5 4v4m-4 2h8"/>';

function creativeMedia(url, controls = false) {
  if (!url) return el("div", { className: "task-placeholder", text: "文件不在了" });
  if (!VIDEO_EXTENSIONS.includes(url.split(".").pop().toLowerCase())) return el("img", { src: url, alt: "", loading: "lazy" });
  return el("video", { src: `${url}#t=0.1`, muted: true, preload: "metadata", playsinline: true, controls });
}

const seconds = (at) => (at === null || at === undefined ? "" : `第 ${at} 秒`);
const numberOf = (record, id) => `${record.task_ids.indexOf(id) + 1} 号`;
const creativeHead = (...tools) => el("div", { className: "creative-head" },
  el("h2", {}, creativeIcon(TROPHY), "挑最好的一条"), ...tools,
  el("button", { type: "button", className: "link-button", text: "收起", onclick: closeCreative }));

function closeCreative() {
  if (creative.record) localStorage.setItem(CREATIVE_CLOSED, creative.record.id);
  creative.draft = creative.record = null;
  drawCreative(true);
}

// ---- 第一步：先想人 ----

const emptyPerson = () => ({ who: "", cares: [], fears: [], when: "" });

function startDraft() {
  const chosen = latestTasks.filter((task) => creative.chosen.has(task.id)).reverse(); // 先出的排前面
  creative.draft = { files: chosen.map((task) => [task.id, task.result_url]), product: "", people: [emptyPerson()], busy: false, problem: "" };
  creative.record = null;
  setPicking(false);
  drawCreative(true); // 允许先自己填人群，此时不请求外部服务。
  creativeCard.scrollIntoView({ block: "start" });
}

async function thinkOfPeople() {
  const draft = creative.draft;
  if (!draft || draft.busy) return;
  const filled = draft.people.some((person) => [person.who, person.when, ...person.cares, ...person.fears].some((value) => value.trim()));
  if (filled && !await openDialog({
    title: "重新分析目标人群？",
    body: [el("p", { text: "模型会读取商品说明和已有素材的提示词，可能收费。成功后将替换当前填写的人群。" })],
    confirmLabel: "分析并替换", read: () => true,
  })) return;
  if (creative.draft !== draft || draft.busy) return;
  Object.assign(draft, { busy: true, problem: "" });
  drawCreative(true);
  try {
    const answer = await creativeCall("/people", { task_ids: draft.files.map(([id]) => id).join(), product: draft.product });
    if (answer.people.length) Object.assign(draft, { product: answer.product, people: answer.people });
    else draft.problem = "没得到可用的人群建议。可以继续手动填写。";
  } catch (error) { draft.problem = error.message; }
  draft.busy = false;
  if (!draft.people.length) draft.people = [emptyPerson()]; // 没想出来，也能自己填
  if (creative.draft === draft) drawCreative(true);
}

function personField(person, key, label, rows) {
  const lines = Array.isArray(person[key]);
  const input = rows ? el("textarea", { rows, placeholder: "一行一条" }) : el("input", { type: "text" });
  input.value = lines ? person[key].join("\n") : person[key];
  input.addEventListener("input", () => { person[key] = lines ? input.value.split("\n") : input.value; });
  return el("label", { className: "field" }, label, input);
}

function renderPerson(person, index, draft) {
  return el("fieldset", { className: "person" },
    el("legend", {}, draft.people.length > 1 ? `第 ${index + 1} 群人` : "这群人"),
    personField(person, "who", "是谁"), personField(person, "cares", "在乎什么", 4),
    personField(person, "fears", "怕什么", 2), personField(person, "when", "什么时候会买"),
    draft.people.length > 1 ? el("button", { type: "button", className: "link-button", text: "不投这群人", onclick: () => {
      draft.people.splice(index, 1);
      drawCreative(true);
    } }) : null);
}

function renderDraft(draft) {
  const product = el("input", { type: "text", id: "creative-product", maxlength: 200, placeholder: "比如：保温杯，投给早上赶地铁的上班族" });
  product.value = draft.product;
  product.disabled = draft.busy;
  product.addEventListener("input", () => { draft.product = product.value; });
  const ready = !draft.busy && draft.people.length;
  return [
    creativeHead(),
    el("div", { className: "creative-strip" }, ...draft.files.map(([, url]) => creativeMedia(url))),
    el("label", { for: "creative-product", text: "卖什么，投给谁" }),
    el("div", { className: "creative-product" }, product,
      el("button", { type: "button", disabled: draft.busy, "aria-busy": String(draft.busy), text: draft.busy ? "正在分析…" : "让 AI 分析人群", onclick: thinkOfPeople })),
    el("p", { className: "hint", text: "可直接填写一到两群人，每群至少写清是谁、在乎什么。AI 分析人群会发送说明与素材提示词，开始挑选会分析素材，两步都可能收费。" }),
    draft.problem ? el("p", { className: "task-error", role: "alert", text: draft.problem }) : null,
    ready ? el("div", { className: "people" }, ...draft.people.map((person, index) => renderPerson(person, index, draft))) : null,
    ready && draft.people.length < 2 ? el("button", { type: "button", className: "link-button creative-go", text: "再加一群人", onclick: () => {
      draft.people.push(emptyPerson());
      drawCreative(true);
    } }) : null,
    ready ? el("button", { type: "button", className: "primary creative-go", text: "开始挑", onclick: () => {
      if (!draft.people.every((p) => p.who.trim() && p.cares.some((care) => care.trim()))) {
        draft.problem = "每群人都要填「是谁」和「在乎什么」。多余的一组可以移除。";
        drawCreative(true);
        return;
      }
      startPick(draft.files.map(([id]) => id), draft);
    } }) : null,
  ];
}

async function startPick(ids, { product, people }, keep = []) {
  if (creative.starting) return; // 连点两下只算一次
  creative.starting = true;
  try {
    const { pick } = await creativeCall("", { task_ids: ids.join(), product, people: JSON.stringify(people), keep: keep.join() });
    creative.draft = null;
    creative.group = 0;
    showPick(pick);
    creativeCard.scrollIntoView({ block: "start" }); // 手机上「开始挑」在很下面，点完要看得到进度
    refreshCreative();
  } catch (error) {
    if (creative.draft) {
      creative.draft.problem = error.message;
      creativeCard.scrollIntoView({ block: "start" });
    }
    else creative.record = { ...creative.record, problem: error.message };
    drawCreative(true);
  } finally { creative.starting = false; }
}

// ---- 第二步：正在挑 ----

function renderRunning(record) {
  const { step, done, total } = record.progress;
  const words = step === "look" ? `正在拆素材，${done} / ${total} 条` : `正在两两比，比了 ${done} 对`;
  return [creativeHead(), el("p", { role: "status", text: words }),
    el("progress", { max: total || 1, value: done, "aria-label": words })];
}

// ---- 第三步：名次 ----

function renderReasons(reasons) {
  return reasons.map((reason) => el("div", { className: "reason" },
    el("p", { text: reason.why }),
    reason.care ? el("p", { className: "care" }, creativeIcon(HEART), el("span", { text: `${reason.feature} → ${reason.care}` })) : null));
}

function renderPlace(record, ranking, place) {
  const id = ranking.order[place];
  if (!id) return null;
  const alone = ranking.order.length === 1;
  const reasons = ranking.reasons[id] || [];
  return el("article", { className: `place place-${place + 1}` },
    creativeMedia(record.files[id], true),
    el("div", { className: "place-words" },
      el("h3", {}, el("span", { className: `medal medal-${place + 1}`, text: place + 1 }), place ? "可以一起投着试" : "给广告主用这条", el("small", { text: numberOf(record, id) })),
      ...(place ? reasons.slice(0, 1) : reasons).length ? renderReasons(place ? reasons.slice(0, 1) : reasons)
        : [el("p", { text: alone ? "别的都没过及格线，只剩这一条。" : "离第一名最近的一条。" })],
      ...warningLine(record.creatives[id])));
}

const warningLine = (card) => (card.warnings.length ? [el("p", { className: "hint", text: `放大看一眼：${card.warnings.join("；")}` })] : []);

function renderRest(record, ranking) {
  const out = record.task_ids.filter((id) => !ranking.order.includes(id));
  const rest = ranking.order.slice(2);
  if (!out.length && !rest.length) return null;
  const row = (id, words, bad, tool) => el("li", {}, creativeMedia(record.files[id]),
    el("p", { className: bad ? "task-error" : "hint" }, el("strong", { text: numberOf(record, id) }), ` ${words}`), tool);
  return el("ul", { className: "rest" },
    ...rest.map((id) => row(id, "没进前两名")),
    ...out.map((id) => row(id, `淘汰：${record.creatives[id].reasons.join("；")}`, true,
      record.creatives[id].features ? el("button", { type: "button", className: "link-button", text: "不淘汰，重新比", onclick: () => startPick(record.task_ids, record, [...record.keep, id]) }) : null)));
}

// 展开过的，重画以后还展开着
function fold(name, title, ...content) {
  const details = el("details", { className: "checks", open: creative.open.has(name) }, el("summary", { text: title }), ...content);
  details.addEventListener("toggle", () => { if (details.open) creative.open.add(name); else creative.open.delete(name); });
  return details;
}

const FEATURE_ROWS = [
  ["长度", (table) => (table.kind === "video" ? `${table.seconds} 秒，${table.pace} 秒一切` : "一张图")],
  ["开头", (table) => table.opening],
  ["让人停下来的", (table) => spoken(table.hook)],
  ["商品看清", (table) => (table.product ? seconds(table.product.at) || "看得清" : "没看清")],
  ["卖点", (table) => table.points.map((point) => `${point.point}（${[point.shown ? "演出来了" : "只写了字", seconds(point.at)].filter(Boolean).join("，")}）`).join("\n")],
  ["画面上的字", (table) => table.texts.map((line) => [line.text, seconds(line.at)].filter(Boolean).join(" ")).join("\n")],
  ["人", (table) => spoken(table.person)],
  ["调子", (table) => table.tone],
  ["叫人做什么", (table) => spoken(table.call)],
];
const spoken = (item) => (item ? [item.what, seconds(item.at)].filter(Boolean).join(" ") : "");

function renderFeatures(record) {
  const ids = record.task_ids.filter((id) => record.creatives[id]?.features);
  const head = el("tr", {}, el("th", {}), ...ids.map((id) => el("th", {},
    el("a", { href: `/api/creative/${record.id}/looks/${id}.jpg`, target: "_blank", title: "看它是从哪几格认出来的", text: numberOf(record, id) }))));
  const rows = FEATURE_ROWS.map(([name, read]) => el("tr", {}, el("th", { scope: "row", text: name }),
    ...ids.map((id) => { const words = read(record.creatives[id].features); return el("td", { className: words ? "" : "none", text: words || "—" }); })));
  return el("div", { className: "table-scroll" }, el("table", { className: "features" }, el("thead", {}, head), el("tbody", {}, ...rows)));
}

function renderMatches(record, ranking) {
  return el("ul", { className: "matches" }, ...ranking.matches.map((match) => {
    const [first, second] = match.sides.map((id) => numberOf(record, id));
    const last = match.asks.findLast((ask) => ask.better === match.winner) || match.asks.at(-1);
    const how = match.winner ? `${numberOf(record, match.winner)}赢${match.by === "senior" ? "，请了第二位裁判" : ""}` : `平，${numberOf(record, match.advanced)}往上走`;
    return el("li", {}, el("strong", { text: `${first} 对 ${second}：${how}` }), el("span", { className: "hint", text: last.why }));
  }));
}

// ---- 投出去以后 ----

function renderNumbers(record, ranking) {
  const saved = record.numbers[creative.group] || {};
  const check = record.checks[creative.group];
  const form = el("form", { className: "numbers" });
  const percent = (rate) => rate == null ? "—" : `${(rate * 100).toFixed(2)}%`;
  const rows = ranking.order.map((id) => el("tr", {}, el("th", { scope: "row", text: `${ranking.order.indexOf(id) + 1}. ${numberOf(record, id)}` }),
    ...[["shown", "展示"], ["clicks", "点击"], ["orders", "下单"]].map(([key, label]) => el("td", {},
      el("input", { type: "number", min: 0, step: 1, inputmode: "numeric", name: `${id}:${key}`, value: saved[id]?.[key], "aria-label": `${numberOf(record, id)}的${label}` }))),
    el("td", { className: "number", text: percent(check?.rates[id]?.ctr) }),
    el("td", { className: "number", text: percent(check?.orders?.rates[id]?.rate) })));
  const problem = el("p", { className: "task-error", role: "alert" });
  form.append(el("div", { className: "table-scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...["名次", "展示", "点击", "下单", "点击率", "下单率"].map((text, index) => el("th", { className: index >= 4 ? "number" : "", text })))),
    el("tbody", {}, ...rows))),
    el("p", { className: "hint", text: "同一人群、同一时段和版位，至少两条有展示才比较。两项都除以展示次数。没有点击或下单填 0，没拿到下单数据留空。" }),
    problem, ...checkWords(record, check), el("button", { type: "submit", text: "对一下账" }));
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const numbers = {};
    for (const [name, value] of new FormData(form)) {
      const [id, key] = name.split(":");
      (numbers[id] ||= {})[key] = value;
    }
    try {
      await creativeCall(`/${record.id}/numbers`, { group: creative.group, numbers: JSON.stringify(numbers) });
      await refreshCreative();
    } catch (error) { problem.textContent = error.message; }
  });
  return form;
}

function checkWords(record, check) {
  if (!check) return [];
  if (!check.orders) return [el("p", { className: "hint", text: "请重启本机服务以查看新版对账。" })];
  const result = (name, item) => {
    const reasons = {
      not_launched: "推荐第一没投，无法核对。",
      missing: "下单数据没填齐，暂不比较。",
      tie: "最高值并列，暂不计入命中统计。",
      overlap: "领先者和其他素材的 95% 区间重叠，暂不计入命中统计。",
    };
    const lead = item.best ? `${numberOf(record, item.best)}最高，` : "";
    const conclusion = reasons[item.status] || (item.hit ? "与推荐第一一致。" : "与推荐第一不同。");
    return el("p", { className: item.hit == null ? "hint" : `repair-end ${item.hit ? "ok" : "bad"}`, text: `${name} · ${lead}${conclusion}` });
  };
  const scope = `只比已投的 ${check.launched} 条，共推荐 ${check.ranked} 条。`;
  const pairs = check.pairs ? `双方都分出高低的 ${check.pairs} 对中，点击率与推荐顺序一致的有 ${check.agreed} 对。` : "";
  return [el("p", { className: "hint", text: scope + pairs }), result("点击率", check), result("下单率", check.orders)];
}

function renderDone(record) {
  const ranking = record.rankings[creative.group] || record.rankings[0];
  const count = ranking.order.length;
  const groups = record.people.length > 1 ? el("div", { className: "segments creative-groups", role: "group", "aria-label": "投给谁" },
    ...record.people.map((person, index) => el("button", { type: "button", "aria-pressed": String(index === creative.group), text: person.who, onclick: () => {
      creative.group = index;
      drawCreative(true);
    } }))) : el("p", { className: "creative-who", text: `投给 ${record.people[0].who}` });
  return [
    creativeHead(renderHistory()),
    el("div", { className: "creative-sub" }, el("span", { className: "creative-what", text: record.product }), groups),
    count ? el("div", { className: "podium" }, renderPlace(record, ranking, 0), renderPlace(record, ranking, 1))
      : el("p", { className: "task-error", text: "都没过及格线，一条都不能用。" }),
    renderRest(record, ranking),
    record.problem ? el("p", { className: "task-error", role: "alert", text: record.problem }) : null,
    fold("features", "特征表", renderFeatures(record)),
    ranking.matches.length ? fold("matches", `每一对怎么比的（比了 ${ranking.matches.length} 对，全比要 ${(count * (count - 1)) / 2} 对）`, renderMatches(record, ranking)) : null,
    count > 1 ? fold("numbers", "投出去以后", renderNumbers(record, ranking)) : null,
    el("p", { className: "hint", text: [`问了大模型 ${record.calls} 次，约 ${record.usd.toFixed(3)} 美元`, trackWords()].filter(Boolean).join("。") }),
  ];
}

function trackWords() {
  if (!creative.compared) return "";
  const show = (name, record) => record ? `${name}可判断 ${record.rounds} 组，命中 ${record.hits} 组` : `${name}暂无明确结果`;
  return `共 ${creative.compared} 组至少投了两条。${show("点击率", creative.track)}。${show("下单率", creative.orderTrack)}`;
}

// 以前挑过的，翻得到
function renderHistory() {
  if (creative.picks.length < 2) return null;
  const select = el("select", { "aria-label": "以前挑过的" }, ...creative.picks.map((pick) => el("option", {
    value: pick.id, selected: pick.id === creative.record.id,
    text: `${new Date(pick.at * 1000).toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false })} ${pick.product || "没写卖什么"}`,
  })));
  select.addEventListener("change", () => {
    creative.group = 0;
    showPick(creative.picks.find((pick) => pick.id === select.value));
  });
  return select;
}

function renderFailed(record) {
  return [creativeHead(renderHistory()), el("p", { className: "task-error", role: "alert", text: record.error }),
    record.usd ? el("p", { className: "hint", text: `停下之前问了大模型 ${record.calls} 次，约 ${record.usd.toFixed(3)} 美元。接着挑，问过的不重问。` }) : null,
    el("button", { type: "button", className: "creative-go", text: "接着挑", onclick: () => startPick(record.task_ids, record, record.keep) })];
}

// ---- 画出来 ----

function showPick(record) {
  creative.draft = null;
  creative.record = record;
  drawCreative();
}

function drawCreative(force = false) {
  const { draft, record } = creative;
  const latest = JSON.stringify([record, draft && Object.values(draft), creative.group]);
  creativeLast.hidden = Boolean(record || draft) || !creative.picks.length;
  creativeCard.hidden = !record && !draft;
  if (!force && latest === drawnCreative) return;
  drawnCreative = latest;
  const content = draft ? renderDraft(draft) : !record ? []
    : { running: renderRunning, done: renderDone, failed: renderFailed }[record.status](record);
  creativeCard.replaceChildren(...content.filter(Boolean));
}

async function refreshCreative() {
  clearTimeout(creativeTimer);
  let wait = CREATIVE_POLL_MILLISECONDS;
  try {
    const { picks, track_record: track, order_track_record: orderTrack, compared_groups: compared, fewest, most } = await creativeCall("");
    Object.assign(creative, { picks, track, orderTrack, compared, fewest, most });
    const opening = !creative.record && !creative.draft && drawnCreative === "";
    if (opening && picks.length && localStorage.getItem(CREATIVE_CLOSED) !== picks[0].id) showPick(picks[0]);
    else if (creative.record) showPick(picks.find((pick) => pick.id === creative.record.id) || null);
    else drawCreative();
  } catch { wait = CREATIVE_OFFLINE_MILLISECONDS; } // 暂时连不上，下一次再问
  if (creative.record?.status === "running") creativeTimer = setTimeout(refreshCreative, wait);
}
refreshCreative();
