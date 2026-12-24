// 一次出完：只出镜头 1 的图，写一份多镜头长提示词，整条交给一个型号，后面几镜由它自己切。
// 是分镜项目页上的一张卡片，挂在 storyboard.js 的 renderProject 里。型号、价钱、确认框、防重复提交，都用那边现成的。
// 接口都在 /api/storyboards/{id}/onetake 下面：
//   GET  ""         现在的样子        PUT  ""       改每镜几秒、改提示词
//   POST /prompt    让大模型写一份    POST /video   拿镜头 1 的图当首帧，整条交给一个型号

const ONETAKE_POLL_MILLISECONDS = 1500;
const onetakes = new Map(); // 项目号 → 后端说的现在的样子
const onetakeBased = new Map(); // 项目号 → 上一次问的时候，镜头文字和首帧是什么。变了就再问一次
const onetakeDrafts = new Map(); // 项目号 → 改了还没保存的提示词 { text, on: 照哪一版改的 }，重画、换项目都不丢
const onetakePicks = new Map(); // 项目号 → 人选过的型号和清晰度。没选过的用默认的
const unansweredWrites = new Map(); // 项目号 → 点了「写提示词」没等到回音的请求编号。再点还用它，后端认得出是同一次，不会重复问大模型
let onetakeDrawn = ""; // 卡片上画的是哪个样子。和后端说的不一样，就是还欠一次重画

const countCharacters = (text) => text.replace(/\s/g, "").length; // 和后端一样，空白不算
const onetakeWriting = (take) => take?.writing?.status === "running";
const onetakeMaking = (take) => take.videos.some(({ task }) => !TERMINAL_STATUSES.includes(task.status));
const onetakeBusy = (take) => onetakeWriting(take) || onetakeMaking(take)
  || take.videos.some(({ task, cut_check: cuts }) => task.status === "succeeded" && !cuts);

async function onetakeCall(path = "", options = undefined, id = storyboard.id) {
  const payload = await storyboardCall(`/${id}/onetake${path}`, options);
  onetakes.set(id, payload.onetake);
  return payload;
}

// 镜头文字、外观、首帧改过，或者头一次打开这个项目：去问一次，问到了只重画这一张卡片
function refreshOnetake() {
  const { id, subject, style, shots } = storyboard;
  const based = JSON.stringify([subject, style, shots[0].selected, shots.map((shot) => [shot.scene, shot.motion])]);
  if (onetakeBased.get(id) === based) return;
  onetakeBased.set(id, based);
  onetakeCall("", undefined, id).then(redrawOnetake, () => onetakeBased.delete(id)); // 没问到，下次重画时再问
}

function redrawOnetake() {
  const card = document.getElementById("onetake");
  if (!card || !storyboard || recutOpen || storyboardBusy) return;
  if (card.contains(document.activeElement) && document.activeElement.tagName === "TEXTAREA") return; // 正在打字，别冲掉。欠着，下一轮再画
  card.replaceWith(renderOnetake());
}

// 正在写、正在出片、正在数切镜头的时候隔一会儿问一次；都停了就不问，只看还欠不欠一次重画
async function pollOnetake() {
  const id = storyboard?.id;
  const before = onetakes.get(id);
  if (before && !recutOpen && !storyboardBusy && onetakeBusy(before)) {
    try { await onetakeCall("", undefined, id); } catch (error) { /* 这一轮没问到，下一轮再问 */ }
  }
  if (before && id === storyboard?.id && JSON.stringify(onetakes.get(id)) !== onetakeDrawn) redrawOnetake();
  setTimeout(pollOnetake, ONETAKE_POLL_MILLISECONDS);
}

// ---- 每一步 ----

const onetakeStep = (action, pending, done) => storyboardStep(action, pending, done, "onetake-status");

const putOnetakePrompt = (prompt, replaces) => onetakeCall("", { method: "PUT", body: formBody({ prompt, replaces }) });

// 存这一页改的提示词；没改过就读一遍最新的。做完以后 onetakes 里一定是后端现在的样子，别的页面改过的也在里面。
// 回 null 是别的页面先改过，人还没定留哪一份：这一页的字还在，后面的也不做了
async function saveOnetakePrompt() {
  const { id } = storyboard;
  const draft = onetakeDrafts.get(id);
  if (!draft) return onetakeCall();
  let saved;
  try {
    saved = await putOnetakePrompt(draft.text, draft.on);
  } catch (error) {
    if (error.status !== 409) throw error;
    const latest = await onetakeCall();
    if (onetakeWriting(latest.onetake)) throw error; // 不是改过，是正在写
    const keep = await chooseOnetakePrompt(latest.onetake.prompt, draft.text);
    if (!keep) return null;
    saved = keep === "mine" ? await putOnetakePrompt(draft.text, latest.onetake.prompt_mark) : latest;
  }
  if (onetakeDrafts.get(id) === draft) onetakeDrafts.delete(id);
  return saved;
}

function chooseOnetakePrompt(theirs, mine) {
  const size = (text) => `${countCharacters(text).toLocaleString("zh-CN")} 字`;
  const ours = el("input", { type: "radio", name: "onetake-keep" });
  return openDialog({
    title: "这份提示词在别的页面换过了，留哪一份？",
    body: [
      el("p", { text: "只能留一份，另一份就没了。两份都想要，先点取消，把这一页的复制出来。" }),
      el("label", { className: "check" }, el("input", { type: "radio", name: "onetake-keep", checked: true }), el("span", { text: `留别的页面那一份（${size(theirs)}）` })),
      el("label", { className: "check" }, ours, el("span", { text: `用这一页改的盖掉它（${size(mine)}）` })),
    ],
    confirmLabel: "就留这一份", read: () => (ours.checked ? "mine" : "theirs"),
  });
}

async function writeOnetake() {
  const { id } = storyboard;
  const latest = await onetakeCall(); // 先读一遍：别的页面可能正在写，或者改过
  if (onetakeWriting(latest.onetake) || (unansweredWrites.has(id) && latest.onetake.writing?.request_id === unansweredWrites.get(id))) {
    unansweredWrites.delete(id); // 上一下其实送到了，接着等那一次
    return latest;
  }
  // 自己写的、改过的，写了就整个换掉，先问一声
  if ((onetakeDrafts.has(id) || latest.onetake.changed) && !await openDialog({
    title: "再写一遍？", body: [el("p", { text: "现在这份提示词改过，再写会整个换掉。想留着，先复制一份。" })], confirmLabel: "再写一遍", read: () => true,
  })) return null;
  if (!unansweredWrites.has(id)) unansweredWrites.set(id, crypto.randomUUID());
  const started = await onetakeCall("/prompt", { method: "POST", body: formBody({ request_id: unansweredWrites.get(id) }) });
  unansweredWrites.delete(id);
  onetakeDrafts.delete(id);
  return started;
}

function setOnetakeSeconds(index, value) {
  const seconds = onetakes.get(storyboard.id).seconds.map((old, at) => (at === index ? value : old));
  return onetakeCall("", { method: "PUT", body: formBody({ seconds: JSON.stringify(seconds) }) });
}

// 按钮上写着哪个型号、什么清晰度，就交给谁。几秒、多少钱照刚读回来的算：别的页面可能改过，这一页画的还是旧的
async function startOnetake(shown, chosen) {
  const path = `/${storyboard.id}/onetake/video`;
  onetakePicks.set(storyboard.id, { model: shown.id, params: chosen });
  if (!await saveOnetakePrompt()) return null;
  const take = onetakes.get(storyboard.id);
  if (onetakeMaking(take)) {
    forgetUnanswered(path); // 上一下没等到回音的，其实送到了。以后再点就是新的一条
    throw new Error("已经有一条在出了，出好了会出现在下面。");
  }
  if (!take.prompt) throw new Error("还没有提示词，先写一份。");
  const stops = take.check.faults.filter((fault) => fault.stops);
  if (stops.length) throw new Error(`提示词还不能交：${stops.map((fault) => fault.words).join("")}`);
  const { why, model, params, price } = onetakeOrder(take);
  if (model?.id !== shown.id) throw new Error(`${shown.label.split("（")[0]}接不了这一条了：${why.get(shown.id)}。换一个型号再点。`);
  const warned = [take.out_of_date, ...take.check.faults.map((fault) => fault.words)].filter(Boolean).map((words) => el("p", { text: `提醒：${words}` }));
  const credits = creditsLabel(model, { ...params, duration: take.total });
  if (price !== 0 && !await openDialog({
    title: `一次出完 · ${take.seconds.length} 镜 ${take.total} 秒`,
    body: [
      el("p", { text: model.label }),
      el("p", { text: `镜头 1 选中的图作首帧，${take.seconds.length > 1 ? `后面 ${take.seconds.length - 1} 镜由它自己切。` : ""}${paramWords(params).join(" · ")}` }),
      el("p", { text: `提示词 ${countCharacters(take.prompt).toLocaleString("zh-CN")} 字，全文提交：「${take.prompt.split("\n")[0]}…」` }),
      ...warned,
      el("strong", { text: credits ? `本次${credits}` : price === null ? "价格待核实，可能收费" : `本次预计 ${price.toFixed(2)} 元` }),
    ],
    confirmLabel: "确认生成", read: () => true,
  })) return null;
  // 和单镜出视频一个规矩：没等到回音再点，沿用同一个请求编号，不会出两遍、扣两次。
  // 指纹是上面这个窗口里写的那一份：窗口开着的时候别的页面又改了，后端对不上就不交
  try {
    const payload = await submitShot({}, path, { model: model.id, params: JSON.stringify(params), order_mark: take.order_mark });
    onetakes.set(storyboard.id, payload.onetake);
    return payload;
  } catch (error) {
    if (error.status === 409) await onetakeCall();
    throw error;
  }
}

// ---- 卡片 ----

function renderOnetake() {
  refreshOnetake();
  const take = onetakes.get(storyboard.id);
  onetakeDrawn = JSON.stringify(take);
  const count = storyboard.shots.length;
  const head = [
    el("h2", { text: "一次出完" }),
    el("p", { className: "hint", text: `只要镜头 1 的图：它当首帧${count > 1 ? `，后面 ${count - 1} 镜由型号照着提示词自己切` : ""}。不用每镜都出图、再一段段接。` }),
  ];
  const card = (...parts) => el("section", { id: "onetake", className: "card film", "aria-label": "一次出完" }, ...head, ...parts);
  if (!take) return card(el("p", { className: "hint", text: "加载中…" }));
  const order = onetakeOrder(take);
  return card(renderOnetakePlan(take, order), renderOnetakePrompt(take), renderOnetakeVideo(take, order), ...take.videos.toReversed().flatMap(renderOnetakeClip));
}

// 这一条交给谁、什么清晰度、多少钱。只在接得了的里面选：一次出得够这么多秒，收得下这么多字
function onetakeOrder(take) {
  const why = new Map(take.models.map((item) => [item.id, item.why_not]));
  const known = models.filter((model) => why.has(model.id));
  const able = known.filter((model) => !why.get(model.id));
  const usable = able.filter((model) => model.available);
  const picked = onetakePicks.get(storyboard.id);
  const id = usable.some((model) => model.id === picked?.model) ? picked.model : defaultModel(usable, storyboard.models?.video);
  const model = usable.find((item) => item.id === id);
  const fields = paramFieldsOf(id, "i2v").filter((field) => field.name !== "duration"); // 几秒由每一镜加起来定
  const params = Object.fromEntries(fields.map((field) =>
    [field.name, field.options.includes(picked?.params[field.name]) ? picked.params[field.name] : cheapest(model, field)]));
  const spent = { ...params, duration: take.total };
  const price = estimateYuan(model, "i2v", spent);
  return { why, able, unable: known.filter((item) => why.get(item.id)), model, fields, params, price,
    amount: model ? creditsLabel(model, spent) || priceLabel(price) : "" };
}

// 首帧、每镜几秒，加起来几秒、多少钱
function renderOnetakePlan(take, { model, params, amount }) {
  const frame = take.first_frame?.result_url
    ? el("a", { className: "sb-material", href: take.first_frame.result_url, target: "_blank" }, el("img", { src: take.first_frame.result_url, alt: "首帧" }), "首帧")
    : el("button", { type: "button", className: "onetake-pick", text: "先给镜头 1 挑一张图", onclick: () => {
      const shot = storyboardPanel.querySelector(".shot");
      shot.scrollIntoView({ behavior: "smooth", block: "start" });
      shot.querySelector("button:enabled")?.focus({ preventScroll: true });
    } });
  const seconds = take.seconds.map((value, index) => el("div", { className: "field" },
    el("label", { for: `onetake-seconds-${index + 1}`, text: `镜头 ${index + 1}` }),
    el("select", { id: `onetake-seconds-${index + 1}`, disabled: onetakeWriting(take),
      onchange: (event) => onetakeStep(() => setOnetakeSeconds(index, take.seconds_options[event.target.selectedIndex]), "正在改…", "秒数改好了。") },
      ...take.seconds_options.map((option) => el("option", { value: option, text: `${option} 秒`, selected: option === value })))));
  const cuts = take.cuts.length ? `，切 ${take.cuts.length} 刀：第 ${take.cuts.map((at) => at.toFixed(1)).join("、")} 秒` : "，中间不切";
  const cost = model ? `${[model.label.split("（")[0], ...paramWords(params)].join(" · ")}，${amount}。` : "";
  return el("div", { className: "sb-look" }, frame, el("div", {},
    el("div", { className: "field-row onetake-seconds", role: "group", "aria-label": "每镜几秒" }, ...seconds),
    el("p", { className: "hint", text: `${take.seconds.length} 镜一共 ${take.total} 秒${cuts}。${cost}一次最多 ${take.longest} 秒。` })));
}

function renderOnetakePrompt(take) {
  const { id } = storyboard;
  const writing = onetakeWriting(take);
  const kept = onetakeDrafts.get(id)?.text ?? take.prompt;
  const text = el("textarea", { id: "onetake-prompt", rows: kept ? 14 : 3, disabled: writing,
    placeholder: "点「写提示词」，大模型照着大纲、镜头文字和首帧图写；也可以自己写好贴进来。" });
  text.value = kept;
  const tally = el("span", { className: "badge" });
  const save = el("button", { type: "button", text: "保存提示词", onclick: () => onetakeStep(saveOnetakePrompt, "正在保存…", "已保存。") });
  const faults = take.check?.faults || [];
  const verdict = !faults.length ? "合格" : faults.some((fault) => fault.stops) ? `${faults.length} 处要改` : `${faults.length} 处看一眼`;
  const update = () => {
    const edited = text.value !== take.prompt;
    if (edited) onetakeDrafts.set(id, { text: text.value, on: onetakeDrafts.get(id)?.on ?? take.prompt_mark }); else onetakeDrafts.delete(id);
    save.disabled = !edited || writing;
    const length = countCharacters(text.value);
    const short = length < take.needed;
    const stops = short || (!edited && faults.some((fault) => fault.stops));
    tally.className = `badge ${stops ? "bad" : edited || faults.length ? "" : "ok"}`;
    tally.textContent = `${length.toLocaleString("zh-CN")} 字 · ${short ? `至少 ${take.needed.toLocaleString("zh-CN")} 字` : edited ? "改了还没保存" : verdict}`;
    tally.hidden = !text.value;
  };
  text.addEventListener("input", update);
  update();
  const first = !take.prompt;
  const write = el("button", { type: "button", className: first ? "primary" : "", "aria-busy": String(writing),
    disabled: writing || !take.can_write || !take.first_frame, text: writing ? "正在写…" : first ? "写提示词" : "再写一遍",
    onclick: () => onetakeStep(writeOnetake, "正在交给大模型…", "开始写了，要几十秒。关掉页面也照样写，写好就出现在这里。") });
  const said = take.writing;
  const how = writing ? said.words
    : said?.status === "failed" ? `没写成：${said.error}`
      : said?.status === "done" && take.prompt ? `${said.models.join("、")} 写的，用了 ${Math.round(said.took)} 秒、${said.tokens.toLocaleString("zh-CN")} 个 token。${take.changed ? "后来改过。" : ""}` : "";
  const notes = [
    ...(writing ? [] : faults.map((fault) => [fault.words, fault.stops])),
    ...(take.out_of_date && !writing ? [[take.out_of_date, true]] : []),
    ...(take.texts.length ? [[`这几处字没让它画：「${take.texts.join("」「")}」。字在剪辑时加，才写得准。`, false]] : []),
  ];
  return el("div", { className: "onetake-prompt" },
    el("div", { className: "shot-head" }, el("label", { for: text.id, text: "提示词" }), tally),
    text,
    notes.length ? el("ul", { className: "joins", "aria-label": "提示词检查" }, ...notes.map(([words, bad]) => el("li", { className: bad ? "bad" : "", text: words }))) : null,
    el("div", { className: "task-actions" }, write, save, storyboardStatus("onetake-status")),
    how ? el("p", { className: said.status === "failed" ? "form-message" : "hint", role: "status", text: how }) : null,
    take.can_write ? null : el("p", { className: "hint", text: `${take.no_writer}。` }));
}

function renderOnetakeVideo(take, { why, able, unable, model, fields, params, amount }) {
  const { id } = storyboard;
  const pick = (change) => { onetakePicks.set(id, { model: model.id, params, ...change }); redrawOnetake(); };
  const selects = [
    el("div", { className: "field" }, el("label", { for: "onetake-model", text: "交给哪个型号" }),
      el("select", { id: "onetake-model", onchange: (event) => pick({ model: event.target.value, params: {} }) }, ...modelOptions(able, model?.id))),
    ...fields.map((field) => el("div", { className: "field" }, el("label", { for: `onetake-${field.name}`, text: field.label }),
      el("select", { id: `onetake-${field.name}`, onchange: (event) => pick({ params: { ...params, [field.name]: field.options[event.target.selectedIndex] } }) },
        ...field.options.map((option) => el("option", { value: option, text: option, selected: option === params[field.name] }))))),
  ];
  const missing = !take.first_frame ? "先给镜头 1 挑一张图" : !(onetakeDrafts.get(id)?.text ?? take.prompt) ? "先写提示词" : !model ? "没有现在能用的型号" : "";
  const waiting = onetakeWriting(take) || onetakeMaking(take);
  const start = el("button", { type: "button", className: take.prompt ? "primary" : "", title: missing, disabled: Boolean(missing) || waiting,
    text: `一次出完${amount && amount !== "免费" ? `（${amount}）` : ""}`,
    onclick: () => onetakeStep(() => startOnetake(model, params), "正在准备…", "交上去了，出好了会出现在下面。") });
  const connect = able.some((item) => item.not_ready)
    ? el("button", { type: "button", className: "link-button", text: "连接 LibTV", onclick: () => document.getElementById("model-list").click() }) : null;
  const named = unable.map((item) => `${item.label.split("（")[0]}（${why.get(item.id)}）`).join("、");
  return el("div", { className: "onetake-order" },
    el("div", { className: "field-row" }, ...selects),
    named ? el("p", { className: "hint", text: `接不了这一条的：${named}。` }) : null,
    el("div", { className: "task-actions" }, start, connect));
}

// 默认最便宜的一档清晰度
function cheapest(model, field) {
  const rates = field.name === "resolution" ? { ...model.yuan_per_second, ...model.credits_per_second } : {};
  const priced = field.options.filter((option) => rates[option] > 0);
  return priced.length ? priced.reduce((best, option) => (rates[option] < rates[best] ? option : best)) : field.default;
}

// 一条片子：画面、切镜头核对、评测
function renderOnetakeClip({ task, seconds, cut_check: cuts }) {
  const usedModel = models.find((model) => model.id === task.provider);
  const facts = [usedModel ? usedModel.label.split("（")[0] : task.provider, `${seconds.length} 镜`, ...paramWords(task.params)].join(" · ");
  const over = TERMINAL_STATUSES.includes(task.status);
  if (task.status !== "succeeded") {
    const requery = renderRequeryButton(task, async () => { await onetakeCall(); redrawOnetake(); });
    return [el("div", { className: "shot-clip onetake-clip" }, el("p", { className: "hint", text: facts }),
      el("p", { className: over ? "task-error" : "hint", role: "status", text: `片子${STATUS_LABELS[task.status]}${task.error_message ? `：${task.error_message}` : over ? "" : "…"}` }),
      requery ? el("div", { className: "task-actions" }, requery) : null)];
  }
  const counted = cuts
    ? el("ul", { className: "joins", "aria-label": "切镜头核对" }, el("li", { className: cuts.passed === false ? "bad" : "", text: cuts.words }))
    : el("p", { className: "hint", role: "status", text: "正在数它切了几刀…" });
  return [el("div", { className: "film-result onetake-clip" }, renderShotVideo(task),
    el("div", {}, el("p", { className: "hint", text: facts }), counted)),
  renderChecks(task.id)].filter(Boolean);
}

pollOnetake();
