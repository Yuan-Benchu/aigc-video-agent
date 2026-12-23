// 分镜工作流：大纲 +（可选）素材图 → 拆成镜头 → 每镜出几张候选分镜图 → 挑一张 → 拿它当首帧出视频。
// 每张分镜图、每段视频都是一条普通任务，在创作台的生成记录里也看得到、也能评测。
// 用到的接口（都在 /api/storyboards 下面）：
//   GET  ""                         项目列表          POST ""                    新建并拆镜头
//   GET  /{id}                      一个项目          PUT  /{id}                 改主体外观、画面风格
//   PUT  /{id}/shots/{n}            改一镜的画面、运动
//   POST /{id}/shots/{n}/candidates 出候选分镜图      POST /{id}/shots/{n}/select  挑一张
//   POST /{id}/shots/{n}/video      出视频            POST /{id}/film            把几镜的视频接成一条

const storyboardPanel = document.getElementById("panel-storyboard");
const STORYBOARD_POLL_MILLISECONDS = 2000;
const CANDIDATE_COUNTS = [1, 2, 3, 4];

let storyboards = []; // 项目列表：[{id, title, shots}]
let plannerAvailable = false; // .env 里填了硅基流动的密钥，才能让模型拆镜头
let storyboard = null; // 正在看的项目；null 表示在填「新建」
let storyboardSignature = "";
let storyboardMessage = "";
let storyboardBusy = false;
const storyboardDrafts = new Map(); // 按项目和镜头分开，轮询、切换项目时保留未保存的修改
let openOutline = ""; // 哪个项目的大纲是展开着的：点出图会重画，不记住它就自己收起来了
let newForm = null; // 还没提交的「新建」表单。去改现成的片子再回来、改正类别，都还是这一张，写了的不丢
// 两张表单各记各的：现在的内容是从哪个方案来的 { plan_id, scene, kind, models, film_params }。
// 人改过表单以后它还在：提交时带上，后端拿成稿和方案里的草稿一比，就知道改没改。
// 提交成功、换成一张空表单、换了创作类型或重新开始才清掉；中间聊别的不清
const planSources = { tasks: null, storyboard: null };
// 「改现成的片子」那一页：和分镜项目是两回事，共用这个页签
const RECUT_KEY = "recut-id";
const RECUT_ACCEPT = "video/mp4,video/quicktime,video/webm";
let recut = null; // 正在改的那条片子；null 表示还没传
let recutOpen = false; // 现在看的是不是这一页
// 出图、出视频用哪个型号、什么参数。一个项目一套：换镜头不用重选，看过别的项目再回来也还在
const generations = new Map();
const newGeneration = () => ({ imageModel: "", imageParams: {}, count: 2, useMaterial: true, videoModel: "", videoParams: {} });
let generation = newGeneration();

async function storyboardCall(path, options) {
  const response = await fetch(`/api/storyboards${path}`, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "操作失败");
  return payload;
}

function formBody(fields) {
  const body = new FormData();
  for (const [name, value] of Object.entries(fields)) body.append(name, value);
  return body;
}

async function initStoryboard() {
  const listing = await storyboardCall("");
  storyboards = listing.storyboards;
  plannerAvailable = listing.planner_available;
  const savedRecut = localStorage.getItem(RECUT_KEY);
  if (savedRecut) {
    try { recut = await recutCall(`/${savedRecut}`); } catch (error) { localStorage.removeItem(RECUT_KEY); }
  }
  if (storyboards.length) await openStoryboard(storyboards[0].id);
  else drawStoryboard(true);
  pollStoryboard();
}

async function openStoryboard(projectId) {
  storyboard = (await storyboardCall(`/${projectId}`)).storyboard;
  storyboardMessage = "";
  drawStoryboard(true);
}

// 同时只提交一步。出错时原地提示，保留新建表单中的文字、选项和文件。
async function storyboardStep(action, pending, done, statusId = "sb-status") {
  if (storyboardBusy) {
    document.getElementById(statusId).textContent = "上一步还没做完，等一下再点。";
    return;
  }
  storyboardBusy = true;
  const screen = storyboardPanel.firstElementChild; // 等的时候对话框可能换了一页，做完就不能再盖回去
  const controls = storyboardPanel.querySelectorAll("button:enabled, input:enabled, select:enabled, textarea:enabled");
  for (const control of controls) control.disabled = true;
  const status = document.getElementById(statusId);
  status.className = "hint";
  status.setAttribute("role", "status");
  status.textContent = pending;
  try {
    storyboardMessage = "";
    const payload = await action();
    if (!screen.isConnected) return leftBehind("刚才那一步做完了，从左边的下拉里打开。");
    if (payload?.storyboard) storyboard = payload.storyboard;
    drawStoryboard(true);
    document.getElementById(statusId).textContent = payload ? done : "已取消。";
  } catch (error) {
    if (!screen.isConnected) return leftBehind(`刚才那一步没成：${error.message || "请检查连接。"}`);
    if (storyboard) drawStoryboard(true);
    const message = document.getElementById(statusId);
    message.className = "form-message";
    message.setAttribute("role", "alert");
    message.textContent = error.message || "操作失败，请检查连接。";
  } finally {
    storyboardBusy = false;
    for (const control of controls) control.disabled = false;
  }
}

// 做完的时候人已经在看别的了：只更新上面那一栏，不动正在填的表单
function leftBehind(words) {
  storyboardPanel.firstElementChild.replaceWith(renderStoryboardBar());
  const status = document.getElementById("sb-status");
  if (status) status.textContent = words;
}

function storyboardStatus(id) {
  return el("span", { id, role: "status", className: "hint" });
}

// 明确点保存，或在用这些文字生成前先保存。不要在失焦时重画，免得吞掉下一次点击。
function draftControls(path, source, fields, label, statusId) {
  const button = el("button", { type: "button", text: label,
    onclick: () => storyboardStep(() => saveDraft(path), "正在保存…", "已保存。", statusId) });
  const status = storyboardStatus(statusId);
  const update = () => {
    const values = Object.fromEntries(Object.entries(fields).map(([name, field]) => [name, field.value]));
    if (Object.keys(values).some((name) => values[name] !== source[name])) storyboardDrafts.set(path, values);
    else storyboardDrafts.delete(path);
    button.disabled = !storyboardDrafts.has(path);
    status.className = "hint";
    status.setAttribute("role", "status");
    status.textContent = button.disabled ? "" : "尚未保存，生成前会自动保存。";
  };
  for (const [name, field] of Object.entries(fields)) {
    field.value = storyboardDrafts.get(path)?.[name] ?? source[name];
    field.addEventListener("input", update);
  }
  update();
  return el("div", { className: "task-actions" }, button, status);
}

async function saveDraft(path) {
  const draft = storyboardDrafts.get(path);
  if (!draft) return;
  const result = await storyboardCall(path, { method: "PUT", body: formBody(draft) });
  if (storyboardDrafts.get(path) === draft) storyboardDrafts.delete(path);
  // 后续提交失败或取消视频时，已经保存的改动也要留在页面上。
  if (storyboard?.id !== result.storyboard.id || recutOpen) throw new Error("分镜已切换。");
  storyboard = result.storyboard;
  return result;
}

async function withSavedShot(base, shot, action) {
  await saveDraft(`/${storyboard.id}`);
  const saved = await saveDraft(base);
  return action(saved ? saved.storyboard.shots.find((item) => item.index === shot.index) : shot);
}

async function pollStoryboard() {
  const busy = storyboard && storyboard.shots.some((shot) =>
    [...shot.candidates, ...shot.videos].some((task) => !TERMINAL_STATUSES.includes(task.status)));
  if (busy && !storyboardBusy) {
    try {
      const current = storyboard;
      const payload = await storyboardCall(`/${current.id}`);
      if (!storyboardBusy && current === storyboard) storyboard = payload.storyboard;
    } catch (error) { /* 这一轮没问到，下一轮再问 */ }
  }
  if (storyboard && !storyboardBusy) drawStoryboard();
  setTimeout(pollStoryboard, STORYBOARD_POLL_MILLISECONDS);
}

// ---- 型号和花费 ----

function modelsFor(capability) {
  return models.filter((model) => model.available && model.capabilities.some((item) => item.value === capability));
}

function imageCapability() {
  return storyboard && storyboard.material_image_url && generation.useMaterial ? "i2i" : "t2i";
}

// 先用方案推荐的型号；没有就用第一个真型号。本机演示只在一个真型号都没有时才当默认，免得以为出了图，其实是假的
function defaultModel(choices, recommended) {
  return (choices.find((model) => model.id === recommended) || choices.find((model) => model.id !== "fake") || choices[0])?.id || "";
}

// 「1280x720」「1024*1024」「16:9」→ 宽除以高。认不出来回 0
function ratioOf(size) {
  const [, width, height] = /^(\d+)[x*:](\d+)$/i.exec(size) || [];
  return width ? width / height : 0;
}

// 每个参数用什么：选过的留着。没选过时，尺寸和比例取离方案要的比例最近的一档；
// 时长把总长平摊到每一镜，取够长的里面最短的一档，和方案卡片上说的一致；别的用型号的默认值
function fillParams(fields, chosen) {
  const film = storyboard.film_params || {};
  const wanted = ratioOf(film.aspect_ratio);
  const each = Math.ceil((film.duration_seconds || 0) / storyboard.shots.length);
  return Object.fromEntries(fields.map((field) => {
    if (field.options.includes(chosen[field.name])) return [field.name, chosen[field.name]];
    if (field.name === "duration" && each) {
      const enough = field.options.filter((option) => option >= each);
      return [field.name, enough.length ? Math.min(...enough) : Math.max(...field.options)];
    }
    const sized = wanted ? field.options.filter(ratioOf) : [];
    const gap = (option) => Math.abs(ratioOf(option) - wanted);
    return [field.name, sized.length ? sized.reduce((best, option) => (gap(option) < gap(best) ? option : best)) : field.default];
  }));
}

function pickDefaults() {
  if (!generations.has(storyboard.id)) generations.set(storyboard.id, newGeneration());
  generation = generations.get(storyboard.id);
  const recommended = storyboard.models || {};
  const imageModels = modelsFor(imageCapability());
  if (!imageModels.some((model) => model.id === generation.imageModel)) generation.imageModel = defaultModel(imageModels, recommended.image);
  const videoModels = modelsFor("i2v");
  if (!videoModels.some((model) => model.id === generation.videoModel)) {
    generation.videoModel = defaultModel(videoModels, recommended.video);
  }
  generation.imageParams = fillParams(paramFieldsOf(generation.imageModel, imageCapability()), generation.imageParams);
  generation.videoParams = fillParams(paramFieldsOf(generation.videoModel, "i2v"), generation.videoParams);
}

function paramFieldsOf(modelId, capability) {
  return models.find((item) => item.id === modelId)?.capabilities.find((item) => item.value === capability).params || [];
}

// 与创作台共用单价，未定价的项目也必须手动确认。
function yuanSuffix(yuan) {
  return yuan === 0 ? "" : `（${priceLabel(yuan)}）`;
}

function imageCost() {
  const model = models.find((item) => item.id === generation.imageModel);
  const unit = estimateYuan(model, imageCapability(), {});
  return unit === null ? null : unit * generation.count;
}

function videoCost() {
  const model = models.find((item) => item.id === generation.videoModel);
  return estimateYuan(model, "i2v", generation.videoParams);
}

// 新建表单里有没有自己写的：改过的大纲，或者手写的镜头
function hasOwnDraft() {
  return Boolean(newForm && (ownText("storyboard") || newForm.querySelector("#sb-lines").value.trim()));
}

function drawStoryboard(force = false) {
  const signature = JSON.stringify(storyboard);
  // 改片那一页只在点了按钮以后重画，不然选好的文件会被冲掉
  if (!force && (recutOpen || signature === storyboardSignature)) return;
  // 正在打字的时候不重画，不然打到一半的字会被冲掉；下一轮轮询再画
  const typing = storyboardPanel.contains(document.activeElement) && ["TEXTAREA", "INPUT"].includes(document.activeElement.tagName);
  if (!force && typing) return;
  storyboardSignature = signature;
  if (storyboard && !hasOwnDraft()) newForm = null; // 自己写了一半的留着，看完老项目回来还在
  const message = storyboardMessage ? el("p", { className: "form-message", role: "alert", text: storyboardMessage }) : null;
  const parts = [renderStoryboardBar(), message, ...(recutOpen ? [renderRecut()] : storyboard ? renderProject() : [newForm ||= renderNewProject()])];
  storyboardPanel.replaceChildren(...parts.filter(Boolean)); // 空的不能往里放，不然页面上会出现 null 四个字母
}

function renderStoryboardBar() {
  const picker = el("select", { id: "storyboard-picker", "aria-label": "选一个分镜项目", onchange: (event) => {
    const id = event.target.value;
    event.target.value = storyboard?.id || "";
    storyboardStep(() => storyboardCall(`/${id}`), "正在打开…", "已打开分镜。");
  } },
    storyboard ? null : el("option", { value: "", text: "打开已有分镜…", selected: true, disabled: true }),
    ...storyboards.map((item) => el("option", { value: item.id, selected: storyboard && item.id === storyboard.id, text: `${item.title}（${item.shots} 镜）` })));
  const fresh = el("button", { type: "button", text: "新建分镜", onclick: () => { storyboard = null; storyboardMessage = ""; drawStoryboard(true); } });
  const show = (open) => () => { recutOpen = open; storyboardMessage = ""; drawStoryboard(true); };
  if (recutOpen) return el("div", { className: "sb-bar" }, el("button", { type: "button", text: "回到分镜", onclick: show(false) }));
  return el("div", { className: "sb-bar" }, storyboards.length ? picker : null, storyboard ? fresh : null,
    el("button", { type: "button", text: "改现成的片子", onclick: show(true) }), storyboardStatus("sb-status"));
}

function renderNewProject() {
  planSources.storyboard = null; // 空表单，和之前的方案没关系了。从方案来的，填好以后再记上
  const brief = el("textarea", { id: "sb-brief", rows: 9, required: true, placeholder: "谁、想做什么、遇到什么、最后怎样。比如：\n片名：够不着的毛线球\n主角：灰猫，趴在窗台上\n想要什么：滚到楼下的毛线球，线头还挂在窗台边\n遇到什么：门关着，下不了楼\n转折：它咬住线头，把球一点点拽了上来\n结尾：球到了怀里，毛线缠了它一身\n调子：黄昏暖光，轻快" });
  const image = el("input", { id: "sb-image", type: "file", accept: "image/png,image/jpeg,image/webp,image/bmp" });
  const count = el("select", { id: "sb-count" }, ...[2, 3, 4, 5, 6].map((number) => el("option", { text: number, selected: number === 3 })));
  const lines = el("textarea", { id: "sb-lines", rows: 4, placeholder: "一行一个镜头，竖线后面写怎么动：\n周瑜站在船头 | 披风被风吹起，镜头推近\n江面上的战船 | 镜头缓缓右移" });
  const byModel = el("input", { type: "radio", name: "sb-mode", value: "model", checked: plannerAvailable, disabled: !plannerAvailable });
  const byHand = el("input", { type: "radio", name: "sb-mode", value: "manual", checked: !plannerAvailable });
  const countField = el("div", { className: "field" }, el("label", { for: "sb-count", text: "拆成几个镜头" }), count,
    el("p", { className: "hint", text: "调 1 次看图大模型（几厘钱）。拆出来的只是草稿，出图前每一镜都能改。" }));
  const linesField = el("div", { className: "field" }, el("label", { for: "sb-lines", text: "镜头" }), lines);
  const showMode = () => { countField.hidden = !byModel.checked; linesField.hidden = byModel.checked; };
  byModel.addEventListener("change", showMode);
  byHand.addEventListener("change", showMode);
  showMode();

  const button = el("button", { id: "sb-split", className: "primary", type: "submit", text: "拆成镜头" });
  const form = el("form", { className: "card", onsubmit: async (event) => {
    event.preventDefault();
    const fields = { brief: brief.value, mode: byModel.checked ? "model" : "manual", shots_text: lines.value, shot_count: count.value };
    if (image.files[0]) fields.image = image.files[0];
    // 从对话框来的：带上是哪一类、哪个场景、推荐的两个型号、要的比例，下一页不用再选一遍
    const source = planSources.storyboard;
    if (source) Object.assign(fields, {
      kind: source.kind, scene: source.scene, plan_id: source.plan_id,
      models: JSON.stringify(source.models), film_params: JSON.stringify(source.film_params),
    });
    await storyboardStep(async () => {
      const payload = await storyboardCall("", { method: "POST", body: formBody(fields) });
      if (planSources.storyboard === source) planSources.storyboard = null;
      if (newForm === form) newForm = null; // 交出去了，下次给一张空的
      const project = payload.storyboard;
      storyboards.unshift({ id: project.id, title: project.title, shots: project.shots.length });
      return payload;
    }, "正在拆镜头…", "分镜已创建。");
  } },
    el("h2", { text: "新建分镜" }),
    el("div", { className: "field" }, el("label", { for: "sb-brief", text: "大纲：想拍什么" }), brief),
    el("div", { className: "field" }, el("label", { for: "sb-image", text: "素材图（可以不传）：人物或商品的参考图，每一镜都照着它出" }), image),
    el("fieldset", { className: "field" }, el("legend", { text: "怎么拆" }),
      el("div", { className: "segments two" },
        el("label", {}, byModel, plannerAvailable ? "让模型拆" : "让模型拆（要先填密钥）"),
        el("label", {}, byHand, "我自己写"))),
    countField, linesField, button);
  return form;
}

function renderProject() {
  pickDefaults();
  return [renderLook(), renderGenerationSettings(), el("ol", { className: "shots" }, ...storyboard.shots.map(renderShot)), renderFilm()];
}

// 没写片名时，后端拿大纲开头的二十几个字当标题，会断在半句上。这里换成完整的第一行，太长才省略
function projectTitle() {
  const first = storyboard.brief.split("\n")[0].trim();
  if (!first.startsWith(storyboard.title) && !storyboard.title.startsWith(first)) return storyboard.title;
  return first.length > 40 ? `${first.slice(0, 40)}…` : first;
}

// 每一镜都带的两句话：主体外观、画面风格。改了以后再出的图才会用新的。
function renderLook() {
  const { id } = storyboard;
  const subject = el("textarea", { id: "sb-subject", rows: 3, placeholder: "比如：白袍金甲的年轻武将，黑色长发" });
  const style = el("textarea", { id: "sb-style", rows: 3, placeholder: "比如：写实摄影，黄昏暖光" });
  const material = storyboard.material_image_url
    ? el("a", { className: "sb-material", href: storyboard.material_image_url, target: "_blank" }, el("img", { src: storyboard.material_image_url, alt: "素材图" }), "素材图")
    : null;
  return el("section", { className: material ? "card sb-look" : "card" }, material,
    el("div", {},
      el("h2", { text: projectTitle() }),
      storyboard.scene_label ? el("p", { className: "chips" }, el("span", { className: "chip static", text: `场景：${storyboard.scene_label}` })) : null,
      el("details", { className: "outline", open: openOutline === id, ontoggle: (event) => {
        if (event.target.open) openOutline = id;
        else if (openOutline === id) openOutline = "";
      } }, el("summary", { text: "看大纲" }), el("p", { className: "draft-text", text: storyboard.brief })),
      el("p", { className: "hint", text: `镜头是${storyboard.planned_by === "自己写的" ? "自己写的" : `模型拆的（${storyboard.planned_by}，用了 ${storyboard.plan_tokens} 个 token）`}。下面两句每一镜出图时都会带上，用来让几镜里的人长得一样。分镜图和视频都在创作台的生成记录里，在那边也能评测。` }),
      el("div", { className: "field-row sb-look-fields" },
        el("div", { className: "field" }, el("label", { for: "sb-subject", text: "主体外观" }), subject),
        el("div", { className: "field" }, el("label", { for: "sb-style", text: "画面风格" }), style)),
      draftControls(`/${storyboard.id}`, storyboard, { subject, style }, "保存外观和风格", "sb-look-status"),
      renderScriptCheck()));
}

// 拆出来的文字先查一遍：有没有两镜差不多，相邻两镜的远近有没有变化
function renderScriptCheck() {
  const check = storyboard.script_check;
  if (!check?.words.length) return null;
  return el("ul", { className: "joins", "aria-label": "分镜脚本检查" },
    ...check.words.map((words) => el("li", { className: check.passed ? "" : "bad", text: words })));
}

function renderGenerationSettings() {
  const redraw = () => drawStoryboard(true);
  const select = (id, label, options, current, onPick) => el("div", { className: "field" }, el("label", { for: id, text: label }),
    el("select", { id, onchange: (event) => { onPick(event.target.selectedIndex); redraw(); } },
      ...options.map((option) => el("option", { value: option.value, text: option.text, selected: option.value === current }))));
  const imageModels = modelsFor(imageCapability());
  const videoModels = modelsFor("i2v");
  const paramSelects = (step, modelId, capability, params, label) => paramFieldsOf(modelId, capability).map((field) =>
    select(`sb-${step}-${field.name}`, label(field.label), field.options.map((value) => ({ value, text: value })), params[field.name],
      (index) => { params[field.name] = field.options[index]; }));
  const fields = [
    select("sb-image-model", "分镜图型号", imageModels.map((model) => ({ value: model.id, text: model.label })), generation.imageModel,
      (index) => { generation.imageModel = imageModels[index].id; }),
    ...paramSelects("image", generation.imageModel, imageCapability(), generation.imageParams, (label) => label.replace("图片", "分镜图")),
    select("sb-candidates", "每次出几张", CANDIDATE_COUNTS.map((number) => ({ value: number, text: `${number} 张` })), generation.count,
      (index) => { generation.count = CANDIDATE_COUNTS[index]; }),
    select("sb-video-model", "视频型号", videoModels.map((model) => ({ value: model.id, text: model.label })), generation.videoModel,
      (index) => { generation.videoModel = videoModels[index].id; generation.videoParams = {}; }),
    ...paramSelects("video", generation.videoModel, "i2v", generation.videoParams, (label) => `视频${label}`),
  ];
  const material = storyboard.material_image_url
    ? checkbox("照素材图出分镜图（图生图）。不勾就只按文字出（文生图）", { checked: generation.useMaterial, onchange: (event) => { generation.useMaterial = event.target.checked; redraw(); } }).label
    : null;
  return el("section", { className: "card sb-settings", "aria-label": "出图和出视频的设置" }, el("div", { className: "field-row" }, ...fields), material);
}

function shotStage(shot) {
  const working = (tasks) => tasks.some((task) => !TERMINAL_STATUSES.includes(task.status));
  if (working(shot.videos)) return ["视频生成中", ""];
  if (shot.videos.some((task) => task.status === "succeeded")) return ["视频已出", "ok"];
  if (shot.selected) return ["已挑图，待出视频", ""];
  if (working(shot.candidates)) return ["分镜图生成中", ""];
  if (shot.candidates.some((task) => task.status === "succeeded")) return ["待挑图", ""];
  return ["待出分镜图", ""];
}

function renderShot(shot) {
  const base = `/${storyboard.id}/shots/${shot.index}`;
  const statusId = `sb-shot-status-${shot.index}`;
  const scene = el("textarea", { id: `sb-scene-${shot.index}`, rows: 3 });
  const motion = el("textarea", { id: `sb-motion-${shot.index}`, rows: 3 });
  const [stage, tone] = shotStage(shot);

  const working = (task) => !TERMINAL_STATUSES.includes(task.status);
  const makeImages = el("button", { type: "button", text: `出 ${generation.count} 张分镜图${yuanSuffix(imageCost())}`,
    disabled: !generation.imageModel || shot.candidates.some(working),
    onclick: () => storyboardStep(() => withSavedShot(base, shot, (saved) => startShotImages(saved, base)),
      "正在准备分镜图…", "分镜图任务已提交。", statusId) });
  const makeVideo = el("button", { type: "button", className: "primary", text: `用选中的图生成视频${yuanSuffix(videoCost())}`,
    disabled: !shot.selected || !generation.videoModel || shot.videos.some(working), title: shot.selected ? "" : "先点一张分镜图把它选中",
    onclick: () => storyboardStep(() => withSavedShot(base, shot, (saved) => startShotVideo(saved, base)),
      "正在准备视频任务…", "视频任务已提交。", statusId) });

  return el("li", { className: "card shot" },
    el("div", { className: "shot-head" },
      el("h3", { text: `镜头 ${shot.index}${shot.shot_size ? ` · ${shot.shot_size}` : ""}` }),
      el("span", { className: `badge ${tone}`, text: stage })),
    el("div", { className: "shot-text" },
      el("div", { className: "field" }, el("label", { for: scene.id, text: "画面（出分镜图用）" }), scene),
      el("div", { className: "field" }, el("label", { for: motion.id, text: "运动（出视频用，只写怎么动）" }), motion)),
    draftControls(base, shot, { scene, motion }, "保存这一镜", statusId),
    el("div", { className: shot.videos.length ? "shot-results with-video" : "shot-results" },
      el("div", { className: "shot-pick" },
        shot.candidates.length ? el("div", { className: "candidates", role: "group", "aria-label": "候选分镜图，点一张选中" }, ...shot.candidates.map((task) => renderCandidate(shot, task, base))) : null,
        // 出几张是为了挑：几张差不多一个样时提醒一句（不调模型，本机算的）
        shot.candidate_spread ? el("p", { className: "hint", text: shot.candidate_spread.words }) : null,
        el("div", { className: "task-actions" }, makeImages, renderAdviceButton(shot, base), makeVideo)),
      shot.videos.length ? el("div", { className: "shot-videos" }, ...shot.videos.map(renderShotVideo)) : null),
    // 评测明细是一张表，放在整张卡片的宽度里才摆得下
    ...shot.videos.map((task) => renderChecks(task.id)));
}

function renderCandidate(shot, task, base) {
  if (task.status !== "succeeded") {
    const failed = TERMINAL_STATUSES.includes(task.status);
    return el("div", { className: `candidate waiting${failed ? " bad" : ""}`, title: task.error_message || "" },
      failed ? `${STATUS_LABELS[task.status]}：${task.error_message || ""}` : STATUS_LABELS[task.status] || task.status);
  }
  const selected = shot.selected === task.id;
  const usedModel = models.find((model) => model.id === task.provider);
  const advice = (shot.advice || {})[task.id];
  const said = (answer) => (answer ? "是" : "否");
  return el("button", { type: "button", className: "candidate", "aria-pressed": String(selected), title: "点一下选中",
    onclick: () => storyboardStep(() => storyboardCall(`${base}/select`, { method: "POST", body: formBody({ task_id: task.id }) }),
      "正在选图…", "已选中分镜图。", `sb-shot-status-${shot.index}`) },
    el("img", { src: task.result_url, alt: `候选分镜图，seed ${task.seed}`, loading: "lazy" }),
    selected ? el("span", { className: "candidate-tag", text: "已选" }) : null,
    el("span", { className: "candidate-note", text: `${usedModel ? usedModel.label.split("（")[0] : task.provider} · seed ${task.seed}` }),
    advice ? el("span", { className: "candidate-note", text: `合画面：${said(advice.fits_scene)}${advice.same_subject === null ? "" : ` · 像素材：${said(advice.same_subject)}`}` }) : null);
}

// 挑之前可以让看图模型先看一遍：每张图问「合不合这一镜的画面」，有素材图再问「像不像素材图」。只是参考，挑还是人挑。
function renderAdviceButton(shot, base) {
  const waiting = shot.candidates.filter((task) => task.status === "succeeded" && !(shot.advice || {})[task.id]).length;
  if (!waiting || !plannerAvailable) return null;
  const calls = waiting * (storyboard.material_image_url ? 2 : 1);
  const button = el("button", { type: "button", text: `让看图模型帮着看（调 ${calls} 次，几厘钱）`, onclick: async () => {
    await storyboardStep(() => withSavedShot(base, shot, () => storyboardCall(`${base}/advice`, { method: "POST" })),
      "正在看图…", "看图建议已更新。", `sb-shot-status-${shot.index}`);
  } });
  return button;
}

function renderShotVideo(task) {
  if (task.status === "succeeded") {
    // 假接口出的「视频」是一张动图，得用图片的办法显示
    const isVideo = VIDEO_EXTENSIONS.includes(task.result_url.split(".").pop().toLowerCase());
    const media = isVideo
      ? el("video", { className: "shot-video", src: `${task.result_url}#t=0.1`, controls: true, muted: true, preload: "metadata" })
      : el("img", { className: "shot-video", src: task.result_url, alt: "这一镜的视频（动图）" });
    // 视频就是一条普通任务，评测直接用生成记录里的那一套：点评测、出一排方面、展开看明细
    const redraw = () => drawStoryboard(true);
    return el("div", { className: "shot-clip" }, media, renderDimensions(task.id),
      el("div", { className: "task-actions" }, renderEvaluationButton(task, redraw), el("a", { href: task.result_url, download: "", text: "下载" })));
  }
  const failed = TERMINAL_STATUSES.includes(task.status);
  return el("p", { className: failed ? "task-error" : "hint", text: failed ? `视频${STATUS_LABELS[task.status]}：${task.error_message || ""}` : `视频${STATUS_LABELS[task.status] || task.status}…` });
}

async function confirmShot(shot, modelId, output, price, detail) {
  if (price === 0) return true;
  const model = models.find((item) => item.id === modelId);
  return openDialog({
    title: `镜头 ${shot.index} · ${output}`,
    body: [
      el("p", { text: model.label }),
      el("p", { text: detail }),
      el("strong", { text: price === null ? "价格待核实，可能收费" : `本次预计 ${price.toFixed(2)} 元` }),
    ],
    confirmLabel: "确认生成", read: () => true,
  });
}

async function startShotImages(shot, base) {
  const material = imageCapability() === "i2i";
  const label = `生成 ${generation.count} 张分镜图`;
  const detail = material ? "使用项目素材图，估价已计入参考图费用。" : "根据已保存的画面描述生成。";
  if (!await confirmShot(shot, generation.imageModel, label, imageCost(), detail)) return;
  return storyboardCall(`${base}/candidates`, { method: "POST", body: formBody({
    model: generation.imageModel, count: generation.count, use_material: material, params: JSON.stringify(generation.imageParams), request_id: crypto.randomUUID(),
  }) });
}

async function startShotVideo(shot, base) {
  const detail = `使用选中的分镜图作首帧。运动提示词为「${shot.video_prompt}」。`;
  if (!await confirmShot(shot, generation.videoModel, "生成视频", videoCost(), detail)) return;
  return storyboardCall(`${base}/video`, { method: "POST", body: formBody({
    model: generation.videoModel, params: JSON.stringify(generation.videoParams), request_id: crypto.randomUUID(),
  }) });
}

// 成片：每一镜最新的那段视频，按顺序。三件事都只在本机做，不调模型：
// 相邻两镜接不接得上（服务端量好的），按顺序连着看（只是连着播），接成一条能下载的文件。
function renderFilm() {
  const playable = (task) => task.status === "succeeded" && VIDEO_EXTENSIONS.includes(task.result_url.split(".").pop().toLowerCase());
  const clips = storyboard.shots.map((shot) => shot.videos.filter(playable).pop()).filter(Boolean);
  const film = storyboard.film;
  if (!storyboard.joins.length && !film) return null;

  const joins = storyboard.joins.length ? el("ul", { className: "joins", "aria-label": "相邻两镜接不接得上" },
    ...storyboard.joins.map((join) => el("li", { className: join.passed ? "" : "bad", text: join.words }))) : null;
  const playAll = clips.length < 2 ? null : el("button", { type: "button", text: `按顺序连着看（${clips.length} 段）`, onclick: () => {
    let position = 0;
    const player = el("video", { className: "shot-video", src: clips[0].result_url, controls: true, autoplay: true });
    player.muted = true; // 浏览器只让静音的视频自动播
    player.addEventListener("ended", () => {
      position += 1;
      if (position < clips.length) { player.src = clips[position].result_url; player.play(); }
    });
    openDialog({ title: "按镜头顺序连着看", body: [player], confirmLabel: "关闭", read: () => true });
  } });
  const make = el("button", { type: "button", text: film ? "重新接成一条" : "接成一条文件", onclick: async () => {
    await storyboardStep(() => storyboardCall(`/${storyboard.id}/film`, { method: "POST" }),
      "正在接成一条…", "已接成一条。", "sb-film-status");
  } });

  const list = (numbers) => numbers.map((position) => film.shot_indexes[position - 1]).join("、");
  const notes = film ? [
    `镜头 ${film.shot_indexes.join("、")} 接成的，${film.seconds} 秒，${film.width}×${film.height}。只接画面，没有声音；段和段之间是硬切。`,
    film.resized_parts.length ? `镜头 ${list(film.resized_parts)} 的尺寸和第一段不一样，缩放后补了黑边。` : "",
    film.plays_in_browser ? "" : "这台机器写不了浏览器能直接放的格式，下载后用播放器看。",
  ].filter(Boolean).join("") : "";
  const result = film ? el("div", { className: "film-result" },
    film.plays_in_browser ? el("video", { className: "shot-video", src: `${film.url}#t=0.1`, controls: true, muted: true, preload: "metadata" }) : null,
    el("div", {},
      film.stale ? el("p", { className: "form-message", role: "status", text: "接完以后有镜头重出过或者新出了视频，这一条是旧的，要用就再接一次。" }) : null,
      el("p", { className: "hint", text: notes }),
      el("div", { className: "task-actions" }, el("a", { href: film.url, download: `${storyboard.title}.mp4`, text: "下载成片" })))) : null;

  return el("section", { className: "card film", "aria-label": "成片" },
    el("h2", { text: "成片" }),
    el("p", { className: "hint", text: "每一镜是分开生成的，接在一起之前先看相邻两镜的色调和亮度对不对得上：拿前一镜的最后一帧和后一镜的第一帧比。只是提醒，接不接由你定。" }),
    joins,
    el("div", { className: "task-actions" }, playAll, make, storyboardStatus("sb-film-status")),
    result);
}

// ---- 改一条现成的片子：传上来切开，换掉一段，接回去 ----
// 接口在 /api/recuts 下面，都只在本机动画面，不调模型：
//   POST ""                 传一条片子，切成几段      GET  /{id}        现在的样子
//   POST /{id}/shots/{n}    把第 n 段换成传上来的     POST /{id}/film   接回成一条

async function recutCall(path, options) {
  const response = await fetch(`/api/recuts${path}`, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "操作失败");
  return payload.recut;
}

async function recutStep(action) {
  try {
    storyboardMessage = "";
    recut = await action();
    localStorage.setItem(RECUT_KEY, recut.id); // 刷新页面以后还能接着改
  } catch (error) {
    storyboardMessage = error.message;
  }
  drawStoryboard(true);
}

function renderRecut() {
  const title = el("h2", { text: "改一条现成片子中间的一段" });
  const intro = el("p", { className: "hint", text: "传一条片子，按切镜头的位置切成几段。想改哪一段，就下载它的第一帧，到创作台用「图生图」改，再用「图生视频」重新出这一段，然后把新的那段传回来，接回去。切和接都在本机做，不调模型。" });
  if (!recut) {
    const file = el("input", { id: "recut-file", type: "file", accept: RECUT_ACCEPT, required: true });
    const button = el("button", { className: "primary", type: "submit", text: "切开" });
    return el("form", { className: "card film", onsubmit: async (event) => {
      event.preventDefault();
      button.disabled = true;
      button.textContent = "正在切…";
      await recutStep(() => recutCall("", { method: "POST", body: formBody({ video: file.files[0] }) }));
    } }, title, intro,
      el("div", { className: "field" }, el("label", { for: "recut-file", text: "片子（mp4、mov、webm，200MB 以内）" }), file),
      el("div", { className: "task-actions" }, button));
  }

  const single = recut.shots.length < 2;
  const parts = el("ol", { className: "recut-parts" }, ...recut.shots.map((shot) => {
    const file = el("input", { type: "file", accept: RECUT_ACCEPT, "aria-label": `用来换掉第 ${shot.shot} 段的视频` });
    const swap = el("button", { type: "button", text: "换成这一段", onclick: async () => {
      if (!file.files[0]) {
        storyboardMessage = `先给第 ${shot.shot} 段选一个视频文件，再点「换成这一段」。`;
        drawStoryboard(true);
        return;
      }
      swap.disabled = true;
      swap.textContent = "正在换…";
      await recutStep(() => recutCall(`/${recut.id}/shots/${shot.shot}`, { method: "POST", body: formBody({ video: file.files[0] }) }));
    } });
    // 能在浏览器里放就直接放现在用的那一段（换过的话就是传上来的那段），放不了就只看原来的第一帧
    const picture = shot.plays_in_browser
      ? el("video", { src: `${shot.current_url}#t=0.05`, controls: true, muted: true, preload: "metadata", "aria-label": `第 ${shot.shot} 段` })
      : el("img", { src: shot.first_frame_url, alt: `第 ${shot.shot} 段原来的第一帧`, loading: "lazy" });
    return el("li", { className: "recut-part" },
      picture,
      el("div", {},
        el("h3", { text: `第 ${shot.shot} 段` }),
        el("p", { className: "hint", text: `从第 ${shot.start_seconds} 秒开始，长 ${shot.seconds} 秒。${shot.replaced ? "已经换成你传的那一段，旁边放的就是它。" : ""}` }),
        el("div", { className: "task-actions" },
          el("a", { href: shot.first_frame_url, download: `第${shot.shot}段_第一帧.png`, text: "下载第一帧" }),
          el("a", { href: shot.url, download: `第${shot.shot}段.mp4`, text: "下载原来这一段" })),
        el("div", { className: "recut-swap" }, file, swap)));
  }));
  const joins = recut.joins.length ? el("ul", { className: "joins", "aria-label": "相邻两段接不接得上" },
    ...recut.joins.map((join) => el("li", { className: join.passed ? "" : "bad", text: join.words }))) : null;
  const film = recut.film;
  const make = el("button", { className: "primary", type: "button", disabled: single, text: film ? "重新接回去" : "接回去", onclick: async () => {
    make.disabled = true;
    make.textContent = "正在接…";
    await recutStep(() => recutCall(`/${recut.id}/film`, { method: "POST" }));
  } });
  const another = el("button", { type: "button", text: "换一条片子", onclick: () => {
    recut = null;
    localStorage.removeItem(RECUT_KEY);
    storyboardMessage = "";
    drawStoryboard(true);
  } });
  const notes = film ? [
    `${film.parts} 段接成的，${film.seconds} 秒，${film.width}×${film.height}，`,
    film.replaced.length ? `其中第 ${film.replaced.join("、")} 段是换过的。` : "一段都没换。",
    "只接画面，没有声音；段和段之间是硬切。",
    film.resized_parts.length ? `第 ${film.resized_parts.join("、")} 段的尺寸和第一段不一样，缩放后补了黑边。` : "",
    film.plays_in_browser ? "" : "这台机器写不了浏览器能直接放的格式，下载后用播放器看。",
  ].join("") : "";
  const result = film ? el("div", { className: "film-result" },
    film.plays_in_browser ? el("video", { className: "shot-video", src: `${film.url}#t=0.1`, controls: true, muted: true, preload: "metadata" }) : null,
    el("div", {},
      el("p", { className: "hint", text: notes }),
      el("div", { className: "task-actions" }, el("a", { href: film.url, download: "改好的片子.mp4", text: "下载改好的片子" })))) : null;

  return el("section", { className: "card film", "aria-label": "改一条现成片子中间的一段" },
    title, intro,
    el("p", { text: `${recut.source_name}：${single ? "没找到切镜头的地方，整条是一段，用不着接。" : `切成了 ${recut.shots.length} 段。`}` }),
    parts,
    single ? null : el("p", { className: "hint", text: "接之前先看相邻两段对不对得上：拿前一段的最后一帧和后一段的第一帧比色调和亮度。只是提醒。" }),
    joins,
    el("div", { className: "task-actions" }, make, another),
    result);
}
