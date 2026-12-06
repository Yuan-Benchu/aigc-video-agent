// 分镜工作流：简介 +（可选）素材图 → 拆成镜头 → 每镜出几张候选分镜图 → 挑一张 → 拿它当首帧出视频。
// 每张分镜图、每段视频都是一条普通任务，在「任务」页里也看得到、也能评测。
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
// 出图、出视频用哪个型号、什么参数。整个项目共用一套，换镜头不用重选
// 「改现成的片子」那一页：和分镜项目是两回事，共用这个页签
const RECUT_KEY = "recut-id";
const RECUT_ACCEPT = "video/mp4,video/quicktime,video/webm";
let recut = null; // 正在改的那条片子；null 表示还没传
let recutOpen = false; // 现在看的是不是这一页
const generation = { imageModel: "", count: 2, useMaterial: true, videoModel: "", videoParams: {} };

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

// 做一步操作：成功了用返回的项目重画，失败了把原因写在页面上。
async function storyboardStep(action) {
  try {
    storyboardMessage = "";
    const payload = await action();
    if (payload && payload.storyboard) storyboard = payload.storyboard;
  } catch (error) {
    storyboardMessage = error.message;
  }
  drawStoryboard(true);
}

async function pollStoryboard() {
  const busy = storyboard && storyboard.shots.some((shot) =>
    [...shot.candidates, ...shot.videos].some((task) => !TERMINAL_STATUSES.includes(task.status)));
  if (busy) {
    try {
      storyboard = (await storyboardCall(`/${storyboard.id}`)).storyboard;
      drawStoryboard();
    } catch (error) { /* 这一轮没问到，下一轮再问 */ }
  }
  setTimeout(pollStoryboard, STORYBOARD_POLL_MILLISECONDS);
}

// ---- 型号和花费 ----

function modelsFor(capability) {
  return models.filter((model) => model.available && model.capabilities.some((item) => item.value === capability));
}

function imageCapability() {
  return storyboard && storyboard.material_image_url && generation.useMaterial ? "i2i" : "t2i";
}

function pickDefaults() {
  const imageModels = modelsFor(imageCapability());
  if (!imageModels.some((model) => model.id === generation.imageModel)) generation.imageModel = imageModels[0]?.id || "";
  const videoModels = modelsFor("i2v");
  if (!videoModels.some((model) => model.id === generation.videoModel)) {
    generation.videoModel = videoModels[0]?.id || "";
    generation.videoParams = {};
  }
  for (const field of videoParamFields()) {
    if (!(field.name in generation.videoParams)) generation.videoParams[field.name] = field.default;
  }
}

function videoParamFields() {
  const model = models.find((item) => item.id === generation.videoModel);
  return model ? model.capabilities.find((item) => item.value === "i2v").params : [];
}

// 按钮上的价钱：收费的写「（约 0.50 元）」，免费的什么都不写
function yuanSuffix(yuan) {
  return yuan > 0 ? `（约 ${yuan.toFixed(2)} 元）` : "";
}

function imageCost() {
  const model = models.find((item) => item.id === generation.imageModel);
  return (model ? model.yuan_per_image : 0) * generation.count;
}

function videoCost() {
  const model = models.find((item) => item.id === generation.videoModel);
  const perSecond = model ? model.yuan_per_second[generation.videoParams.resolution] : undefined;
  if (perSecond !== undefined) return perSecond * generation.videoParams.duration;
  return model ? model.yuan_per_image : 0;
}

// ---- 画 ----

function drawStoryboard(force = false) {
  const signature = JSON.stringify(storyboard);
  // 改片那一页只在点了按钮以后重画，不然选好的文件会被冲掉
  if (!force && (recutOpen || signature === storyboardSignature)) return;
  // 正在打字的时候不重画，不然打到一半的字会被冲掉；下一轮轮询再画
  const typing = storyboardPanel.contains(document.activeElement) && ["TEXTAREA", "INPUT"].includes(document.activeElement.tagName);
  if (!force && typing) return;
  storyboardSignature = signature;
  const message = storyboardMessage ? el("p", { className: "form-message", role: "alert", text: storyboardMessage }) : null;
  const parts = [renderStoryboardBar(), message, ...(recutOpen ? [renderRecut()] : storyboard ? renderProject() : [renderNewProject()])];
  storyboardPanel.replaceChildren(...parts.filter(Boolean)); // 空的不能往里放，不然页面上会出现 null 四个字母
}

function renderStoryboardBar() {
  const picker = el("select", { id: "storyboard-picker", "aria-label": "选一个分镜项目", onchange: (event) => openStoryboard(event.target.value) },
    ...storyboards.map((item) => el("option", { value: item.id, selected: storyboard && item.id === storyboard.id, text: `${item.title}（${item.shots} 镜）` })));
  const fresh = el("button", { type: "button", text: "新建分镜", onclick: () => { storyboard = null; storyboardMessage = ""; drawStoryboard(true); } });
  const show = (open) => () => { recutOpen = open; storyboardMessage = ""; drawStoryboard(true); };
  if (recutOpen) return el("div", { className: "sb-bar" }, el("button", { type: "button", text: "回到分镜", onclick: show(false) }));
  return el("div", { className: "sb-bar" }, storyboards.length ? picker : null, storyboard ? fresh : null,
    el("button", { type: "button", text: "改现成的片子", onclick: show(true) }));
}

function renderNewProject() {
  const brief = el("textarea", { id: "sb-brief", rows: 3, required: true, placeholder: "比如：周瑜站在赤壁江边的船头，望着远处的战船，转身拔剑" });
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

  const button = el("button", { className: "primary", type: "submit", text: "拆成镜头" });
  const form = el("form", { className: "card", onsubmit: async (event) => {
    event.preventDefault();
    button.disabled = true;
    button.textContent = "正在拆…";
    const fields = { brief: brief.value, mode: byModel.checked ? "model" : "manual", shots_text: lines.value, shot_count: count.value };
    if (image.files[0]) fields.image = image.files[0];
    await storyboardStep(async () => {
      const payload = await storyboardCall("", { method: "POST", body: formBody(fields) });
      storyboards = (await storyboardCall("")).storyboards;
      return payload;
    });
  } },
    el("h2", { text: "新建分镜" }),
    el("div", { className: "field" }, el("label", { for: "sb-brief", text: "简介：想拍什么" }), brief),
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

// 每一镜都带的两句话：主体外观、画面风格。改了以后再出的图才会用新的。
function renderLook() {
  const save = () => storyboardStep(() => storyboardCall(`/${storyboard.id}`, { method: "PUT", body: formBody({ subject: subject.value, style: style.value }) }));
  const subject = el("textarea", { id: "sb-subject", rows: 3, placeholder: "比如：白袍金甲的年轻武将，黑色长发", onchange: save });
  const style = el("textarea", { id: "sb-style", rows: 3, placeholder: "比如：写实摄影，黄昏暖光", onchange: save });
  subject.value = storyboard.subject;
  style.value = storyboard.style;
  const material = storyboard.material_image_url
    ? el("a", { className: "sb-material", href: storyboard.material_image_url, target: "_blank" }, el("img", { src: storyboard.material_image_url, alt: "素材图" }), "素材图")
    : null;
  return el("section", { className: material ? "card sb-look" : "card" }, material,
    el("div", {},
      el("h2", { text: storyboard.brief }),
      el("p", { className: "hint", text: `镜头是${storyboard.planned_by === "自己写的" ? "自己写的" : `模型拆的（${storyboard.planned_by}，用了 ${storyboard.plan_tokens} 个 token）`}。下面两句每一镜出图时都会带上，用来让几镜里的人长得一样。分镜图和视频都是普通任务，在「任务」页里能评测。` }),
      el("div", { className: "field-row sb-look-fields" },
        el("div", { className: "field" }, el("label", { for: "sb-subject", text: "主体外观" }), subject),
        el("div", { className: "field" }, el("label", { for: "sb-style", text: "画面风格" }), style))));
}

function renderGenerationSettings() {
  const redraw = () => drawStoryboard(true);
  const select = (id, label, options, current, onPick) => el("div", { className: "field" }, el("label", { for: id, text: label }),
    el("select", { id, onchange: (event) => { onPick(event.target.selectedIndex); redraw(); } },
      ...options.map((option) => el("option", { text: option.text, selected: option.value === current }))));
  const imageModels = modelsFor(imageCapability());
  const videoModels = modelsFor("i2v");
  const fields = [
    select("sb-image-model", "分镜图型号", imageModels.map((model) => ({ value: model.id, text: model.label })), generation.imageModel,
      (index) => { generation.imageModel = imageModels[index].id; }),
    select("sb-candidates", "每次出几张", CANDIDATE_COUNTS.map((number) => ({ value: number, text: `${number} 张` })), generation.count,
      (index) => { generation.count = CANDIDATE_COUNTS[index]; }),
    select("sb-video-model", "视频型号", videoModels.map((model) => ({ value: model.id, text: model.label })), generation.videoModel,
      (index) => { generation.videoModel = videoModels[index].id; generation.videoParams = {}; }),
    ...videoParamFields().map((field) => select(`sb-video-${field.name}`, `视频${field.label}`,
      field.options.map((value) => ({ value, text: value })), generation.videoParams[field.name],
      (index) => { generation.videoParams[field.name] = field.options[index]; })),
  ];
  const material = storyboard.material_image_url
    ? checkbox("照素材图出分镜图（图生图）。不勾就只按文字出（文生图）", { checked: generation.useMaterial, onchange: (event) => { generation.useMaterial = event.target.checked; redraw(); } }).label
    : null;
  return el("section", { className: "card", "aria-label": "出图和出视频的设置" }, el("div", { className: "field-row" }, ...fields), material);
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
  const save = () => storyboardStep(() => storyboardCall(base, { method: "PUT", body: formBody({ scene: scene.value, motion: motion.value }) }));
  const scene = el("textarea", { id: `sb-scene-${shot.index}`, rows: 3, onchange: save });
  const motion = el("textarea", { id: `sb-motion-${shot.index}`, rows: 3, onchange: save });
  scene.value = shot.scene;
  motion.value = shot.motion;
  const [stage, tone] = shotStage(shot);

  const makeImages = el("button", { type: "button", text: `出 ${generation.count} 张分镜图${yuanSuffix(imageCost())}`, disabled: !generation.imageModel,
    onclick: () => storyboardStep(() => storyboardCall(`${base}/candidates`, { method: "POST", body: formBody({
      model: generation.imageModel, count: generation.count, use_material: imageCapability() === "i2i", request_id: crypto.randomUUID(),
    }) })) });
  const makeVideo = el("button", { type: "button", className: "primary", text: `用选中的图生成视频${yuanSuffix(videoCost())}`,
    disabled: !shot.selected || !generation.videoModel, title: shot.selected ? "" : "先点一张分镜图把它选中",
    onclick: () => startShotVideo(shot, base) });

  return el("li", { className: "card shot" },
    el("div", { className: "shot-head" },
      el("h3", { text: `镜头 ${shot.index}${shot.shot_size ? ` · ${shot.shot_size}` : ""}` }),
      el("span", { className: `badge ${tone}`, text: stage })),
    el("div", { className: "shot-text" },
      el("div", { className: "field" }, el("label", { for: scene.id, text: "画面（出分镜图用）" }), scene),
      el("div", { className: "field" }, el("label", { for: motion.id, text: "运动（出视频用，只写怎么动）" }), motion)),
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
    onclick: () => storyboardStep(() => storyboardCall(`${base}/select`, { method: "POST", body: formBody({ task_id: task.id }) })) },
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
    button.disabled = true;
    button.textContent = "正在看…";
    await storyboardStep(() => storyboardCall(`${base}/advice`, { method: "POST" }));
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
    // 视频就是一条普通任务，评测直接用「任务」页的那一套：点评测、出一排方面、展开看明细
    const redraw = () => drawStoryboard(true);
    return el("div", { className: "shot-clip" }, media, renderDimensions(task.id),
      el("div", { className: "task-actions" }, renderEvaluationButton(task, redraw), el("a", { href: task.result_url, download: "", text: "下载" })));
  }
  const failed = TERMINAL_STATUSES.includes(task.status);
  return el("p", { className: failed ? "task-error" : "hint", text: failed ? `视频${STATUS_LABELS[task.status]}：${task.error_message || ""}` : `视频${STATUS_LABELS[task.status] || task.status}…` });
}

// 视频是整条流程里最贵的一步：要花钱的时候先说清楚花多少，点了确认才提交。
async function startShotVideo(shot, base) {
  const yuan = videoCost();
  if (yuan > 0) {
    const agreed = await openDialog({
      title: `生成镜头 ${shot.index} 的视频`,
      body: [el("p", { text: `这一步会调收费接口，约 ${yuan.toFixed(2)} 元。首帧是你选中的那张分镜图，提示词是「${shot.video_prompt}」。` })],
      confirmLabel: "生成",
      read: () => true,
    });
    if (!agreed) return;
  }
  await storyboardStep(() => storyboardCall(`${base}/video`, { method: "POST", body: formBody({
    model: generation.videoModel, params: JSON.stringify(generation.videoParams), request_id: crypto.randomUUID(),
  }) }));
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
    make.disabled = true;
    make.textContent = "正在接…";
    await storyboardStep(() => storyboardCall(`/${storyboard.id}/film`, { method: "POST" }));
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
    el("div", { className: "task-actions" }, playAll, make),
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
  const intro = el("p", { className: "hint", text: "传一条片子，按切镜头的位置切成几段。想改哪一段，就下载它的第一帧，到「任务」页用「图生图」改，再用「图生视频」重新出这一段，然后把新的那段传回来，接回去。切和接都在本机做，不调模型。" });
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
