// 改一条现成的片子：传上来切开，看哪一段的字写错了，换掉那一段，接回去。是「分镜工坊」页签里的一页。
// 看没看着这一页、正在改哪一条（recutOpen、recut）记在 storyboard.js 里，画面也由它的 drawStoryboard 重画。
// 接口在 /api/recuts 下面，都只在本机动画面、认字，不调模型：
//   POST ""                 传一条片子，切成几段      GET  /{id}         现在的样子
//   POST /{id}/shots/{n}    把第 n 段换成传上来的     POST /{id}/film    接回成一条
//   POST /{id}/texts        填上该有的字，逐段认一遍；again 是照上次填的再看一遍

const RECUT_TEXTS_LABEL = "片子里应该出现的字（可以不填，多串用逗号隔开）";
let recutBusy = false; // 正在切、换或者接。一次只做一步
const recutFiles = new Map(); // 哪一段选好了哪个文件、还没换。换完一段整页会重画，别的段选好的不能丢
let recutTexts = null; // 逐段认字的结果 {id, expected, shots, never_seen}；null 是还没问过后端。等的时候、没认成的时候，expected 是人填的原话

async function recutCall(path, options) {
  const response = await fetch(`/api/recuts${path}`, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "操作失败");
  return payload.recut || payload.texts;
}

// 一次只做一步，做完之前这一页的按钮都锁住：换着第 1 段又去换第 3 段，人分不清哪一步成了
async function recutStep(action) {
  if (recutBusy) return;
  recutBusy = true;
  lockControls(storyboardPanel.querySelector(".film"));
  try {
    storyboardMessage = "";
    recut = await action();
    localStorage.setItem(RECUT_KEY, recut.id); // 刷新页面以后还能接着改
  } catch (error) {
    storyboardMessage = error.message;
  }
  recutBusy = false;
  drawStoryboard(true);
}

function lockControls(part) {
  for (const control of part.querySelectorAll("button, input")) control.disabled = true;
}

async function joinRecut() {
  const join = (rewrite) => recutCall(`/${recut.id}/film`, { method: "POST", body: formBody({ rewrite }) });
  const first = await join(false); // 有要重新编码的，先不接，asks 里写着为什么
  return first.asks && await agreeToRewrite(first.asks) ? join(true) : first; // 不点头就原样留着
}

// ---- 逐段认字：该换哪一段 ----

// 一段要认几秒到十几秒。认完只换掉说字的那几行，不重画整页：这时人可能已经选好了要换的文件，重画会把它冲掉
async function readRecutTexts(expected) {
  const asked = { id: recut.id, busy: true, expected: expected === undefined ? recutTexts?.expected : [expected] };
  recutTexts = asked;
  paintRecutTexts();
  let answer;
  try {
    const body = formBody(expected === undefined ? { again: true } : { expected_text: expected }); // 不给就照上次填的
    answer = await recutCall(`/${asked.id}/texts`, { method: "POST", body });
  } catch (error) {
    answer = { error: error.message };
  }
  if (recutTexts !== asked) return; // 等的时候又换了一段或者换了一条片子，以后问的那次为准
  recutTexts = { ...asked, busy: false, ...answer };
  paintRecutTexts();
}

function paintRecutTexts() {
  const input = document.getElementById("recut-expected");
  if (!input || !recut) return; // 人去看别的页了，回来时会照 recutTexts 画出来
  input.value ||= (recutTexts.expected || []).join("，");
  document.getElementById("recut-read").disabled = recutTexts.busy || recutBusy;
  document.getElementById("recut-texts").replaceChildren(...renderRecutSummary());
  for (const shot of recut.shots) document.getElementById(`recut-text-${shot.shot}`).replaceChildren(...renderPartTexts(shot));
}

// 一段里读到的字分三种：写错了，认不准（太小、一直没读到「一」，doubt 里写着为什么），写对了
const wrongIn = (part) => part.texts.filter((text) => text.wrong_from !== null);
const doubtfulIn = (part) => part.texts.filter((text) => text.wrong_from === null && text.doubt);
const rightIn = (part) => part.texts.filter((text) => text.wrong_from === null && !text.doubt);

function renderRecutSummary() {
  const { busy, error, shots, never_seen: neverSeen } = recutTexts || {};
  if (busy) return [el("p", { className: "hint", text: `正在逐段认字，一共 ${recut.shots.length} 段，一段要几秒到十几秒…` })];
  if (error) return [el("p", { className: "form-message", text: `没认成：${error}` })];
  if (!shots?.length) return []; // 没填要查的字
  const wrong = shots.filter((part) => wrongIn(part).length).map((part) => part.shot);
  const doubts = shots.some((part) => doubtfulIn(part).length);
  return [
    wrong.length ? el("p", { className: "form-message", text: `字写错了的是第 ${wrong.join("、")} 段。` }) : null,
    !wrong.length && shots.some((part) => rightIn(part).length) ? el("p", { className: "hint", text: `${doubts ? "认得准的字" : "读到的字"}都写对了。` }) : null,
    doubts ? el("p", { className: "hint", text: "有几处认不准，写在那一段下面，自己看一眼。" }) : null,
    neverSeen.length ? el("p", { className: "hint", text: `整条片子都没读到${inQuotes(neverSeen)}，自己看一眼：没写出来，还是错得认不出。` }) : null,
  ].filter(Boolean);
}

// 先说在整条片子的第几秒，好找位置；再说是这一段里的第几秒，好在旁边的小窗里拖过去。换上去的段只说后一个
function recutMoment(shot, seconds) {
  if (shot.replaced) return `这一段的第 ${seconds} 秒`;
  if (!shot.start_seconds) return `第 ${seconds} 秒`;
  return `第 ${Number((shot.start_seconds + seconds).toFixed(2))} 秒（这一段的第 ${seconds} 秒）`;
}

function renderPartTexts(shot) {
  const part = recutTexts?.shots?.find((item) => item.shot === shot.shot);
  if (!part) return [];
  const wrong = wrongIn(part);
  const right = rightIn(part);
  const lastSeen = [...new Set(right.map((text) => text.gone_after))].filter((time) => time !== null); // 同一刻没了的并成一句
  const line = (className, text) => el("p", { className, text });
  return [
    wrong.length ? el("span", { className: "badge bad", text: "该换这一段" }) : null,
    ...wrong.map((text) => line("task-error",
      `「${text.target}」从${recutMoment(shot, text.wrong_from)}开始写错，读到的是「${text.observed}」。`)),
    ...doubtfulIn(part).map((text) => line("hint", `「${text.target}」${text.doubt}，自己看一眼。`)),
    right.length ? line("hint", `写对了：${inQuotes(right.map((text) => text.target))}。`) : null,
    ...lastSeen.map((time) => line("hint",
      `${inQuotes(right.filter((text) => text.gone_after === time).map((text) => text.target))}${recutMoment(shot, time)}以后读不到了。`)),
    part.texts.length ? null : line("hint", `这一段没读到要查的字。${part.seen_texts.length ? `读到的是${inQuotes(part.seen_texts)}。` : ""}`),
  ].filter(Boolean);
}

// ---- 页面 ----

function renderRecut() {
  const title = el("h2", { text: "改一条现成片子中间的一段" });
  const intro = el("p", { className: "hint", text: "传一条片子，按切镜头的位置切成几段。填上片子里该有的字，就逐段认一遍，写错的那一段会标出来。想改哪一段，就下载它的第一帧，到创作台用「图生图」改，再用「图生视频」重新出这一段，然后把新的那段传回来，接回去。切、认字和接都在本机做，不调模型。" });
  const expected = el("input", { id: "recut-expected", type: "text", placeholder: "比如：净白洗衣液，今天的衣服真干净", value: (recutTexts?.expected || []).join("，") });
  if (!recut) {
    const file = el("input", { id: "recut-file", type: "file", accept: RECUT_ACCEPT, required: true });
    const button = el("button", { className: "primary", type: "submit", disabled: recutBusy, text: recutBusy ? "上一步还没做完…" : "切开" });
    return el("form", { className: "card film", onsubmit: async (event) => {
      event.preventDefault();
      button.disabled = true;
      button.textContent = "正在切…";
      await recutStep(async () => {
        recutTexts = { expected: [expected.value] }; // 没切成的话，填好的字还在，不用重打
        const made = await recutCall("", { method: "POST", body: formBody({ video: file.files[0] }) });
        recutTexts.id = made.id; // 刚切开的，还没认过字
        return made;
      });
      if (recut && expected.value.trim()) readRecutTexts(expected.value);
    } }, title, intro,
      el("div", { className: "field" }, el("label", { for: "recut-file", text: "片子（mp4、mov、webm，200MB 以内）" }), file),
      el("div", { className: "field" }, el("label", { for: "recut-expected", text: RECUT_TEXTS_LABEL }), expected),
      el("div", { className: "task-actions" }, button));
  }

  const single = recut.shots.length < 2;
  const parts = el("ol", { className: "recut-parts" }, ...recut.shots.map((shot) => {
    const file = el("input", { type: "file", accept: RECUT_ACCEPT, "aria-label": `用来换掉第 ${shot.shot} 段的视频`, onchange: () => recutFiles.set(shot.shot, file.files) });
    if (recutFiles.has(shot.shot)) file.files = recutFiles.get(shot.shot);
    const swap = el("button", { type: "button", text: "换成这一段", onclick: async () => {
      if (!file.files[0]) {
        storyboardMessage = `先给第 ${shot.shot} 段选一个视频文件，再点「换成这一段」。`;
        drawStoryboard(true);
        return;
      }
      swap.disabled = true;
      swap.textContent = "正在换…";
      await recutStep(async () => {
        const swapped = await recutCall(`/${recut.id}/shots/${shot.shot}`, { method: "POST", body: formBody({ video: file.files[0] }) });
        recutFiles.delete(shot.shot);
        return swapped;
      });
      // 换上来的这一段字对不对，也认一遍。上一次还没认完就接着换了一段的，也得重新问，不然这一段挂着的是换之前的结果
      if (recutTexts?.busy || recutTexts?.shots?.length) readRecutTexts();
    } });
    // 能在浏览器里放就直接放现在用的那一段（换过的话就是传上来的那段），放不了就只看原来的第一帧
    const picture = shot.plays_in_browser
      ? el("video", { src: shot.current_url.includes("#") ? shot.current_url : `${shot.current_url}#t=0.05`, controls: true, muted: true, preload: "metadata", "aria-label": `第 ${shot.shot} 段` })
      : el("img", { src: shot.first_frame_url, alt: `第 ${shot.shot} 段原来的第一帧`, loading: "lazy" });
    return el("li", { className: "recut-part" },
      picture,
      el("div", {},
        el("h3", { text: `第 ${shot.shot} 段` }),
        el("p", { className: "hint", text: `从第 ${shot.start_seconds} 秒开始，长 ${shot.seconds} 秒。${shot.replaced ? "已经换成你传的那一段，旁边放的就是它。" : ""}` }),
        el("div", { id: `recut-text-${shot.shot}` }, ...renderPartTexts(shot)),
        el("div", { className: "task-actions" },
          el("a", { href: shot.first_frame_url, download: `第${shot.shot}段_第一帧.png`, text: "下载第一帧" }),
          shot.url ? el("a", { href: shot.url, download: `第${shot.shot}段.mp4`, text: "下载原来这一段" }) : null),
        shot.why && !shot.replaced ? el("p", { className: "hint", text: `${shot.url ? "" : "没有单独存成文件："}${shot.why}。` }) : null,
        el("div", { className: "recut-swap" }, file, swap)));
  }));
  const joins = recut.joins.length ? el("ul", { className: "joins", "aria-label": "相邻两段接不接得上" },
    ...recut.joins.map((join) => el("li", { className: join.passed ? "" : "bad", text: join.words }))) : null;
  const film = recut.film;
  const making = recutBusy ? "上一步还没做完…" : film ? "重新接回去" : "接回去";
  const make = el("button", { className: "primary", type: "button", disabled: single, text: making, onclick: async () => {
    make.disabled = true;
    make.textContent = "正在接…";
    await recutStep(joinRecut);
  } });
  const another = el("button", { type: "button", text: "换一条片子", onclick: () => {
    recut = null;
    recutTexts = null;
    recutFiles.clear();
    localStorage.removeItem(RECUT_KEY);
    storyboardMessage = "";
    drawStoryboard(true);
  } });
  const notes = film ? [
    `${film.parts} 段接成的，${film.seconds} 秒，${film.width}×${film.height}，`,
    film.replaced.length ? `其中第 ${film.replaced.join("、")} 段是换过的。` : "一段都没换。",
    `${film.words || "只接画面，没有声音。"}段和段之间是硬切。`,
    film.resized_parts.length ? `第 ${film.resized_parts.join("、")} 段的尺寸和原片不一样，缩放后补了黑边。` : "",
    film.plays_in_browser ? "" : "这种编码浏览器放不了，下载后用播放器看。",
  ].join("") : "";
  const result = film ? el("div", { className: "film-result" },
    film.plays_in_browser ? el("video", { className: "shot-video", src: `${film.url}#t=0.1`, controls: true, muted: !film.has_audio, preload: "metadata" }) : null,
    el("div", {},
      el("p", { className: "hint", text: notes }),
      el("div", { className: "task-actions" }, el("a", { href: film.url, download: "改好的片子.mp4", text: "下载改好的片子" })))) : null;

  if (recutTexts?.id !== recut.id) setTimeout(readRecutTexts); // 刷新页面回来的：等画好了，照上次填的字再看一遍
  const page = el("section", { className: "card film", "aria-label": "改一条现成片子中间的一段" },
    title, intro,
    el("p", { text: `${recut.source_name}：${single ? "没找到切镜头的地方，整条是一段，用不着接。" : `切成了 ${recut.shots.length} 段。`}` }),
    el("form", { onsubmit: (event) => { event.preventDefault(); readRecutTexts(expected.value); } },
      el("label", { for: "recut-expected", text: RECUT_TEXTS_LABEL }),
      el("div", { className: "recut-swap" }, expected, el("button", { id: "recut-read", type: "submit", disabled: Boolean(recutTexts?.busy), text: "逐段认字" }))),
    el("div", { id: "recut-texts", role: "status" }, ...renderRecutSummary()),
    parts,
    single ? null : el("p", { className: "hint", text: "接之前先看相邻两段对不对得上：拿前一段的最后一帧和后一段的第一帧比色调和亮度。只是提醒。" }),
    joins,
    recut.join_note ? el("p", { className: "hint", text: recut.join_note }) : null,
    el("div", { className: "task-actions" }, make, another),
    result);
  if (recutBusy) lockControls(page); // 接的时候去看了别的页再回来：还没接完，照样锁着
  return page;
}
