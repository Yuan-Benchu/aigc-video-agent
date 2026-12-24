// 连接 LibTV：看状态、去授权、断开。令牌只在后端，页面一个都看不到。
// 这一块放在「本机模型」窗口的最上面（studio.js 放进去的）。
// 用到的接口：
//   GET  /api/connect/libtv             连没连、能不能用、还剩多少积分（LibTV 不给查的时候是空的）
//   POST /api/connect/libtv/start       回 LibTV 的授权网址
//   POST /api/connect/libtv/disconnect  断开

// 整页只有这一份，窗口每次打开放的都是它
const libtvTitle = el("strong");
const libtvWords = el("p", { role: "status" });
const libtvButton = el("button", { type: "button", onclick: () => {
  if (libtvButton.ariaBusy !== "true") libtvAction();
} });
const libtvCard = el("div", { className: "connect" }, el("div", {}, libtvTitle, libtvWords), libtvButton);
let libtvAction = connectLibTV; // 按钮现在管哪件事：连接，还是断开
// 每连、断、核对一次加一。晚回来的旧答复不算数：刚断开，断开前问的那次才回来，不能又写成「已连接」
let libtvTurn = 0;

function drawLibTV({ connected, usable = true, credits = null, words, link = null, busy = false }) {
  const left = typeof credits === "number" ? `，剩 ${credits.toLocaleString("zh-CN")} 积分` : "";
  if (!connected) libtvTitle.textContent = `连上 LibTV，多 ${models.filter(onLibTV).length} 个生视频的型号`;
  else if (!usable) libtvTitle.textContent = "LibTV 已连接，现在用不了";
  else libtvTitle.replaceChildren(el("span", { className: "dot" }), `LibTV 已连接${left}`);
  libtvWords.replaceChildren(words || "", link || "");
  libtvButton.textContent = connected ? "断开" : "连接 LibTV";
  libtvButton.className = connected ? "" : "primary";
  libtvButton.ariaBusy = String(busy);
  libtvAction = connected ? disconnectLibTV : connectLibTV;
}

async function callLibTV(path = "", method = "GET") {
  const response = await fetch(`/api/connect/libtv${path}`, { method }).catch(() => null);
  if (!response) throw new Error("连不上本机的平台，看看它还开着没有。");
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(payload.detail || "没成，过一会儿再试。"), { status: response.status });
  return payload;
}

// 打开窗口、授权回来以后都核对一次。连着的时候要去问 LibTV，几秒才回，所以先照型号清单里说的写上
async function checkLibTV() {
  const turn = ++libtvTurn;
  const known = models.some((model) => onLibTV(model) && model.available);
  drawLibTV({ connected: known, words: known ? "正在核对能不能用…" : "" });
  let status;
  try {
    status = await callLibTV();
  } catch (error) {
    status = { connected: known, message: error.message };
  }
  if (turn !== libtvTurn) return;
  drawLibTV({ ...status, words: status.message + (status.usable ? status.credits_note : "") });
  if (status.connected !== known) await refreshModels(); // 授权被收回了，或者是在另一个泡泡片场连上的
}

// 先开一个空白标签页，再去要授权网址：等网址回来才开，浏览器会当成乱弹的窗口拦掉。真被拦了，就留一个链接给人自己点
async function connectLibTV() {
  const turn = ++libtvTurn;
  const tab = window.open("", "_blank");
  if (tab) tab.document.body.textContent = "正在打开 LibTV 的授权页…"; // 要等几秒，别让人对着一张白纸
  drawLibTV({ connected: false, words: "正在打开 LibTV 的授权页…", busy: true });
  try {
    const { url } = await callLibTV("/start", "POST");
    if (tab) {
      tab.opener = null; // 去了别的网站，就别让它够得着我们这一页
      tab.location = url;
    }
    if (turn !== libtvTurn) return;
    drawLibTV(tab
      ? { connected: false, words: "授权页开在新标签页里了。登录后点同意，这里会自己更新。" }
      : { connected: false, words: "浏览器拦住了新标签页，点这里去：", link: el("a", { href: url, target: "_blank", rel: "noopener", text: "LibTV 的授权页" }) });
  } catch (error) {
    tab?.close();
    if (error.status === 409) return checkLibTV(); // 已经连着了，多半是在另一个泡泡片场连的
    if (turn === libtvTurn) drawLibTV({ connected: false, words: error.message });
  }
}

async function disconnectLibTV() {
  const turn = ++libtvTurn;
  drawLibTV({ connected: true, words: "正在断开…", busy: true });
  let said;
  const waiting = latestTasks.filter((task) => onLibTV({ id: task.provider }) && !TERMINAL_STATUSES.includes(task.status)).length;
  try {
    const { message } = await callLibTV("/disconnect", "POST");
    said = { connected: false, words: message + (waiting ? `还有 ${waiting} 条片子没取回来，重新连上会接着取。` : "") };
  } catch (error) {
    said = { connected: true, words: error.message };
  }
  if (turn === libtvTurn) drawLibTV(said);
  await refreshModels();
}

// 授权那一页办完会在这个频道上喊一声，成没成都喊。不用刷新整页，正在写的提示词不会丢
new BroadcastChannel("libtv").addEventListener("message", async ({ data }) => {
  if (!data.connected) {
    libtvTurn += 1;
    return drawLibTV({ connected: false, words: "没连上，再点一次「连接 LibTV」。" });
  }
  await refreshModels(); // 先让型号能选。核对要几秒，放在后面
  await checkLibTV();
});

// 同意也可能是在别的浏览器里点的，喊不到这一页。人一回到这里就再看一眼。还没连上的话，那句话留着不动
window.addEventListener("focus", async () => {
  if (!libtvCard.isConnected || libtvAction !== connectLibTV || libtvButton.ariaBusy === "true") return;
  const { connected } = await callLibTV().catch(() => ({}));
  if (connected) await checkLibTV();
});

// 型号下拉旁边的「连接 LibTV」：只负责把人带到那个窗口，那里写着要点什么、令牌存在哪
document.getElementById("connect-libtv").addEventListener("click", () => document.getElementById("model-list").click());
