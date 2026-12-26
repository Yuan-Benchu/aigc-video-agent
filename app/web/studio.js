// 创作台辅助操作都留在浏览器里，灵感卡只把话填进创作助手，不替人发。
(() => {
  const byId = (id) => document.getElementById(id);
  const toast = byId("studio-toast");
  let timeout;
  function notifyUser(message) {
    clearTimeout(timeout);
    toast.textContent = message;
    toast.hidden = false;
    timeout = setTimeout(() => { toast.hidden = true; }, 2400);
  }

  const infoRows = (entries) => entries.map(([name, detail]) =>
    el("section", {}, el("strong", { text: name }), el("p", { text: detail })));

  // content 是一列元素，长了能滚。里面有更要紧的按钮时，把 closeStyle 留空，「知道了」就不抢眼
  function showInfo(title, content, closeStyle = "primary") {
    const dialog = el("dialog", { className: "dialog", "aria-label": title },
      el("h2", { text: title }),
      el("div", { className: "info-list" }, ...content),
      el("div", { className: "dialog-actions" },
        el("button", { className: closeStyle, text: "知道了", onclick: () => dialog.close() })));
    dialog.addEventListener("close", () => dialog.remove(), { once: true });
    document.body.append(dialog);
    dialog.showModal();
    return dialog;
  }

  byId("help").addEventListener("click", () => showInfo("从想法到作品", infoRows([
    ["直接说", "在「创作助手」里说想拍什么。它会聊、会问，也会自己动手写剧本、拆分镜。回车发送，Shift + 回车换行。说过的话、稿子和传的图会发给大模型，每句回话下面写着花了多少。"],
    ["改稿子", "稿子摆在右边，点哪一格就改哪一格，它看得到你改了什么。想让它改，点那一行的「对它说」。"],
    ["开拍", "分镜满意了，送进分镜工坊，一镜一镜出图、挑图、出视频。只要一张图、一段视频，直接跟它说。收费的，点之前都写着价钱。"],
    ["关掉再来", "对话和稿子都存在这台电脑上，刷新、断网、平台重启以后接着来。不想留，在右上角「⋯」里删掉。"],
    ["查看和评测", "在生成记录里查看进度、下载原件和打分。评测中心汇总不同型号的表现。"],
  ])));

  function modelRows() {
    const choices = models.slice().sort((a, b) => Number(b.available) - Number(a.available));
    return infoRows([
      ["创作助手", minds.map((mind) => `${mind.name}（${mind.model}）`).join(" · ") || "还没接大模型，聊天和写稿用不了"],
      ...choices.map((model) => [
        model.label,
        model.available
          ? [model.capabilities.map((item) => CAPABILITY_LABELS[item.value]).join("、"), model.cost_note].join(" · ")
          : model.not_ready || "未配置 · " + model.missing_settings.join("、"),
      ]),
    ]);
  }

  // 最上面是连接 LibTV（connect.js），下面是每个型号一条。窗口开着的时候连上或断开了，下面那些跟着变
  byId("model-list").addEventListener("click", () => {
    const rows = el("div", { className: "info-rows" }, ...modelRows());
    const redraw = () => rows.replaceChildren(...modelRows());
    const dialog = showInfo("本机模型", [libtvCard, rows], "");
    document.addEventListener("modelschange", redraw);
    dialog.addEventListener("close", () => document.removeEventListener("modelschange", redraw), { once: true });
    checkLibTV();
  });

  // 去创作助手的两个入口：只把人带过去，不替他发
  const quiet = matchMedia("(prefers-reduced-motion: reduce)");
  const goToTalk = () => {
    selectTab(byId("tab-chat"));
    showPane("chat");
    talkInput.focus();
  };
  byId("prompt-help").addEventListener("click", goToTalk);

  const ideas = byId("ideas");
  const toggle = byId("idea-toggle");
  toggle.addEventListener("click", () => {
    ideas.hidden = !ideas.hidden;
    toggle.setAttribute("aria-expanded", String(!ideas.hidden));
    toggle.textContent = ideas.hidden ? "展开" : "收起";
  });
  for (const card of ideas.querySelectorAll(".idea")) {
    card.addEventListener("click", () => {
      goToTalk();
      fillInput(card.dataset.prompt);
    });
  }

  const dice = byId("dice");
  dice.addEventListener("click", () => {
    seedInput.value = crypto.getRandomValues(new Uint32Array(1))[0] & 0x7fffffff;
    seedInput.dispatchEvent(new Event("input", { bubbles: true }));
    notifyUser("已换一颗随机种子");
  });
  const copy = byId("copy-prompt");
  copy.addEventListener("click", async () => {
    if (!taskPrompt.value.trim()) return;
    try {
      await navigator.clipboard.writeText(taskPrompt.value);
      notifyUser("提示词已复制");
    } catch {
      taskPrompt.select();
      notifyUser("已选中提示词，请手动复制");
    }
  });
  function syncControls() {
    dice.disabled = seedInput.disabled;
    copy.disabled = !taskPrompt.value.trim();
  }
  form.addEventListener("input", syncControls);
  new MutationObserver(syncControls).observe(seedInput, { attributes: true, attributeFilter: ["disabled"] });
  syncControls();

  // 按下时从落点弹出小圆环；键盘激活和减少动态效果模式只保留原生焦点反馈。
  document.addEventListener("pointerdown", (event) => {
    if (quiet.matches || event.button !== 0 || !event.target.closest("button:enabled, .attach, .segments label")) return;
    const ring = el("span", { className: "tap-ring", "aria-hidden": "true" });
    ring.style.left = event.clientX + "px";
    ring.style.top = event.clientY + "px";
    (event.target.closest("dialog") || document.body).append(ring);
    setTimeout(() => ring.remove(), 440);
  });
})();
