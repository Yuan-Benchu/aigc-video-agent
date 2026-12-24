// 创作台辅助操作都留在浏览器里，不通过灵感卡触发识别或生成。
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
    ["先说想法", "写下主体、画风和用途，也可以点灵感卡改一改。回车发送，Shift + 回车换行。继续聊天就能改需求，换个主题时点「重新开始」。"],
    ["它先听懂你", "你要什么由大模型来揣摩，会把文字和对话发给它，可能计费。图只告诉它有几张，不发图片内容。听错了，在「判得不对？」里选对的那一类。"],
    ["确认生成", "检查型号、画幅和费用。开启自动生成只适用于标明免费的单个任务。点了生成、拆镜头，图片才会发给模型。"],
    ["关掉再来", "说过的话、写好的大纲、改过的表单和传的图都存在这台电脑上，刷新、断网、平台重启以后接着来。不想留，就点「删掉这次对话」。"],
    ["查看和评测", "在生成记录里查看进度、下载原件和打分。评测中心汇总不同型号的表现。"],
  ])));

  function modelRows() {
    const choices = models.slice().sort((a, b) => Number(b.available) - Number(a.available));
    return infoRows([
      ["意图识别", askBrains.map((item) => item.name).join(" · ") || "还没接大模型，先按关键词猜"],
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

  // 快捷入口只定位，不覆盖草稿，也不发起识别。
  const quiet = matchMedia("(prefers-reduced-motion: reduce)");
  const assistant = byId("assistant-title").closest(".card");
  let highlightTimer;
  byId("prompt-help").addEventListener("click", (event) => {
    event.preventDefault();
    askInput.focus({ preventScroll: true });
    const target = assistant.offsetHeight + 24 <= window.innerHeight ? assistant : askInput;
    target.scrollIntoView({ block: "nearest", behavior: quiet.matches ? "instant" : "smooth" });
    assistant.classList.add("is-highlighted");
    clearTimeout(highlightTimer);
    highlightTimer = setTimeout(() => assistant.classList.remove("is-highlighted"), 2600);
  });

  const ideas = byId("ideas");
  const toggle = byId("idea-toggle");
  toggle.addEventListener("click", () => {
    ideas.hidden = !ideas.hidden;
    toggle.setAttribute("aria-expanded", String(!ideas.hidden));
    toggle.textContent = ideas.hidden ? "展开" : "收起";
  });
  let lastExample = "";
  for (const card of ideas.querySelectorAll(".idea")) {
    card.addEventListener("click", async () => {
      const draft = askInput.value;
      if (draft.trim() && draft !== lastExample) {
        const replace = await openDialog({
          title: "用示例替换输入框里的文字？", body: [el("p", { text: card.dataset.prompt })],
          confirmLabel: "替换", read: () => true,
        });
        if (!replace || draft !== askInput.value) return;
      }
      lastExample = askInput.value = card.dataset.prompt;
      askInput.dispatchEvent(new Event("input", { bubbles: true }));
      askInput.focus();
      askInput.scrollIntoView({ block: "nearest" });
      notifyUser("示例已填入，改好后点发送");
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
  const observer = new MutationObserver(syncControls);
  observer.observe(seedInput, { attributes: true, attributeFilter: ["disabled"] });
  observer.observe(askThread, { childList: true, subtree: true });
  syncControls();

  // 按下时从落点弹出小圆环；键盘激活和减少动态效果模式只保留原生焦点反馈。
  document.addEventListener("pointerdown", (event) => {
    if (quiet.matches || event.button !== 0 || !event.target.closest("button:enabled, .ask-attach, .segments label")) return;
    const ring = el("span", { className: "tap-ring", "aria-hidden": "true" });
    ring.style.left = event.clientX + "px";
    ring.style.top = event.clientY + "px";
    (event.target.closest("dialog") || document.body).append(ring);
    setTimeout(() => ring.remove(), 440);
  });
})();
