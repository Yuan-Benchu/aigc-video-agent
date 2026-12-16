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

  function showInfo(title, entries) {
    const dialog = el("dialog", { className: "dialog", "aria-label": title },
      el("h2", { text: title }),
      el("div", { className: "info-list" }, ...entries.map(([name, detail]) =>
        el("section", {}, el("strong", { text: name }), el("p", { text: detail })))),
      el("div", { className: "dialog-actions" },
        el("button", { className: "primary", text: "知道了", onclick: () => dialog.close() })));
    dialog.addEventListener("close", () => dialog.remove(), { once: true });
    document.body.append(dialog);
    dialog.showModal();
  }

  byId("help").addEventListener("click", () => showInfo("从想法到作品", [
    ["先说想法", "写下主体、画风和用途，也可以点灵感卡改一改。回车发送，Shift + 回车换行。继续聊天就能改需求，换个主题时点「重新开始」。"],
    ["选识别方式", "本地识别免费，保留你的原文。选云端识别会发送文字和对话，识别与润色可能分别计费。识别只传参考图数量，不传图片内容。"],
    ["确认生成", "检查型号、画幅和费用。开启自动生成只适用于标明免费的单个任务。生成或保存分镜项目时才会上传所选图片。"],
    ["查看和评测", "在生成记录里查看进度、下载原件和打分。评测中心汇总不同型号的表现。"],
  ]));
  byId("model-list").addEventListener("click", () => {
    const choices = models.slice().sort((a, b) => Number(b.available) - Number(a.available));
    showInfo("本机模型", [
      ["意图识别", ["本地规则", ...askBrains.map((item) => item.name)].join(" · ")],
      ...choices.map((model) => [
        model.id === "fake" ? "本机演示（模拟生成）" : model.label,
        model.available
          ? [model.capabilities.map((item) => CAPABILITY_LABELS[item.value]).join("、"), model.cost_note].join(" · ")
          : "未配置 · " + model.missing_settings.join("、"),
      ]),
    ]);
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
