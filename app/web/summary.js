// 成绩表：把所有评测过的任务按型号汇总，每个方面过了几条；
// 标过人工判定的，再列出评测和人说的对不对得上。
// 用到的接口：GET /api/evaluations/summary

const summaryBox = document.getElementById("summary");

function headRow(titles) {
  return el("tr", {}, ...titles.map((title, index) => el("th", { className: index ? "number" : "", text: title })));
}

function renderModelTable(summary) {
  const table = el("table", {},
    headRow(["型号", "评过", "全部过线", ...summary.dimensions.map((item) => item.label), "文字总分"]));
  for (const model of summary.models) {
    const cells = summary.dimensions.map((dimension) => {
      const counted = model.dimensions[dimension.key];
      // 没查过这个方面就留一条横线，不写成 0：没查和没过是两回事
      if (!counted) return el("td", { className: "number none", text: "—" });
      const allPassed = counted.passed === counted.checked;
      return el("td", { className: allPassed ? "number" : "number bad", text: `${counted.passed}/${counted.checked}` });
    });
    table.append(el("tr", {},
      // 型号的全名带平台和价格（「Kolors（硅基流动，免费）」），表里只留名字，全名放在鼠标悬停的提示里
      el("td", { title: model.group, text: model.group.split("（")[0] }),
      el("td", { className: "number", text: model.samples }),
      el("td", { className: model.all_passed === model.samples ? "number" : "number bad", text: model.all_passed }),
      ...cells,
      el("td", { className: model.text_v_score_mean === null ? "number none" : "number", text: model.text_v_score_mean ?? "—" })));
  }
  return el("div", { className: "table-scroll" }, table);
}

function renderAgreement(summary) {
  const block = el("div", { className: "agreement" }, el("h3", { text: "评测和你的判定对不对得上" }));
  if (!summary.agreement) {
    block.append(el("p", { className: "hint", text: "还没有人工判定。给几条评过的任务点「人工判定」，这里就会列出评测和你说的一不一致。" }));
    return block;
  }
  const overall = summary.agreement.overall;
  block.append(el("p", {
    text: `${overall.samples} 条里 ${overall.agreed} 条一致。`
      + `误报（评测说不过、你说没毛病）${overall.false_alarms.length} 条，`
      + `漏报（评测说过了、你说有毛病）${overall.missed.length} 条。`,
  }));
  const table = el("table", {}, headRow(["方面", "一致", "误报", "漏报"]));
  for (const dimension of Object.values(summary.agreement.dimensions)) {
    table.append(el("tr", {},
      el("td", { text: dimension.label }),
      el("td", { className: dimension.agreed === dimension.samples ? "number" : "number bad", text: `${dimension.agreed}/${dimension.samples}` }),
      el("td", { className: "number", text: dimension.false_alarms.length }),
      el("td", { className: "number", text: dimension.missed.length })));
  }
  block.append(el("div", { className: "table-scroll" }, table));
  for (const suggestion of summary.line_suggestions) {
    block.append(el("p", {
      className: "hint",
      text: `${suggestion.metric}：现在的线 ${suggestion.current_line} 和你一致 ${Math.round(suggestion.current_agreement * 100)}%，`
        + `挪到 ${suggestion.suggested_line} 能到 ${Math.round(suggestion.suggested_agreement * 100)}%（${suggestion.samples} 条样本）。`,
    }));
  }
  return block;
}

async function refreshSummary() {
  try {
    const summary = await (await fetch("/api/evaluations/summary")).json();
    if (!summary.models.length) {
      summaryBox.replaceChildren(el("p", { className: "empty", text: "还没有评测过的任务。到「创作台」的生成记录里点「评测」，这里就会出成绩表。" }));
      return;
    }
    summaryBox.replaceChildren(renderModelTable(summary), renderAgreement(summary));
  } catch {
    summaryBox.replaceChildren(el("p", { className: "task-error", text: "成绩表读不出来，点「刷新」再试。" }));
  }
}

// 评测中心三张卡片一起更新
const refreshScores = () => Promise.all([refreshSummary(), refreshPipeline(), refreshBenchmark(), refreshEvidence()]);
document.getElementById("tab-summary").addEventListener("click", refreshScores); // 打开就是新的，不用再点刷新
document.getElementById("summary-refresh").addEventListener("click", async ({ currentTarget: button }) => {
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  try {
    await refreshScores();
    button.textContent = document.querySelector("#panel-summary .task-error") ? "重试" : "已更新";
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
    setTimeout(() => { button.textContent = "刷新"; }, 1500);
  }
});
refreshSummary();
