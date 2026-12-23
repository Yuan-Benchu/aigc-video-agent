// 每一环节的指标：同一张表两边看。左边是离线考的分，右边是真用的时候用户买不买账。
// 用到的接口：GET /api/pipeline

const pipelineBox = document.getElementById("pipeline");
const asPercent = (value) => (value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`);

function offlineCell(offline) {
  if (!offline) return el("td", { className: "none", text: "—" });
  return el("td", {},
    el("strong", { text: asPercent(offline.rate) }), el("span", { className: "count", text: ` ${offline.good}/${offline.total}` }),
    el("span", { className: "hint", text: [offline.name, offline.detail].filter(Boolean).join("。") }));
}

// 真用的时候：做对的占几成，加上没做对的几成、改了多少、没往下走几成。
// 没做对是什么意思，每个环节不一样（改过字、第一批没挑中、重出过），用接口给的说法
function onlineCell(stage) {
  if (!stage.shown) return el("td", { className: "none", text: "还没有记录" });
  const notes = [];
  if (stage.edit_rate) notes.push(`往下走的里面 ${asPercent(stage.edit_rate)} ${stage.not_good || "改过"}${stage.edit_size ? `，平均动了 ${asPercent(stage.edit_size)} 的字` : ""}`);
  if (stage.touched?.length) notes.push(`最常改「${stage.touched[0][0]}」`);
  if (stage.rounds > 1) notes.push(`平均出 ${stage.rounds.toFixed(1)} 轮`);
  if (stage.leave_rate) notes.push(`${asPercent(stage.leave_rate)} 没往下走`);
  notes.push(stage.enough
    ? `95% 把握在 ${asPercent(stage.keep_range[0])} 到 ${asPercent(stage.keep_range[1])} 之间`
    : "样本还少，先看个大概");
  const reached = stage.target === null || stage.keep_rate >= stage.target;
  return el("td", {},
    el("strong", { className: stage.enough && !reached ? "bad" : "", text: asPercent(stage.keep_rate) }),
    el("span", { className: "count", text: ` ${stage.kept}/${stage.shown}` }),
    el("span", { className: "hint", text: notes.join("。") }));
}

async function refreshPipeline() {
  try {
    const { stages } = await (await fetch("/api/pipeline")).json();
    const head = el("tr", {}, ...["环节", "怎样算做对", "离线考的", "真用的时候", "目标"].map((text) => el("th", { text })));
    const rows = stages.map((stage) => el("tr", {},
      el("td", {}, el("strong", { text: stage.label })), el("td", { text: stage.good }),
      offlineCell(stage.offline), onlineCell(stage), el("td", { className: "number", text: asPercent(stage.target) })));
    pipelineBox.replaceChildren(el("div", { className: "table-scroll" }, el("table", { className: "pipeline" }, el("thead", {}, head), el("tbody", {}, ...rows))));
  } catch {
    pipelineBox.replaceChildren(el("p", { className: "task-error", text: "指标读不出来，点「刷新」再试。" }));
  }
}
refreshPipeline();
