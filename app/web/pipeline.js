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
  if (stage.key === "intent") notes.push("未改正只代表没有纠正记录");
  if (stage.key === "outline") notes.push("本行仅含已送工坊的助手稿，全部留存稿另见下方");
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

function adoptionPanel(summary, minSamples) {
  if (!summary) return el("p", { className: "hint", text: "当前服务尚未提供稿件统计，重新启动新版服务后可查看。" });
  const entries = [["剧本", summary.script], ["分镜", summary.storyboard]];
  const cards = entries.map(([name, record]) => {
    const ratio = (rate, top, base) => rate == null ? "—" : `${asPercent(rate)}（${top}/${base}）`;
    const panel = el("article", { className: "adoption-item" }, el("h4", { text: name }),
      el("p", {}, el("strong", { text: record.total }), " 份助手初稿 ", el("span", { className: "hint", text: `人写初稿另计 ${record.manual} 份` })));
    if (!record.total) {
      panel.append(el("p", { className: "hint", text: "还没有可统计的助手初稿" }));
      return panel;
    }
    const parts = [["原样送出", "unchanged"], ["修改后送出", "edited"], ["未见送出", "unsent"], ["已送待核", "unknown"]];
    panel.append(el("div", { className: "adoption-bar", "aria-hidden": "true" },
      ...parts.map(([, key]) => el("span", { className: key, style: `flex:${record[key]}` }))),
      el("ul", { className: "adoption-legend" }, ...parts.map(([label, key]) => el("li", {}, el("i", { className: key }), `${label} ${record[key]}`))),
      el("p", { text: `原样送出率 ${ratio(record.keep_rate, record.unchanged, record.total)}` }),
      el("p", { text: `已送稿件修改率 ${ratio(record.edit_rate, record.edited, record.sent)}` }),
      el("p", { className: "hint", text: record.unknown ? "部分送稿版本无法还原，暂不报原样率和修改率。" :
        record.total < minSamples ? "目前样本较少，先看数量。" : `共送出 ${record.sent} 份` }));
    return panel;
  });
  return el("section", { className: "adoption", "aria-label": "助手稿件去向" },
    el("h3", { text: "助手写的稿子，有多少送进了工坊？" }),
    el("p", { className: "hint", text: "本机留存的每份稿件只算一次。首次送出时与最近一版助手稿比较。未送出也可能是仍在编辑。" }),
    summary.unreadable ? el("p", { className: "task-error", text: `有 ${summary.unreadable} 条记录无法核实，暂不计算比例。` }) : null,
    el("div", { className: "adoption-grid" }, ...cards),
    el("p", { className: "hint", text: "原样送出率用所有助手初稿作分母，修改率只看已送工坊的稿件。剧本随关联分镜一起送出。用户首创的稿件单列。" }));
}

async function refreshPipeline() {
  try {
    const { stages, assistant_adoption: adoption, min_samples: minSamples } = await (await fetch("/api/pipeline")).json();
    // 运行中的旧服务会返回没有注明方法的接力分数，避免在刷新静态页面后把它当成当前分类器成绩。
    if (!adoption) {
      const intent = stages.find((stage) => stage.key === "intent");
      if (intent) intent.offline = null;
    }
    const head = el("tr", {}, ...["环节", "怎样算做对", "离线考的", "真用的时候", "目标"].map((text) => el("th", { text })));
    const rows = stages.map((stage) => el("tr", {},
      el("td", {}, el("strong", { text: stage.label })), el("td", { text: stage.good }),
      offlineCell(stage.offline), onlineCell(stage), el("td", { className: "number", text: asPercent(stage.target) })));
    pipelineBox.replaceChildren(el("div", { className: "table-scroll" }, el("table", { className: "pipeline" }, el("thead", {}, head), el("tbody", {}, ...rows))), adoptionPanel(adoption, minSamples));
  } catch {
    pipelineBox.replaceChildren(el("p", { className: "task-error", text: "指标读不出来，点「刷新」再试。" }));
  }
}
refreshPipeline();
