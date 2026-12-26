// 页面各处共用的小工具：造元素、弹小窗口、切页签。

// 造一个元素。options 里 className 是样式名，text 是文字，on 开头的是事件，其余都当属性。
function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  const { className, text, ...attributes } = options;
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value !== null && value !== undefined) node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

// 弹一个小窗口。点确认得到 read() 的返回值，点取消或按 Esc 得到 null。
// 不用浏览器自带的 prompt()：有的内嵌浏览器不支持它，点了按钮会没反应。
// 小窗口挂在页面最外层，不在任务列表里，所以列表重画时不会把正在填的东西冲掉。
function openDialog({ title, body, confirmLabel, read }) {
  return new Promise((resolve) => {
    // 确认按钮写在前面：在输入框里按回车，浏览器会按第一个按钮算。显示顺序由样式倒过来
    const actions = el("div", { className: "dialog-actions" },
      el("button", { className: "primary", value: "confirm", text: confirmLabel }),
      el("button", { value: "cancel", formnovalidate: true, text: "取消" }));
    const dialog = el("dialog", { className: "dialog" },
      el("form", { method: "dialog" }, el("h3", { text: title }), ...body, actions));
    dialog.addEventListener("close", () => {
      resolve(dialog.returnValue === "confirm" ? read() : null);
      dialog.remove();
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

function checkbox(labelText, options = {}) {
  const box = el("input", { type: "checkbox", ...options });
  return { box, label: el("label", { className: "check" }, box, el("span", { text: labelText })) };
}

// ---- 把助手写的 Markdown 变成页面上的元素 ----
// 只认标题、列表、加粗、表格这几样，全用 el() 造，不碰 HTML：大模型写的字里就算有标签，也只当字显示

const LIST_LINE = /^(\s*)([-*•]|\d+[.)])\s+(.*)$/;
const HEADING_LINE = /^(#{1,6})\s+(.*)$/;
const TABLE_RULE = /^\s*\|?\s*:?-{2,}[\s:|-]*$/;

const richWords = (text) => text.split(/(\*\*.+?\*\*|`[^`]+`)/).filter(Boolean).map((piece) =>
  /^\*\*.+\*\*$/.test(piece) ? el("strong", { text: piece.slice(2, -2) }) : /^`.+`$/.test(piece) ? el("code", { text: piece.slice(1, -1) }) : piece);

// 缩进更深的几行，归到上面那一条里
function richList(lines) {
  const [, base, mark] = LIST_LINE.exec(lines[0]);
  const list = /\d/.test(mark) ? el("ol", { start: parseInt(mark, 10) }) : el("ul");
  let inner = [];
  const close = () => {
    if (inner.length) list.lastChild.append(...(LIST_LINE.test(inner[0]) ? [richList(inner)] : inner.flatMap((line) => [el("br"), ...richWords(line.trim())])));
    inner = [];
  };
  for (const line of lines) {
    const found = LIST_LINE.exec(line);
    if (found && found[1].length <= base.length) {
      close();
      list.append(el("li", {}, ...richWords(found[3])));
    } else inner.push(line);
  }
  close();
  return list;
}

function richTable(lines) {
  const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((words) => words.trim());
  const row = (line, tag) => el("tr", {}, ...cells(line).map((words) => el(tag, {}, ...richWords(words))));
  return el("div", { className: "table-scroll" }, el("table", {}, el("thead", {}, row(lines[0], "th")), el("tbody", {}, ...lines.slice(2).map((line) => row(line, "td")))));
}

function richText(text) {
  const lines = text.split("\n");
  const blocks = [];
  let at = 0;
  const take = (wanted) => {
    const start = at;
    do at += 1; while (at < lines.length && wanted(lines[at]));
    return lines.slice(start, at);
  };
  const special = (index) => LIST_LINE.test(lines[index]) || HEADING_LINE.test(lines[index]) || (lines[index].includes("|") && TABLE_RULE.test(lines[index + 1] || ""));
  while (at < lines.length) {
    const heading = HEADING_LINE.exec(lines[at]);
    if (!lines[at].trim()) at += 1;
    else if (heading) {
      blocks.push(el(`h${Math.min(heading[1].length + 2, 6)}`, {}, ...richWords(heading[2])));
      at += 1;
    } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(lines[at])) {
      blocks.push(el("hr"));
      at += 1;
    } else if (LIST_LINE.test(lines[at])) blocks.push(richList(take((line) => LIST_LINE.test(line) || /^\s+\S/.test(line))));
    else if (special(at)) blocks.push(richTable(take((line) => line.includes("|"))));
    else blocks.push(el("p", {}, ...take(() => lines[at].trim() && !special(at)).flatMap((line, index) => [index ? el("br") : null, ...richWords(line)]).filter((piece) => piece !== null)));
  }
  return blocks;
}

// ---- 页签：创作助手、创作台、分镜工坊、评测中心 ----

const tabs = [...document.querySelectorAll(".tab")];
let cameFrom = ""; // 来创作助手之前在哪一页。他在工坊里看着第 3 镜，切过来说「这一镜太暗」，助手得知道说的是哪儿
function selectTab(chosen) {
  const before = tabs.find((tab) => tab.getAttribute("aria-selected") === "true");
  if (chosen.id === "tab-chat" && before !== chosen) cameFrom = before.id.replace("tab-", "");
  for (const tab of tabs) {
    const selected = tab === chosen;
    tab.tabIndex = selected ? 0 : -1;
    tab.setAttribute("aria-selected", String(selected));
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  // 创作助手占满一屏，自己滚；别的三页在另一个框里。左边「生成设置」那一栏只有创作台用得上
  const chatting = chosen.id === "tab-chat";
  document.body.classList.toggle("at-chat", chatting);
  document.querySelector(".layout").hidden = chatting;
  document.querySelector(".layout").classList.toggle("solo", chosen.id !== "tab-tasks");
}
selectTab(tabs[0]);
for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    const destination = {
      ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0, End: tabs.length - 1,
    }[event.key];
    if (destination === undefined) return;
    event.preventDefault();
    tabs[destination].focus();
    tabs[destination].click();
  });
}
