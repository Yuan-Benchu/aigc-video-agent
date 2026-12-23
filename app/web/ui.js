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

// 右边的页签：创作台、分镜工坊、评测中心。
const tabs = [...document.querySelectorAll(".tab")];
function selectTab(chosen) {
  for (const tab of tabs) {
    const selected = tab === chosen;
    tab.tabIndex = selected ? 0 : -1;
    tab.setAttribute("aria-selected", String(selected));
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  // 分镜工作流自己有一整套表单，左边「新建任务」那一栏用不上，收起来把宽度让给它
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
