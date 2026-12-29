// Small helpers. Text always goes in as text, never as HTML: it may come from a model.

const given = (child) => child !== null && child !== undefined && child !== false;

function fill(node, props, children) {
  for (const [key, value] of Object.entries(props ?? {})) {
    if (!given(value)) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") for (const [name, v] of Object.entries(value)) node.style.setProperty(name, v);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat(2).filter(given));
  return node;
}

export const h = (tag, props, ...children) => fill(document.createElement(tag), props, children);
export const svg = (tag, props, ...children) =>
  fill(document.createElementNS("http://www.w3.org/2000/svg", tag), props, children);

/** Changes a text only when it is another one, so that nothing is selected or read out again for nothing. */
export function say(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

/** A strong first line and the lines under it, for tooltips. */
export const lines = (strong, ...rest) => [h("b", null, strong), ...rest.filter(given).map((text) => h("span", null, text))];

/** A table. The first `left` columns hold words, the others numbers. A row is a list of cells, or
 *  `{ cells, pick, selected }` when it can be chosen. */
export function table(heads, rows, left = 1) {
  const side = (k) => (k < left ? null : "number");
  return h("table", null,
    heads && h("thead", null, h("tr", null, heads.map((head, k) => h("th", { scope: "col", class: side(k) }, head)))),
    h("tbody", null, rows.filter(given).map((row) => {
      const { cells = row, pick, selected } = row;
      return h("tr", { onclick: pick, "data-pick": Boolean(pick), "aria-selected": selected === undefined ? null : String(selected) },
        cells.map((cell, k) => h("td", { class: side(k) }, pick && !k ? h("button", { type: "button" }, cell) : cell)));
    })));
}

/** A part of the page that is built again only when what it shows has changed. Focus stays where it was. */
export function part(props) {
  const node = h("div", props);
  let known = [];
  const controls = () => [...node.querySelectorAll("button, summary")];
  return {
    node,
    show(facts, build) {
      if (facts.length === known.length && facts.every((fact, k) => fact === known[k])) return;
      known = facts;
      const focused = controls().indexOf(document.activeElement);
      node.replaceChildren(...[build()].flat(2).filter(given));
      if (focused >= 0) controls()[focused]?.focus({ preventScroll: true });
    },
  };
}

const known = (n) => n !== null && n !== undefined && !Number.isNaN(n);

/** +0.31, −0.05, or n/a where there is no number. */
export function signed(n, digits = 2) {
  if (!known(n)) return "n/a";
  const text = Math.abs(n).toFixed(digits);
  return Number(text) === 0 ? text : (n < 0 ? "−" : "+") + text;
}
/** A real minus sign in front of the numbers of a text. */
export const minus = (text) => text.replace(/-(?=\d)/g, "−");
export const plain = (n, digits = 2) => (known(n) ? minus(n.toFixed(digits)) : "n/a");
export const percent = (n) => (known(n) ? minus(`${Math.round(n * 100)}%`) : "n/a");
export const whole = (n) => (known(n) ? Math.round(n).toLocaleString("en-US") : "n/a");
export const mean = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;

export function orderText(order) {
  if (!order) return "no order";
  return order.strategy === "flat" ? "flat, stay out" : `${order.strategy} ${order.lookback}, size ${order.size}`;
}
