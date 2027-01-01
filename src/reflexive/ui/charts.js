import { h, lines, minus, percent, signed, svg, table } from "./dom.js";

const LEFT = 42; // room for the numbers of the axis

export function ticks(low, high, count, least = 0) {
  const raw = Math.max((high - low) / count, least);
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * base).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + 1e-9; v += step) out.push(Math.abs(v) < 1e-9 ? 0 : v);
  return out;
}

/** Running average over the last `n` points, so that a noisy curve shows its course. */
function average(points, n) {
  let sum = 0;
  return points.map(([x, y], i) => {
    sum += y - (i >= n ? points[i - n][1] : 0);
    return [x, sum / Math.min(n, i + 1)];
  });
}

/**
 * A figure that fills the width it gets and is drawn again when that changes, so text and lines keep
 * their size. A subclass draws, sets `stops` (what the pointer and the arrow keys can visit) and says
 * what is there.
 */
export class Chart {
  constructor({ height, label, onPick = null }) {
    Object.assign(this, { height, onPick, stops: [], at: -1 });
    this.picture = svg("svg", { role: "img", "aria-label": label, tabindex: 0 });
    this.tip = h("div", { class: "tip", hidden: true });
    this.node = h("figure", { class: onPick ? "chart picks" : "chart" }, this.picture, this.tip);
    new ResizeObserver(([{ contentRect }]) => {
      const width = Math.round(contentRect.width);
      if (!width || width === this.width) return;
      this.width = width;
      this.draw();
    }).observe(this.node);
    const on = (name, act) => this.picture.addEventListener(name, act);
    on("pointermove", (event) => this.visit(this.nearest(event)));
    on("pointerleave", () => this.visit(-1));
    on("blur", () => this.visit(-1));
    on("click", (event) => this.pick(this.nearest(event)));
    on("keydown", (event) => {
      if (event.key === "Enter") return this.pick(this.at);
      const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!move || !this.stops.length) return;
      event.preventDefault();
      event.stopPropagation();
      const from = this.at < 0 && move < 0 ? this.stops.length : this.at;
      this.visit(Math.min(this.stops.length - 1, Math.max(0, from + move)));
    });
  }

  nearest({ clientX, clientY }) {
    const box = this.picture.getBoundingClientRect();
    const [px, py] = [clientX - box.left, clientY - box.top];
    const far = ({ x, y = py }) => Math.hypot(x - px, y - py);
    return this.stops.reduce((best, stop, k) => (best < 0 || far(stop) < far(this.stops[best]) ? k : best), -1);
  }

  pick(k) {
    if (this.stops[k]) this.onPick?.(this.stops[k]);
  }

  visit(k) {
    this.at = k;
    const stop = this.stops[k];
    this.tip.hidden = !stop;
    this.mark?.replaceChildren(...(stop ? this.highlight(stop) : []));
    if (!stop) return;
    this.tip.replaceChildren(...this.describe(stop));
    const right = stop.x > this.width / 2;
    this.tip.style.transform = `translate(${stop.x + (right ? -12 : 12)}px, ${stop.y ?? 8}px) translateX(${right ? "-100%" : "0"})`;
  }

  paint(parts) {
    this.mark = svg("g");
    this.picture.setAttribute("viewBox", `0 0 ${this.width} ${this.height}`);
    this.picture.setAttribute("height", this.height);
    this.picture.replaceChildren(...parts, this.mark);
    if (this.at >= 0) this.visit(Math.min(this.at, this.stops.length - 1));
  }

  /** Lines across the picture with their numbers on the left. */
  scale(low, high, sy, format, right = 0) {
    return ticks(low, high, this.height > 120 ? 4 : 2).flatMap((v) => [
      svg("line", { class: v === 0 && low < 0 ? "zero" : "grid", x1: LEFT, x2: this.width - right, y1: sy(v), y2: sy(v) }),
      svg("text", { x: LEFT - 8, y: sy(v) + 4, "text-anchor": "end" }, format(v, 2)),
    ]);
  }
}

/**
 * series: [{ name, color, points: [[x, y], ...], named }], and `named: false` writes no name beside its end
 * references: [{ name, points }], dashed, for example what was possible at that time. `stepped`: such a
 *   value holds until the next one
 * flags: [{ x, name }], moments with a name, such as a promotion
 * hidden: from this value on, the axis lies in the future
 * cover: values that the scale has to include, so that charts side by side can share one
 * across: what to write under a place of the lower axis
 */
export class LineChart extends Chart {
  constructor({ format = signed, x = "Step", says = (at) => `${x} ${at}`, names = 0, smooth = 1, area = false, stepped = true, numbers = true, across = String, onPick, ...rest }) {
    super({ ...rest, onPick: onPick && (({ value }) => onPick(value)) });
    Object.assign(this, { format, name: x, says, names, smooth, area, stepped, across });
    if (!numbers) return;
    this.numbers = h("details", null, h("summary", null, "Show the numbers"), h("div", { class: "scroll" }));
    this.numbers.addEventListener("toggle", () => this.list());
    this.node.append(this.numbers);
  }

  update(data) {
    Object.assign(this, { references: [], flags: [], range: null, hidden: null, cover: [], ...data });
    this.draw();
    this.list();
  }

  draw() {
    const { width, height, series, references, flags, cover } = this;
    if (!width || !series) return;
    const tall = height > 120;
    const xs = [...new Set(series.flatMap((s) => s.points.map(([x]) => x)))].sort((a, b) => a - b);
    const ys = [...cover, ...[...series, ...references].flatMap((s) => s.points.map(([, y]) => y))];
    if (this.area) ys.push(0);
    const pad = (Math.max(...ys) - Math.min(...ys) || 0.1) * 0.08;
    const [low, high] = [Math.min(...ys) - pad, Math.max(...ys) + pad];
    const [first, last] = this.range ?? [xs[0], Math.max(xs.at(-1), xs[0] + 1)];
    const top = flags.length || cover.length ? 24 : 10;
    const bottom = height - (tall ? 24 : 8);
    const right = this.names || 8;
    const sx = (x) => LEFT + ((x - first) / (last - first)) * (width - LEFT - right);
    const sy = (y) => top + (1 - (y - low) / (high - low)) * (bottom - top);
    Object.assign(this, { sx, sy, top, bottom, last });
    this.stops = xs.map((value) => ({ x: sx(value), value }));

    const parts = this.scale(low, high, sy, this.format, right);
    const marks = ticks(first, last, Math.min(8, width / 80), 1);
    if (tall) parts.push(...marks.map((x) => svg("text", { x: sx(x), y: height - 4, "text-anchor": "middle" }, minus(this.across(x)))));
    if (this.hidden !== null) {
      const from = sx(this.hidden);
      parts.push(svg("rect", { class: "hidden-part", x: from, y: top, width: width - right - from, height: bottom - top }));
    }
    // "promoted, market 2", "market 2" or "2": the longest form that fits everywhere. Names stand on the right of
    // their line (1), the last one also on the left (-1), when the picture ends there. 0: no room
    const forms = [(name) => name, (name) => name.split(", ").at(-1), (name) => name.replace(/\D+/, "")];
    const ends = (form, k) => sx(flags[k].x) + form(flags[k].name).length * 6 + 12;
    const side = (form, k) => {
      if (ends(form, k) < (flags[k + 1] ? sx(flags[k + 1].x) : width)) return 1;
      const free = 2 * sx(flags[k].x) - ends(form, k) > (k ? ends(form, k - 1) : LEFT);
      return k === flags.length - 1 && free ? -1 : 0;
    };
    const short = forms.find((form) => flags.every((_, k) => side(form, k))) ?? forms.at(-1);
    flags.forEach(({ x, name }, k) => {
      const where = side(short, k);
      parts.push(
        svg("line", { class: "flag", x1: sx(x), x2: sx(x), y1: 4, y2: bottom }),
        svg("text", { x: sx(x) + 6 * where, y: 13, "text-anchor": where < 0 ? "end" : null }, where ? short(name) : ""),
      );
    });
    const path = (points) => `M${points.map(([x, y]) => `${sx(x)} ${sy(y)}`).join("L")}`;
    for (const { points } of references) parts.push(svg("path", { class: "reference", d: this.stepped ? this.steps(points) : path(points) }));
    for (const { color, points } of series) {
      const drawn = this.smooth > 1 ? average(points, this.smooth) : points;
      if (this.area) parts.push(svg("path", { class: "area", fill: color, d: `${path(drawn)}L${sx(drawn.at(-1)[0])} ${sy(0)}L${sx(drawn[0][0])} ${sy(0)}Z` }));
      if (drawn !== points) parts.push(svg("path", { class: "raw", stroke: color, d: path(points) }));
      parts.push(svg("path", { class: "line", stroke: color, d: path(drawn) }));
      const [x, y] = drawn.at(-1);
      parts.push(svg("circle", { class: "dot", r: 4.5, cx: sx(x), cy: sy(y), fill: color }));
    }
    if (this.names) parts.push(...this.nameLines(width - right + 12));
    this.paint(parts);
  }

  /** Every line's name beside its end, moved apart where two lines end close together. */
  nameLines(x) {
    const gap = 16;
    const labels = [...this.series.filter(({ named = true }) => named), ...this.references]
      .map((line) => ({ name: line.name, strong: this.series.includes(line), y: this.sy(line.points.at(-1)[1]) + 4 }))
      .sort((a, b) => a.y - b.y);
    for (let k = 1; k < labels.length; k++) labels[k].y = Math.max(labels[k].y, labels[k - 1].y + gap);
    let floor = this.bottom + 4;
    for (const label of labels.toReversed()) {
      label.y = Math.min(label.y, floor);
      floor = label.y - gap;
    }
    return labels.map(({ name, strong, y }) => svg("text", { class: strong ? "strong" : null, x, y }, name));
  }

  steps(points) {
    return points
      .map(([x, y], i) => `${i ? "L" : "M"}${this.sx(x)} ${this.sy(y)}H${this.sx(points[i + 1]?.[0] ?? this.last)}`)
      .join("");
  }

  /** Every line's value at x: [name, value, colour]. A dashed line keeps its value until its next step. */
  values(x) {
    return [
      ...this.series.map(({ name, color, points }) => [name, points.findLast(([at]) => at === x)?.[1], color]),
      ...this.references.map(({ name, points }) => [name, points.findLast(([from]) => from <= x)?.[1]]),
    ];
  }

  highlight({ x, value }) {
    return [
      svg("line", { class: "cross", x1: x, x2: x, y1: this.top, y2: this.bottom }),
      ...this.values(value)
        .filter(([, y, color]) => color && y !== undefined)
        .map(([, y, color]) => svg("circle", { class: "dot", r: 4.5, cx: x, cy: this.sy(y), fill: color })),
    ];
  }

  describe({ value }) {
    const rows = this.values(value).filter(([, y]) => y !== undefined);
    return [h("span", null, this.says(value)), h("dl", null, rows.flatMap(([name, y]) => [h("dt", null, this.format(y, 3)), h("dd", null, name)]))];
  }

  list() {
    if (!this.numbers?.open || !this.series) return;
    this.numbers.lastChild.replaceChildren(
      table(
        [this.name, ...[...this.series, ...this.references].map(({ name }) => name)],
        this.stops.map(({ value }) => [String(value), ...this.values(value).map(([, y]) => (y === undefined ? "" : this.format(y, 3)))]),
      ),
    );
  }
}

/** One bar per item, from zero. `of` puts an outline around it: what was possible there.
 *  bars: [{ value, of, name, says: [strong, ...] }] */
export class BarChart extends Chart {
  constructor({ format = signed, ...rest }) {
    super(rest);
    this.format = format;
  }

  update({ bars, range }) {
    Object.assign(this, { bars, range });
    this.draw();
  }

  draw() {
    const { width, height, bars } = this;
    if (!width || !bars) return;
    const [low, high] = this.range;
    const bottom = height - (bars.some(({ name }) => name) ? 22 : 6);
    const sy = (v) => 8 + (1 - (v - low) / (high - low)) * (bottom - 8);
    const slot = (width - LEFT) / bars.length;
    const thick = Math.max(1.5, Math.min(24, slot - 2));
    this.slot = slot;
    this.stops = bars.map((bar, k) => ({ ...bar, x: LEFT + (k + 0.5) * slot }));
    const box = (x, value, kind) =>
      svg("rect", { class: kind, x: x - thick / 2, y: Math.min(sy(value), sy(0)), width: thick, height: Math.max(1.5, Math.abs(sy(value) - sy(0))), rx: 1.5 });
    this.paint([
      ...this.scale(low, high, sy, this.format),
      ...this.stops.flatMap(({ x, value, of, name }) => [
        of > 0 && box(x, of, "possible"),
        value !== undefined && box(x, value, Math.abs(value) < 0.005 ? "nothing" : value < 0 ? "lost" : "earned"),
        name && svg("text", { x, y: height - 4, "text-anchor": "middle" }, name),
      ]).filter(Boolean),
    ]);
  }

  highlight({ x }) {
    return [svg("rect", { class: "column", x: x - this.slot / 2, y: 4, width: this.slot, height: this.height - 8, rx: 2 })];
  }

  describe({ says }) {
    return lines(...says);
  }
}

/**
 * Answers on one reward axis, a row per window. Equal answers share a dot that shows how many they are.
 * rows: [{ name, mean, dots: [{ value, count, kind: "more" | "less" | "failed", says }] }]
 */
export class DotPlot extends Chart {
  update({ rows, picked }) {
    this.row = Math.max(30, Math.min(52, 260 / rows.length));
    Object.assign(this, { rows, picked, height: rows.length * this.row + 24 });
    this.draw();
  }

  draw() {
    const { width, rows, picked, row: tall } = this;
    if (!width || !rows) return;
    const values = rows.flatMap((row) => row.dots.map(({ value }) => value));
    const [low, high] = [Math.min(-0.25, ...values), Math.max(0.25, ...values)];
    const [start, end] = [120, width - 20];
    const sx = (v) => start + ((v - low) / (high - low)) * (end - start);
    const bottom = rows.length * tall;
    this.stops = rows.flatMap(({ dots }, row) => dots.map((dot) => ({ ...dot, row, x: sx(dot.value), y: (row + 0.5) * tall })));
    this.paint([
      svg("rect", { class: "picked", x: 0, y: picked * tall, width, height: tall, rx: 4 }),
      ...ticks(low, high, width > 520 ? 6 : 4).flatMap((v) => [
        svg("line", { class: v === 0 ? "zero" : "grid", x1: sx(v), x2: sx(v), y1: 0, y2: bottom }),
        svg("text", { x: sx(v), y: bottom + 18, "text-anchor": "middle" }, signed(v)),
      ]),
      ...rows.flatMap(({ name, mean }, k) => [
        svg("text", { class: k === picked ? "strong" : null, x: 10, y: (k + 0.5) * tall + 4 }, name),
        mean !== null && svg("line", { class: "mean", x1: sx(mean), x2: sx(mean), y1: k * tall + 5, y2: (k + 1) * tall - 5 }),
      ]).filter(Boolean),
      ...this.stops.flatMap((stop) => this.dot(stop)),
    ]);
  }

  dot({ x, y, count, kind }) {
    return [
      svg("circle", { class: `answer ${kind}`, cx: x, cy: y, r: 4.5 + 1.7 * Math.sqrt(count - 1) }),
      count > 1 && svg("text", { class: `count ${kind}`, x, y: y + 3.5, "text-anchor": "middle" }, String(count)),
    ].filter(Boolean);
  }

  highlight({ x, y, count }) {
    return [svg("circle", { class: "ring", cx: x, cy: y, r: 8 + 1.7 * Math.sqrt(count - 1) })];
  }

  describe({ says }) {
    return lines(...says);
  }
}

/** entries: [[name, kind, colour]], where the kind is the shape of the mark in the chart. */
export function legend(...entries) {
  return h("div", { class: "legend" }, entries.map(([name, kind, color]) =>
    h("span", null, h("i", { class: kind, style: color && { "--key": color } }), name)));
}

/** The price of a window in small. Its scale uses only what is shown, so it gives nothing away. */
export function spark({ path, ahead }, revealed) {
  const [all, seen] = [path.length + ahead.length - 1, revealed ? [...path, ...ahead] : path];
  const low = Math.min(...seen);
  const span = Math.max(...seen) - low || 1;
  const line = (prices, from) => `M${prices.map((p, k) => `${((k + from) / all) * 100} ${37 - ((p - low) / span) * 34}`).join("L")}`;
  const now = path.length - 1;
  return svg("svg", { class: "spark", viewBox: "0 0 100 40", preserveAspectRatio: "none", "aria-hidden": "true" },
    svg("rect", { class: "hidden-part", x: (now / all) * 100, y: 0, width: 100 - (now / all) * 100, height: 40 }),
    svg("path", { class: "line", stroke: "var(--learning)", d: line(path, 0) }),
    revealed && svg("path", { class: "line", stroke: "var(--ink)", d: line([path[now], ...ahead], now) }));
}

/** One number per order of the list: a block of columns per strategy, a row per lookback, and staying out at the end.
 *  `both`: numbers below zero have a colour of their own. `full`: from this size on a number has the full colour, so windows can be compared.
 *  `columns`: what to write over a column of one size. */
export function board(orders, values, { marked, both = false, full, format, columns = String }) {
  const strategies = [...new Set(orders.map(({ strategy }) => strategy))].filter((name) => name !== "flat");
  const [lookbacks, sizes] = ["lookback", "size"].map((word) => [...new Set(orders.filter((o) => o.strategy !== "flat").map((o) => o[word]))]);
  const cell = (k, props) => {
    const value = values?.[k];
    const share = value === undefined ? 0 : Math.min(1, Math.abs(value) / full);
    return h("td", {
      ...props,
      class: k === marked ? "right" : null,
      style: {
        background: `color-mix(in oklab, var(${both && value < 0 ? "--loss" : "--learning"}) ${Math.round(share * 100)}%, var(--raised))`,
        color: share > 0.73 && !(both && value < 0) ? "var(--bg)" : share > 0.02 ? "var(--ink)" : "var(--dim)",
      },
    }, value === undefined ? "" : format(value));
  };
  const find = (strategy, lookback, size) => orders.findIndex((o) => o.strategy === strategy && o.lookback === lookback && o.size === size);
  return h("table", { class: "matrix board" },
    h("colgroup", null, h("col")), ...strategies.map(() => h("colgroup", { span: sizes.length })), h("colgroup", null, h("col")),
    h("thead", null,
      h("tr", null, h("td"), strategies.map((name) => h("th", { scope: "colgroup", colspan: sizes.length }, name)), h("th", { scope: "col", rowspan: 2 }, "stay out")),
      h("tr", null, h("th", { scope: "col" }, "lookback"), strategies.flatMap(() => sizes.map((size) => h("th", { scope: "col" }, columns(size)))))),
    h("tbody", null, lookbacks.map((lookback, row) => h("tr", null,
      h("th", { scope: "row" }, String(lookback)),
      strategies.flatMap((name) => sizes.map((size) => cell(find(name, lookback, size)))),
      row ? null : cell(orders.length - 1, { rowspan: lookbacks.length })))));
}

/** Which strategy was chosen in which market state. The darker cell is the rarer choice. */
export function matrix(counts, rows, columns) {
  return h("table", { class: "matrix" },
    h("thead", null, h("tr", null, h("td"), columns.map((name) => h("th", { scope: "col" }, name)))),
    h("tbody", null, counts.map((row, i) => {
      const total = row.reduce((a, b) => a + b, 0);
      return h("tr", null, h("th", { scope: "row" }, rows[i]), row.map((n, k) => {
        const share = total ? n / total : 0;
        return h("td", { class: rows.length > 1 && i === k ? "right" : null, style: shade(share) }, String(n));
      }));
    })));
}

/** Shares by two facts, as shades with their numbers. `null` where nothing was counted. */
const heat = (shares, rows, columns) =>
  h("table", { class: "matrix heat" },
    h("thead", null, h("tr", null, h("td"), columns.map((name) => h("th", { scope: "col" }, name)))),
    h("tbody", null, shares.map((row, i) =>
      h("tr", null, h("th", { scope: "row" }, rows[i]), row.map((share) =>
        share === null ? h("td") : h("td", { style: shade(share) }, percent(share)))))));

/** How often a teacher would trade one strategy, and under it how often the model does; see `sideBySide`. */
export const facing = ({ teacher, model, volumes, strengths }) => [
  h("h4", null, "The teacher"), heat(teacher, volumes, strengths),
  h("h4", null, "The model"), heat(model, volumes, strengths),
];

const shade = (share) => ({
  background: `color-mix(in oklab, var(--learning) ${Math.round(share * 100)}%, var(--raised))`,
  color: share > 0.73 ? "var(--bg)" : share ? "var(--ink)" : "var(--dim)",
});
