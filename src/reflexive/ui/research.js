// The results of the researcher: one file of numbers, drawn flat. Made by `python -m reflexive.research.report`.

import { Chart, LineChart, legend, ticks } from "./charts.js";
import { h, lines, mean, percent, plain, signed, svg, table } from "./dom.js";

const WHO = {
  learner: ["the model", "var(--learning)"],
  "small reader": ["small reader, by hand", "var(--frozen)"],
  "first line": ["clearest in the notes", "var(--accent)"],
  "full search": ["all 209 laws tried", "var(--search)"],
  "fixed list": ["fixed list", "var(--dim)"],
  "30 tries by lot": ["30 laws tried, by lot", "var(--dim)"],
  hindsight: ["hindsight", "var(--dim)"],
  "house model": ["one regression for all coins", "var(--dim)"],
  "own regression": ["a regression of their own", "var(--ink)"],
};
const name = (who) => WHO[who][0];
const error = (value, spread) => `${signed(value)} ± ${plain(spread)}`;

/** One row per method: a dot, its error as a line through it, and the number. `from` is the value of somebody who knows nothing. */
class Ranges extends Chart {
  constructor(props) {
    super({ height: props.rows.length * 34 + 26, ...props });
    Object.assign(this, { rows: props.rows, digits: props.digits, from: props.from ?? 0 });
  }

  draw() {
    const { width, rows, from } = this;
    const [start, end] = [Math.min(170, width * 0.42), width - 64];
    const ends = rows.flatMap(({ value, spread = 0 }) => [value - spread, value + spread]);
    const [low, high] = [Math.min(from, ...ends), Math.max(...ends)];
    const sx = (v) => start + ((v - low) / (high - low || 1)) * (end - start);
    const bottom = rows.length * 34;
    this.stops = rows.map((row, k) => ({ ...row, x: sx(row.value), y: (k + 0.5) * 34 }));
    this.paint([
      ...ticks(low, high, width > 520 ? 5 : 3).flatMap((v) => [
        svg("line", { class: v === from ? "zero" : "grid", x1: sx(v), x2: sx(v), y1: 0, y2: bottom }),
        svg("text", { x: sx(v), y: bottom + 18, "text-anchor": "middle" }, this.tick(v, high - low)),
      ]),
      ...this.stops.flatMap(({ who, value, spread, x, y }) => [
        svg("text", { class: who === "learner" ? "strong" : null, x: 0, y: y + 4 }, name(who)),
        spread && svg("line", { class: "range", style: { "--key": WHO[who][1] }, x1: sx(value - spread), x2: sx(value + spread), y1: y, y2: y }),
        svg("circle", { class: "dot", r: 5, cx: x, cy: y, fill: WHO[who][1] }),
        svg("text", { class: "value", x: width, y: y + 4, "text-anchor": "end" }, this.format(value)),
      ]).filter(Boolean),
    ]);
  }

  format(value) {
    return plain(value, 2);
  }

  withError(value, spread) {
    return error(value, spread);
  }

  tick(value, span) {
    return plain(value, span > 8 ? 0 : 1);
  }

  highlight({ x, y }) {
    return [svg("circle", { class: "ring", cx: x, cy: y, r: 9 })];
  }

  describe({ who, value, spread, runs }) {
    return lines(name(who), spread ? this.withError(value, spread) : this.format(value), runs?.length > 1 && `each run: ${runs.map((v) => this.format(v)).join(", ")}`);
  }
}

class Gains extends Ranges {
  format(value) {
    return signed(value, this.digits ?? 2);
  }
}

class Shares extends Ranges {
  format(value) {
    return percent(value);
  }

  withError(value, spread) {
    return `${percent(value)} ± ${plain(spread * 100, 1)}`;
  }

  tick(value) {
    return percent(value);
  }
}

const section = (id, title, says, ...rest) => h("section", { id, "aria-labelledby": `${id}-title` }, h("h2", { id: `${id}-title` }, title), h("p", null, says), ...rest);
const numbers = (heads, rows, label = "Show the numbers") => h("details", null, h("summary", null, label), h("div", { class: "scroll" }, table(heads, rows)));

function question({ questions }) {
  let at = 3;
  const [notes, answers, where] = [h("pre", { class: "talk" }), h("div"), h("span", { role: "status" })];
  const show = (step) => {
    at = (at + step + questions.length) % questions.length;
    const { notes: text, answers: rows, planted, known } = questions[at];
    notes.textContent = text;
    where.textContent = `${at + 1} of ${questions.length}${planted.length ? ", one law hidden" : `, ${known.length} ${known.length === 1 ? "law" : "laws"} known`}`;
    const best = Math.max(...rows.map(({ pays }) => pays));
    answers.replaceChildren(
      h("table", null,
        h("thead", null, h("tr", null, ["Answer", "What it means", "How likely", "Pays later"].map((head, k) => h("th", { scope: "col", class: k > 1 ? "number" : null }, head)))),
        h("tbody", null, rows.map(({ reply, law, share, pays }) => h("tr", { class: pays === best ? "best" : null },
          h("td", null, reply), h("td", null, law),
          h("td", { class: "number" }, h("div", { class: "share" }, percent(share), h("span", { class: "meter" }, h("i", { style: { transform: `scaleX(${share})` } })))),
          h("td", { class: "number" }, signed(pays, 1)))))),
      h("p", { class: "quiet" }, planted.length ? `Somebody hid this law in the prices: ${planted[0][0]}, strength ${signed(planted[0][1], 1)}.` : "Real prices, nothing added."),
    );
  };
  show(0);
  return section("question", "One question", "Four months of one coin, without its name or a date. Every quantity has a letter that is drawn anew each time, so the model has to read.",
    h("div", { class: "pick" },
      h("button", { type: "button", class: "button", onclick: () => show(-1) }, "Previous"),
      h("button", { type: "button", class: "button", onclick: () => show(1) }, "Next"), where),
    h("div", { class: "two reading" }, notes, h("div", null, h("h3", null, "Its likeliest answers, and the best one in hindsight"), answers)));
}

function gate({ runs, references }) {
  const colors = ["var(--learning)", "var(--accent)", "var(--ink)"];
  const last = runs[0].scores.at(-1)[0];
  const flat = (key) => [[0, references[key]], [last, references[key]]];
  const chart = new LineChart({ height: 300, names: 150, label: "Score at the gate by training step", format: (v) => plain(v, 2) });
  chart.update({
    series: runs.map(({ seed, scores }, k) => ({ name: `run ${seed}`, color: colors[k % 3], points: scores.map(([step, score]) => [step, score]) })),
    references: [["first line", "clearest in the notes"], ["fixed list", "fixed list"], ["full search", "all laws tried"]].map(([who, says]) => ({ name: says, points: flat(who) })),
  });
  const gates = runs.flatMap((run) => run.gates);
  return section("gate", "The gate",
    "Every 80 steps the model answers the same questions about coins and months that no lesson has shown. 1 would be the best law every time. To pass it has to beat the better one of two simple rules.",
    chart.node,
    h("p", { class: "quiet" }, `${gates.filter(({ passed }) => passed).length} of ${gates.length} looks ended in a promotion. What it earns more than the rule is small, and the gate wants to be sure. Without a promotion the last state took the exam.`),
    numbers(["Run", "Step", "Score", "Hidden laws found", "Silent on shuffled prices", "Gate"],
      runs.flatMap(({ seed, scores, gates }) => scores.slice(1).map(([step, score, hidden, silent]) => {
        const { passed, checks } = gates.find((g) => g.step === step);
        return [`run ${seed}`, String(step), signed(score, 3), percent(hidden), percent(silent), passed ? "promoted" : `refused: ${checks.filter((c) => !c.passed).map((c) => c.name).join(", ")}`];
      })), "Show every gate"));
}

function exam({ real, no_names: unnamed, lasting }) {
  const others = ["small reader", "first line", "fixed list", "full search"];
  const rows = others.map((who) => real.find((r) => r.who === who)).map((r) => ({ who: r.who, value: r.behind, spread: r.behind_error, runs: r.behind_runs }));
  const tells = new Shares({ from: 0.5, label: "How often a method points at the law that lasts", rows: lasting.real.map(({ who, value, error: spread, runs }) => ({ who, value, spread, runs })) });
  const { behind, behind_error } = unnamed.find((r) => r.who === "learner");
  const points = (who) => percent(lasting.real.find((r) => r.who === who).value);
  return section("exam", "The exam",
    "Coins that were never shown, from June 2025 to November 2026. A law pays what it explains in the four months after, in nats per 1,000 hours, less 1 for having it.",
    h("div", { class: "two" },
      h("div", null, h("h3", null, "What the model's law pays more than theirs"), new Gains({ rows, label: "How much more the law that the model names pays, by other method" }).node),
      h("div", null, h("h3", null, "Two laws look true on the past, one will last. Who points at it?"), tells.node)),
    h("p", { class: "quiet" }, `The model points at the law that lasts in ${points("learner")}, the past itself in ${points("full search")}. So it has learned which laws last. But a fixed list, which reads nothing, does it in ${points("fixed list")}.`),
    h("p", { class: "quiet" }, `When everything that it reads has an invented name, its law pays ${plain(behind)} ± ${plain(behind_error)} less.`),
    numbers(["Laws known before", "0", "1", "2", "3", "4", "5", "6", "7", "All"], real.map(({ who, by_step, pays }) => [name(who), ...by_step.map((v) => plain(v, 1)), plain(pays, 1)]), "Show what each next law pays"));
}

/** Each method works alone until it says none. What it finds counts on top of what one regression knows already. */
function house({ alone }) {
  const shown = ["learner", "small reader", "first line", "fixed list", "full search", "own regression"];
  const regressions = ["house model", "own regression"];
  const chart = (part, label) => new Gains({ digits: 1, label, rows: alone[part].filter(({ who }) => shown.includes(who)).map((r) => ({ who: r.who, value: r.net, spread: r.error, runs: r.runs })) }).node;
  const markets = { exam: "Coins it never saw", shares: "Shares, metals, energy and funds", "coins, same months": "Coins in the same months as the shares" };
  const row = (part, { who, laws, explains, net }) => {
    const after = alone[`${part}, house`].find((r) => r.who === who);
    const count = (r, value) => (regressions.includes(r.who) ? "" : plain(value, 1));
    return [`${markets[part]}: ${name(who)}`, count({ who }, laws), plain(explains, 1), count({ who }, net), ...(after ? [count(after, after.laws), plain(after.explains, 1), signed(after.net, 1)] : ["", "", ""])];
  };
  const regression = (part) => plain(alone[part].find((r) => r.who === "house model").explains, 0);
  return section("house", "Where one regression ends",
    `One regression for all coins explains ${regression("exam")} of a new coin, more than any researcher finds in four months of it. So research has to start where it ends, and each method works alone until it says none.`,
    h("div", { class: "two" },
      h("div", null, h("h3", null, markets.exam), chart("exam, house", "What each method adds on coins")),
      h("div", null, h("h3", null, markets.shares), chart("shares, house", "What each method adds on shares, metals, energy and funds"))),
    h("p", { class: "quiet" }, "On coins nothing is left, and who searches finds luck. Shares and metals have been traded around the clock only since 2026, and no lesson has shown one. Much is left there, but a regression made from their own four months finds more of it than anybody who names laws."),
    numbers(["", "Laws", "Explain", "Net", "After it: laws", "add", "net"], Object.keys(markets).flatMap((part) => alone[part].map((r) => row(part, r))), "Show all markets and methods, with the regression and without it"));
}

function hidden({ hidden: kinds, earned, strengths, silent }) {
  const shown = ["learner", "small reader", "first line", "full search"];
  // Of what the best law pays when a strong one is hidden. For a clock there is no span to choose, and everybody finds it
  const pays = (who) => ["turnover", "new column"].flatMap((kind) => earned[kind][who].slice(-2)).reduce((a, b) => a + b);
  const share = (who) => percent(pays(who) / pays("hindsight"));
  const titles = { clock: "A law about the clock", turnover: "A law about turnover", "new column": "A law about a column it never saw" };
  return section("hidden", "Laws that somebody hid",
    "One regression is known and nothing is left to find. Then a law is put into the real prices. This is the only way to know that there was something.",
    legend(...shown.map((who) => [name(who), "line", WHO[who][1]])),
    h("div", { class: "three" }, Object.entries(kinds).map(([kind, found]) => {
      const points = (who) => strengths.map((s, k) => [Math.round(s * 100), mean(found[who][k])]);
      const chart = new LineChart({ height: 210, x: "Strength", label: `${titles[kind]}: how often the right quantity is named, by strength`, format: (v) => percent(v), says: (s) => `strength ${s / 100}`, stepped: false });
      chart.update({ series: shown.map((who) => ({ name: name(who), color: WHO[who][1], points: points(who) })), cover: [0, 1] });
      return h("div", null, h("h3", null, titles[kind]), chart.node);
    })),
    h("p", { class: "quiet" }, "How often the right quantity is named. Strength 30 makes moves 35% larger when the law reads one. At 0 nothing is hidden, so what is named there is a false alarm."),
    h("p", { class: "quiet" }, `The right quantity is not yet the right law. When a strong law about turnover or a new column is hidden, what the model names pays ${share("learner")} of the best law. The law that stands out most in the notes pays ${share("first line")}.`),
    h("div", { class: "two" },
      h("div", null, h("h3", null, "Says none when prices are shuffled"),
        new Shares({ label: "How often a method names no law on shuffled prices", rows: ["learner", "small reader", "first line", "fixed list", "full search"].map((who) => ({ who, value: mean(silent[who]), runs: silent[who] })) }).node)));
}

function limits({ moments }) {
  return h("section", { id: "limits", "aria-labelledby": "limits-title" }, h("h2", { id: "limits-title" }, "What this does not show"),
    h("ul", { class: "limits" }, [
      "It earns no money. The model learns how large moves will be, not where they go.",
      "It is not the better tool. An ordinary regression explains more, on coins and on shares.",
      "It sees that there is something, but not where: it takes the first line of the notes, where the clearest one stands. In another order it names the wrong one.",
      "It names laws from a list and invents none. The hidden laws come from the same list.",
      `Coins move together, so the exam has ${moments} observations that are really apart, and the shares have one.`,
    ].map((text) => h("li", null, text))));
}

async function open() {
  const notice = document.getElementById("notice");
  try {
    const answer = await fetch("recorded/research.json");
    if (!answer.ok) throw new Error("There are no results yet. Run `reflexive research`, then `python -m reflexive.research.report`.");
    const data = await answer.json();
    const { runs, laws } = data;
    notice.replaceWith(
      h("div", { class: "opening" }, h("h1", null, "A model that learns to research"),
        h("p", null, `It reads what is known about a real market and names the next law, one of ${laws}. Later months decide what the law is worth. ${["One run", "Two runs", "Three runs"][runs.length - 1] ?? `${runs.length} runs`} of a language model with 0.6 billion numbers, on a laptop.`)),
      question(data), gate(data), exam(data), house(data), hidden(data), limits(data));
  } catch (reason) {
    notice.textContent = reason.message;
    notice.classList.add("error");
  }
}

open();
