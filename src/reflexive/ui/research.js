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
};
const name = (who) => WHO[who][0];
const error = (value, spread) => `${signed(value)} ± ${plain(spread)}`;

/** One row per method: a dot, its error as a line through it, and the number. */
class Ranges extends Chart {
  constructor(props) {
    super({ height: props.rows.length * 34 + 26, ...props });
    this.rows = props.rows;
  }

  draw() {
    const { width, rows } = this;
    const [start, end] = [Math.min(170, width * 0.42), width - 64];
    const ends = rows.flatMap(({ value, spread = 0 }) => [value - spread, value + spread]);
    const [low, high] = [Math.min(0, ...ends), Math.max(...ends)];
    const sx = (v) => start + ((v - low) / (high - low || 1)) * (end - start);
    const bottom = rows.length * 34;
    this.stops = rows.map((row, k) => ({ ...row, x: sx(row.value), y: (k + 0.5) * 34 }));
    this.paint([
      ...ticks(low, high, width > 520 ? 5 : 3).flatMap((v) => [
        svg("line", { class: v ? "grid" : "zero", x1: sx(v), x2: sx(v), y1: 0, y2: bottom }),
        svg("text", { x: sx(v), y: bottom + 18, "text-anchor": "middle" }, this.mark(v, high - low)),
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

  mark(value, span) {
    return plain(value, span > 8 ? 0 : 1);
  }

  highlight({ x, y }) {
    return [svg("circle", { class: "ring", cx: x, cy: y, r: 9 })];
  }

  describe({ who, value, spread, runs }) {
    return lines(name(who), spread ? error(value, spread) : this.format(value), runs?.length > 1 && `each run: ${runs.map((v) => this.format(v)).join(", ")}`);
  }
}

class Shares extends Ranges {
  format(value) {
    return percent(value);
  }

  mark(value) {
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
    const { notes: text, answers: rows, coins, planted, known } = questions[at];
    notes.textContent = text;
    where.textContent = `${at + 1} of ${questions.length}, ${coins.length > 1 ? `${coins.length} coins` : "one coin"}, ${known.length} ${known.length === 1 ? "law" : "laws"} known${planted.length ? ", one law hidden" : ""}`;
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
  return section("question", "One question", "The model sees no coin names and no dates. Every quantity has a letter that is drawn anew each time, so it has to read.",
    h("div", { class: "pick" },
      h("button", { type: "button", class: "button", onclick: () => show(-1) }, "Previous"),
      h("button", { type: "button", class: "button", onclick: () => show(1) }, "Next"), where),
    h("div", { class: "two" }, notes, h("div", null, h("h3", null, "Its likeliest answers, and the best one in hindsight"), answers)));
}

function gate({ runs, references }) {
  const colors = ["var(--learning)", "var(--accent)", "var(--ink)"];
  const last = runs[0].scores.at(-1)[0];
  const flat = (key) => [[0, references[key]], [last, references[key]]];
  const chart = new LineChart({ height: 300, names: 150, label: "Score at the gate by training step", format: (v) => plain(v, 2) });
  chart.update({
    series: runs.map(({ seed, scores }, k) => ({ name: `run ${seed}`, color: colors[k % 3], points: scores.map(([step, score]) => [step, score]) })),
    references: [{ name: "all laws tried", points: flat("full search") }, { name: "fixed list", points: flat("fixed list") }],
  });
  return section("gate", "The gate",
    "Every 80 steps the model answers the same questions about coins and months that no lesson has shown. 1 would be the best law every time.",
    chart.node,
    numbers(["Run", "Step", "Score", "Hidden laws found", "Silent on shuffled prices", "Gate"],
      runs.flatMap(({ seed, scores, gates }) => scores.slice(1).map(([step, score, hidden, silent]) => {
        const { passed, checks } = gates.find((g) => g.step === step);
        return [`run ${seed}`, String(step), signed(score, 3), percent(hidden), percent(silent), passed ? "promoted" : `refused: ${checks.filter((c) => !c.passed).map((c) => c.name).join(", ")}`];
      })), "Show every gate"));
}

function exam({ real, chosen, tries }) {
  const rows = real.map(({ who, late, late_error, runs }) => ({ who, value: late, spread: late_error, runs }));
  const few = new LineChart({ height: 260, names: 150, x: "Laws tried", label: "What the best of a few tried laws pays", format: (v) => plain(v, 1), says: (k) => `${tries[k]} laws tried`, across: (k) => String(tries[k]), stepped: false });
  few.update({
    series: [["learner", "the model chooses"], ["small reader", "small reader chooses"]].map(([who, says]) => ({ name: says, color: WHO[who][1], points: chosen[who].map((v, k) => [k, v]) })),
    references: [["fixed list", "fixed list chooses"], ["chance", "chance chooses"]].map(([who, says]) => ({ name: says, points: chosen[who].map((v, k) => [k, v]) })),
  });
  return section("exam", "The exam",
    "Coins that were never shown, from June 2025 to November 2026. Everybody finds the first law, so this counts the laws after it, in nats per 1,000 hours of a coin.",
    h("div", { class: "two" },
      h("div", null, h("h3", null, "What the next law pays"), new Ranges({ rows, label: "What the named law pays, by method" }).node),
      h("div", null, h("h3", null, "When a few laws may be tried on the past"), few.node)),
    numbers(["Laws known before", "0", "1", "2", "3", "4", "5", "6", "7"], real.map(({ who, by_step }) => [name(who), ...by_step.map((v) => plain(v, 1))]), "Show what each next law pays"));
}

function hidden({ hidden: kinds, strengths, silent }) {
  const shown = ["learner", "small reader", "full search"];
  const titles = { clock: "A law about the clock", turnover: "A law about turnover", "new column": "A law about a column it never saw" };
  return section("hidden", "Laws that somebody hid",
    "A law is put into real prices, then everybody has to find it. This is the only way to know that there was something to find.",
    legend(...shown.map((who) => [name(who), "line", WHO[who][1]]), ["fixed list", "dashes"]),
    h("div", { class: "three" }, Object.entries(kinds).map(([kind, found]) => {
      const points = (who) => strengths.map((s, k) => [Math.round(s * 100), mean(found[who][k])]);
      const chart = new LineChart({ height: 210, x: "Strength", label: `${titles[kind]}: share found by strength`, format: (v) => percent(v), says: (s) => `strength ${s / 100}`, stepped: false });
      chart.update({ series: shown.map((who) => ({ name: name(who), color: WHO[who][1], points: points(who) })), references: [{ name: "fixed list", points: points("fixed list") }], cover: [0, 1] });
      return h("div", null, h("h3", null, titles[kind]), chart.node);
    })),
    h("p", { class: "quiet" }, "Strength 20 makes moves 22% larger when the law reads one. At 0 nothing is hidden, so what is named there is a false alarm."),
    h("div", { class: "two" },
      h("div", null, h("h3", null, "Says none when prices are shuffled"),
        new Shares({ label: "How often a method names no law on shuffled prices", rows: ["learner", "small reader", "30 tries by lot", "full search", "fixed list"].map((who) => ({ who, value: mean(silent[who]), runs: silent[who] })) }).node)));
}

function alone({ alone: parts }) {
  const titles = { exam: "Coins it never saw", shares: "Shares, metals, energy and funds", "coins, same months": "Coins in the same months" };
  return section("alone", "Research alone",
    "From an empty list, each method names one law after the other until it says none. What the list explains in the months after counts, less 1 for every law.",
    h("div", { class: "three" }, Object.entries(parts).map(([part, rows]) => h("div", null, h("h3", null, titles[part]),
      h("div", { class: "scroll" }, table(["", "Laws", "Explains", "Net"], rows.map(({ who, laws, explains, net }) => [name(who), plain(laws, 1), plain(explains, 1), plain(net, 1)])))))),
    h("p", { class: "quiet" }, "The model learned from crypto coins only. Shares and metals have been traded there since 2026, so they are a real market of a kind that it has never met."));
}

function limits({ moments }) {
  return h("section", { id: "limits", "aria-labelledby": "limits-title" }, h("h2", { id: "limits-title" }, "What this does not show"),
    h("ul", { class: "limits" }, [
      "It does not trade and it earns no money. It learns how large moves will be, not where they go.",
      "There are 209 laws to choose from. A computer tries them all in a tenth of a second, so here the full search is the better tool. The model matters where a try takes hours.",
      "The notes already show a rough look at half of the laws. The model reads that look, it does not invent a law.",
      `Coins move together, so the exam has only ${moments} observations that are really apart, one for every two months.`,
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
        h("p", null, `It reads what is known about a real market and names the next law, one of ${laws}. Later months decide what the law is worth. ${runs.length > 1 ? `${runs.length} runs` : "One run"} of a language model with 0.6 billion numbers, on a laptop.`)),
      question(data), gate(data), exam(data), hidden(data), alone(data), limits(data));
  } catch (reason) {
    notice.textContent = reason.message;
    notice.classList.add("error");
  }
}

open();
