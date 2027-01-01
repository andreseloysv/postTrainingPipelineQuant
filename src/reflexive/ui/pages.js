import { BarChart, board, DotPlot, facing, LineChart, legend, matrix, spark } from "./charts.js";
import { h, mean, minus, orderText, part, percent, plain, say, signed, svg, table, whole } from "./dom.js";
import { captured, caution, era, graded, rivals, sideBySide, standouts, taught } from "./state.js";

export const STATIONS = [
  ["overview", "Overview"],
  ["market", "Market"],
  ["tasks", "Tasks"],
  ["answers", "Answers"],
  ["model", "Training"],
  ["gate", "Gate"],
  ["league", "League"],
];

const LEARNING = "var(--learning)";
const FROZEN = "var(--frozen)";
const INK = "var(--ink)";
const RIGHT_ORDER = { trend: "momentum", range: "reversion", squeeze: "breakout", noise: "flat" };

const section = (width, title, ...content) => h("section", { class: width }, title && h("h3", null, title), content);
const quiet = (...text) => h("p", { class: "quiet" }, text);

/** What the market offered over time, as dashed steps: [[step, value], ...]. */
const limits = (state, key) => state.markets.filter((m) => m[key] !== null).map((m) => [m.step, m[key]]);
/** The same for the teacher: what a perfect copy of the lesson would earn in the exam, for the last one in each market. */
const teachers = ({ markets, evals }) => markets.flatMap(({ step, generation }) => {
  const exam = evals.findLast((e) => e.generation === generation && e.teacher !== undefined);
  return exam ? [[step, exam.teacher]] : [];
});
const promotions = (state) => state.promotions.map((p) => ({ x: p.step, name: era(p.generation, state.market.calendar) }));

/** Reward per exam against what the market allowed at that time. */
function rewardCurve(ctx, height) {
  const chart = new LineChart({ height, label: "Reward on unseen windows over training", onPick: ctx.toStep, names: 104, area: true });
  const wait = quiet("Appears after the first exam.");
  return {
    nodes: [chart.node, wait],
    update(state) {
      const exams = state.evals.filter((e) => e.step > 0);
      chart.node.hidden = !exams.length;
      wait.hidden = !chart.node.hidden;
      if (!exams.length) return;
      chart.update({
        series: [{ name: "policy", color: LEARNING, points: exams.map((e) => [e.step, e.score]) }],
        references: [
          { name: "best possible", points: limits(state, "oracle") },
          { name: "its teacher", points: teachers(state) },
          { name: "one fixed rule", points: limits(state, "fixed") },
        ].filter((line) => line.points.length),
        flags: promotions(state),
        range: [0, Math.max(state.step, state.run.config.eval.every)],
      });
    },
  };
}

/** Every view builds its parts once and then only takes new state. */
const views = {
  overview(ctx) {
    const number = h("b");
    const meaning = h("span");
    const curve = rewardCurve(ctx, 360);
    const before = quiet();
    const habits = part();
    const finishing = part();
    return {
      title: "The loop",
      lead: ({ market, run }) => `${actor(run)} learns to trade from ${run?.orders ? "what every possible order would have earned" : "the results of its own decisions"}. Each time it is good enough to be promoted, ${market?.calendar ? "time moves on to days it has never seen" : "the market gets harder"}.`,
      figure: "loop",
      beside: h("div", { class: "figure" }, number, meaning),
      body: [
        section("main", "Reward on windows it never trained on", curve.nodes, before),
        h("div", { class: "side" },
          section(null, "Which strategy it chooses", habits.node),
          section(null, "Does it finish its orders?", finishing.node)),
      ],
      update(state) {
        const { eval: report, evals, run } = state;
        const share = captured(state);
        const earns = share !== null && share > 0;
        number.textContent = earns ? percent(share) : signed(report?.score);
        meaning.textContent = earns
          ? "of what this market still offers is earned by the current policy"
          : report && report.finished < 0.5
            ? "reward per unseen window: most orders are never finished, and those count as −1"
            : "reward per unseen window, after costs and risk";
        before.textContent = evals.length ? `Before training it was ${signed(evals[0].score, 3)}.` : "";
        curve.update(state);
        const rows = run?.regimes ?? ["all windows"];
        habits.show([report], () => report
          ? [matrix(report.matrix, rows, run.strategies), rows.length > 1 && quiet("The outlined cells are the right answers. The model is never told the state; it only sees numbers.")]
          : quiet("Appears after the first exam."));
        finishing.show([report], () => finishTable(state));
      },
    };
  },

  market() {
    const charts = Object.keys(RIGHT_ORDER).map((name) => new BarChart({ height: 220, label: `Possible and earned reward per unseen ${name} window` }));
    const left = part({ class: "scroll" });
    const generations = part({ class: "scroll" });
    const answer = quiet();
    return {
      title: "Market",
      lead: "A synthetic market with planted edges, so the right answer is known. A pipeline that cannot find these edges must not be trusted with real ones.",
      missing: ({ market }) => !market && "The market is being prepared.",
      body: [
        section(null, "What each unseen window offers, and what the policy earns there",
          legend(["possible with the best order", "outline"], ["earned", "box", LEARNING], ["lost", "box", "var(--loss)"], ["stayed out", "line", "var(--dim)"]),
          h("div", { class: "quarters" }, charts.map((chart, k) => {
            const [name, order] = Object.entries(RIGHT_ORDER)[k];
            return h("div", null, h("h4", null, name, h("span", null, order === "flat" ? "right order: stay out" : `right order: ${order}`)), chart.node);
          }))),
        section("main", "What is left to earn", left.node),
        section("side", "How the market answers", generations.node, answer),
      ],
      update(state) {
        const { market, eval: report, run } = state;
        const { regime, trap, best } = market.windows;
        const of = (k) => regime.map((r, i) => i).filter((i) => regime[i] === k).sort((a, b) => best[b] - best[a] || trap[a] - trap[b]);
        const seen = [...best, ...(report?.rewards ?? [])];
        const range = [Math.min(-0.25, ...seen), Math.max(0.5, ...seen)];
        charts.forEach((chart, k) => chart.update({
          range,
          bars: of(k).map((i) => ({
            value: report?.rewards[i],
            of: best[i],
            says: [
              report ? `${signed(report.rewards[i])} of ${signed(best[i])}` : `${signed(best[i])} possible`,
              report && (report.choices[i] < 0 ? "no finished order" : `chose ${run.strategies[report.choices[i]]}`),
              trap[i] && "a trap: the usual order loses here",
            ],
          })),
        }));
        const [base] = state.markets;
        left.show([market, report], () => table(
          ["State", "Right order", "Edge left", "", "Traps", "Possible", "Earned"],
          run.regimes.map((name, k) => {
            const edge = market.edges[k] === undefined ? null : market.edges[k] / base.edges[k];
            const windows = of(k);
            return [
              name,
              RIGHT_ORDER[name],
              edge === null ? "none planted" : h("div", { class: "meter" }, h("i", { style: { transform: `scaleX(${edge})` } })),
              edge === null ? "" : percent(edge),
              edge === null ? "" : percent(market.traps[k]),
              signed(mean(windows.map((i) => best[i])), 3),
              report ? signed(mean(windows.map((i) => report.rewards[i])), 3) : "",
            ];
          }), 3));
        generations.show([market], () => table(
          ["Generation", "From step", "Best possible", "One fixed rule"],
          state.markets.map((m) => [m.generation || "original", m.step, signed(m.oracle, 3), signed(m.fixed, 3)]).reverse()));
        answer.textContent = market.generation
          ? `The champions so far have made this market ${percent(market.efficiency)} efficient. What they harvested shrank, and some setups became traps that only volume gives away. Edges nobody trades recover.`
          : "When a policy is promoted, the edges it harvested shrink and some setups become traps that only volume gives away. Edges nobody trades recover.";
      },
    };
  },

  /** The market view of a run on real prices. */
  calendar() {
    const facts = part();
    const folds = part();
    const why = quiet();
    const meaning = quiet();
    const running = new LineChart({ height: 260, label: "Running reward over the judged windows", x: "Window", names: 104, area: true });
    return {
      title: "Market",
      lead: ({ market }) => `One year of real ${market.calendar.symbol} prices, one block per day. Height is the volatility of the day. The dark days were trained on, the bright ones judge the policy, and the grey week between them is left out.`,
      figure: "calendar",
      beside: facts.node,
      body: [
        section("main", "Running reward over the judged windows", running.node, meaning),
        section("side", "Folds so far", folds.node, why),
      ],
      update(state) {
        const { market, markets, eval: report, run } = state;
        const { calendar, windows, fixed, fixed_order } = market;
        facts.show([market], () => table(null, [
          ["Learned from", `${run.config.market.start.slice(0, 4)} to ${date(calendar, calendar.split.indexOf(1) - 1)}`],
          ["Judged on", `${date(calendar, calendar.split.indexOf(2))} to ${date(calendar, calendar.split.length - 1)}`],
          ["Coins", run.config.market.symbols.map((s) => s.replace("USDT", "")).join(", ")],
        ]));
        const sum = (rewards) => rewards.reduce((all, r) => [...all, [all.length + 1, (all.at(-1)?.[1] ?? 0) + r]], []);
        running.update({
          series: [report && { name: "policy", color: LEARNING, points: sum(report.rewards) }].filter(Boolean),
          references: [{ name: "one fixed rule", points: sum(windows.fixed) }],
          range: [1, windows.fixed.length],
        });
        const idle = report?.rewards.every((r) => Math.abs(r) < 0.0005);
        meaning.textContent = idle
          ? "The policy stays out of the market. After costs it has found nothing on these prices that is worth trading, and staying out beats losing."
          : fixed === 0 ? "The fixed rule stays out of the market, so everything above zero is an edge after costs." : "";
        folds.show([markets.length, report], () => table(
          ["Judged from", "One fixed rule", "Policy"],
          markets.map((m, k) => {
            const exam = state.evals.findLast((e) => e.generation === m.generation);
            return [date(m.calendar, m.calendar.split.indexOf(2)), signed(m.fixed, 3), signed(exam?.score, 3)];
          }).reverse()));
        why.textContent = `The fixed rule of this fold is ${orderText(fixed_order)}, chosen on the days before. ${run.language_model
          ? `The model was released on ${day(run.config.model.released)}, so it cannot have read about the days it is judged on.`
          : "This policy has never read anything. A language model has, so its judged days must start after its release; the pipeline refuses to run otherwise."} Coins move together, so all windows of one hour count as a single observation.`;
      },
    };
  },

  tasks(ctx) {
    const grid = part({ class: "windows", role: "group", "aria-label": "The windows of this step" });
    const heading = h("h3");
    const key = part();
    const chart = new LineChart({
      height: 300, label: "Price of the chosen window", x: "Hour", format: (v) => `${signed(v, Number.isInteger(v) ? 0 : 1)}%`,
      says: (hour) => (hour ? `${Math.abs(hour)} hours ${hour < 0 ? "before" : "after"} the decision` : "the decision"),
    });
    const reads = part();
    return {
      title: "Tasks",
      lead: "Each task is a window of hourly bars. The model gets a few numbers and what they mean, but no ticker, date or price, so it cannot simply remember what happened next.",
      missing: ({ tasks }) => !tasks && "The first windows appear when training starts.",
      body: [
        section(null, "The windows of this step", grid.node),
        h("section", { class: "main" }, heading, key.node, chart.node),
        section("side", "What the model reads", reads.node),
      ],
      update(state) {
        const { tasks, episodes, run } = state;
        const i = Math.min(ctx.picked.task, tasks.length - 1);
        const task = tasks[i];
        const revealed = episodes !== null;
        grid.node.style.setProperty("--columns", [6, 5, 4, 3].find((n) => tasks.length % n === 0) ?? 6);
        grid.show([tasks, revealed, i], () => tasks.map((t, k) =>
          h("button", { type: "button", "aria-pressed": String(k === i), onclick: () => ctx.pick({ task: k, sample: 0 }) },
            h("span", null, h("b", null, windowName(t, k, revealed)), revealed && `${signed(t.ahead.at(-1), 1)}%`), spark(t, revealed))));
        const named = task.label || `${capital(task.regime)} window${task.trap ? " with a trap" : ""}`;
        heading.textContent = `${revealed ? named : `Window ${i + 1}`}, one point every two hours`;
        key.show([revealed], () => legend(
          ["what the model saw", "line", LEARNING],
          revealed ? ["what came next", "line", INK] : [run.orders ? "hidden until the orders are graded" : "hidden until all answers are in", "veil"],
        ));
        const hours = (prices, from) => prices.map((p, k) => [from + 2 * k, p]);
        const before = 2 - 2 * task.path.length;
        chart.update({
          series: [
            { name: "what the model saw", color: LEARNING, points: hours(task.path, before) },
            revealed && { name: "what came next", color: INK, points: [[0, task.path.at(-1)], ...hours(task.ahead, 2)] },
          ].filter(Boolean),
          range: [before, 2 * task.ahead.length],
          hidden: 0,
        });
        reads.show([task, run], () => [
          h("p", { class: "talk" }, task.prompt),
          quiet(task.compacted
            ? "This one starts from a compacted context: the summary lost the rule that an order needs is_done."
            : "The rule that an order only counts with is_done is in its context."),
          h("details", null, h("summary", null, "Show the full instructions"), h("p", { class: "talk" }, run.prompts[task.compacted ? "compacted" : "full"])),
        ]);
      },
    };
  },

  answers(ctx) {
    const plot = new DotPlot({ label: "Reward of every answer, a row per window", onPick: ({ row, first }) => ctx.pick({ task: row, sample: first }) });
    const key = part();
    const heading = h("h3");
    const group = part();
    const wrote = part();
    return {
      title: "Answers",
      lead: "Every window is answered several times and every order is traded on the hidden future. Only the comparison within a window trains the model, so a lucky market teaches nothing.",
      missing: ({ tasks }) => !tasks && "The first answers appear when training starts.",
      body: [
        h("div", { class: "main" },
          section(null, "Reward of every answer in this step", key.node, plot.node),
          section(null, "What it wrote", wrote.node)),
        h("section", { class: "side" }, heading, group.node),
      ],
      update(state) {
        const { tasks, episodes, texts, run } = state;
        const i = Math.min(ctx.picked.task, tasks.length - 1);
        const j = Math.min(ctx.picked.sample, run.config.rl.samples - 1);
        const revealed = episodes !== null;
        key.show([run], () => legend(
          ["becomes more likely", "dot", LEARNING], ["becomes less likely", "ring", LEARNING], ["no valid order", "dot", "var(--loss)"], ["average of the window", "tick", INK]));
        plot.update({
          picked: i,
          rows: tasks.map((task, k) => ({
            name: windowName(task, k, revealed),
            mean: revealed ? mean(episodes[k].samples.filter((s) => !s.guest).map((s) => s.reward)) : null,
            dots: revealed ? dots(episodes[k].samples) : [],
          })),
        });
        heading.textContent = `Window ${i + 1}${revealed && tasks[i].regime ? `, ${tasks[i].regime}` : ""}`;
        group.show([episodes, tasks, i, j], () => (revealed ? judged(state, i, j, ctx) : quiet("The orders are traded when all answers are in.")));
        const writing = [...texts.values()].filter((t) => t.task === i).sort((a, b) => a.sample - b.sample);
        wrote.show(revealed ? [episodes, i, j] : [tasks, i, ...writing.map((t) => t.text)], () => revealed
          ? talk(episodes[i].samples[j])
          : writing.length
            ? h("div", { class: "drafts" }, writing.map((t) => h("p", { class: "talk model" }, t.text)))
            : quiet("The model is reading the window."));
      },
    };
  },

  /** The answers page of a run that learns from every order. */
  orders(ctx) {
    const heading = h("h3");
    const rewards = part({ class: "scroll" });
    const chances = part({ class: "scroll" });
    const pull = part();
    const windows = part({ class: "scroll" });
    const [worth, earned, wanted] = [document.createTextNode(""), h("span"), h("span")];
    const gap = missingCosts();
    return {
      title: "Orders",
      lead: ({ run }) => taught(run)
        ? `When a market opens, a processor replays ${whole(taught(run))} of its windows and notes what all ${whole(graded(run))} orders of a list earn. That is the teacher. It knows what each order is worth on average where the prompt reads the same, and the model learns that. It writes nothing until the next exam.`
        : `The verifier trades all ${whole(graded(run))} orders of a list on the hidden future of every window. The model says how likely it is to place each one and learns from the whole table. It writes nothing until the next exam.`,
      missing: ({ tasks }) => !tasks && "The first orders are graded when training starts.",
      body: [
        h("section", { class: "main" }, heading,
          h("h4", null, worth, earned), rewards.node,
          h("h4", null, "How likely the model is to place it", wanted), chances.node),
        section("side", "What it learns from this window", pull.node),
        ...gap.nodes,
        section(null, "The windows of this step", windows.node),
      ],
      update(state) {
        const { tasks, orders, run } = state;
        const i = Math.min(ctx.picked.task, tasks.length - 1);
        const window = orders?.windows[i];
        const revealed = Boolean(orders);
        const { best, own } = window ? standouts(window, run) : {};
        const each = graded(run) / run.orders.length > 2 && Math.round(graded(run) / run.orders.length);
        worth.data = taught(run) ? "What each order earns on average" : "What each order would have earned";
        earned.textContent = each ? `every cell holds ${each} sizes and shows the best, the best order is outlined` : "the best one is outlined";
        wanted.textContent = each ? "all sizes of a cell together, outlined: what it would place in an exam" : "outlined: what it would place in an exam";
        heading.textContent = `Window ${i + 1}${revealed && tasks[i].regime ? `, ${windowName(tasks[i], i, true)}` : ""}`;
        const columns = each ? (size) => `≤ ${size}` : String;
        rewards.show([window, run], () => board(run.orders, window?.rewards, { marked: best?.cell, both: true, full: 0.4, format: signed, columns }));
        chances.show([window, run], () => board(run.orders, window?.policy, { marked: own?.cell, full: 0.25, format: percent, columns }));
        gap.update(state);
        pull.show([window, run], () => (window ? pulled(window, orders.aim, run) : quiet("The orders are graded in a moment.")));
        windows.show([orders, tasks, i], () => table(
          ["Window", "Best order", "It would place", "Best earns", "Its order earns", "On average", "Finishes"],
          tasks.map((task, k) => {
            const one = orders?.windows[k];
            const name = windowName(task, k, revealed);
            if (!one) return { pick: () => ctx.pick({ task: k }), selected: k === i, cells: [name, "", "", "", "", "", ""] };
            const { best, own, mean } = standouts(one, run);
            return {
              pick: () => ctx.pick({ task: k }),
              selected: k === i,
              cells: [
                name, orderText(best.order), orderText(own.order), signed(best.reward), signed(own.reward),
                signed(mean, 3), percent(one.finished),
              ],
            };
          }), 3));
      },
    };
  },

  model() {
    // `meaning` has a second text for runs that learn from every order.
    const small = (key, name, meaning, format = plain) => {
      const value = h("b");
      const note = quiet();
      const chart = new LineChart({ height: 132, label: name, format, numbers: false, smooth: 12 });
      const node = h("section", { class: "third" }, h("header", null, h("h3", null, name), value), chart.node, note);
      return {
        node,
        update(rows, run) {
          say(note, [meaning].flat().at(run.orders ? -1 : 0));
          const points = rows.filter((r) => r[key] !== undefined && r[key] !== null).map((r) => [r.step, r[key]]);
          node.hidden = !points.length;
          if (!points.length) return;
          value.textContent = format(points.at(-1)[1], 2);
          chart.update({ series: [{ name: name.toLowerCase(), color: LEARNING, points }] });
        },
      };
    };
    const curves = [
      small("reward", "Reward while exploring", ["Average of all answers of a step, wrong tries included.", "What it would earn on average if it placed every order as often as it finds it likely."], signed),
      small("finished", "Finished orders", ["Share of answers that end in a valid order with is_done.", "How likely it is to finish an order with is_done. One without it fails."], percent),
      small("entropy", "Entropy", ["How undecided the policy still is, in nats per token.", "How undecided the policy still is about the order, in nats."]),
      small("kl", "Drift", ["How far its answers have moved from the warm start, in nats per answer.", "How far its choice of orders has moved from trying all alike, in nats."]),
      small("format", "Format", "What it still loses on words that only have to keep the format, in nats per window."),
      small("luck", "Luck", "How much of the difference between rewards comes from the windows, not from the decisions. Comparing within a window removes it.", percent),
      small("grad_norm", "Gradient norm", "Size of one update before it is clipped."),
    ];
    const maps = compared();
    const steps = part({ class: "scroll" });
    const gap = quiet();
    const layers = new BarChart({ height: 220, label: "How far training has moved each layer", format: percent });
    const untouched = quiet();
    return {
      title: "Training",
      lead: ({ run }) => run && !run.language_model
        ? "The fast policy is no language model: five small softmax heads run the same loop in seconds. The strong lines average twelve steps."
        : "The original weights stay frozen and small LoRA adapters learn. The strong lines average twelve steps.",
      missing: ({ train, warmup }) => !train.length && (warmup
        ? `Warm start, where the model only learns the format of an answer: batch ${warmup.done} of ${warmup.total}, loss ${plain(warmup.loss)}.`
        : "Training has not started yet."),
      body: [
        ...maps.nodes,
        ...curves.map((c) => c.node),
        section("main", "The last steps", steps.node, gap),
        section("side", "How far each layer has moved", layers.node, untouched),
      ],
      update(state) {
        const { run, train } = state;
        const last = train.at(-1);
        maps.update(state);
        gap.textContent = [
          run.orders
            ? "Nothing is written in training. The model reads all orders as one tree of words, and one pass says how likely each of them is."
            : run.language_model && "The sampler gap compares the model that answers with the one that learns. It has to stay near zero.",
          run.config.rl.epochs === 2 && "Every batch of windows is learned twice, with an optimizer step each time.",
        ].filter(Boolean).join(" ");
        const rows = train.length > 400 ? train.filter((_, i) => i % 4 === 0) : train;
        curves.forEach((c) => c.update(rows, run));
        const writes = !run.orders;
        steps.show([last], () => table(
          ["Step", "Reward", "Windows used", "Tokens", writes && "Answering", "Learning", writes && run.language_model && "Sampler gap"].filter(Boolean),
          train.slice(-8).reverse().map((t) => [
            t.step, signed(t.reward, 3), `${t.groups_used} of ${run.config.rl.tasks}`, whole(t.tokens), writes && seconds(t.rollout_seconds), seconds(t.train_seconds), writes && run.language_model && plain(t.sampler_gap, 4),
          ].filter((cell) => cell !== false))));
        const most = Math.max(...last.layers, 1e-9);
        const first = last.layers.findIndex((v) => v > 0);
        untouched.textContent = `Compared with the layer that moved most.${first > 0 ? ` The first ${first} have no adapter and stay as they are.` : ""}`;
        layers.update({
          range: [0, 1],
          bars: last.layers.map((v, k) => ({
            value: v / most,
            name: k === 0 || (k + 1) % (last.layers.length > 12 ? 7 : 1) === 0 ? String(k + 1) : null,
            says: [`Layer ${k + 1}`, `moved ${percent(v / most)} as far as the most changed one`],
          })),
        });
      },
    };
  },

  gate(ctx) {
    const curve = rewardCurve(ctx, 300);
    const heading = h("h3");
    const checks = part();
    const first = quiet("Until the first promotion the champion is the policy that training started from. It is easy to beat, so the fixed rule is the bar that counts.");
    const history = part({ class: "scroll" });
    const careful = new LineChart({ height: 260, label: "Share of the traps and of the real setups in which the policy stays out", onPick: ctx.toStep, names: 148, format: percent });
    const kinds = part();
    const hint = quiet();
    const traps = [
      h("section", { class: "main", id: "traps" }, h("h3", null, "Does it see the traps?"), careful.node),
      section("side", "Where it stays out", kinds.node, hint),
    ];
    return {
      title: "Promotion gate",
      lead: "A checkpoint becomes champion only if it passes all six checks. Every look at the same exam raises the bar, across runs, so trying often does not help.",
      missing: ({ gate }) => !gate && "The first exam has not been taken yet.",
      body: [
        section("main", "Exams against what the market allows", curve.nodes),
        h("section", { class: "side" }, heading, checks.node, first),
        ...traps,
        section(null, "All exams of this run", history.node),
      ],
      update(state) {
        const { gate, gates, evals } = state;
        curve.update(state);
        heading.textContent = gate.passed ? `Promoted at step ${gate.step}` : `Not promoted at step ${gate.step}`;
        checks.show([gate], () => h("ul", { class: "checks" }, gate.checks.map(({ name, says, passed }) =>
          h("li", null, verdict(passed), h("div", null, capital(name), h("span", null, minus(says)))))));
        first.hidden = gates.slice(0, -1).some((g) => g.passed);
        const met = caution(state);
        traps.forEach((node) => (node.hidden = !met.length));
        say(hint, `A trap looks like a real setup and turns against the trade. ${unmarked(state.run)}`);
        if (met.length) {
          const line = (kind) => met.map((row) => [row.step, row[kind].out]);
          careful.update({
            series: [
              { name: "out of the traps", color: LEARNING, points: line("traps") },
              { name: "out of the real setups", color: FROZEN, points: line("real") },
            ],
            range: [0, Math.max(state.step, met.at(-1).step)],
            cover: [0, 1],
          });
          const last = met.at(-1);
          kinds.show([last.step, met.length], () => table([`Step ${last.step}`, "Windows", "Stays out"], [
            ["Traps", last.traps.windows, percent(last.traps.out)],
            ["Real setups", last.real.windows, percent(last.real.out)],
            ["Neither", last.noise.windows, percent(last.noise.out)],
          ]));
        }
        const exams = evals.filter((e) => e.label === "checkpoint");
        history.show([gates.length], () => table(
          ["Step", "Reward", "Looks", ...gate.checks.map((c) => c.name), "Result"],
          gates.map((g, k) => ({
            pick: () => ctx.toStep(g.step),
            cells: [String(g.step), signed(exams[k].score, 3), exams[k].looks, ...g.checks.map((c) => verdict(c.passed)), g.passed ? "promoted" : "refused"],
          })).reverse()));
      },
    };
  },

  league() {
    const chart = new LineChart({ height: 320, label: "Reward per market generation, learning and frozen champion", x: "Generation", stepped: false });
    const key = legend(["keeps learning", "line", LEARNING], ["first champion, frozen", "line", FROZEN], ["best possible", "dashes"]);
    const rows = part();
    const summary = quiet();
    return {
      title: "League",
      lead: ({ run }) => `The first champion is kept exactly as it was and traded again in every new market. It shows what happens to a strategy that stops learning.${run?.config.rl.restart ? " In this run the training starts again at every promotion: it goes on from the champion, with a new optimizer." : ""}`,
      missing: ({ league }) => !league.length && "Starts with the first promotion.",
      body: [
        section("main", "Reward in each generation of the market", key, chart.node),
        section("side", "Generation by generation", rows.node, summary),
      ],
      update(state) {
        const best = new Map(state.markets.map((m) => [m.generation, m.oracle]));
        const all = rivals(state);
        rows.show([all.length, all.at(-1).learning], () => table(
          ["Generation", "Best possible", "Learning", "Frozen"],
          all.map((r) => [r.generation || "original", signed(best.get(r.generation), 3), signed(r.learning, 3), signed(r.frozen, 3)]).reverse()));
        chart.update({
          series: [
            { name: "keeps learning", color: LEARNING, points: all.map((r) => [r.generation, r.learning]) },
            { name: "first champion, frozen", color: FROZEN, points: all.map((r) => [r.generation, r.frozen]) },
          ],
          references: [{ name: "best possible", points: all.filter((r) => best.get(r.generation)).map((r) => [r.generation, best.get(r.generation)]) }].filter((r) => r.points.length),
        });
        const { generation, learning, frozen } = all.at(-1);
        summary.textContent = `Both trade the same windows. The learning policy counts with its last exam in each market${generation === 1 && learning === frozen ? " and has not taken one here yet" : ""}.`;
      },
    };
  },
};

/** How a policy can find out about the traps. */
export const unmarked = (run) => (taught(run)
  ? "Only fading volume gives it away. Nobody told the teacher so, it shows in the averages."
  : "Only fading volume gives it away, and nothing tells the policy so.");
const windowName = (task, i, revealed) => {
  if (!revealed) return `Window ${i + 1}`;
  return task.regime ? (task.trap ? `${task.regime}, trap` : task.regime) : task.label.split(",")[0];
};
/** The fast policy is not a language model, and the page must not call it one. */
export const actor = (run) => (run && !run.language_model ? "A small policy, standing in for a language model," : "A language model");
const capital = (text) => text[0].toUpperCase() + text.slice(1);
const seconds = (n) => `${plain(n, n < 1 ? 3 : 1)} s`;
const day = (iso, later = 0) =>
  new Date(Date.parse(`${iso}T00:00:00Z`) + later * 864e5).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const date = (calendar, i) => day(calendar.first, i);

const verdict = (passed) =>
  svg("svg", { class: passed ? "verdict passed" : "verdict failed", viewBox: "0 0 16 16", role: "img", "aria-label": passed ? "passed" : "failed" },
    svg("path", { d: passed ? "m2.5 8.5 3.5 3.5 7.5-8" : "m3.5 3.5 9 9m0-9-9 9" }));

function finishTable({ evals, eval: report, run }) {
  const names = { "base model": "Untrained model", start: run?.language_model ? "After learning the format" : "Before training" };
  const rows = evals.filter((e) => names[e.label]).map((e) => [names[e.label], e]);
  if (report && !names[report.label]) rows.push(["Now", report]);
  if (!rows.length) return quiet("Appears after the first exam.");
  return [
    table(["", "Rule in context", "Rule lost"], rows.map(([name, e]) => [name, percent(e.finished), percent(e.finished_compacted)])),
    quiet(`An order only counts with is_done. When a context is compacted, that rule can get lost. After training it is in the weights.${run?.language_model ? " The untrained model already fails at the format of a call." : ""}`),
  ];
}

/** Equal answers of a window as one dot, with their number. */
function dots(samples) {
  const same = new Map();
  samples.forEach((s, k) => {
    const name = s.order ? orderText(s.order) : s.failure;
    const dot = same.get(name) ?? same.set(name, { value: s.reward, first: k, all: [] }).get(name);
    dot.all.push(s);
  });
  return [...same].map(([name, { value, first, all }]) => {
    const credit = mean(all.map((s) => s.advantage));
    return {
      value,
      first,
      count: all.length,
      kind: !all[0].order ? "failed" : credit > 0 ? "more" : "less",
      says: [
        name, `reward ${signed(value)}`, `credit ${signed(credit)}`,
        all.length > 1 && `${all.length} of ${samples.length} answers`,
        all.some((s) => s.guest) && (all.length > 1 ? "one of them by the warm start" : "by the warm start"),
      ],
    };
  });
}

function judged({ episodes, run }, i, j, ctx) {
  const group = episodes[i];
  const sample = group.samples[j];
  const answers = run.config.rl.samples;
  const share = sample.share ?? (sample.advantage + 1) / answers; // older recordings lack it
  return [
    table(["Answer", "Reward", "Drift charge", "Credit"], group.samples.map((s, k) => ({
      pick: () => ctx.pick({ task: i, sample: k }),
      selected: k === j,
      cells: [[orderText(s.order), s.guest && h("small", null, "by the warm start")], signed(s.reward), signed(-s.penalty), signed(s.advantage)],
    }))),
    sample.guest && quiet("The policy did not write this answer. The warm start did, which still tries every strategy. So none can be lost for good, and a habit that the policy's own answers share gets a price."),
    h("h4", null, "How this reward is made"),
    table(null, [
      ...(sample.order
        ? [["Result before costs", signed(sample.gross, 3)], ["Fees and slippage", signed(-sample.cost, 3)], ["Charge for risk", signed(-sample.risk, 3)], sample.research > 0 && ["Backtests", signed(-sample.research, 3)]]
        : [[`Failed: ${sample.failure}`, signed(sample.reward, 3)]]),
      ["Reward", signed(sample.reward, 3)],
      ["Charge for drifting from the warm start", signed(-sample.penalty, 3)],
      run.config.rl.advantage === "softmax"
        ? ["Its share of the window's weight", `${percent(share)}, ${sample.advantage < 0 ? "down" : "up"} from ${percent(share - sample.advantage / answers)}`]
        : ["Average of the window", signed(-group.mean, 3)],
      ["Credit that trains the model", signed(sample.advantage, 3)],
    ]),
  ];
}

/** Two maps for every strategy: how often its teacher would trade it in the last exam, and how often the model did. */
function compared() {
  const summary = quiet();
  const strategies = [0, 1, 2].map(() => ({ title: h("h3"), maps: part() }));
  const nodes = [
    section(null, "Does it trade as its teacher would?", summary),
    ...strategies.map(({ title, maps }) => section("third", null, title, maps.node)),
  ];
  return {
    nodes,
    update(state) {
      const seen = sideBySide(state);
      nodes.forEach((node) => { node.hidden = !seen; });
      if (!seen) return;
      const { exam, same, trapped } = seen;
      const does = exam.label === "after adaptation"
        ? "The market has just moved on, and the model has learned nothing there yet. It decides like its new teacher"
        : `At step ${exam.step} the model decides like its teacher`;
      say(summary, `${does} in ${percent(same)} of the unseen windows and earns ${signed(exam.score, 3)}, where a perfect copy of the lesson would earn ${signed(exam.teacher, 3)}. The maps show how often each strategy is traded. ${trapped
        ? "Some setups are traps by now, and only low volume gives them away. The top rows show who has noticed."
        : ""}`);
      seen.maps.forEach((one, k) => {
        say(strategies[k].title, one.title);
        strategies[k].maps.show([exam], () => facing(one));
      });
    },
  };
}

/** What a replay cannot know, because the market it replays never saw the order: per strategy the cost that real orders
 *  have shown so far, by size, next to the true one. And the real orders themselves. */
function missingCosts() {
  const charts = ["momentum", "reversion", "breakout"].map((name) => {
    const chart = new LineChart({ height: 200, label: `Cost of ${name} that the replay misses`, format: plain, x: "Size", says: (at) => `size ${at / 100}`, names: 64, stepped: false });
    return { chart, node: section("third", name, chart.node) };
  });
  const [summary, title, placed] = [quiet(), h("h3"), part({ class: "scroll" })];
  const nodes = [section(null, "What real orders have shown", summary), ...charts.map(({ node }) => node), section(null, null, title, placed.node)];
  return {
    nodes,
    update({ fills, run }) {
      const learns = run.config.rl.learn_gap;
      nodes.forEach((node, k) => { node.hidden = !learns || (k > 0 && !fills); });
      if (!learns) return;
      say(summary, fills
        ? `The market in a replay never saw the order, so a replay cannot know what the order itself does to the price. That is why one order per window is really placed, ${whole(fills.placed)} so far. The same order is then replayed on the prices that came, and the difference teaches a small regression the cost that is missing. All grades above are corrected by it. The charts show this cost for sizes from 0 to 100% of the risk budget.`
        : "The first real orders are placed after this step.");
      if (!fills) return;
      const sizes = run.orders.filter((o) => o.strategy === "momentum" && o.lookback === run.orders[0].lookback).map((o) => 100 * o.size);
      const line = (row) => [[0, 0], ...row.map((cost, k) => [sizes[k], cost])];
      const top = Math.max(...fills.missing.flat(), ...fills.learned.flat());
      charts.forEach(({ chart }, k) => chart.update({
        series: [{ name: "learned", color: LEARNING, points: line(fills.learned[k]) }],
        references: [{ name: "real", points: line(fills.missing[k]) }],
        cover: [0, top],
        range: [0, 100],
      }));
      title.textContent = `The real orders of step ${fills.step}`;
      placed.show([fills], () => table(
        ["Window", "Order", "The replay says", "Really earned", "Missing in the replay"],
        fills.windows.map(({ order, promised, real }, k) => [`Window ${k + 1}`, orderText(order), signed(promised), signed(real), signed(promised - real, 3)]), 2));
    },
  };
}

/** Per strategy: how likely it is now, and the policies that it is pulled towards: what a teacher would do here, or the
 *  two best ones for this window alone. */
function pulled({ rewards, policy, pays, stays }, { charge, cover }, run) {
  const { orders, strategies, config } = run;
  const name = (strategy) => (strategy === "flat" ? "flat, stay out" : strategy);
  const of = (name) => orders.map((_, k) => k).filter((k) => orders[k].strategy === name);
  const share = (all) => strategies.map((name) => of(name).reduce((sum, k) => sum + all[k], 0));
  if (charge === 0) {
    const model = share(policy);
    return [
      table(["Strategy", "The model", "The teacher"], strategies.map((strategy, k) => [name(strategy), percent(model[k]), percent(stays[k])])),
      quiet("The model is asked how likely it is to place each order, and moves towards the column on the right. The teacher places an order more often the more it earns on average where the prompt reads the same. Two windows can read the same and still pay differently, and that is averaged out before the model learns."),
      quiet(`An order without is_done fails, and the model has to find that out as well. Leaving the undecided start costs the teacher ${plain(cover, 3)} per nat. That is little, because its averages hold hardly any luck that a model could fall for.`),
    ];
  }
  const prior = orders.map(({ strategy }) => 1 / strategies.length / of(strategy).length);
  const best = (price) => {
    const weight = rewards.map((reward, k) => prior[k] * Math.exp(reward / price));
    const all = weight.reduce((a, b) => a + b);
    return weight.map((w) => w / all);
  };
  const columns = [share(policy), pays ?? share(best(charge)), stays ?? share(best(cover))];
  return [
    table(["Strategy", "The model", "Pays here", "Stays in play"], strategies.map((strategy, k) => [
      name(strategy), ...columns.map((column) => percent(column[k])),
    ])),
    quiet("The model is pulled towards both columns on the right, half and half. “Pays here” asks what would earn most. “Stays in play” is more patient: it keeps every strategy that was right in some window, so that none is lost before the model has learned when to use it."),
    quiet(`An order without is_done fails, and the model has to find that out as well. Leaving the undecided start costs ${plain(charge)} per nat in the first column and ${plain(cover)} in the second.${config.rl.relative ? " Both prices follow what the best orders earn in this market, so a harder market does not make the model give up." : ""}`),
  ];
}

const talk = ({ turns }) =>
  turns.flatMap(({ text, reply }) => [h("p", { class: "talk model" }, text), reply && h("p", { class: "talk" }, reply)]);

/** One station at a time: title and introduction in `head`, charts and tables in `body`. */
export class Page {
  constructor(head, body, ctx) {
    this.title = h("h2");
    this.lead = h("p", { class: "lead" });
    this.beside = h("div", { class: "beside" });
    this.wait = quiet();
    this.head = head;
    this.head.append(this.title, this.lead, this.beside);
    this.body = body;
    this.body.before(this.wait);
    this.ctx = ctx;
  }

  /** The 3D figure of this page: "loop", "calendar", or null for a flat page. */
  get figure() {
    return this.view.figure ?? null;
  }

  show(station, state) {
    const name = station === "market" && state.market?.calendar ? "calendar" : station === "answers" && state.run?.orders ? "orders" : station;
    if (name !== this.name) {
      this.name = name;
      this.view = views[name](this.ctx);
      this.title.textContent = this.view.title;
      this.beside.replaceChildren(this.view.beside ?? "");
      this.body.replaceChildren(...this.view.body);
    }
    const { lead, missing } = this.view;
    this.lead.textContent = typeof lead === "function" ? lead(state) : lead;
    const text = missing?.(state) || "";
    this.wait.textContent = text;
    this.wait.hidden = !text;
    this.body.hidden = Boolean(text);
    if (!text) this.view.update(state);
  }
}
