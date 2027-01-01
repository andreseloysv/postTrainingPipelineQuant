// The charts and the two 3D figures of the landing page. They are the ones of the replay.
import { facing, LineChart, legend } from "./replay/charts.js";
import { h, percent, signed } from "./replay/dom.js";
import { sideBySide } from "./replay/state.js";

const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const LEARNING = "var(--learning)";
const FROZEN = "var(--frozen)";
const RULES = "var(--rules)";
const wide = matchMedia("(min-width: 60rem)");

// charts: on wide screens every line has its name at its end, on small ones above the picture ---------

const names = (slot, ...entries) => wide.matches || slot.append(legend(...entries));

const charts = {
  curve(slot) {
    const run = data.curves[slot.dataset.run ?? 0];
    names(slot, ["policy", "line", LEARNING], ["best possible, and one fixed rule below it", "dashes"]);
    const chart = new LineChart({
      height: wide.matches ? 380 : 280,
      label: "Reward on unseen windows over training",
      names: wide.matches ? 116 : 0,
      area: true,
      onPick: (step) => (location.href = `replay/?run=${run.file}&step=${step}#gate`),
    });
    chart.update({
      series: [{ name: "policy", color: LEARNING, points: run.policy }],
      references: [
        { name: "best possible", points: run.best },
        { name: "one fixed rule", points: run.fixed },
      ],
      flags: run.promoted.map(([x, generation]) => ({ x, name: `promoted, market ${generation}` })),
      range: [0, run.steps],
      cover: data.curves.flatMap(({ policy, best }) => [...policy, ...best].map(([, reward]) => reward)),
    });
    return chart;
  },

  traps(slot) {
    names(slot, ["out of the traps", "line", LEARNING], ["out of the real setups", "line", FROZEN]);
    const chart = new LineChart({
      height: wide.matches ? 380 : 280,
      label: "Share of the traps and of the real setups in which the model stays out, at every exam",
      names: wide.matches ? 156 : 0,
      format: percent,
      onPick: (step) => (location.href = `replay/?run=${data.curves[0].file}&step=${step}#gate`),
    });
    const line = (k) => data.traps.map((row) => [row[0], row[k]]);
    chart.update({
      series: [
        { name: "out of the traps", color: LEARNING, points: line(1) },
        { name: "out of the real setups", color: FROZEN, points: line(2) },
      ],
    });
    return chart;
  },

  tried(slot) {
    names(slot, ["now", "line", LEARNING], ["before", "line", FROZEN]);
    const chart = new LineChart({
      height: wide.matches ? 320 : 260,
      label: "Share of the model's own answers that trade momentum, over training",
      says: (step) => `Steps ${step - 9} to ${step}`,
      names: wide.matches ? 64 : 0,
      format: percent,
    });
    chart.update({
      series: [
        { name: "now", color: LEARNING, points: data.tried.now },
        { name: "before", color: FROZEN, points: data.tried.before },
      ],
      range: [0, data.curves[0].steps],
    });
    return chart;
  },

  sooner(slot) {
    const { six, every } = data.sooner[slot.dataset.run];
    slot.append(legend(["every order", "line", LEARNING], ["six answers", "line", FROZEN])); // the lines end far apart
    const chart = new LineChart({
      height: 280,
      label: "Reward on unseen windows of the first market until the first promotion, by minutes since the start",
      x: "Minute",
    });
    chart.update({
      series: [
        { name: "every order", color: LEARNING, points: every },
        { name: "six answers", color: FROZEN, points: six },
      ],
      range: [0, Math.max(...data.sooner.flatMap(({ six }) => six.map(([minute]) => minute)))],
      cover: data.sooner.flatMap(({ six, every }) => [...six, ...every].map(([, reward]) => reward)),
    });
    return chart;
  },

  maps() {
    const { maps } = sideBySide(data.copied);
    return { node: h("div", { class: "maps" }, maps.map((one) => h("div", null, h("h3", null, one.title), facing(one)))) };
  },

  stays(slot) {
    const { one, two } = data.stays;
    // The lines end side by side, so names at their ends could not tell them apart.
    slot.append(legend(["two steps", "line", LEARNING], ["one step", "line", FROZEN], ["what the teacher asks", "dashes"]));
    const chart = new LineChart({
      height: wide.matches ? 380 : 280,
      label: "How likely the model is to stay out of a trap when it first reads the window in training, with one and with two optimizer steps per batch",
      says: (step) => `Steps ${step - 9} to ${step}`,
      format: percent,
      stepped: false,
    });
    const line = (rows) => rows.map(([step, model]) => [step, model]);
    chart.update({
      series: [
        { name: "two steps", color: LEARNING, points: line(two) },
        { name: "one step", color: FROZEN, points: line(one) },
      ],
      references: [{ name: "what the teacher asks", points: one.map(([step, , lesson], k) => [step, (lesson + two[k][2]) / 2]) }],
      flags: [40, 80, 120].map((x, k) => ({ x, name: `promoted, market ${k + 1}` })),
      range: [40, one.at(-1)[0]],
      cover: [0, 1],
    });
    return chart;
  },

  window(slot) {
    const { path, ahead } = data.window;
    slot.append(legend(["past", "line", LEARNING], ["future", "line", "var(--ink)"])); // the past ends in the middle
    const hours = (prices, from) => prices.map((price, k) => [from + 2 * k, price]);
    const chart = new LineChart({
      height: 300,
      label: "The price of the window, 96 hours before the decision and 24 after it",
      x: "Hour",
      format: (v) => `${signed(v, Number.isInteger(v) ? 0 : 1)}%`,
      says: (hour) => (hour ? `${Math.abs(hour)} hours ${hour < 0 ? "before" : "after"} the decision` : "the decision"),
    });
    chart.update({
      series: [
        { name: "past", color: LEARNING, points: hours(path, 2 - 2 * path.length) },
        { name: "future", color: "var(--ink)", points: [[0, path.at(-1)], ...hours(ahead, 2)] },
      ],
      range: [2 - 2 * path.length, 2 * ahead.length],
      hidden: 0,
    });
    return chart;
  },

  league(slot) {
    names(slot, ["keeps learning", "line", LEARNING], ["frozen", "line", FROZEN], ["by hand", "line", RULES], ["best possible", "dashes"]);
    const chart = new LineChart({
      height: 420,
      label: "Reward in each market, for the policy that keeps learning, its frozen first champion and rules written by hand",
      x: "Market",
      names: wide.matches ? 116 : 0,
      stepped: false,
    });
    const line = (k) => data.league.map((row) => [row[0], row[k]]);
    chart.update({
      series: [
        { name: "keeps learning", color: LEARNING, points: line(2) },
        { name: "frozen", color: FROZEN, points: line(3) },
        { name: "by hand", color: RULES, points: line(4) },
      ],
      references: [{ name: "best possible", points: line(1) }],
    });
    return chart;
  },
};
for (const slot of document.querySelectorAll("[data-chart]")) slot.append(charts[slot.dataset.chart](slot).node);

// 3D: loaded when it comes near, asleep when out of sight, and only a picture where WebGL is missing -------

async function figure(root, start) {
  const near = await new Promise((resolve) => {
    new IntersectionObserver(([{ isIntersecting }], observer) => {
      if (!isIntersecting) return;
      observer.disconnect();
      resolve(true);
    }, { rootMargin: "600px" }).observe(root);
  });
  if (!near) return;
  try {
    const [{ World }, labels, state] = await Promise.all([
      import("./replay/scene/world.js"),
      import("./replay/scene/labels.js"),
      import("./replay/state.js"),
      document.fonts.load("400 16px Inter").catch(() => {}),
    ]);
    const world = new World(root.querySelector("canvas"));
    const seen = await start({ world, labels, state });
    let first = true;
    world.stage.onDraw(() => {
      if (first) root.classList.add("live");
      first = false;
    });
    new IntersectionObserver(([{ isIntersecting }]) => seen(isIntersecting)).observe(root);
  } catch (error) {
    console.info("The 3D figure stays a picture:", error.message);
  }
}

const recorded = async (file) => (await fetch(file)).json();

figure($("loop"), async ({ world, labels: { Labels }, state: { captured, era } }) => {
  const [events, { Player }, { STATIONS }, { h, percent }] = await Promise.all([
    recorded("loop.json"),
    import("./replay/player.js"),
    import("./replay/pages.js"),
    import("./replay/dom.js"),
  ]);
  const labels = new Labels(world, $("loop").querySelector(".tags"), STATIONS.slice(1), (key, ...text) =>
    h("a", { href: `replay/#${key}` }, text));
  const start = events.findIndex(({ step }) => step >= data.loop);
  const button = $("loop-toggle");
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let [held, visible, again] = [calm, false, null];

  const draw = (now) => {
    const share = captured(now);
    world.write(now.market ? era(now.market.generation, false) : "", share > 0 ? `earns ${percent(share)} of what is left` : "loses money for now");
    labels.show(now);
  };
  const player = new Player({
    onEvent: (event, now) => {
      world.react(event, now, player.speed);
      draw(now);
    },
    onJump: (now) => {
      world.show(now);
      draw(now);
    },
    onChange: () => {
      if (!player.atEnd || again) return;
      again = setTimeout(() => {
        again = null;
        if (player.playing) player.seek(start);
      }, 6000);
    },
  });
  const sync = () => {
    button.textContent = held ? "Play" : "Pause";
    if (player.playing !== (visible && !held)) player.toggle(visible && !held);
  };
  button.hidden = false;
  button.addEventListener("click", () => {
    held = !held;
    sync();
  });
  player.playing = false;
  player.events = events;
  player.seek(calm ? events.length : start);
  return (now) => {
    visible = now;
    if (visible) world.wake(player.state);
    else world.sleep();
    sync();
  };
});

figure($("calendar"), async ({ world, labels: { tellDay }, state: { stateAt } }) => {
  const events = await recorded("prices.json");
  const now = stateAt(events, events.length);
  const canvas = $("calendar").querySelector("canvas");
  const tip = $("calendar").querySelector(".tip");
  world.look("calendar");
  canvas.addEventListener("pointermove", ({ offsetX, offsetY, buttons }) =>
    tellDay(tip, buttons ? null : world.pick(offsetX, offsetY)?.day, offsetX, offsetY, canvas.clientWidth));
  canvas.addEventListener("pointerleave", () => (tip.hidden = true));
  return (visible) => (visible ? world.wake(now) : world.sleep());
});
