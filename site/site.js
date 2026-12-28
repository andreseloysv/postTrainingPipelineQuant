// The charts and the two 3D figures of the landing page. They are the ones of the replay.
import { LineChart, legend } from "./replay/charts.js";
import { signed } from "./replay/dom.js";

const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const LEARNING = "var(--learning)";
const FROZEN = "var(--frozen)";
const wide = matchMedia("(min-width: 60rem)");

// charts: on wide screens every line has its name at its end, on small ones above the picture ---------

const names = (slot, ...entries) => wide.matches || slot.append(legend(...entries));

const charts = {
  curve(slot) {
    const run = data.runs[Number(slot.dataset.run)];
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
      cover: data.runs.flatMap(({ policy, best }) => [...policy, ...best].map(([, reward]) => reward)),
    });
    return chart;
  },

  window(slot) {
    const { path, ahead } = data.window;
    names(slot, ["past", "line", LEARNING], ["future", "line", "var(--ink)"]);
    const hours = (prices, from) => prices.map((price, k) => [from + 2 * k, price]);
    const chart = new LineChart({
      height: 300,
      label: "The price of the window, 96 hours before the decision and 24 after it",
      x: "Hour",
      format: (v) => `${signed(v, Number.isInteger(v) ? 0 : 1)}%`,
      says: (hour) => (hour ? `${Math.abs(hour)} hours ${hour < 0 ? "before" : "after"} the decision` : "the decision"),
      names: wide.matches ? 84 : 0,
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
    names(slot, ["keeps learning", "line", LEARNING], ["frozen", "line", FROZEN], ["best possible", "dashes"]);
    const chart = new LineChart({
      height: 420,
      label: "Reward in each generation of the market, learning and frozen champion",
      x: "Generation",
      names: wide.matches ? 116 : 0,
      stepped: false,
    });
    const line = (k) => data.league.map((row) => [row[0], row[k]]);
    chart.update({
      series: [
        { name: "keeps learning", color: LEARNING, points: line(2) },
        { name: "frozen", color: FROZEN, points: line(3) },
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
