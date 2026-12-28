import { h, lines, percent, signed, whole } from "./dom.js";
import { Page, STATIONS } from "./pages.js";
import { Player, SPEEDS } from "./player.js";
import { World } from "./scene/world.js";
import { Source } from "./source.js";
import { captured, era } from "./state.js";
import { Strip } from "./strip.js";
import { Tour } from "./tour.js";

const $ = (id) => document.getElementById(id);

await document.fonts.load("400 16px Inter").catch(() => {});

const world = new World($("canvas"));
const source = await new Source().open();
let station = null;
let unfollow = null;
let runId = null;

// what the pages may ask for -------------------------------------------------------------------

const ctx = {
  picked: { task: 0, sample: 0 },
  pick(choice) {
    Object.assign(ctx.picked, choice);
    refresh();
  },
  toStep(step) {
    player.seekStep(step);
  },
};
const page = new Page($("head"), $("body"), ctx);

const player = new Player({
  onEvent: (event, state) => {
    if (world.awake) world.react(event, state, player.speed);
    refresh();
  },
  onJump: (state) => {
    if (world.awake) world.show(state);
    refresh();
  },
  onChange: () => refresh(),
});

// tabs --------------------------------------------------------------------------------------------

const tabs = STATIONS.map(([key, name], i) =>
  h("button", { type: "button", role: "tab", "aria-controls": "page", "aria-keyshortcuts": String(i + 1), onclick: () => look(key) }, name));
$("tabs").append(...tabs);

function look(key, { remember = true } = {}) {
  station = STATIONS.some(([name]) => name === key) ? key : "overview";
  tabs.forEach((tab, i) => tab.setAttribute("aria-selected", String(STATIONS[i][0] === station)));
  tabs[STATIONS.findIndex(([name]) => name === station)].scrollIntoView({ block: "nearest", inline: "nearest" });
  $("main").scrollTop = 0;
  if (remember) saveUrl();
  draw();
}

function saveUrl() {
  const url = new URL(location.href);
  url.searchParams.set("run", runId ?? "");
  for (const once of ["step", "tour"]) url.searchParams.delete(once);
  url.hash = station;
  try {
    history.replaceState(null, "", url);
  } catch {
    // Inside another page the address may be out of reach. Everything else works without it.
  }
}
addEventListener("hashchange", () => look(location.hash.slice(1)));

// the 3D figure: the loop on the overview, the calendar on the market page of real prices ------------

const canvas = $("canvas");
const tip = $("tip");
let shown = null;

const tags = new Map(STATIONS.slice(1).map(([key, name]) => {
  const value = h("span");
  const node = h("button", { type: "button", tabindex: -1, onclick: () => look(key) }, h("b", null, name), value);
  $("tags").append(node);
  return [key, { node, value }];
}));

function arrange(figure) {
  if (figure === shown) return;
  shown = figure;
  $("page").toggleAttribute("data-figure", Boolean(figure));
  $("figure").hidden = !figure;
  $("tags").hidden = figure !== "loop";
  hideTip();
  if (figure) world.look(figure);
}

// It sleeps while nobody can see it: on the flat pages, and when the page is scrolled past it.
new IntersectionObserver(([{ isIntersecting }]) => (isIntersecting ? world.wake(player.state) : world.sleep())).observe($("figure"));

world.stage.onDraw(() => {
  if ($("tags").hidden) return;
  for (const [key, { x, y, line }] of world.anchors()) {
    const { node } = tags.get(key);
    const left = x + node.offsetWidth > canvas.clientWidth;
    node.classList.toggle("below", line < 0);
    node.classList.toggle("left", left);
    node.style.setProperty("--line", `${Math.abs(line)}px`);
    node.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px) translate(${left ? "-100%" : "0"}, ${line < 0 ? "0" : "-100%"})`;
  }
});

function drawTags({ market, tasks, episodes, finished, run, gate, league }) {
  const text = {
    market: market && (market.calendar ? `${market.calendar.symbol}, one year` : market.efficiency > 0.005 ? `${percent(market.efficiency)} harvested` : "untouched"),
    tasks: tasks && `${run.config.rl.tasks} windows`,
    answers: episodes ? `${percent(finished)} finished` : tasks && "writing",
    model: run && run.model.replace(/-4bit$/, ""),
    gate: gate ? `${gate.checks.filter((c) => c.passed).length} of ${gate.checks.length} passed` : run && "no exam yet",
    league: run && (league.length ? `${league.length} promoted` : "no champion yet"),
  };
  for (const [key, { value }] of tags) if (value.textContent !== (text[key] || "")) value.textContent = text[key] || "";
}

canvas.addEventListener("pointermove", ({ offsetX, offsetY, buttons }) => {
  const under = buttons ? null : world.pick(offsetX, offsetY);
  const day = shown === "calendar" ? under?.day : null;
  canvas.classList.toggle("pointing", shown === "loop" && Boolean(under));
  for (const [key, { node }] of tags) node.setAttribute("aria-current", String(shown === "loop" && under?.station === key));
  tip.hidden = !day;
  if (!day) return;
  tip.replaceChildren(...lines(
    `${signed((Math.exp(day.change) - 1) * 100, 1)}%`,
    day.date.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }),
    `closed at ${whole(day.close)} dollars`,
    ["trained on", "left out, so that nothing leaks", "judged"][day.split],
  ));
  const right = offsetX > canvas.clientWidth / 2;
  tip.style.transform = `translate(${offsetX + (right ? -14 : 14)}px, ${offsetY + 14}px) translateX(${right ? "-100%" : "0"})`;
});
canvas.addEventListener("pointerleave", hideTip);
let pressed = [0, 0];
canvas.addEventListener("pointerdown", ({ offsetX, offsetY }) => (pressed = [offsetX, offsetY]));
canvas.addEventListener("click", ({ offsetX, offsetY }) => {
  const turned = Math.hypot(offsetX - pressed[0], offsetY - pressed[1]) > 4;
  const under = turned || shown !== "loop" ? null : world.pick(offsetX, offsetY);
  if (under) look(under.station);
});

function hideTip() {
  tip.hidden = true;
  for (const { node } of tags.values()) node.removeAttribute("aria-current");
}

// playback --------------------------------------------------------------------------------------

const icon = (path) => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${path}"/></svg>`;
const PLAY = icon("M4 2.5v11l9-5.5z");
const PAUSE = icon("M4 2.5h3v11H4zM9 2.5h3v11H9z");
const playButton = h("button", { type: "button", class: "button icon", "aria-keyshortcuts": "Space", onclick: () => player.toggle() });
const speedButton = h("button", { type: "button", class: "button speed", title: "Playback speed", onclick: () => {
  player.speed = SPEEDS[(SPEEDS.indexOf(player.speed) + 1) % SPEEDS.length];
  refresh();
} });
const liveButton = h("button", { type: "button", class: "button", hidden: true, onclick: () => player.goLive() }, "Go live");
const stripRoot = h("div", { class: "strip", role: "slider", tabindex: 0, "aria-label": "Training step", "aria-valuemin": 0 }, h("canvas"));
const output = h("output");
$("player").append(h("div", { class: "group" }, playButton, speedButton, liveButton), stripRoot, output);
const strip = new Strip(stripRoot, { onSeek: (step) => player.seekStep(step) });
const tour = new Tour($("tour"), { player, look });

// drawing: at most once per frame, and not more often than eyes can follow ------------------------

let asked = false;
let drawn = 0;
function refresh() {
  if (asked) return;
  asked = true;
  const wait = Math.max(0, 90 - (performance.now() - drawn));
  setTimeout(() => requestAnimationFrame(draw), wait);
}

function draw() {
  asked = false;
  drawn = performance.now();
  if (!station) return;
  const { state } = player;
  page.show(station, state);
  $("page").toggleAttribute("data-empty", !player.events.length);
  arrange(player.events.length ? page.figure : null);
  strip.draw(state.step);
  const paused = !player.playing || (player.atEnd && !player.live);
  playButton.innerHTML = paused ? PLAY : PAUSE;
  playButton.setAttribute("aria-label", paused ? "Play" : "Pause");
  speedButton.textContent = `${player.speed}×`;
  speedButton.setAttribute("aria-label", `Speed ${player.speed} times`);
  liveButton.hidden = !unfollow || player.live;
  const now = state.market ? era(state.market.generation, state.market.calendar) : "";
  output.replaceChildren(h("b", null, `Step ${state.step} of ${strip.steps}`), now);
  drawTags(state);
  world.write(now, state.run ? note(state) : "");
  showNotice(state);
}

function note(state) {
  const share = captured(state);
  if (share === null) return state.eval ? `reward ${signed(state.eval.score, 3)} per window` : "";
  return share > 0 ? `earns ${percent(share)} of what is left` : "loses money for now";
}

function showNotice(state) {
  const notice = $("notice");
  const text = state.error ?? (state.status === "loading" ? `Loading ${state.loading.model}` : player.events.length ? "" : notice.textContent);
  notice.classList.toggle("error", Boolean(state.error));
  notice.textContent = text;
  notice.hidden = !text || tour.open;
}

function complain(message) {
  $("notice").hidden = false;
  $("notice").classList.add("error");
  $("notice").textContent = message;
}

// runs --------------------------------------------------------------------------------------------

async function listRuns() {
  const runs = await source.runs();
  $("run").replaceChildren(...runs.map(({ id, name }) => h("option", { value: id }, name)));
  return runs;
}

/** `watch`: play a run that is still going from its first step instead of jumping to its newest one.
 *  The fast policy trains quicker than anyone can follow. */
async function openRun(id, runs, { watch = false } = {}) {
  const run = runs.find((r) => r.id === id) ?? runs[0];
  if (!run) return complain("There is no run to show yet. Start one with “New run”.");
  unfollow?.();
  unfollow = null;
  tour.close();
  runId = run.id;
  $("run").value = run.id;
  const events = await source.events(run.id);
  strip.clear();
  events.forEach((event) => strip.take(event));
  player.load(events, { live: run.live && !watch });
  if (run.live)
    unfollow = source.follow(run.id, events.at(-1)?.seq ?? 0, (event) => {
      if (event.seq) strip.take(event);
      player.push(event);
      if (event.type !== "finished" && event.type !== "failed") return;
      unfollow?.();
      unfollow = null;
      listRuns().then(() => ($("run").value = runId));
    });
  else player.seek(trailer(events));
  saveUrl();
}

/** Where a recorded run starts playing: the step in which a champion is promoted, so that the whole
 *  loop passes by within seconds. */
function trailer(events) {
  const promoted = events.filter((e) => e.type === "promoted");
  const step = (promoted[1] ?? promoted[0])?.step ?? Math.ceil((events.at(-1)?.step ?? 0) / 2);
  return Math.max(0, events.findIndex((e) => e.step === step));
}

$("run").addEventListener("change", async (event) => openRun(event.target.value, await source.runs()).catch((e) => complain(e.message)));

// starting a run ------------------------------------------------------------------------------------

if (source.server) {
  $("new-run").hidden = false;
  $("new-run").addEventListener("click", () => toggleLauncher($("launcher").hidden));
}

function toggleLauncher(open, message = "") {
  $("launcher").hidden = !open;
  $("new-run").setAttribute("aria-expanded", String(open));
  if (!open) return;
  const start = (config) => async () => {
    try {
      const { run } = await source.start(config.file);
      toggleLauncher(false);
      player.speed = config.quick ? 4 : 1;
      await openRun(String(run), await listRuns(), { watch: config.quick });
    } catch (error) {
      toggleLauncher(true, error.message);
    }
  };
  const choices = [
    ...source.server.configs.map((config) =>
      h("button", { type: "button", onclick: start(config), disabled: Boolean(config.missing) }, h("b", null, config.name), h("span", null, config.says), config.missing && h("span", { class: "missing" }, config.missing))),
    unfollow && h("button", { type: "button", onclick: () => source.stop().then(() => toggleLauncher(false)) }, h("b", null, "Stop the running run"), h("span", null, "Its results and checkpoints are kept.")),
    h("p", { class: message ? "error" : "" }, message || "One run at a time. It keeps running if you close this page."),
  ];
  $("launcher").replaceChildren(...choices.filter(Boolean));
}

// keys -------------------------------------------------------------------------------------------------

addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey || event.target.matches("select, input, textarea")) return;
  const button = event.target.matches("button, summary, a");
  if (event.key === " " && !button) {
    event.preventDefault();
    player.toggle();
  } else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
    const way = event.key === "ArrowRight" ? 1 : -1;
    if (tour.open) tour.go(tour.k + way);
    else player.seekStep(Math.max(0, player.state.step + way));
  } else if (/^[1-7]$/.test(event.key)) look(STATIONS[event.key - 1][0]);
  else if (event.key === "t") tour.start();
  else if (event.key === "Escape") {
    if (tour.open) tour.close();
    else if (!$("launcher").hidden) toggleLauncher(false);
    else look("overview");
  }
});

$("tour-open").addEventListener("click", () => tour.start());

// go -----------------------------------------------------------------------------------------------------

const params = new URLSearchParams(location.search);
look(location.hash.slice(1), { remember: false });
try {
  await openRun(params.get("run"), await listRuns());
  if (params.has("step")) player.seekStep(Number(params.get("step")));
  if (params.has("tour")) tour.start();
} catch (error) {
  complain(error.message);
}
window.reflexive = { world, player, look }; // for the console, and for screenshots
