import { h, lines, percent, say, signed, whole } from "../dom.js";
import { graded, stationName } from "../state.js";

/** Names over the stations of the loop, each with a short note on what is happening there. */
export class Labels {
  /** `make(key, name, note)` returns the element for one station. */
  constructor(world, root, stations, make) {
    this.items = new Map(stations.map(([key, name]) => {
      const [title, note] = [h("b", null, name), h("span")];
      const node = make(key, title, note);
      root.append(node);
      return [key, { node, name, title, note }];
    }));
    world.stage.onDraw(() => root.hidden || this.place(world));
  }

  place(world) {
    const { width } = world.stage.size;
    for (const [key, { x, y, line }] of world.anchors()) {
      const { node } = this.items.get(key);
      const left = x + node.offsetWidth > width;
      node.classList.toggle("below", line < 0);
      node.classList.toggle("left", left);
      node.style.setProperty("--line", `${Math.abs(line)}px`);
      node.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px) translate(${left ? "-100%" : "0"}, ${line < 0 ? "0" : "-100%"})`;
    }
  }

  show({ market, tasks, episodes, finished, run, gate, league }) {
    const text = {
      market: market && (market.calendar ? `${market.calendar.symbol}, one year` : market.efficiency > 0.005 ? `${percent(market.efficiency)} harvested` : "untouched"),
      tasks: tasks && `${run.config.rl.tasks} windows`,
      answers: run?.orders ? (episodes ? `${whole(graded(run))} per window` : tasks && "grading") : episodes ? `${percent(finished)} finished` : tasks && "writing",
      model: run && run.model.replace(/-4bit$/, ""),
      gate: gate ? `${gate.checks.filter((c) => c.passed).length} of ${gate.checks.length} passed` : run && "no exam yet",
      league: run && (league.length ? `${league.length} promoted` : "no champion yet"),
    };
    for (const [key, { name, title, note }] of this.items) {
      say(title, stationName(key, name, run));
      say(note, text[key] || "");
    }
  }

  mark(station) {
    for (const [key, { node }] of this.items) node.setAttribute("aria-current", String(key === station));
  }
}

/** Beside the pointer: what happened on the day under it, a block of the price calendar. */
export function tellDay(tip, day, x, y, width) {
  tip.hidden = !day;
  if (!day) return;
  tip.replaceChildren(...lines(
    `${signed((Math.exp(day.change) - 1) * 100, 1)}%`,
    day.date.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }),
    `closed at ${whole(day.close)} dollars`,
    ["trained on", "left out, so that nothing leaks", "judged"][day.split],
  ));
  const right = x > width / 2;
  tip.style.transform = `translate(${x + (right ? -14 : 14)}px, ${y + 14}px) translateX(${right ? "-100%" : "0"})`;
}
