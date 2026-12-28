import { Group } from "three";
import { Blocks } from "./blocks.js";
import { FloorText } from "./floor.js";
import { MARKET } from "./layout.js";
import { LOSS, SLATE, STONE, tone } from "./palette.js";

const RISE = 5.2; // height of a reward of 1
const SHOWN = 192; // a large exam would turn the blocks into needles; the charts show all of it
const WEEKDAYS = 7;
const HERE = { station: "market" };

/**
 * Arena: one block per held-out window. The outline is what the best order could earn there, the solid
 * body is what the policy earned. When the market adapts, the outlines shrink.
 * Real prices: a calendar of one year. Height is the day's volatility, brightness the walk-forward split.
 */
export class Market {
  constructor(scene) {
    this.earned = new Blocks(400, { rate: 5 });
    this.offered = new Blocks(400, { ghost: true, rate: 4 });
    this.group = new Group().add(this.earned.group, this.offered.group);
    this.names = Array.from({ length: 4 }, (_, row) => {
      const text = new FloorText({ x: this.row(row, 4), z: MARKET.z + MARKET.length + 0.7, along: "z", align: "right", size: 0.95 });
      this.group.add(text.mesh);
      return text;
    });
    this.months = Array.from({ length: 13 }, () => {
      const text = new FloorText({ x: MARKET.x + MARKET.depth + 0.5, z: 0, size: 0.85 });
      this.group.add(text.mesh);
      return text;
    });
    scene.add(this);
  }

  /** The names are too small to read when the calendar is one part of the loop. */
  nameMonths(visible) {
    for (const month of this.months) month.show(visible);
  }

  row(row, rows) {
    return MARKET.x + ((row + 0.5) * MARKET.depth) / rows;
  }

  show({ market, eval: report, run }) {
    if (!market) {
      this.earned.dropFrom(0);
      this.offered.dropFrom(0);
      return;
    }
    if (market.calendar) this.year(market.calendar);
    else this.windows(market, report, run);
  }

  windows({ windows }, report, run) {
    const count = Math.min(SHOWN, windows.regime.length);
    const columns = Math.ceil(count / 4);
    const pitch = MARKET.length / columns;
    const size = Math.min(1.02, pitch * 0.84);
    this.names.forEach((name, row) => name.set(run?.regimes?.[row] ?? ""));
    windows.regime.slice(0, count).forEach((regime, i) => {
      const column = Math.floor(i / 4);
      const place = { x: this.row(regime, 4), z: MARKET.z + (columns - 0.5 - column) * pitch, w: size, d: size };
      const best = Math.max(0, windows.best[i]);
      const delay = column * 0.016;
      const reward = report?.rewards[i];
      this.offered.put(i, { ...place, h: Math.max(0.07, best * RISE), color: tone(0.85), delay, info: HERE });
      if (reward === undefined) return this.earned.drop(i);
      const share = best > 0.02 ? Math.min(1, reward / best) : 0;
      const out = Math.abs(reward) <= 0.005; // stayed out of the market
      this.earned.put(i, {
        ...place,
        w: size * 0.93,
        d: size * 0.93,
        h: Math.max(0.09, Math.min(4.5, Math.abs(reward) * RISE)),
        color: out ? SLATE : reward < 0 ? LOSS : tone(0.36 + 0.42 * share),
        glow: reward > 0.02 ? 0.1 * share : 0,
        delay,
        info: HERE,
      });
    });
    this.earned.dropFrom(count);
    this.offered.dropFrom(count);
  }

  year({ first, volatility, change, close, split }) {
    this.names.forEach((name) => name.set(""));
    const start = new Date(`${first}T00:00:00Z`);
    const lead = (start.getUTCDay() + 6) % 7;
    const weeks = Math.ceil((volatility.length + lead) / WEEKDAYS);
    const pitch = MARKET.length / weeks;
    const usual = [...volatility].sort((a, b) => a - b)[Math.floor(volatility.length * 0.95)];
    volatility.forEach((v, day) => {
      const week = Math.floor((day + lead) / WEEKDAYS);
      const strength = Math.min(1.4, v / usual);
      this.earned.put(day, {
        x: this.row((day + lead) % WEEKDAYS, WEEKDAYS),
        z: MARKET.z + (weeks - 0.5 - week) * pitch,
        w: 0.72,
        d: pitch * 0.82,
        h: 0.12 + 3.1 * strength,
        color: split[day] === 1 ? STONE : split[day] === 2 ? tone(0.8 + 0.2 * strength) : tone(0.16 + 0.42 * strength),
        glow: split[day] === 2 ? 0.14 : 0,
        delay: week * 0.016,
        info: { ...HERE, day: { date: new Date(start.getTime() + day * 864e5), change: change[day], close: close[day], split: split[day] } },
      });
    });
    this.earned.dropFrom(volatility.length);
    this.offered.dropFrom(0);
    this.months.forEach((text, k) => {
      const month = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + k + 1, 1));
      const day = (month - start) / 864e5;
      text.set(day < volatility.length ? month.toLocaleDateString("en-US", { month: "short", timeZone: "UTC" }) : "");
      text.mesh.position.z = text.home.z = MARKET.z + (weeks - 0.5 - Math.floor((day + lead) / WEEKDAYS)) * pitch;
    });
  }

  /** Where a window of a regime leaves the market, for couriers. */
  exit(regime, k) {
    const row = regime < 0 ? 1.5 : regime;
    return [this.row(row, 4), 2.5, MARKET.z + ((k * 7.3) % 14) + 1];
  }

  pick(ray) {
    return this.earned.pick(ray) ?? this.offered.pick(ray);
  }

  update(dt) {
    const a = this.earned.update(dt);
    return this.offered.update(dt) || a;
  }
}
