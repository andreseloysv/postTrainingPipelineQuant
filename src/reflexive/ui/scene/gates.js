import { Group } from "three";
import { Blocks } from "./blocks.js";
import { ride } from "./couriers.js";
import { GATES, LEAGUE, MODEL } from "./layout.js";
import { AMBER, FAIL, LOSS, PASS, FROZEN, STONE, tone } from "./palette.js";
import { rivals } from "../state.js";

const COUNT = 6;
const PARTS = 3;
const TALL = 3.1;
const WIDE = 3.3;

/** Six checks in a row. A checkpoint has to pass every one of them to become the next champion. */
export class Gates {
  constructor(scene) {
    this.frames = new Blocks(COUNT * PARTS, { rate: 9 });
    this.group = new Group().add(this.frames.group);
    scene.add(this);
  }

  x(i) {
    return GATES.first - i * GATES.gap;
  }

  paint(i, check, delay = 0) {
    const color = check ? (check.passed ? PASS : FAIL) : STONE;
    const glow = check ? 0.35 : 0;
    const post = { x: this.x(i), w: 0.24, d: 0.24, h: TALL, color, glow, delay, info: { station: "gate" } };
    this.frames.put(i * PARTS, { ...post, z: GATES.z - WIDE / 2 });
    this.frames.put(i * PARTS + 1, { ...post, z: GATES.z + WIDE / 2 });
    this.frames.put(i * PARTS + 2, { ...post, y: TALL, z: GATES.z, h: 0.24, d: WIDE + 0.24 });
  }

  show({ gate }) {
    for (let i = 0; i < COUNT; i++) this.paint(i, gate?.checks[i]);
  }

  /** The checkpoint leaves the model and drives through the frames until one stops it. */
  run({ checks, passed }, track, couriers, pace) {
    for (let i = 0; i < COUNT; i++) this.paint(i, null);
    const from = track.near(MODEL.x, MODEL.z + MODEL.side / 2);
    const stop = checks.findIndex((check) => !check.passed);
    const last = passed ? this.x(COUNT - 1) - 2 : this.x(stop) + 0.75;
    const to = track.near(last, GATES.z);
    const seconds = pace * (passed ? 2.6 : 1.1 + 0.25 * stop);
    couriers.send({ route: ride(track, from, to), seconds, size: 1.25, color: AMBER, glow: 0.5 });
    checks.forEach((check, i) => {
      const gone = track.near(this.x(i), GATES.z) - from;
      const share = Math.min(1, gone / (to - from));
      // The inverse of the couriers' ease-in-out, so a frame lights up as the cube arrives.
      const when = 0.5 - Math.sin(Math.asin(1 - 2 * share) / 3);
      this.paint(i, check, seconds * (i > stop && stop >= 0 ? 1 + 0.12 * (i - stop) : when));
    });
  }

  pick(ray) {
    return this.frames.pick(ray);
  }

  update(dt) {
    return this.frames.update(dt);
  }
}

const MOST = 12;
const TALLEST = 3.4;

/** For every market generation: the policy that kept learning, and the first champion, left as it was. */
export class League {
  constructor(scene) {
    this.bars = new Blocks(MOST * 2, { rate: 5 });
    this.group = new Group().add(this.bars.group);
    scene.add(this);
  }

  show(state) {
    const rows = rivals(state).slice(-MOST);
    const pitch = Math.min(1.45, (LEAGUE.x - LEAGUE.end) / Math.max(rows.length, 1));
    const size = Math.min(1, pitch * 0.74);
    const scale = TALLEST / Math.max(0.05, ...rows.flatMap((row) => [Math.abs(row.learning), Math.abs(row.frozen)]));
    rows.forEach((row, i) => {
      [["learning", LEAGUE.z], ["frozen", LEAGUE.z + 1.35]].forEach(([who, z], k) => {
        const score = row[who];
        this.bars.put(i * 2 + k, {
          x: LEAGUE.x - (i + 0.5) * pitch,
          z,
          w: size,
          d: size,
          h: Math.max(0.1, Math.abs(score) * scale),
          color: score < 0 ? LOSS : k ? FROZEN : tone(0.72),
          glow: k || score < 0 ? 0 : 0.12,
          delay: i * 0.03,
          info: { station: "league" },
        });
      });
    });
    this.bars.dropFrom(rows.length * 2);
  }

  pick(ray) {
    return this.bars.pick(ray);
  }

  update(dt) {
    return this.bars.update(dt);
  }
}
