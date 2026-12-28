import { Group } from "three";
import { Blocks } from "./blocks.js";
import { LANES } from "./layout.js";
import { AMBER, LOSS, tone } from "./palette.js";

const PAST = 48;
const AHEAD = 12;
const BARS = PAST + AHEAD;
const MOST_LANES = 12; // as many as the pipeline stores, see pipeline.py
const MOST_ANSWERS = 8;
const UNIT = 1.5; // height of a reward of 1

/** Height of a reward: a failed episode (-1) lies almost on the floor. */
const level = (reward) => 0.3 + (Math.min(1.3, Math.max(-1, reward)) + 1) * UNIT;

/**
 * One lane per task. Left, the prices the model may read. Then their future, an outline until the
 * verifier reveals it. Right, the answers: height is the reward, the glass plate the group's mean.
 * Only the distance to that plate trains the model.
 */
export class Lanes {
  constructor(scene) {
    this.prices = new Blocks(MOST_LANES * BARS, { rate: 8 });
    this.hidden = new Blocks(MOST_LANES * AHEAD, { ghost: true, rate: 8 });
    this.answers = new Blocks(MOST_LANES * MOST_ANSWERS, { rate: 6 });
    this.drafts = new Blocks(MOST_LANES * MOST_ANSWERS, { ghost: true, rate: 9 });
    this.means = new Blocks(MOST_LANES, { ghost: true, rate: 6 });
    this.actors = [this.prices, this.hidden, this.answers, this.drafts, this.means];
    this.group = new Group().add(...this.actors.map((a) => a.group));
    scene.add(this);
  }

  lane(i, lanes) {
    const pitch = LANES.depth / Math.max(4, lanes);
    return { z: LANES.back + (i + 0.5 + Math.max(0, 4 - lanes) / 2) * pitch, pitch };
  }

  answer(i, j, lanes, samples) {
    const { z, pitch } = this.lane(i, lanes);
    const step = LANES.width / Math.max(6, samples);
    return { x: LANES.answers + (j + 0.5) * step, z, w: Math.min(0.96, step * 0.76), d: Math.min(0.96, pitch * 0.7) };
  }

  show({ tasks, texts, episodes }) {
    if (!tasks) return this.actors.forEach((a) => a.dropFrom(0));
    this.showPrices(tasks, episodes !== null);
    this.showAnswers(tasks, texts, episodes);
  }

  showPrices(tasks, revealed) {
    const lanes = tasks.length;
    const step = (LANES.end - LANES.past) / BARS;
    tasks.forEach((task, i) => {
      const { z, pitch } = this.lane(i, lanes);
      const all = [...task.path, ...task.ahead];
      const low = Math.min(...all);
      const span = Math.max(...all) - low || 1;
      const tall = 0.25 + pitch * 0.5;
      all.forEach((price, k) => {
        const share = (price - low) / span;
        const box = { x: LANES.past + (k + 0.5) * step, z, w: step * 0.82, d: Math.min(1.3, pitch * 0.56), h: 0.14 + tall * share };
        const known = k < PAST;
        const slot = i * BARS + k;
        const info = { station: "tasks" };
        if (known) this.prices.put(slot, { ...box, color: tone(0.16 + 0.44 * share), delay: k * 0.009, info });
        else {
          const ghost = i * AHEAD + k - PAST;
          this.hidden.put(ghost, { ...box, color: tone(0.7), delay: k * 0.009, info });
          if (revealed) this.prices.put(slot, { ...box, color: tone(0.84), delay: (k - PAST) * 0.03, info });
          else this.prices.drop(slot);
        }
      });
    });
    this.prices.dropFrom(lanes * BARS);
    this.hidden.dropFrom(lanes * AHEAD);
  }

  showAnswers(tasks, texts, episodes) {
    const lanes = tasks.length;
    if (!episodes) {
      this.answers.dropFrom(0);
      this.means.dropFrom(0);
      this.drafts.dropFrom(0);
      for (const [key, { text, finished }] of texts) {
        const [i, j] = key.split("-").map(Number);
        this.write(i, j, lanes, Math.min(1, text.length / 190), finished);
      }
      return;
    }
    const samples = episodes[0].samples.length;
    episodes.forEach(({ samples: group, mean }, i) => {
      group.forEach((sample, j) => {
        const slot = i * MOST_ANSWERS + j;
        const failed = !sample.order;
        const credit = Math.min(1, Math.abs(sample.advantage) / 0.5);
        const good = sample.advantage > 0;
        const place = this.answer(i, j, lanes, samples);
        this.drafts.drop(slot);
        this.answers.put(slot, {
          ...place,
          h: level(sample.reward),
          color: failed ? LOSS : good ? tone(0.56 + 0.3 * credit) : tone(0.36 - 0.12 * credit),
          glow: good ? 0.3 * credit : 0,
          delay: 0.15 + j * 0.03,
          info: { station: "answers" },
        });
      });
      const { z, pitch } = this.lane(i, lanes);
      this.means.put(i, {
        x: LANES.answers + LANES.width / 2,
        y: level(mean),
        z,
        w: LANES.width + 0.2,
        h: 0.03,
        d: pitch * 0.86,
        color: tone(1),
        glow: 0.2,
        delay: 0.5,
      });
    });
    this.means.dropFrom(lanes);
  }

  /** An answer that is still being written: an outline that grows with the text. */
  write(i, j, lanes, share, finished) {
    this.samples = Math.max(this.samples ?? 6, j + 1);
    this.drafts.put(i * MOST_ANSWERS + j, {
      ...this.answer(i, j, lanes, this.samples),
      h: 0.15 + share * level(0),
      color: finished ? tone(0.8) : AMBER,
      glow: finished ? 0 : 0.9,
      info: { station: "answers" },
    });
  }

  entry(i, lanes) {
    return [LANES.past, 0.3, this.lane(i, lanes).z];
  }

  spot(i, j, lanes, samples) {
    const { x, z } = this.answer(i, j, lanes, samples);
    return [x, level(0), z];
  }

  pick(ray) {
    const hits = [this.answers, this.drafts, this.prices].map((b) => b.pick(ray)).filter(Boolean);
    return hits.sort((a, b) => a.distance - b.distance)[0] ?? null;
  }

  update(dt) {
    let moving = false;
    for (const actor of this.actors) moving = actor.update(dt) || moving;
    return moving;
  }
}
