import { Vector3 } from "three";
import { Couriers, arc, ride } from "./couriers.js";
import { FloorText, Track, grid } from "./floor.js";
import { Gates, League } from "./gates.js";
import { Lanes } from "./lanes.js";
import { GATES, LANES, LEAGUE, MARKET, MODEL, RING, VIEWS } from "./layout.js";
import { Market } from "./market.js";
import { Model } from "./model.js";
import { AMBER, LOSS, tone } from "./palette.js";
import { Stage } from "./stage.js";

// Above this speed nobody could follow single cubes, so only the blocks themselves move.
const FLOURISH_UP_TO = 6;

// Where the label of each station points, and the length of its line. Negative: the label hangs below.
const ANCHORS = {
  market: { at: [MARKET.x, 1, MARKET.z + 11], line: 96 },
  tasks: { at: [LANES.past + 8, 1.4, LANES.back + 0.6], line: 44 },
  answers: { at: [LANES.answers + 6.5, 2.4, LANES.back + 0.6], line: 44 },
  model: { at: [MODEL.x + MODEL.side / 2, 0, MODEL.z - 0.6], line: -34 },
  gate: { at: [GATES.first - 3 * GATES.gap, 0, GATES.z + 2], line: -44 },
  league: { at: [LEAGUE.x - 2.4, 0, LEAGUE.z + 2.2], line: -30 },
};

/** The whole scene. `show` draws a state; `react` adds the motion that explains an event. */
export class World {
  constructor(canvas) {
    const stage = (this.stage = new Stage(canvas));
    stage.scene.add((this.floor = grid()));
    this.track = stage.add(new Track(RING, 3));
    this.couriers = stage.add(new Couriers());
    this.stations = {
      market: new Market(stage),
      lanes: new Lanes(stage),
      model: new Model(stage),
      gates: new Gates(stage),
      league: new League(stage),
    };
    this.title = new FloorText({ x: -4.6, z: 1.4, size: 2.5, weight: 200, opacity: 0.92 });
    this.note = new FloorText({ x: -4.5, z: 4, size: 0.92, opacity: 0.5 });
    stage.scene.add(this.title.mesh, this.note.mesh);
    stage.frame(VIEWS.loop, true);
  }

  get awake() {
    return this.stage.awake;
  }

  /** Someone can see the figure again: draw what is true now. */
  wake(state) {
    this.show(state);
    this.stage.wake();
  }

  sleep() {
    this.stage.sleep();
  }

  /** Two lines on the floor inside the ring. */
  write(title, note) {
    const changed = this.title.set(title);
    if (this.note.set(note) || changed) this.stage.dirty = true;
  }

  show(state) {
    this.couriers.clear();
    this.track.light(null);
    this.stations.model.run(0);
    for (const station of Object.values(this.stations)) station.show(state);
  }

  look(figure) {
    const { market, ...others } = this.stations;
    const rest = [this.floor, this.track.group, this.couriers.group, this.title.mesh, this.note.mesh, ...Object.values(others).map((s) => s.group)];
    for (const thing of rest) thing.visible = figure === "loop";
    market.nameMonths(figure === "calendar");
    this.stage.frame(VIEWS[figure]);
  }

  react(event, state, speed) {
    const { market, lanes, model, gates, league } = this.stations;
    const lively = speed <= FLOURISH_UP_TO && !this.stage.calm.matches;
    const pace = 1 / speed;
    switch (event.type) {
      case "started":
      case "warmup":
        model.show(state);
        break;
      case "market":
        market.show(state);
        break;
      case "eval":
        market.show(state);
        league.show(state);
        break;
      case "stage":
        this.stageLight(event, lively);
        break;
      case "tasks":
        lanes.show(state);
        if (lively) this.deliver(event.tasks, state, pace);
        break;
      case "writing":
        if (lively) this.type(event);
        break;
      case "text":
        lanes.write(event.task, event.sample, state.tasks.length, Math.min(1, event.text.length / 190), event.finished);
        break;
      case "episodes":
      case "orders":
        lanes.show(state);
        break;
      case "train":
        model.show(state);
        if (lively) this.credit(state, pace);
        break;
      case "gate":
        if (lively) gates.run(event, this.track, this.couriers, pace);
        else gates.show(state);
        break;
      case "promoted":
        if (lively) this.crown(pace);
        break;
      case "league":
        league.show(state);
        break;
      case "finished":
      case "failed":
        this.track.light(null);
        model.run(0);
        break;
    }
  }

  /** Light the part of the track, and the direction of the model's inner wave, that belong to a stage. */
  stageLight({ stage, on }, lively) {
    const { track } = this;
    const at = (x, z) => track.near(x, z);
    const parts = {
      market: [at(-9, 12), at(-9, -4)],
      forge: [at(-9, 4), at(-2, -8)],
      rollout: [at(17, -8), at(21, 1)],
      verify: [at(2, -8), at(20, -8)],
      train: [at(17, -8), at(21, 1)],
      warmup: [at(17, -8), at(21, 1)],
      gate: [at(21, 5), at(4, 15)],
      league: [at(4, 15), at(-9, 12)],
    };
    if (on) track.light(parts[stage] ?? null);
    else if (!lively) track.light(null);
    const wave = { rollout: 1, gate: 1, train: -1, warmup: -1 }[stage] ?? 0;
    this.stations.model.run(on && lively ? wave : 0);
  }

  /** New windows are cut from the market and land at the start of their lanes. */
  deliver(tasks, state, pace) {
    const { market, lanes } = this.stations;
    tasks.forEach((task, i) => {
      const regime = state.run?.regimes?.indexOf(task.regime) ?? -1;
      const from = market.exit(regime, i + state.step);
      for (let k = 0; k < 5; k++)
        this.couriers.send({
          route: arc(from, lanes.entry(i, tasks.length), 1.6),
          seconds: 0.95 * pace,
          delay: (i * 0.05 + k * 0.06) * pace,
          size: 0.62 - k * 0.09,
          color: AMBER,
        });
    });
  }

  /** Tokens fly from the model to every answer that is being written. */
  type({ groups, seconds }) {
    const { lanes, model } = this.stations;
    const parts = 6;
    lanes.samples = groups[0].samples.length;
    groups.forEach((group, i) =>
      group.samples.forEach((_, j) => {
        for (let k = 0; k < parts; k++)
          this.couriers.send({
            route: arc(model.peak, lanes.spot(i, j, groups.length, lanes.samples), 1.4),
            seconds: 0.2 * seconds,
            delay: seconds * ((0.7 * k) / parts + 0.01 * j),
            size: 0.2,
            glow: 1.1,
            color: AMBER,
          });
      }));
  }

  /** Credit flows back into the model: bright for better than the group, dark for worse. */
  credit(state, pace) {
    const { lanes } = this.stations;
    const lanesCount = state.tasks.length;
    const end = this.track.near(MODEL.x, MODEL.z - MODEL.side / 2);
    state.episodes?.forEach((group, i) => {
      group.samples.forEach((sample, j) => {
        const credit = Math.min(1, Math.abs(sample.advantage) / 0.5);
        if (credit < 0.08) return;
        const spot = lanes.spot(i, j, lanesCount, group.samples.length);
        const start = this.track.near(Math.min(spot[0], 18), RING[0][1]);
        const drop = this.track.at(start);
        const color = sample.advantage > 0 ? tone(0.6 + 0.25 * credit) : LOSS;
        const size = 0.22 + 0.3 * credit;
        const delay = (0.05 * j + 0.03 * i) * pace;
        this.couriers.send({
          route: arc(spot, [drop.x, 0.12, drop.z], 0.6),
          seconds: 0.45 * pace,
          delay,
          size,
          color,
          arrive: () => this.couriers.send({ route: ride(this.track, start, end), seconds: 0.75 * pace, size, color }),
        });
      });
    });
  }

  /** The new champion drives on, and what it learned reaches the market. */
  crown(pace) {
    const from = this.track.near(GATES.first - 5 * GATES.gap - 2, GATES.z);
    const to = this.track.near(-9, 6);
    for (let k = 0; k < 7; k++)
      this.couriers.send({
        route: ride(this.track, from, to),
        seconds: 1.5 * pace,
        delay: k * 0.09 * pace,
        size: k ? 0.5 - 0.05 * k : 1.2,
        color: AMBER,
        glow: 0.7,
      });
  }

  anchors() {
    return Object.entries(ANCHORS).map(([station, { at, line }]) => [station, { ...this.stage.project(new Vector3(...at)), line }]);
  }

  /** What lies under a pixel: `{ station }`, with the `day` where a block of the calendar is hit. */
  pick(x, y) {
    const ray = this.stage.ray(x, y);
    let best = null;
    for (const station of Object.values(this.stations)) {
      const hit = station.pick(ray);
      if (hit && (!best || hit.distance < best.distance)) best = hit;
    }
    return best?.info ?? null;
  }
}
