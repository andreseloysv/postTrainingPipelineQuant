import { apply, empty, stateAt } from "./state.js";

// How long each event stays on screen at normal speed, in milliseconds.
const HOLD = {
  started: 300,
  market: 1500,
  warmup: 70,
  eval: 900,
  tasks: 1500,
  episodes: 2000,
  orders: 2000,
  fills: 900,
  train: 1700,
  gate: 3600,
  promoted: 2000,
  league: 1300,
};
const WRITING = 2600; // recorded answers are typed out again
export const SPEEDS = [1, 2, 4, 8, 16, 32, 64];
const LATE = 250; // Timers come late, and the player catches up with that much. A hidden tab is later still.

/** Plays events like a video: there is a buffer, a playhead, a speed, and "live" follows the newest event. */
export class Player {
  constructor({ onEvent, onJump, onChange }) {
    Object.assign(this, { onEvent, onJump, onChange });
    this.speed = 1;
    this.events = [];
    this.cursor = this.wait = this.due = 0;
    this.state = empty();
    this.playing = true;
    this.live = false;
  }

  load(events, { live = false } = {}) {
    this.events = events;
    this.live = live;
    this.playing = true;
    this.seek(live ? events.length : 0);
  }

  /** New events of a running run. */
  push(event) {
    if (event.seq === undefined) {
      // Streamed text only means something at the newest moment.
      if (this.live && this.cursor === this.events.length) this.play(event);
      return;
    }
    if (event.seq <= (this.events.at(-1)?.seq ?? 0)) return;
    this.events.push(event);
    this.onChange();
    this.schedule();
  }

  play(event) {
    apply(this.state, event);
    this.onEvent(event, this.state);
  }

  schedule() {
    if (this.timer || !this.playing || this.cursor >= this.events.length) return;
    const now = performance.now();
    const behind = this.live ? this.events.length - this.cursor : 0;
    // The clock goes on from when the last event was due, not from when its timer rang: 64 times is 64 times.
    // A live view that falls behind by more than about a step catches up at once.
    this.due = behind > 24 ? now : Math.max(this.due, now - LATE) + this.wait / this.speed;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.next();
      this.schedule();
    }, this.due - now);
  }

  next() {
    const event = this.events[this.cursor++];
    this.play(event);
    const answers = event.type === "stage" && event.on && event.stage === "rollout" && this.upcoming("episodes");
    this.wait = answers ? WRITING : (HOLD[event.type] ?? 0);
    if (answers) this.type(answers.groups);
    this.onChange();
  }

  /** Recorded answers are typed again, long ones for longer, as they appeared while the run was live. */
  type(groups) {
    const [cursor, began, seconds] = [this.cursor, performance.now(), WRITING / 1000 / this.speed];
    this.onEvent({ type: "writing", groups, seconds }, this.state);
    const texts = groups.flatMap(({ samples }, task) =>
      samples.map(({ turns }, sample) => ({ task, sample, text: turns.map((turn) => turn.text).join("\n") })));
    const longest = Math.max(...texts.map(({ text }) => text.length));
    const typing = setInterval(() => {
      const share = (performance.now() - began) / 1000 / seconds / 0.95;
      if (this.cursor !== cursor || share > 1.05) return clearInterval(typing);
      for (const { text, ...where } of texts) {
        const shown = Math.min(text.length, Math.ceil(share * longest));
        this.play({ type: "text", ...where, text: text.slice(0, shown), finished: shown === text.length });
      }
    }, 100);
  }

  /** The state right after the next event, without playing it. */
  preview() {
    return stateAt(this.events, Math.min(this.events.length, this.cursor + 1));
  }

  /** The next event of a type within the current step, if it is already known. */
  upcoming(type) {
    for (let i = this.cursor; i < Math.min(this.events.length, this.cursor + 6); i++)
      if (this.events[i].type === type) return this.events[i];
    return null;
  }

  seek(cursor) {
    clearTimeout(this.timer);
    this.timer = null;
    this.wait = 0;
    this.due = performance.now();
    this.cursor = Math.max(0, Math.min(cursor, this.events.length));
    this.state = this.cursor ? stateAt(this.events, this.cursor) : empty();
    this.onJump(this.state);
    this.onChange();
    this.schedule();
  }

  /** The moment a step is complete: right before the next one begins. */
  seekStep(step) {
    const next = this.events.findIndex((e) => e.step > step);
    this.live = false;
    this.seek(next < 0 ? this.events.length : next);
  }

  toggle(playing = !this.playing) {
    this.playing = playing;
    if (playing && this.cursor >= this.events.length && !this.live) return this.seek(0);
    clearTimeout(this.timer);
    this.timer = null;
    this.due = performance.now();
    this.onChange();
    this.schedule();
  }

  goLive() {
    this.live = this.playing = true;
    this.seek(this.events.length);
  }

  get atEnd() {
    return this.cursor >= this.events.length;
  }
}
