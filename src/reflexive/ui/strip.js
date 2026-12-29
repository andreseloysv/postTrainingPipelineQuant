// The timeline: one bar per training step (average reward while exploring), a mark per exam, a line per
// promotion, and the playhead. Drag it like a video.

import { era } from "./state.js";

const colour = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export class Strip {
  constructor(root, { onSeek }) {
    this.root = root;
    this.canvas = root.querySelector("canvas");
    this.onSeek = onSeek;
    this.clear();
    const seek = (event) => {
      const box = root.getBoundingClientRect();
      onSeek(Math.round(((event.clientX - box.left) / box.width) * this.steps));
    };
    root.addEventListener("pointerdown", (event) => {
      root.setPointerCapture(event.pointerId);
      seek(event);
    });
    root.addEventListener("pointermove", (event) => root.hasPointerCapture(event.pointerId) && seek(event));
    new ResizeObserver(() => this.draw()).observe(root);
  }

  clear() {
    this.rewards = [];
    this.exams = [];
    this.promotions = [];
    this.steps = 1;
    this.real = false;
    this.known = 0;
    this.step = 0;
  }

  take(event) {
    if (event.type === "started") this.steps = event.config.steps;
    if (event.type === "market") this.real = Boolean(event.calendar);
    if (event.type === "train") this.rewards[event.step] = event.reward;
    if (event.type === "gate") this.exams.push(event);
    if (event.type === "promoted") this.promotions.push(event);
    if (event.type === "finished" && event.status !== "running") this.steps = Math.max(1, this.known);
    this.known = Math.max(this.known, event.step ?? 0);
  }

  draw(step = this.step) {
    this.step = step;
    const { clientWidth: width, clientHeight: height } = this.root;
    const ratio = Math.min(2, devicePixelRatio);
    if (!width) return;
    if (this.canvas.width !== width * ratio || this.canvas.height !== height * ratio) {
      this.canvas.width = width * ratio;
      this.canvas.height = height * ratio;
    }
    const pen = this.canvas.getContext("2d");
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, height);
    const slot = width / this.steps;
    const x = (s) => s * slot;
    const middle = height * 0.6;
    const reach = Math.max(0.25, ...this.rewards.filter((r) => r !== undefined).map(Math.abs));
    const scale = (height * 0.36) / reach;

    pen.fillStyle = colour("--hair");
    pen.fillRect(0, middle, width, 1);
    pen.fillStyle = colour("--hair-strong");
    pen.fillRect(0, middle, x(this.known), 1);

    const thick = Math.max(1, Math.min(10, slot * 0.7));
    this.rewards.forEach((reward, s) => {
      pen.globalAlpha = s <= step ? 1 : 0.32;
      pen.fillStyle = colour(reward < 0 ? "--loss" : "--learning");
      const tall = Math.max(1, Math.abs(reward) * scale);
      pen.fillRect(x(s - 0.5) - thick / 2, reward < 0 ? middle + 1 : middle - tall, thick, tall);
    });

    pen.font = `400 11px Inter, sans-serif`;
    this.promotions.forEach(({ step: s, generation }, k) => {
      const at = Math.min(width - 1, Math.round(x(s)));
      pen.globalAlpha = s <= step ? 1 : 0.45;
      pen.fillStyle = colour("--hair-strong");
      pen.fillRect(at, 0, 1, height);
      pen.fillStyle = colour("--mut");
      const text = era(generation, this.real);
      // A promotion at the last step has its name on the left, next to the one of the promotion before it.
      const last = s === this.steps;
      const room = last ? x(s - (this.promotions[k - 1]?.step ?? 0)) / 2 : x((this.promotions[k + 1]?.step ?? this.steps) - s);
      const label = room > pen.measureText(text).width + 12 ? text : text.replace(/\D+/, "");
      pen.textAlign = last ? "right" : "left";
      pen.fillText(label, last ? at - 6 : at + 6, 11);
    });
    this.exams.forEach(({ step: s, passed }) => {
      pen.globalAlpha = s <= step ? 1 : 0.45;
      pen.fillStyle = colour(passed ? "--go" : "--dim");
      pen.fillRect(Math.min(width - 5, Math.round(x(s)) - 2), height - 5, 5, 5);
    });
    pen.globalAlpha = 1;
    pen.fillStyle = colour("--ink");
    pen.fillRect(Math.min(width - 2, Math.max(0, Math.round(x(step)) - 1)), 0, 2, height);

    this.root.setAttribute("aria-valuemax", this.steps);
    this.root.setAttribute("aria-valuenow", step);
    this.root.setAttribute("aria-valuetext", `Step ${step} of ${this.steps}`);
  }
}
