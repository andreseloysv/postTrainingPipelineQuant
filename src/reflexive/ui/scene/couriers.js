import { Blocks } from "./blocks.js";

export const arc = (from, to, height) => (t) => [
  from[0] + (to[0] - from[0]) * t,
  from[1] + (to[1] - from[1]) * t + 4 * height * t * (1 - t),
  from[2] + (to[2] - from[2]) * t,
];

export const ride = (track, from, to, y = 0.12) => (t) => {
  const { x, z } = track.at(from + (to - from) * t);
  return [x, y, z];
};

/** Small cubes that carry something from one station to the next. */
export class Couriers {
  constructor(capacity = 220) {
    this.blocks = new Blocks(capacity, { rate: 1e4 });
    this.group = this.blocks.group;
    this.trips = [];
    this.free = Array.from({ length: capacity }, (_, i) => i);
  }

  send({ route, seconds, delay = 0, size = 0.34, color, glow = 0.5, arrive }) {
    if (!this.free.length) return arrive?.();
    this.trips.push({ slot: this.free.pop(), route, seconds, age: -delay, size, color, glow, arrive });
  }

  clear() {
    for (const trip of this.trips) this.release(trip);
    this.trips = [];
  }

  release(trip) {
    this.blocks.drop(trip.slot);
    this.free.push(trip.slot);
  }

  update(dt) {
    if (!this.trips.length) return this.blocks.update(dt);
    this.trips = this.trips.filter((trip) => {
      trip.age += dt;
      const t = trip.age / trip.seconds;
      if (t < 0) return true;
      if (t >= 1) {
        this.release(trip);
        trip.arrive?.();
        return false;
      }
      const eased = t * t * (3 - 2 * t);
      const [x, y, z] = trip.route(eased);
      const size = trip.size * Math.min(1, 8 * t, 8 * (1 - t));
      this.blocks.put(trip.slot, { x, y, z, w: size, h: size, d: size, color: trip.color, glow: trip.glow, jump: true });
      return true;
    });
    this.blocks.update(dt);
    return true;
  }
}
