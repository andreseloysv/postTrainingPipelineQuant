import { Group } from "three";
import { Blocks } from "./blocks.js";
import { MODEL } from "./layout.js";
import { STONE, tone } from "./palette.js";

const MOST_LAYERS = 40;
const GRID = 4; // a layer is drawn as 4 x 4 cubes; Qwen3-0.6B has 16 attention heads
const CUBES = GRID * GRID;

/** The network, one storey per layer. Colour shows how far training has moved a layer from the original.
 *  Light runs up while it answers and down while it learns, like the numbers inside. */
export class Model {
  constructor(scene) {
    this.layers = new Blocks(MOST_LAYERS * CUBES, { rate: 4 });
    this.group = new Group().add(this.layers.group);
    this.count = 0;
    this.wave = 0; // 1 up, -1 down, 0 none
    this.phase = 0;
    this.base = [];
    scene.add(this);
  }

  show({ train, run }) {
    const activity = train.at(-1)?.layers ?? (run ? Array(run.language_model ? 28 : 5).fill(0) : []);
    this.count = activity.length;
    const most = Math.max(...activity, 1e-9);
    const pitch = Math.min(1.6, MODEL.height / Math.max(1, this.count));
    const cell = MODEL.side / GRID;
    this.base = activity.map((value) => 0.22 * (value / most));
    activity.forEach((value, layer) => {
      const share = value / most;
      for (let k = 0; k < CUBES; k++)
        this.layers.put(layer * CUBES + k, {
          x: MODEL.x + ((k % GRID) - (GRID - 1) / 2) * cell,
          y: 0.3 + layer * pitch,
          z: MODEL.z + (Math.floor(k / GRID) - (GRID - 1) / 2) * cell,
          w: cell * 0.9,
          h: pitch * 0.82,
          d: cell * 0.9,
          color: value > 0 ? tone(0.2 + 0.5 * share) : STONE,
          glow: this.base[layer],
          delay: layer * 0.012,
          info: { station: "model" },
        });
    });
    this.layers.dropFrom(this.count * CUBES);
  }

  run(direction) {
    this.wave = direction;
    if (direction) this.phase = 0;
  }

  light(layer, glow, jump) {
    for (let k = 0; k < CUBES; k++) this.layers.glow(layer * CUBES + k, glow, jump);
  }

  get peak() {
    return [MODEL.x, 0.6 + Math.min(1.6 * this.count, MODEL.height), MODEL.z];
  }

  pick(ray) {
    return this.layers.pick(ray);
  }

  update(dt) {
    if (this.wave && this.count) {
      this.phase = (this.phase + dt * 1.1) % 1.4;
      const front = (this.wave > 0 ? this.phase : 1 - this.phase) * this.count;
      for (let i = 0; i < this.count; i++) {
        const off = (i - front) / (this.count * 0.09);
        this.light(i, this.base[i] + 0.9 * Math.exp(-off * off), true);
      }
    } else if (this.lit) for (let i = 0; i < this.count; i++) this.light(i, this.base[i], false);
    this.lit = this.wave !== 0;
    return this.layers.update(dt) || this.wave !== 0;
  }
}
