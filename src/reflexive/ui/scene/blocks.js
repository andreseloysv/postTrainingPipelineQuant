import * as THREE from "three";
import { linear } from "./palette.js";

// Many boxes in one draw call. Callers say where a box should be; it eases there by itself.
// `ghost` boxes are outlines: things that exist but are not known, or not earned, yet.

const VERTEX = /* glsl */ `
  attribute vec3 iPlace;
  attribute vec3 iSize;
  attribute vec3 iColor;
  attribute float iGlow;
  uniform float uMirror;
  varying vec3 vLocal;
  varying vec3 vSize;
  varying vec3 vNormalW;
  varying vec3 vColorW;
  varying float vGlow;
  varying float vHeight;
  void main() {
    vLocal = position * iSize;
    vSize = iSize;
    vNormalW = normal;
    vColorW = iColor;
    vGlow = iGlow;
    vec3 world = iPlace + vLocal;
    vHeight = world.y;
    world.y *= uMirror;
    gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);
  }
`;

const FRAGMENT = /* glsl */ `
  uniform float uMirror;
  uniform float uGhost;
  varying vec3 vLocal;
  varying vec3 vSize;
  varying vec3 vNormalW;
  varying vec3 vColorW;
  varying float vGlow;
  varying float vHeight;
  void main() {
    if (min(vSize.x, min(vSize.y, vSize.z)) < 0.004) discard;
    vec3 n = normalize(vNormalW);
    vec3 half3 = vSize * 0.5;
    vec3 q = vec3(vLocal.x, vLocal.y - half3.y, vLocal.z);
    vec3 own = abs(n) * 1e4;
    vec3 d = half3 - abs(q) + own;
    vec3 px = d / max(fwidth(vLocal), vec3(1e-5)) + own;
    float line = 1.0 - smoothstep(0.35, 1.35, min(px.x, min(px.y, px.z)));

    if (uGhost > 0.5) {
      float body = n.y > 0.5 ? 0.075 : 0.03;
      gl_FragColor = vec4(vColorW * (1.0 + vGlow), clamp(body + line * 0.5, 0.0, 1.0));
      #include <colorspace_fragment>
      return;
    }

    // A soft bevel: near an edge the normal leans towards the neighbouring face.
    float near = min(d.x, min(d.y, d.z));
    vec3 lean = near == d.x ? vec3(sign(q.x), 0.0, 0.0) : near == d.y ? vec3(0.0, sign(q.y), 0.0) : vec3(0.0, 0.0, sign(q.z));
    float radius = min(0.085, 0.3 * min(vSize.x, min(vSize.y, vSize.z)));
    n = normalize(n + lean * 0.75 * (1.0 - smoothstep(0.0, radius, near)));

    float light = 0.2 + 0.8 * max(n.y, 0.0) + 0.46 * max(n.z, 0.0) + 0.2 * max(n.x, 0.0);
    float side = 1.0 - max(vNormalW.y, 0.0);
    light *= mix(1.0, mix(0.55, 1.0, smoothstep(0.0, 1.6, vHeight)), side);
    light = min(light, 1.06);
    // Shadows turn warm instead of grey.
    vec3 color = vColorW * light * mix(vec3(1.0, 0.78, 0.7), vec3(1.0), smoothstep(0.1, 0.95, light));
    color += vColorW * vGlow;
    float alpha = 1.0;
    if (uMirror < 0.0) alpha = 0.2 * exp(-vHeight * 0.75);
    gl_FragColor = vec4(color, alpha);
    #include <colorspace_fragment>
  }
`;

const UNIT = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
// Place (3), size (3), colour (3), glow (1)
const FIELDS = 10;

export class Blocks {
  constructor(capacity, { ghost = false, mirror = !ghost, rate = 7 } = {}) {
    this.capacity = capacity;
    this.rate = rate;
    this.now = new Float32Array(capacity * FIELDS);
    this.goal = new Float32Array(capacity * FIELDS);
    this.wait = new Float32Array(capacity);
    this.info = new Array(capacity);
    this.moving = false;

    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = UNIT.index;
    geometry.setAttribute("position", UNIT.attributes.position);
    geometry.setAttribute("normal", UNIT.attributes.normal);
    this.buffer = new THREE.InstancedInterleavedBuffer(this.now, FIELDS).setUsage(THREE.DynamicDrawUsage);
    for (const [name, size, offset] of [["iPlace", 3, 0], ["iSize", 3, 3], ["iColor", 3, 6], ["iGlow", 1, 9]])
      geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(this.buffer, size, offset));
    geometry.instanceCount = capacity;

    this.group = new THREE.Group();
    const layer = (mirrored) => {
      const mesh = new THREE.Mesh(
        geometry,
        new THREE.ShaderMaterial({
          vertexShader: VERTEX,
          fragmentShader: FRAGMENT,
          uniforms: { uMirror: { value: mirrored ? -1 : 1 }, uGhost: { value: ghost ? 1 : 0 } },
          transparent: ghost || mirrored,
          depthWrite: !ghost,
          side: mirrored ? THREE.BackSide : THREE.FrontSide,
        }),
      );
      mesh.frustumCulled = false;
      mesh.renderOrder = mirrored ? 0 : ghost ? 3 : 2;
      this.group.add(mesh);
    };
    layer(false);
    if (mirror) layer(true);
  }

  /** Ask for a box. `y` is its base. A new box grows out of the floor. */
  put(i, { x, y = 0, z, w = 1, h = 1, d = 1, color, glow = 0, delay = 0, info = null, jump = false }) {
    const o = i * FIELDS;
    const wasEmpty = this.goal[o + 3] === 0;
    const [r, g, b] = linear(color);
    this.goal.set([x, y, z, w, h, d, r, g, b, glow], o);
    if (wasEmpty || jump) this.now.set([x, y, z, w, jump ? h : 0, d, r, g, b, glow], o);
    this.wait[i] = delay;
    this.info[i] = info;
    this.moving = true;
  }

  /** Let a box sink into the floor. */
  drop(i, delay = 0) {
    const o = i * FIELDS;
    if (this.goal[o + 3] === 0) return;
    this.goal[o + 3] = this.goal[o + 4] = this.goal[o + 5] = 0;
    this.goal[o + 9] = 0;
    this.wait[i] = delay;
    this.info[i] = null;
    this.moving = true;
  }

  dropFrom(first) {
    for (let i = first; i < this.capacity; i++) this.drop(i);
  }

  update(dt) {
    if (!this.moving) return false;
    let moving = false;
    const step = 1 - Math.exp(-this.rate * dt);
    for (let i = 0; i < this.capacity; i++) {
      if (this.wait[i] > 0) {
        this.wait[i] -= dt;
        moving = true;
        continue;
      }
      for (let k = i * FIELDS, end = k + FIELDS; k < end; k++) {
        const gap = this.goal[k] - this.now[k];
        if (gap === 0) continue;
        if (Math.abs(gap) < 0.002) this.now[k] = this.goal[k];
        else {
          this.now[k] += gap * step;
          moving = true;
        }
      }
    }
    this.buffer.needsUpdate = true;
    this.moving = moving;
    return true;
  }

  /** Change only the glow, at once or eased. */
  glow(i, value, jump = true) {
    this.goal[i * FIELDS + 9] = value;
    if (jump) this.now[i * FIELDS + 9] = value;
    this.moving = true;
  }

  /** The nearest box with `info` that a ray hits: {distance, info, index}. */
  pick({ origin, direction }) {
    let best = null;
    for (let i = 0; i < this.capacity; i++) {
      if (!this.info[i]) continue;
      const o = i * FIELDS;
      let near = -Infinity;
      let far = Infinity;
      for (const [axis, low, size] of [
        ["x", this.now[o] - this.now[o + 3] / 2, this.now[o + 3]],
        ["y", this.now[o + 1], this.now[o + 4]],
        ["z", this.now[o + 2] - this.now[o + 5] / 2, this.now[o + 5]],
      ]) {
        const a = (low - origin[axis]) / direction[axis];
        const b = (low + size - origin[axis]) / direction[axis];
        near = Math.max(near, Math.min(a, b));
        far = Math.min(far, Math.max(a, b));
      }
      if (near <= far && (!best || near < best.distance)) best = { distance: near, info: this.info[i], index: i };
    }
    return best;
  }

  top(i) {
    const o = i * FIELDS;
    return new THREE.Vector3(this.now[o], this.now[o + 1] + this.now[o + 4], this.now[o + 2]);
  }
}
