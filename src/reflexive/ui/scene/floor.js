import * as THREE from "three";
import { AMBER, INK, linear } from "./palette.js";

const FONT = "Inter";
const PIXELS = 96;

/** A field of tiny crosses that fades out towards the edges. */
export function grid() {
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(160, 160).rotateX(-Math.PI / 2),
    new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      vertexShader: /* glsl */ `
        varying vec2 vPlace;
        void main() {
          vPlace = position.xz;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: /* glsl */ `
        varying vec2 vPlace;
        void main() {
          vec2 cell = abs(fract(vPlace / 2.0 + 0.5) - 0.5) * 2.0;
          vec2 wide = fwidth(vPlace);
          vec2 thin = 1.0 - smoothstep(wide * 0.4, wide * 1.2, cell);
          vec2 arm = 1.0 - smoothstep(0.1, 0.13, cell);
          float cross = max(thin.x * arm.y, thin.y * arm.x);
          float fade = 1.0 - smoothstep(8.0, 27.0, length(vPlace));
          gl_FragColor = vec4(vec3(0.3, 0.32, 0.36), cross * fade * 0.36);
        }`,
    }),
  );
  mesh.renderOrder = 1;
  return mesh;
}

/** Text lying on the floor. `along` is the axis it runs on: "x" to the lower right, "z" to the upper right. */
export class FloorText {
  constructor({ x, z, size = 0.8, along = "x", align = "left", color = INK, opacity = 0.55, weight = 400, text = "" }) {
    this.style = { size, align, weight };
    this.canvas = document.createElement("canvas");
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 8;
    this.material = new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, depthWrite: false, opacity });
    this.color = color;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), this.material);
    this.mesh.rotation.y = along === "z" ? Math.PI / 2 : 0;
    this.mesh.position.set(x, 0.01, z);
    this.mesh.renderOrder = 1;
    this.home = new THREE.Vector3(x, 0.01, z);
    this.set(text);
  }

  set(text) {
    if (text === this.text) return false;
    this.text = text;
    const { size, align, weight } = this.style;
    const pen = this.canvas.getContext("2d");
    const font = `${weight} ${PIXELS}px ${FONT}, sans-serif`;
    pen.font = font;
    this.canvas.width = Math.max(2, Math.ceil(pen.measureText(text).width) + 8);
    this.canvas.height = Math.ceil(PIXELS * 1.3);
    pen.font = font;
    pen.fillStyle = this.color;
    pen.textBaseline = "middle";
    pen.fillText(text, 4, this.canvas.height / 2);
    this.texture.dispose();
    this.texture.needsUpdate = true;
    const width = (this.canvas.width / PIXELS) * size;
    this.mesh.scale.set(width, 1, (this.canvas.height / PIXELS) * size);
    const shift = align === "left" ? width / 2 : align === "right" ? -width / 2 : 0;
    this.mesh.position.copy(this.home).add(new THREE.Vector3(shift, 0, 0).applyEuler(this.mesh.rotation));
    return true;
  }

  show(visible) {
    this.mesh.visible = visible;
  }
}

/** The glowing track: a closed line with rounded corners. Parts of it can be live. */
export class Track {
  constructor(corners, radius) {
    this.points = round(corners, radius);
    this.length = this.points.at(-1).s;
    this.live = 0;
    this.group = new THREE.Group();
    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uColor: { value: new THREE.Vector3(...linear(AMBER)) },
        uTime: { value: 0 },
        uLength: { value: this.length },
        uFrom: { value: 0 },
        uSpan: { value: 0 },
        uPower: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute float along;
        attribute float across;
        varying float vAlong;
        varying float vAcross;
        void main() {
          vAlong = along;
          vAcross = across;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor;
        uniform float uTime, uLength, uFrom, uSpan, uPower;
        varying float vAlong;
        varying float vAcross;
        void main() {
          float off = abs(vAcross);
          float core = 1.0 - smoothstep(0.05, 0.05 + 1.5 * fwidth(vAcross), off);
          float halo = exp(-off * off * 5.0);
          float inside = mod(vAlong - uFrom, uLength);
          float live = uPower * smoothstep(0.0, 1.0, inside) * (1.0 - smoothstep(uSpan - 1.0, uSpan, inside));
          float phase = fract((vAlong - uTime * 7.0) / 4.5);
          float comet = pow(phase, 3.0) * (1.0 - smoothstep(0.96, 1.0, phase));
          float glow = core * (0.42 + live * (0.9 + 1.6 * comet)) + halo * (0.035 + live * (0.16 + 0.3 * comet));
          gl_FragColor = vec4(uColor * glow, 1.0);
        }`,
    });
    const mesh = new THREE.Mesh(this.ribbon(1.1), this.material);
    mesh.renderOrder = 1;
    this.group.add(mesh);
  }

  ribbon(reach) {
    const position = [];
    const along = [];
    const across = [];
    const index = [];
    this.points.forEach(({ x, z, dx, dz, s }, i) => {
      for (const side of [-reach, reach]) {
        position.push(x - dz * side, 0.02, z + dx * side);
        along.push(s);
        across.push(side);
      }
      if (i) index.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1);
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute("along", new THREE.Float32BufferAttribute(along, 1));
    geometry.setAttribute("across", new THREE.Float32BufferAttribute(across, 1));
    geometry.setIndex(index);
    this.material.side = THREE.DoubleSide;
    return geometry;
  }

  /** Position at a distance along the track. */
  at(distance) {
    const s = ((distance % this.length) + this.length) % this.length;
    let low = 0;
    let high = this.points.length - 1;
    while (high - low > 1) {
      const middle = (low + high) >> 1;
      if (this.points[middle].s <= s) low = middle;
      else high = middle;
    }
    const [a, b] = [this.points[low], this.points[high]];
    const t = (s - a.s) / Math.max(1e-6, b.s - a.s);
    return { x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t };
  }

  /** Distance along the track of the point closest to (x, z). */
  near(x, z) {
    let best = this.points[0];
    const far = (p) => (p.x - x) ** 2 + (p.z - z) ** 2;
    for (const p of this.points) if (far(p) < far(best)) best = p;
    return best.s;
  }

  /** Light the part between two distances, or nothing. */
  light(part) {
    this.live = part ? 1 : 0;
    if (!part) return;
    this.material.uniforms.uFrom.value = part[0];
    this.material.uniforms.uSpan.value = (((part[1] - part[0]) % this.length) + this.length) % this.length;
  }

  update(dt, calm) {
    const { uPower, uTime } = this.material.uniforms;
    if (uPower.value === this.live && (calm || !this.live)) return false;
    uPower.value += (this.live - uPower.value) * (1 - Math.exp(-6 * dt));
    if (Math.abs(uPower.value - this.live) < 0.004) uPower.value = this.live;
    if (!calm) uTime.value += dt;
    return true;
  }
}

function round(corners, radius) {
  const points = [];
  const add = (x, z) => {
    const last = points.at(-1);
    if (last && Math.hypot(x - last.x, z - last.z) < 1e-4) return;
    points.push({ x, z, s: last ? last.s + Math.hypot(x - last.x, z - last.z) : 0 });
  };
  const n = corners.length;
  corners.forEach(([x, z], i) => {
    const [px, pz] = corners[(i + n - 1) % n];
    const [nx, nz] = corners[(i + 1) % n];
    const back = Math.hypot(px - x, pz - z);
    const on = Math.hypot(nx - x, nz - z);
    const from = [x + ((px - x) / back) * radius, z + ((pz - z) / back) * radius];
    const to = [x + ((nx - x) / on) * radius, z + ((nz - z) / on) * radius];
    for (let k = 0; k <= 12; k++) {
      const t = k / 12;
      const u = 1 - t;
      add(u * u * from[0] + 2 * u * t * x + t * t * to[0], u * u * from[1] + 2 * u * t * z + t * t * to[1]);
    }
  });
  add(points[0].x, points[0].z);
  points.forEach((p, i) => {
    const a = points[Math.max(0, i - 1)];
    const b = points[Math.min(points.length - 1, i + 1)];
    const size = Math.hypot(b.x - a.x, b.z - a.z);
    p.dx = (b.x - a.x) / size;
    p.dz = (b.z - a.z) / size;
  });
  return points;
}
