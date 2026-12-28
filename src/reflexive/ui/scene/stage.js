import * as THREE from "three";
import { EffectComposer, OrbitControls, OutputPass, RenderPass, UnrealBloomPass } from "three";
import { BACKGROUND } from "./palette.js";

const TURN = Math.PI / 4;
const TILT = (33 * Math.PI) / 180;
const DISTANCE = 120;
const GLIDE = 3.2; // how fast the camera follows, per second

/** Renderer, isometric camera and frame loop. It draws only while something moves. */
export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, powerPreference: "high-performance" });
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -100, 400);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, {
      enableDamping: true,
      dampingFactor: 0.12,
      minPolarAngle: 0.35,
      maxPolarAngle: 1.35,
      minAzimuthAngle: TURN - 0.75,
      maxAzimuthAngle: TURN + 0.75,
      // The wheel and vertical swipes belong to the page, which scrolls.
      enableZoom: false,
      enablePan: false,
    });
    canvas.style.touchAction = "pan-y";
    this.controls.addEventListener("start", () => (this.gliding = false));
    this.controls.addEventListener("change", () => (this.dirty = true));

    const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(this.renderer, target);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.42, 0.6, 1);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.view = { x: 0, y: 0, z: 0, width: 50, height: 28 };
    this.actors = [];
    this.listeners = [];
    this.dirty = true;
    this.calm = matchMedia("(prefers-reduced-motion: reduce)");
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    this.awake = false;
  }

  /** Draws only while awake, so a page without this figure costs nothing. */
  wake() {
    if (this.awake) return;
    this.awake = this.dirty = true;
    this.last = performance.now();
    this.renderer.setAnimationLoop((now) => this.tick(now));
  }

  sleep() {
    this.awake = false;
    this.renderer.setAnimationLoop(null);
  }

  /** Anything with `group` and `update(dt, calm)`; update returns true while it moves. */
  add(actor) {
    if (actor.group) this.scene.add(actor.group);
    if (actor.update) this.actors.push(actor);
    return actor;
  }

  onDraw(listener) {
    this.listeners.push(listener);
  }

  resize() {
    const { clientWidth, clientHeight } = this.canvas.parentElement;
    if (!clientWidth && this.size) return; // hidden: keep the last size
    this.size = { width: Math.max(1, clientWidth), height: Math.max(1, clientHeight) };
    const ratio = Math.min(devicePixelRatio, 2);
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(this.size.width, this.size.height, false);
    this.composer.setPixelRatio(ratio);
    this.composer.setSize(this.size.width, this.size.height);
    this.frame(this.view, this.gliding === undefined);
  }

  /** Look at a point and show at least `width` x `height` world units around it. */
  frame(view, instant = false) {
    this.view = view;
    this.goal = {
      target: new THREE.Vector3(view.x, view.y ?? 0, view.z),
      zoom: Math.min(this.size.width / view.width, this.size.height / view.height),
      turn: TURN + (view.turn ?? 0),
      tilt: TILT + (view.tilt ?? 0),
    };
    this.gliding = true;
    if (instant || !this.awake || this.calm.matches || this.angle === undefined) this.settle(1);
    this.dirty = true;
  }

  settle(share) {
    const goal = this.goal;
    const spherical = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target));
    this.angle ??= { turn: goal.turn, tilt: goal.tilt };
    if (share < 1) Object.assign(this.angle, { turn: spherical.theta, tilt: Math.PI / 2 - spherical.phi });
    const mix = (from, to) => from + (to - from) * share;
    this.angle.turn = mix(this.angle.turn, goal.turn);
    this.angle.tilt = mix(this.angle.tilt, goal.tilt);
    this.controls.target.lerp(goal.target, share);
    this.camera.zoom = Math.exp(mix(Math.log(this.camera.zoom), Math.log(goal.zoom)));
    this.camera.position
      .setFromSpherical(new THREE.Spherical(DISTANCE, Math.PI / 2 - this.angle.tilt, this.angle.turn))
      .add(this.controls.target);
    const done =
      this.controls.target.distanceTo(goal.target) < 0.01 && Math.abs(Math.log(this.camera.zoom / goal.zoom)) < 0.001;
    if (done) this.gliding = false;
    this.controls.update();
  }

  tick(now) {
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    if (this.gliding) {
      this.settle(1 - Math.exp(-GLIDE * dt));
      this.dirty = true;
    } else this.controls.update();
    // With reduced motion everything is at once where it belongs.
    const calm = this.calm.matches;
    for (const actor of this.actors) if (actor.update(calm ? 60 : dt, calm)) this.dirty = true;
    if (!this.dirty) return;
    this.dirty = false;
    const { width, height } = this.size;
    Object.assign(this.camera, { left: -width / 2, right: width / 2, top: height / 2, bottom: -height / 2 });
    this.camera.updateProjectionMatrix();
    this.composer.render(dt);
    for (const listener of this.listeners) listener();
  }

  /** World position to pixels inside the canvas. */
  project(point) {
    const p = point.clone().project(this.camera);
    return { x: ((p.x + 1) / 2) * this.size.width, y: ((1 - p.y) / 2) * this.size.height };
  }

  ray(x, y) {
    const caster = new THREE.Raycaster();
    caster.setFromCamera(new THREE.Vector2((x / this.size.width) * 2 - 1, 1 - (y / this.size.height) * 2), this.camera);
    return caster.ray;
  }
}
