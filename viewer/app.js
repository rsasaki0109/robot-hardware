// SPDX-License-Identifier: Apache-2.0
// Static viewer for rhw build outputs: robot.json (kinematic tree), meshes/*.stl, bom.json, report.json.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { loadModel, loadSceneFiles, WebSim } from "./sim.js";

const $ = (id) => document.getElementById(id);
const canvas = $("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene();
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
scene.background = new THREE.Color(dark ? 0x1b1f27 : 0xeef1f5);
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const camera = new THREE.PerspectiveCamera(40, 1, 0.005, 20);
camera.up.set(0, 0, 1);
camera.position.set(0.45, -0.45, 0.32);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0.1);
scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, -1.5, 2);
scene.add(sun);
const grid = new THREE.GridHelper(1, 20, 0x8899aa, 0xc0c8d0);
grid.rotation.x = Math.PI / 2;
scene.add(grid);

const loader = new STLLoader();
let robotRoot = null;
let joints = {};

function resize() {
  const w = canvas.parentElement.clientWidth, h = canvas.parentElement.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
new ResizeObserver(resize).observe(canvas.parentElement); // layout changes (phone rotation, panel reflow)
if (matchMedia("(pointer: coarse)").matches)
  $("overlay").textContent = "1 finger: rotate · pinch: zoom · 2 fingers: pan";

const quat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]); // wxyz -> xyzw

function makeMesh(geom, v) {
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(v.rgba[0], v.rgba[1], v.rgba[2]),
    roughness: v.kind === "purchased" ? 0.45 : 0.75, metalness: v.kind === "purchased" ? 0.2 : 0.0,
    transparent: v.rgba[3] < 1, opacity: v.rgba[3],
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.position.fromArray(v.xyz);
  mesh.quaternion.copy(quat(v.quat_wxyz));
  mesh.userData.kind = v.kind;
  mesh.userData.label = v.name;
  return mesh;
}

async function buildRobot(base, data) {
  const parts = [...Object.values(data.links), ...(data.fixtures || [])];
  const meshes = new Set(parts.flatMap(part => part.visuals.map(v => v.mesh)));
  const geometry = new Map();
  const results = await Promise.allSettled([...meshes].map(async path => {
    geometry.set(path, await loader.loadAsync(`${base}/${path}`));
    $("loading").textContent = `Loading meshes… ${geometry.size} / ${meshes.size}`;
  }));
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
  const linkGroups = {};
  for (const [name, link] of Object.entries(data.links)) {
    const g = new THREE.Group();
    g.name = name;
    for (const v of link.visuals) {
      const geom = geometry.get(v.mesh);
      g.add(makeMesh(geom, v));
    }
    linkGroups[name] = g;
  }
  for (const fx of data.fixtures || []) {
    for (const v of fx.visuals) {
      const m = makeMesh(geometry.get(v.mesh), v);
      m.userData.fixture = fx.name;
      m.visible = false;
      linkGroups[data.root].add(m);
    }
  }
  joints = {};
  for (const j of data.joints) {
    const origin = new THREE.Group();
    origin.position.fromArray(j.xyz);
    origin.quaternion.copy(quat(j.quat_wxyz));
    const rot = new THREE.Group();
    origin.add(rot);
    rot.add(linkGroups[j.child]);
    linkGroups[j.parent].add(origin);
    joints[j.name] = { ...j, rot, axis: new THREE.Vector3(...j.axis).normalize(), q: 0 };
  }
  return linkGroups[data.root];
}

function setJoint(name, q) {
  const j = joints[name];
  j.q = q;
  j.rot.quaternion.setFromAxisAngle(j.axis, q);
  const el = document.querySelector(`[data-joint="${name}"]`);
  if (el) { el.value = q; el.nextElementSibling.textContent = q.toFixed(2); }
}

function applyPose(data, poseName) {
  stopSim();
  const pose = data.poses[poseName] || {};
  for (const name of Object.keys(joints)) setJoint(name, pose[name] ?? 0);
  // drop the robot (and a shown fixture) so the lowest visible point touches the grid
  robotRoot.position.set(0, 0, 0);
  robotRoot.quaternion.identity();
  robotRoot.updateMatrixWorld(true);
  const box = new THREE.Box3();
  robotRoot.traverse((o) => { if (o.isMesh && (o.visible || !o.userData.fixture)) box.expandByObject(o); });
  robotRoot.position.z = -box.min.z;
}

function renderControls(data) {
  $("pose").hidden = false;
  $("sliders").hidden = !data.joints.length;
  const pb = $("pose-buttons");
  pb.innerHTML = "";
  for (const p of Object.keys(data.poses)) {
    const b = document.createElement("button");
    b.textContent = p;
    b.onclick = () => applyPose(data, p);
    pb.appendChild(b);
  }
  const jd = $("joints");
  jd.innerHTML = "";
  for (const j of data.joints) {
    const row = document.createElement("div");
    row.className = "joint";
    row.innerHTML = `<span>${j.name}</span><input aria-label="${j.name} in radians" type="range" min="${j.lower}" max="${j.upper}" step="0.01" data-joint="${j.name}"><span>0.00</span>`;
    row.querySelector("input").oninput = (e) => setJoint(j.name, parseFloat(e.target.value));
    jd.appendChild(row);
  }
}

// ------------------------------------------------------------------ in-browser simulation (sim.js)
let mujoco = null;
const simState = { cfg: null, base: null, model: null, sim: null, running: false, acc: 0, last: 0 };

function stopSim() {
  simState.running = false;
  syncFab();
}

// the play button over the canvas mirrors Start/Stop
function syncFab() {
  const b = $("fab-play");
  b.textContent = simState.running ? "■ Stop" : `▶ ${(simState.cfg && simState.cfg.verb) || "Walk"}`;
  b.classList.toggle("running", simState.running);
}

function showSimState() {
  const s = simState.sim && simState.sim.state();
  $("sim-state").innerHTML = s
    ? `t ${s.t.toFixed(1)} s · x ${s.x.toFixed(2)} m · y ${s.y.toFixed(2)} m · vx ${s.vx.toFixed(2)} m/s · tilt ${s.tilt.toFixed(1)}°` +
      (s.volts != null ? ` · battery ${s.volts.toFixed(2)} V (${(100 * s.soc).toFixed(0)} %)` : "") +
      (s.fallen ? ' · <span class="st-fail">fallen</span>' : "")
    : "";
}

function syncSimPose() {
  const { sim, cfg } = simState;
  const q = sim.d.qpos;
  cfg.joints.forEach((n, j) => { if (joints[n]) setJoint(n, q[sim.qadr[j]]); });
  robotRoot.position.set(q[0], q[1], q[2]);
  robotRoot.quaternion.set(q[4], q[5], q[6], q[3]);
  // follow the robot: move the camera with the orbit target
  const dx = q[0] - controls.target.x, dy = q[1] - controls.target.y;
  controls.target.x += dx; controls.target.y += dy;
  camera.position.x += dx; camera.position.y += dy;
  if (cfg.swim || cfg.fly) {  // a swimming or flying robot moves up and down too
    const dz = q[2] - controls.target.z;
    controls.target.z += dz; camera.position.z += dz;
  }
}

async function resetSim() {
  stopSim();
  const { cfg, base } = simState;
  const buttons = document.querySelectorAll("#sim-fab button, #sim-section button, #sim-section select");
  $("loading").setAttribute("aria-busy", "true");
  buttons.forEach(el => el.disabled = true);
  try {
    if (typeof WebAssembly === "undefined") {
      $("loading").textContent = "Simulation unavailable. Enable WebAssembly to run MuJoCo.";
      return false;
    }
    if (!mujoco) {
      $("loading").textContent = "Loading MuJoCo (WebAssembly, ~6 MB)…";
      mujoco = await (await import("@mujoco/mujoco")).default();
    }
    if (!simState.model) {
      $("loading").textContent = "Loading simulation scene…";
      const files = await loadSceneFiles(
        async (p) => { const r = await fetch(`${base}/${p}`); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.text(); },
        async (p) => { const r = await fetch(`${base}/${p}`); if (!r.ok) throw new Error(`${p}: ${r.status}`); return new Uint8Array(await r.arrayBuffer()); },
        cfg.scene,
      );
      simState.model = loadModel(mujoco, files, cfg.scene);
    }
    $("loading").textContent = "Preparing controller…";
    const choice = $("sim-ctrl").value;
    const pol = cfg.policies.find((p) => p.name === choice);
    const spec = pol ? await (await fetch(`${base}/${pol.file}`)).json() : null;
    const sim = new WebSim(mujoco, simState.model, cfg, spec);
    if (simState.sim) simState.sim.delete();
    simState.sim = sim;
    simState.sim.reset(parseFloat($("sim-vx").value), parseFloat($("sim-yaw").value || "0"));
    $("loading").textContent = "";
    syncSimPose();
    showSimState();
    return true;
  } catch (e) {
    $("loading").textContent = `Simulation unavailable. Check WebAssembly support and your connection. ${e.message}`;
    return false;
  } finally {
    $("loading").removeAttribute("aria-busy");
    buttons.forEach(el => el.disabled = false);
  }
}

function stepSim(now) {
  if (!simState.running) return;
  const { sim, cfg } = simState;
  simState.acc += Math.min(0.1, (now - simState.last) / 1000);
  simState.last = now;
  while (simState.acc >= cfg.control_dt && !sim.fallen) {
    sim.step();
    simState.acc -= cfg.control_dt;
  }
  syncSimPose();
  showSimState();
  if (sim.fallen) stopSim();
}


async function setupSim(base, simulate) {
  simState.base = base;
  $("sim-fab").hidden = true;
  if (simulate === false) {  // fixed-base robots have no websim.json (robot.json "simulate")
    $("sim-section").style.display = "none";
    return;
  }
  const r = await fetch(`${base}/websim.json`);
  if (!r.ok) throw new Error("Missing simulation settings");
  const cfg = (simState.cfg = await r.json());
  $("sim-section").style.display = "";
  $("sim-fab").hidden = false;
  if (cfg.water_surface_z != null) {
    const water = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshStandardMaterial({
      color: 0x3377cc, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false }));
    water.position.z = cfg.water_surface_z;
    scene.add(water);
  }
  const ctrl = $("sim-ctrl");
  ctrl.innerHTML = "";
  ctrl.add(new Option(cfg.controller_label || (cfg.ramp_s > 0 || cfg.vx_labels ? "open-loop gait" : "open-loop trot"), ""));
  if (cfg.note) $("sim-note").innerHTML = cfg.note;
  $("sim-verb").textContent = (cfg.verb || "walk").toLowerCase();
  for (const p of cfg.policies) {
    const note = p.current_design ? (p.gate_pass ? "gate PASS" : "gate not passed") : "trained on a DIFFERENT design";
    ctrl.add(new Option(`${p.name} (${note})`, p.name));
  }
  const best = cfg.policies.find((p) => p.current_design && p.gate_pass);
  if (best) ctrl.value = best.name;
  const vx = $("sim-vx");
  vx.innerHTML = "";
  // snakes name their gaits (websim.json vx_labels); walkers offer speeds in m/s
  const labels = cfg.vx_labels;
  cfg.vx_grid.forEach((v, i) => vx.add(new Option(labels ? labels[i] : v.toFixed(3), String(v))));
  vx.value = String(labels ? cfg.vx_grid[0] : cfg.vx_grid.reduce((a, b) => (Math.abs(b - 0.15) < Math.abs(a - 0.15) ? b : a)));
  $("sim-vx-name").textContent = cfg.command_label || "speed";
  $("sim-vx-unit").style.display = labels ? "none" : "";
  const yaw = $("sim-yaw");
  yaw.innerHTML = "";
  const yawGrid = cfg.yaw_grid && cfg.yaw_grid.length ? cfg.yaw_grid : [0];
  for (const w of yawGrid) yaw.add(new Option(w === 0 ? "straight" : `${w > 0 ? "left" : "right"} ${Math.abs(w).toFixed(1)}`, String(w)));
  yaw.value = "0";
  $("sim-yaw-label").style.display = yawGrid.length > 1 ? "" : "none";
  showSimState();
  syncFab();
  $("sim-start").onclick = async () => {
    if (!simState.sim || simState.sim.fallen) { if (!(await resetSim())) return; }
    simState.running = true;
    simState.acc = 0;
    simState.last = performance.now();
    syncFab();
  };
  $("sim-stop").onclick = stopSim;
  $("sim-reset").onclick = resetSim;
  $("fab-play").onclick = () => (simState.running ? stopSim() : $("sim-start").onclick());
  $("fab-reset").onclick = resetSim;
  ctrl.onchange = vx.onchange = yaw.onchange = () => { if (simState.sim) resetSim(); };
}

// Point the camera at the whole robot from the default viewing direction (robots differ in size).
function frameRobot() {
  robotRoot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(robotRoot);
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3());
  const r = box.getSize(new THREE.Vector3()).length() / 2;
  const dist = r / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.9 / Math.min(1, camera.aspect);
  const dir = new THREE.Vector3(0.45, -0.45, 0.32).normalize();
  controls.target.copy(c);
  camera.position.copy(c).addScaledVector(dir, dist);
  camera.near = dist / 100;
  camera.far = dist * 100;
  camera.updateProjectionMatrix();
}

export async function loadRobot(base, data) {
  resize();
  robotRoot = await buildRobot(base, data);
  scene.add(robotRoot);
  renderControls(data);
  applyPose(data, data.poses.stand ? "stand" : Object.keys(data.poses)[0]);
  frameRobot();
  for (const id of ["show-purchased", "show-printed"]) {
    $(id).onchange = () => robotRoot.traverse((o) => {
      if (o.isMesh && o.userData.kind !== "fixture")
        o.visible = (o.userData.kind === "printed" ? $("show-printed") : $("show-purchased")).checked;
    });
  }
  const fxs = data.fixtures || [];
  $("fixture-row").style.display = fxs.length ? "" : "none";
  if (fxs.length) {
    $("fixture-label").textContent = fxs[0].title;
    $("show-fixture").checked = false;
    $("show-fixture").onchange = () => {
      const on = $("show-fixture").checked;
      robotRoot.traverse((o) => { if (o.isMesh && o.userData.fixture === fxs[0].name) o.visible = on; });
      applyPose(data, on ? fxs[0].pose : (data.poses.stand ? "stand" : Object.keys(data.poses)[0]));
    };
  }
  $("loading").textContent = "";
  $("overlay").hidden = false;
  renderer.setAnimationLoop((now) => { stepSim(now); controls.update(); renderer.render(scene, camera); });
  try {
    await setupSim(base, data.simulate);
  } catch {
    $("loading").textContent = "Simulation settings unavailable. Reload to try again.";
  }
  document.body.dataset.loaded = data.name;
}
