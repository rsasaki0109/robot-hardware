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
const meshCache = new Map();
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

async function loadGeometry(url) {
  if (!meshCache.has(url)) meshCache.set(url, loader.loadAsync(url));
  return meshCache.get(url);
}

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
  const linkGroups = {};
  for (const [name, link] of Object.entries(data.links)) {
    const g = new THREE.Group();
    g.name = name;
    for (const v of link.visuals) {
      const geom = await loadGeometry(`${base}/${v.mesh}`);
      g.add(makeMesh(geom, v));
    }
    linkGroups[name] = g;
  }
  for (const fx of data.fixtures || []) {
    for (const v of fx.visuals) {
      const m = makeMesh(await loadGeometry(`${base}/${v.mesh}`), v);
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

function fmtUsd(x) { return "$" + x.toFixed(x < 10 ? 2 : 0); }

function renderPanels(base, data, bom, report) {
  $("title").textContent = data.title;
  $("status").textContent = data.status === "UNVERIFIED" ? "UNVERIFIED design: not built or tested" : data.status;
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
    row.innerHTML = `<span>${j.name}</span><input type="range" min="${j.lower}" max="${j.upper}" step="0.01" data-joint="${j.name}"><span>0.00</span>`;
    row.querySelector("input").oninput = (e) => setJoint(j.name, parseFloat(e.target.value));
    jd.appendChild(row);
  }
  if (bom) {
    const s = bom.summary;
    const cats = Object.entries(s.by_category_usd).map(([k, v]) => `<tr><td>${k}</td><td class="num">${fmtUsd(v)}</td></tr>`).join("");
    $("cost").innerHTML = `<div class="big">≈ ${fmtUsd(s.total_usd)}</div>
      <div class="muted">${(s.total_mass_kg * 1000).toFixed(0)} g · filament ${s.filament_g.toFixed(0)} g · print ≈ ${s.print_hours_est.toFixed(0)} h</div>
      <table>${cats}</table><p class="muted">${s.disclaimer}</p>`;
    $("bom").innerHTML = `<table><tr><th>Item</th><th class="num">Qty</th><th class="num">Total</th></tr>` +
      bom.lines.map((l) => `<tr title="${l.source}"><td>${l.name}${l.verified ? "" : " <span class='muted'>(unverified)</span>"}</td><td class="num">${l.qty}</td><td class="num">${fmtUsd(l.total_usd)}</td></tr>`).join("") + "</table>";
  }
  if (report) {
    const s = report.summary;
    $("checks").innerHTML = `<div>${s.pass} pass · <span class="st-warn">${s.warn} warn</span> · <span class="st-fail">${s.fail} fail</span></div><table>` +
      report.checks.filter((c) => c.status !== "pass" || !c.id.startsWith("print.")).map((c) =>
        `<tr><td class="st-${c.status}">${c.status}</td><td><code>${c.id}</code><br><span class="muted">${c.message}</span></td></tr>`).join("") + "</table>";
  }
  const files = [`${data.name}.urdf`, `${data.name}.xml`, "scene.xml", "bom.csv", "bom.md", "report.md", "electrical.mmd"];
  $("downloads").innerHTML = files.map((f) => `<a href="${base}/${f}" download>${f}</a>`).join(" · ") +
    `<p class="muted">STL for printing: ${base}/print/*.stl · STEP: run <code>rhw build</code> locally.</p>`;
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

function disposeSim() {
  stopSim();
  if (simState.sim) simState.sim.delete();
  if (simState.model) simState.model.delete();
  Object.assign(simState, { cfg: null, model: null, sim: null });
}

function showSimState(extra = "") {
  const s = simState.sim && simState.sim.state();
  $("sim-state").innerHTML = s
    ? `t ${s.t.toFixed(1)} s · x ${s.x.toFixed(2)} m · y ${s.y.toFixed(2)} m · vx ${s.vx.toFixed(2)} m/s · tilt ${s.tilt.toFixed(1)}°` +
      (s.volts != null ? ` · battery ${s.volts.toFixed(2)} V (${(100 * s.soc).toFixed(0)} %)` : "") +
      (s.fallen ? ' · <span class="st-fail">fallen</span>' : "") + extra
    : extra;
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
  try {
    if (!mujoco) {
      showSimState("loading MuJoCo (WebAssembly)…");
      mujoco = await (await import("@mujoco/mujoco")).default();
    }
    if (!simState.model) {
      showSimState("loading scene…");
      const files = await loadSceneFiles(
        async (p) => { const r = await fetch(`${base}/${p}`); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.text(); },
        async (p) => { const r = await fetch(`${base}/${p}`); if (!r.ok) throw new Error(`${p}: ${r.status}`); return new Uint8Array(await r.arrayBuffer()); },
        cfg.scene,
      );
      simState.model = loadModel(mujoco, files, cfg.scene);
    }
    const choice = $("sim-ctrl").value;
    const pol = cfg.policies.find((p) => p.name === choice);
    const spec = pol ? await (await fetch(`${base}/${pol.file}`)).json() : null;
    if (simState.sim) simState.sim.delete();
    simState.sim = new WebSim(mujoco, simState.model, cfg, spec);
    simState.sim.reset(parseFloat($("sim-vx").value), parseFloat($("sim-yaw").value || "0"));
    syncSimPose();
    showSimState();
    return true;
  } catch (e) {
    console.error(e);
    showSimState(`<span class="st-fail">simulation unavailable: ${e.message || e}</span>`);
    return false;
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

let simNote0 = null;
let water = null;  // see-through water surface (underwater robots' scene.xml has the same)

async function setupSim(base, simulate) {
  disposeSim();
  if (water) { scene.remove(water); water = null; }
  simState.base = base;
  $("sim-fab").hidden = true;
  if (simulate === false) {  // fixed-base robots have no websim.json (robot.json "simulate")
    $("sim-section").style.display = "none";
    return;
  }
  const r = await fetch(`${base}/websim.json`);
  $("sim-section").style.display = r.ok ? "" : "none";
  $("sim-fab").hidden = !r.ok;
  if (!r.ok) return;
  const cfg = (simState.cfg = await r.json());
  if (cfg.water_surface_z != null) {
    water = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshStandardMaterial({
      color: 0x3377cc, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false }));
    water.position.z = cfg.water_surface_z;
    scene.add(water);
  }
  const ctrl = $("sim-ctrl");
  ctrl.innerHTML = "";
  ctrl.add(new Option(cfg.controller_label || (cfg.ramp_s > 0 || cfg.vx_labels ? "open-loop gait" : "open-loop trot"), ""));
  simNote0 ??= $("sim-note").innerHTML;  // the walking robots' note, restored when switching back
  $("sim-note").innerHTML = cfg.note || simNote0;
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
  showSimState("");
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
  const dist = r / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.9;
  const dir = new THREE.Vector3(0.45, -0.45, 0.32).normalize();
  controls.target.copy(c);
  camera.position.copy(c).addScaledVector(dir, dist);
  camera.near = dist / 100;
  camera.far = dist * 100;
  camera.updateProjectionMatrix();
}

async function loadRobot(name) {
  const base = `robots/${name}`;
  const data = await (await fetch(`${base}/robot.json`)).json();
  const [bom, report] = await Promise.all([
    fetch(`${base}/bom.json`).then((r) => (r.ok ? r.json() : null)),
    fetch(`${base}/report.json`).then((r) => (r.ok ? r.json() : null)),
  ]);
  if (robotRoot) scene.remove(robotRoot);
  robotRoot = await buildRobot(base, data);
  scene.add(robotRoot);
  renderPanels(base, data, bom, report);
  await setupSim(base, data.simulate);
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
  document.body.dataset.loaded = name;
}

async function main() {
  resize();
  // index.json: [{name, label, kind}] (older sites: [name])
  const robots = (await (await fetch("robots/index.json")).json()).map((r) => (typeof r === "string" ? { name: r, label: r } : r));
  const sel = $("robot-select");
  for (const r of robots) sel.add(new Option(r.label, r.name));
  const names = robots.map((r) => r.name);
  const wanted = new URLSearchParams(location.search).get("robot");
  // the site lists walking robots first (rhw site)
  sel.value = names.includes(wanted) ? wanted : names[0];
  sel.onchange = () => {
    history.replaceState(null, "", `?robot=${encodeURIComponent(sel.value)}`);
    loadRobot(sel.value);
  };
  await loadRobot(sel.value);
}

renderer.setAnimationLoop((now) => { stepSim(now); controls.update(); renderer.render(scene, camera); });
main().catch((e) => { document.body.dataset.error = String(e); console.error(e); });
