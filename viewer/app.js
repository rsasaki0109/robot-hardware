// SPDX-License-Identifier: Apache-2.0
// Static viewer for rhw build outputs: robot.json (kinematic tree), meshes/*.stl, bom.json, report.json.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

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
  const pose = data.poses[poseName] || {};
  for (const name of Object.keys(joints)) setJoint(name, pose[name] ?? 0);
  // drop the robot (and a shown fixture) so the lowest visible point touches the grid
  robotRoot.position.set(0, 0, 0);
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
  applyPose(data, data.poses.stand ? "stand" : Object.keys(data.poses)[0]);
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
  const robots = await (await fetch("robots/index.json")).json();
  const sel = $("robot-select");
  for (const r of robots) sel.add(new Option(r, r));
  const wanted = new URLSearchParams(location.search).get("robot");
  sel.value = robots.includes(wanted) ? wanted : robots[0];
  sel.onchange = () => loadRobot(sel.value);
  await loadRobot(sel.value);
}

renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
main().catch((e) => { document.body.dataset.error = String(e); console.error(e); });
