// SPDX-License-Identifier: Apache-2.0
// In-browser MuJoCo simulation of a built robot: the same scene.xml in MuJoCo's official WebAssembly build
// (@mujoco/mujoco) and the same controller as rhw.rl.env.LocomotionEnv with randomization off (nominal model,
// no IMU error, no delay): tabulated open-loop trot targets (websim.json, from rhw.control.gait) plus an
// optional MLP/linear policy residual (rhw.rl.policy). Pure logic, no DOM: runs in a browser and in node.
// Simulation only. The design is UNVERIFIED; nothing here says the hardware will behave like this.

// Files a scene needs: scene.xml, its <include>s and every file="..." asset (relative to meshdir).
export async function loadSceneFiles(fetchText, fetchBytes, scene = "scene.xml") {
  const files = new Map();
  const queue = [scene];
  while (queue.length) {
    const name = queue.shift();
    if (files.has(name)) continue;
    const xml = await fetchText(name);
    files.set(name, xml);
    const meshdir = (xml.match(/meshdir="([^"]*)"/) || [, ""])[1];
    for (const m of xml.matchAll(/<include\s+file="([^"]+)"/g)) queue.push(m[1]);
    for (const m of xml.matchAll(/<(?:mesh|hfield|texture|skin)\b[^>]*\sfile="([^"]+)"/g)) {
      const path = meshdir ? `${meshdir}/${m[1]}` : m[1];
      if (!files.has(path)) files.set(path, await fetchBytes(path));
    }
  }
  return files;
}

export function loadModel(mujoco, files, scene = "scene.xml") {
  const vfs = new mujoco.MjVFS();
  const enc = new TextEncoder();
  for (const [path, content] of files) {
    vfs.addBuffer(path, typeof content === "string" ? enc.encode(content) : content);
  }
  try {
    return mujoco.MjModel.from_xml_path(scene, vfs);
  } finally {
    vfs.delete();
  }
}

const elu = (x) => (x > 0 ? x : Math.expm1(x));
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const wrap = (a) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;

// numpy-free port of rhw.rl.policy: z = clip((obs - mu) / sd, -5, 5); a = clip(net(z), -1, 1)
export function makePolicy(spec) {
  const norm = (obs) => obs.map((o, i) => clip((o - spec.mu[i]) / spec.sd[i], -5, 5));
  const matvec = (W, b, x) => W.map((row, i) => row.reduce((s, w, j) => s + w * x[j], b ? b[i] : 0));
  if (spec.type === "linear_residual") {
    return (obs) => matvec(spec.M, null, norm(obs)).map((a) => clip(a, -1, 1));
  }
  if (spec.type === "mlp_residual") {
    if ((spec.activation || "elu") !== "elu") throw new Error(`activation ${spec.activation}`);
    const L = spec.layers;
    return (obs) => {
      let h = norm(obs);
      L.forEach((l, i) => {
        h = matvec(l.W, l.b, h);
        if (i < L.length - 1) h = h.map(elu);
      });
      return h.map((a) => clip(a, -1, 1));
    };
  }
  throw new Error(`unknown policy type ${spec.type}`);
}

const FORCE0 = new WeakMap(); // model -> actuator_forcerange as loaded

export class WebSim {
  constructor(mujoco, model, cfg, policySpec = null) {
    this.mj = mujoco;
    this.m = model;
    this.d = new mujoco.MjData(model);
    this.cfg = cfg;
    const m = model;
    this.act = cfg.joints.map((n) => m.actuator(n).id);
    // underwater robots command thrusters (actuators without a joint)
    this.qadr = cfg.swim ? cfg.joints.map(() => -1) : cfg.joints.map((n) => m.jnt_qposadr[m.jnt(n).id]);
    this.lo = this.act.map((i) => m.actuator_ctrlrange[2 * i]);
    this.hi = this.act.map((i) => m.actuator_ctrlrange[2 * i + 1]);
    // the runtime writes the hardware.yaml torque-limit register; LocomotionEnv trains with it
    // (from the model's own ranges, kept once: the viewer builds a new WebSim on the same model at each reset)
    if (!FORCE0.has(m)) FORCE0.set(m, Float64Array.from(m.actuator_forcerange));
    const f0 = FORCE0.get(m);
    for (let i = 0; i < 2 * m.nu; i++) m.actuator_forcerange[i] = f0[i] * cfg.torque_limit;
    this.base = m.body(cfg.base_body || "base").id;
    this.key = m.key(cfg.keyframe).id;
    this.substeps = Math.max(1, Math.round(cfg.control_dt / m.opt.timestep));
    this.setPolicy(policySpec);
  }

  setPolicy(spec) {
    this.spec = spec;
    this.policy = spec ? makePolicy(spec) : null;
    const env = (spec && spec.env) || {};
    this.actionScale = env.action_scale ?? this.cfg.action_scale;
    this.observeHeading = env.observe_heading ?? false;
    // policies trained with turning observe the yaw command (rhw.rl.env EnvConfig.command_yaw)
    const cy = env.command_yaw || [0, 0];
    this.observeYaw = cy[0] !== 0 || cy[1] !== 0;
    // rhw.control.biped balance feedback: the policy's own gait gains, else the current design's
    const bal = (spec && spec.gait && spec.gait.params && spec.gait.params.balance) || this.cfg.balance || [];
    this.balance = [];
    for (const [name, ka, kr] of bal) {
      for (const jn of this.cfg.leg_joints || []) {
        if (jn.endsWith("_" + name)) this.balance.push([this.cfg.joints.indexOf(jn), name.includes("pitch"), ka, kr]);
      }
    }
    if (spec) {
      if (Math.abs((env.period ?? this.cfg.period) - this.cfg.period) > 1e-9) throw new Error("policy gait period differs");
      this.polIdx = spec.actuators.map((n) => this.cfg.joints.indexOf(n));
      this.qNom = spec.q_nominal;
      if (this.polIdx.some((j) => j < 0)) throw new Error("policy actuators do not match the robot");
    }
  }

  reset(vx, yaw = 0) {
    const { mj, m, d, cfg } = this;
    const iv = cfg.vx_grid.findIndex((v) => Math.abs(v - vx) < 1e-9);
    if (iv < 0) throw new Error(`command ${vx} is not on the tabulated grid`);
    this.iv = iv;
    this.cmd = cfg.vx_grid[iv];
    // turning (rhw.control.gait.TrotGait wz): one tabulated trot per yaw command
    this.table = cfg.trot;
    this.cmdYaw = 0;
    if (yaw !== 0) {
      const iw = (cfg.yaw_grid || []).findIndex((w) => Math.abs(w - yaw) < 1e-9);
      if (iw < 0) throw new Error(`turn command ${yaw} is not on the tabulated grid`);
      if (this.policy && !this.observeYaw) throw new Error("this policy was trained to walk straight");
      this.table = cfg.trot_yaw[iw];
      this.cmdYaw = cfg.yaw_grid[iw];
    }
    mj.mj_resetDataKeyframe(m, d, this.key);
    mj.mj_forward(m, d);
    const settle = Math.round(cfg.settle_s / m.opt.timestep);
    for (let i = 0; i < settle; i++) mj.mj_step(m, d);
    this.k = 0;
    this.t = 0;
    if (cfg.swim) {
      // rhw.control.swim.command: the depth target is relative to where the settle leaves the vehicle
      const [surge, yawRate, dz] = cfg.swim.commands[iv];
      this.swimCmd = { surge, yaw_rate: yawRate, z: d.qpos[2] + dz };
      this.iz = 0;
      this.ir = 0;
    }
    this.lastTarget = this.act.map((i) => d.ctrl[i]);
    this.lastAction = new Array(cfg.joints.length).fill(0);
    this.qPrev = null;
    this.x0 = [d.qpos[0], d.qpos[1]];
    this.yaw0 = this.yaw();
    this.fallen = false;
    this.obs = this.policy ? this.observe() : null;
  }

  R() { return this.d.xmat.subarray(9 * this.base, 9 * this.base + 9); }
  yaw() { const R = this.R(); return Math.atan2(R[3], R[0]); }
  gravityBody() { const R = this.R(); return [-R[6], -R[7], -R[8]]; } // R^T (0, 0, -1)
  tiltDeg() { return (Math.acos(clip(-this.gravityBody()[2], -1, 1)) * 180) / Math.PI; }

  // rhw.rl.obs.observation, in the policy's actuator order
  observe() {
    const { d, cfg } = this;
    const tick = cfg.tick;
    const q = this.polIdx.map((j) => Math.round(d.qpos[this.qadr[j]] / tick) * tick);
    const dq = this.qPrev ? q.map((v, i) => (v - this.qPrev[i]) / cfg.control_dt) : q.map(() => 0);
    this.qPrev = q;
    const ph = (2 * Math.PI * this.t) / cfg.period;
    const o = [
      ...this.gravityBody(),
      d.qvel[3] * 0.25, d.qvel[4] * 0.25, d.qvel[5] * 0.25, // freejoint angular velocity is body-frame
      this.cmd * 4,
      ...(this.observeYaw ? [this.cmdYaw] : []),
      ...q.map((v, i) => v - this.qNom[i]),
      ...dq.map((v) => v * 0.1),
      ...this.lastAction,
    ];
    if (this.observeHeading) o.push(wrap(this.yaw() - this.yaw0 - this.cmdYaw * this.t)); // reference heading turns
    o.push(Math.sin(ph), Math.cos(ph));
    return o;
  }

  // rhw.control.swim.SwimController.step with ideal sensors (rhw.control.swim.observe)
  swimForces() {
    const { d, cfg } = this;
    const s = cfg.swim, g = s.gains, dt = cfg.control_dt, c = this.swimCmd;
    const R = this.R();
    const roll = Math.atan2(R[7], R[8]);
    const fx = c.surge * s.surge_max * (c.surge >= 0 ? s.fx_max[1] : s.fx_max[0]);
    const ez = c.z - d.qpos[2];
    const izmax = (g.imax * 30.0) / g.iz;
    this.iz = clip(this.iz + ez * dt, -izmax, izmax);
    const fz = g.kz * ez - g.dz * d.qvel[2] + g.iz * this.iz - s.net_buoyancy;
    const er = c.yaw_rate - d.qvel[5];
    const irmax = (g.imax * 3.0) / g.ir;
    this.ir = clip(this.ir + er * dt, -irmax, irmax);
    const mz = g.kr * er + g.ir * this.ir;
    const mx = -g.kroll * roll - g.droll * d.qvel[3];
    const w = [fx, fz, mx, mz];
    return s.P.map((row, i) => {
      let f = row.reduce((acc, p, k) => acc + p * w[k], 0);
      f = clip(f, s.lo[i], s.hi[i]);
      return clip(f, this.lastTarget[i] - cfg.max_goal_step, this.lastTarget[i] + cfg.max_goal_step);
    });
  }

  step() {
    const { mj, m, d, cfg } = this;
    const n = cfg.joints.length;
    if (cfg.swim) {
      const f = this.swimForces();
      f.forEach((v, i) => { this.lastTarget[i] = v; d.ctrl[this.act[i]] = v; });
      for (let s = 0; s < this.substeps; s++) mj.mj_step(m, d);
      this.k += 1;
      this.t += cfg.control_dt;
      this.fallen = this.fallen || this.tiltDeg() > cfg.fall_tilt_deg;
      return;
    }
    const kk = this.k % this.table[this.iv].length;
    let base = this.table[this.iv][kk];
    if (cfg.ramp_s > 0) {
      // bipeds (rhw.control.biped.BipedGait.joint_targets): the speed rises over 2 ramp_s (rows interpolated
      // between the tabulated speeds) and the pattern fades in from the stand pose over ramp_s
      const clamp01 = (x) => Math.min(Math.max(x, 0), 1);
      let r = clamp01(this.t / cfg.ramp_s);
      r = r * r * (3 - 2 * r);
      const g = cfg.vx_grid;
      const v = Math.min(Math.max(this.cmd * clamp01(this.t / (2 * cfg.ramp_s)), g[0]), g[g.length - 1]);
      let i = 0;
      while (i < g.length - 2 && v > g[i + 1]) i++;
      const h = g.length > 1 ? (v - g[i]) / (g[i + 1] - g[i]) : 0;
      const r0 = cfg.trot[i][kk], r1 = cfg.trot[Math.min(i + 1, g.length - 1)][kk];
      base = r0.map((q0, j) => {
        const q = (1 - h) * q0 + h * r1[j];
        return cfg.q_nominal[j] + r * (q - cfg.q_nominal[j]);
      });
    }
    if (cfg.amp_ramp_s > 0) {
      // snakes (rhw.control.serpenoid.SerpenoidGait): the wave's amplitude fades in over amp_ramp_s
      const r = Math.min(1, this.t / cfg.amp_ramp_s);
      base = base.map((q, j) => cfg.q_nominal[j] + r * (q - cfg.q_nominal[j]));
    }
    if (this.balance.length) {
      // BipedGait.balance_offsets with an ideal IMU (the browser sim has no IMU error), not faded in
      const g = this.gravityBody();
      const pitch = Math.asin(clip(g[0], -1, 1)), roll = -Math.asin(clip(g[1], -1, 1));
      base = base.slice();
      for (const [j, isPitch, ka, kr] of this.balance) {
        base[j] += isPitch ? ka * pitch + kr * d.qvel[4] : ka * roll + kr * d.qvel[3];
      }
    }
    const res = new Array(n).fill(0);
    let a = this.lastAction;
    if (this.policy) {
      const pa = this.policy(this.obs);
      a = pa;
      this.polIdx.forEach((j, i) => { res[j] = this.actionScale * pa[i]; });
    }
    for (let j = 0; j < n; j++) {
      let tg = clip(base[j] + res[j], this.lo[j], this.hi[j]);
      tg = clip(tg, this.lastTarget[j] - cfg.max_goal_step, this.lastTarget[j] + cfg.max_goal_step);
      this.lastTarget[j] = tg;
      d.ctrl[this.act[j]] = tg;
    }
    for (let s = 0; s < this.substeps; s++) mj.mj_step(m, d);
    this.k += 1;
    this.t += cfg.control_dt;
    // as LocomotionEnv.step: the observation is taken before last_action is updated
    if (this.policy) this.obs = this.observe();
    this.lastAction = a;
    this.fallen = this.fallen || this.tiltDeg() > cfg.fall_tilt_deg || d.qpos[2] < cfg.fall_height_m;
  }

  state() {
    const d = this.d;
    return {
      t: this.t,
      x: d.qpos[0] - this.x0[0],
      y: d.qpos[1] - this.x0[1],
      vx: d.qvel[0],
      tilt: this.tiltDeg(),
      fallen: this.fallen,
    };
  }

  delete() { this.d.delete(); }
}
