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
const G = 9.81; // rhw.control.fly.G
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
    this.qadr = cfg.swim || cfg.fly ? cfg.joints.map(() => -1) : cfg.joints.map((n) => m.jnt_qposadr[m.jnt(n).id]);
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
    if (cfg.fly) {
      // rhw.control.fly.fly_run: from the floor, take off to hover_z, hover takeoff_s, then the command
      const [vx, vy, yawRate, dz] = cfg.fly.commands[iv];
      const z = d.qpos[2] + cfg.fly.hover_z;
      this.flyHover = { vx: 0, vy: 0, yaw_rate: 0, z };
      this.flyCmd = { vx, vy, yaw_rate: yawRate, z: z + dz };
      this.pRef = [d.qpos[0], d.qpos[1]];
      this.yawRef = this.yaw();
      this.iz = 0;
      // rhw.control.fly.RotorPlant: a full battery at every reset
      const p = cfg.fly.plant;
      this.bat = { soc: p.soc, current: 0 };
      this.rotorSites = cfg.joints.map((n) => m.site(`thruster_${n}`).id);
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
    const fx = c.surge * (c.surge >= 0 ? s.surge_max * s.fx_max[1] : (s.surge_max_back ?? s.surge_max) * s.fx_max[0]);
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

  // rhw.control.fly.FlyController.step with ideal sensors (rhw.control.fly.observe)
  flyForces() {
    const { d, cfg } = this;
    const s = cfg.fly, g = s.gains, dt = cfg.control_dt;
    const c = this.k * dt < s.takeoff_s ? this.flyHover : this.flyCmd;
    // battery-sag compensation (FlyController.step): the limits in actual thrust, the command divided back
    const scale = (this.vbat() / s.v_ref) ** 2;
    const R = this.R(); // row-major: R[3 * i + j]
    const w = [d.qvel[3], d.qvel[4], d.qvel[5]];
    const cy = Math.cos(this.yawRef), sy = Math.sin(this.yawRef);
    const vRef = [cy * c.vx - sy * c.vy, sy * c.vx + cy * c.vy];
    this.pRef = [this.pRef[0] + vRef[0] * dt, this.pRef[1] + vRef[1] * dt];
    let e = [this.pRef[0] - d.qpos[0], this.pRef[1] - d.qpos[1]];
    const en = Math.hypot(e[0], e[1]);
    if (en > g.pmax) {
      this.pRef = [d.qpos[0] + e[0] * (g.pmax / en), d.qpos[1] + e[1] * (g.pmax / en)];
      e = [this.pRef[0] - d.qpos[0], this.pRef[1] - d.qpos[1]];
    }
    this.yawRef += c.yaw_rate * dt;
    const ax = g.kp * e[0] + g.kv * (vRef[0] - d.qvel[0]);
    const ay = g.kp * e[1] + g.kv * (vRef[1] - d.qvel[1]);
    const ez = c.z - d.qpos[2];
    if (Math.abs(ez) < g.iwin) this.iz = clip(this.iz + g.kiz * ez * dt, -g.izmax, g.izmax);
    const az = g.kpz * ez - g.kvz * d.qvel[2] + this.iz;
    const F = [s.mass * ax, s.mass * ay, s.mass * Math.max(G + az, 0.2 * G)];
    const h = Math.hypot(F[0], F[1]), hmax = F[2] * Math.tan(s.tilt_max);
    if (h > hmax) { F[0] *= hmax / h; F[1] *= hmax / h; }
    const nF = Math.hypot(F[0], F[1], F[2]);
    const b3 = F.map((v) => v / nF);
    const b1c = [Math.cos(this.yawRef), Math.sin(this.yawRef), 0];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let b2 = cross(b3, b1c);
    const n2 = Math.hypot(b2[0], b2[1], b2[2]);
    b2 = b2.map((v) => v / n2);
    const b1 = cross(b2, b3);
    const Rd = (i, j) => [b1, b2, b3][j][i];
    const Rm = (i, j) => R[3 * i + j];
    // S = Rd^T R - R^T Rd; eR = vee(S) / 2
    const S = (i, j) => {
      let a = 0;
      for (let k = 0; k < 3; k++) a += Rd(k, i) * Rm(k, j) - Rm(k, i) * Rd(k, j);
      return a;
    };
    const eR = [S(2, 1) / 2, S(0, 2) / 2, S(1, 0) / 2];
    const ew = [w[0], w[1], w[2] - c.yaw_rate];
    const kR = [g.kR, g.kR, g.kyaw], kw = [g.kw, g.kw, g.kr];
    const M = [0, 1, 2].map((i) => s.inertia[i] * (-kR[i] * eR[i] - kw[i] * ew[i]));
    const T = F[0] * Rm(0, 2) + F[1] * Rm(1, 2) + F[2] * Rm(2, 2);
    // FlyController.mix: yaw scaled down first if a rotor would leave its range
    const base = s.P.map((row) => row[0] * T + row[1] * M[0] + row[2] * M[1]);
    const yaw = s.P.map((row) => row[3] * M[2]);
    let k = 1;
    base.forEach((b, i) => {
      const y = yaw[i];
      const lo = s.lo[i] * scale, hi = s.hi[i] * scale;
      if (y > 1e-12 && b + y > hi) k = Math.min(k, Math.max(hi - b, 0) / y);
      else if (y < -1e-12 && b + y < lo) k = Math.min(k, Math.max(b - lo, 0) / -y);
    });
    return base.map((b, i) => {
      const f = clip(b + k * yaw[i], s.lo[i] * scale, s.hi[i] * scale) / scale;
      return clip(f, this.lastTarget[i] - cfg.max_goal_step, this.lastTarget[i] + cfg.max_goal_step);
    });
  }

  // rhw.battery.Battery.voltage: open-circuit voltage at the state of charge minus R x the last step's current
  vbat() {
    const p = this.cfg.fly.plant, [xs, ys] = p.ocv, x = this.bat.soc;
    let v;
    if (x <= xs[0]) v = ys[0];
    else if (x >= xs[xs.length - 1]) v = ys[ys.length - 1];
    else {
      let i = 0;
      while (x > xs[i + 1]) i++;
      v = ys[i] + ((ys[i + 1] - ys[i]) * (x - xs[i])) / (xs[i + 1] - xs[i]);
    }
    return v - p.r * this.bat.current;
  }

  // rhw.control.fly.RotorPlant.forces: thrust ~ V^2, ground effect (rhw.thrust.ground_effect, floor at z = 0)
  rotorForces(fCmd) {
    const p = this.cfg.fly.plant, R = p.radius, sc = (this.vbat() / p.v_ref) ** 2;
    return fCmd.map((f, i) => {
      const h = Math.max(this.d.site_xpos[3 * this.rotorSites[i] + 2], R / 2);
      return (f * sc) / (1 - (R / (4 * h)) ** 2);
    });
  }

  // RotorPlant.drain: rotor power at the published efficiency plus the electronics' current
  drain(f, dt) {
    const p = this.cfg.fly.plant;
    const power = (f.reduce((a, v) => a + v, 0) / p.kgf) * 1e3 / p.eff;
    const i = power / this.vbat() + p.i_other;
    this.bat.current = i;
    this.bat.soc -= (i * dt) / p.capacity_c;
  }

  step() {
    const { mj, m, d, cfg } = this;
    const n = cfg.joints.length;
    if (cfg.fly) {
      const fc = this.flyForces();
      const f = this.rotorForces(fc);
      fc.forEach((v, i) => { this.lastTarget[i] = v; d.ctrl[this.act[i]] = f[i]; });
      mj.mj_step(m, d);
      this.drain(f, cfg.control_dt);
      this.k += 1;
      this.t += cfg.control_dt;
      this.fallen = this.fallen || this.tiltDeg() > cfg.fall_tilt_deg;
      return;
    }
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
      ...(this.bat ? { volts: this.vbat(), soc: this.bat.soc } : {}),
    };
  }

  delete() { this.d.delete(); }
}
