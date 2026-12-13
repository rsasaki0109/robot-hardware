# SPDX-License-Identifier: Apache-2.0
"""Open-loop biped walking pattern: periodic LIPM CoM trajectory + whole-body IK, tabulated per speed.

The same role as ``rhw.control.gait.TrotGait`` for quadrupeds: a baseline that the RL residual starts from and
that every policy is compared against. It is not a balance controller (no feedback): it walks only while the
robot follows the plan, which the RL policy is there to fix.

Pattern (one gait period = two steps; step 0 has the LEFT foot in stance, step 1 the RIGHT foot):

- ZMP reference: under the stance foot during single support, moved linearly to the next stance foot during
  the double-support part at the start of each step. ``zmp_y_ratio`` < 1 keeps it inboard of the foot centre.
- CoM: the periodic solution of the linear inverted pendulum c'' = w^2 (c - p) for that reference, solved
  exactly over one period with periodic boundary conditions (a circulant linear system, no transient). Along x
  the forward motion vx*t is removed first: c = vx*t + c~ with c~ periodic.
- Swing foot: flat, a cosine blend between footholds and a sine bump of ``step_height``.
- Whole-body IK in MuJoCo: the base stays level at a constant height; each leg's 6 joints place its foot (pose)
  and the base is shifted until the measured whole-body CoM (``subtree_com``) is on the planned CoM.

Joint angles are tabulated at ``samples`` points of one period for each speed of ``vx_grid`` and interpolated
(linear in phase and speed). From rest the pattern is faded in over ``ramp_s`` in joint space, which is only
approximately consistent with the pendulum (slow fade), and the speed rises over ``2 * ramp_s``.

Balance feedback (``balance``, optional): the table alone has no feedback, and with the servo lag of the actuator
model the robot leans back and falls often. Given the IMU reading, ``joint_targets`` adds to each leg joint whose
name ends in ``<name>`` (e.g. ``ankle_pitch``) ``k_angle * angle + k_rate * rate``, with the body pitch
(asin g_x, forward lean positive) and the gyro y rate for pitch joints, and the roll (-asin g_y) and the gyro x
rate for roll joints: the ankle (and hip) strategy of a standing person. The gains are tuned in simulation on
randomized actuators (see robots/hm1/params.yaml). It does not step to recover: pushes that move the capture point
off the foot still tip the robot over. STATUS: simulation only, UNVERIFIED.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

G = 9.81


@dataclass(frozen=True)
class BipedGaitParams:
    step_period: float = 0.32  # s per step; the gait period is two steps
    double_support: float = 0.2  # fraction of each step with both feet loaded
    step_height: float = 0.02  # m
    zmp_y_ratio: float = 0.8  # lateral ZMP as a fraction of the foot-centre offset
    body_drop: float = 0.01  # m, the base walks this much lower than in the stand pose (knee room)
    ramp_s: float = 1.0  # fade-in from the stand pose
    vx_max: float = 0.15  # m/s, largest tabulated speed
    vx_step: float = 0.025
    samples: int = 32  # table rows per period (= period / control_dt for the 50 Hz runtime)
    # IMU feedback ((joint suffix, k_angle, k_rate), ...), rad per rad and rad per rad/s; () = open loop
    balance: tuple = ()

    @staticmethod
    def from_dict(d: dict | None) -> BipedGaitParams:
        d = dict(d or {})
        kw = {k: d[k] for k in BipedGaitParams.__dataclass_fields__ if k in d}
        b = kw.get("balance") or ()
        if isinstance(b, dict):  # params.yaml: {ankle_pitch: [k_angle, k_rate], ...}
            b = [(k, *v) for k, v in b.items()]
        kw["balance"] = tuple(sorted((str(n), float(ka), float(kr)) for n, ka, kr in b))
        return BipedGaitParams(**kw)

    @property
    def period(self) -> float:
        return 2 * self.step_period

    @property
    def vx_grid(self) -> np.ndarray:
        n = int(round(self.vx_max / self.vx_step))
        return np.round(np.arange(n + 1) * self.vx_step, 6)


def periodic_lipm(p: np.ndarray, dt: float, omega: float) -> np.ndarray:
    """Periodic solution c of c'' = omega^2 (c - p) on a uniform grid (central differences, wrap-around)."""
    n = len(p)
    M = np.zeros((n, n))
    idx = np.arange(n)
    M[idx, idx] = -2.0 / dt**2 - omega**2
    M[idx, (idx + 1) % n] = 1.0 / dt**2
    M[idx, (idx - 1) % n] = 1.0 / dt**2
    return np.linalg.solve(M, -(omega**2) * np.asarray(p, float))


def plan(params: BipedGaitParams, vx: float, foot_y: float, com_z: float, n: int):
    """Plan one period at ``n`` instants t_k = k * period / n.

    Returns (com_xy [n,2] relative to the forward motion vx*t, feet {L,R: [n,3]} offsets of each foot from its
    stand position (x, y, lift) in the frame moving with vx*t, zmp [n,2])."""
    T, ds = params.step_period, params.double_support
    s = vx * T  # step length: each foot advances 2s per period
    t = np.arange(n) * params.period / n
    step = (t // T).astype(int) % 2  # 0: left stance, 1: right stance
    u = (t % T) / T  # progress within the step
    side = np.where(step == 0, 1.0, -1.0)  # stance side (+1 left)
    # stance foothold of step k (world x), relative to vx*t: left lands at x = 0 at t = 0 (start of step 0)
    k = t // T
    stance_x = k * s
    prev_x = (k - 1) * s
    yz = params.zmp_y_ratio * foot_y
    w = np.clip(u / ds, 0.0, 1.0) if ds > 0 else np.ones_like(u)
    zmp_x = prev_x + w * (stance_x - prev_x) - vx * t
    zmp_y = (-side + w * 2 * side) * yz  # from the previous stance foot (other side) to this one
    omega = np.sqrt(G / com_z)
    dt = params.period / n
    cx = periodic_lipm(zmp_x, dt, omega)
    cy = periodic_lipm(zmp_y, dt, omega)
    feet = {}
    for name, sgn in (("L", 1.0), ("R", -1.0)):
        x = np.zeros(n)
        z = np.zeros(n)
        for i in range(n):
            stance = side[i] == sgn
            ki = k[i]
            if stance:
                x[i] = stance_x[i]
            else:
                # swing foot: from the foothold before the previous one to the next one (2s), lifted in single
                # support; during double support it is still on the ground at its previous foothold
                x0, x1 = (ki - 1) * s, (ki + 1) * s
                if u[i] <= ds:
                    x[i] = x0
                else:
                    r = (u[i] - ds) / (1 - ds)
                    x[i] = x0 + (0.5 - 0.5 * np.cos(np.pi * r)) * (x1 - x0)
                    z[i] = params.step_height * np.sin(np.pi * r)
        feet[name] = np.column_stack([x - vx * t, np.zeros(n), z])
    return np.column_stack([cx, cy]), feet, np.column_stack([zmp_x, zmp_y])


class _WholeBodyIK:
    """Base-level, foot-pose and CoM IK on a MuJoCo model of the robot (free-floating base)."""

    def __init__(self, m: mujoco.MjModel, legs: dict[str, list[str]], feet: dict[str, str], q_stand: dict):
        self.m, self.d = m, mujoco.MjData(m)
        self.legs = legs
        self.feet = {k: m.body(b).id for k, b in feet.items()}
        self.base = m.body(m.jnt_bodyid[0]).id  # body of the free joint
        self.qadr = {j: m.joint(j).qposadr[0] for js in legs.values() for j in js}
        self.dadr = {j: m.joint(j).dofadr[0] for js in legs.values() for j in js}
        self.lim = {j: tuple(m.jnt_range[m.joint(j).id]) for j in self.qadr}
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("stand").id)
        for j, v in q_stand.items():
            self.d.qpos[m.joint(j).qposadr[0]] = v
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self._fwd()
        self.base0 = self.d.qpos[:3].copy()
        self.foot0 = {k: self.d.xpos[b].copy() for k, b in self.feet.items()}
        self.com0 = self.d.subtree_com[self.base].copy()
        sole = [self.d.site_xpos[m.site(f"{b}_foot").id] for b in feet.values()]
        self.zmp0 = np.mean(sole, axis=0)  # midpoint of the sole centres: origin of the ZMP plan
        self.foot_y = 0.5 * abs(sole[0][1] - sole[1][1])
        self.q0 = self.d.qpos.copy()

    def _fwd(self):
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def solve(self, base_z: float, com_xy, foot_pos: dict[str, np.ndarray], iters: int = 8) -> np.ndarray:
        d, m = self.d, self.m
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        d.qpos[2] = base_z
        for _ in range(iters):
            for leg, joints in self.legs.items():
                dofs = [self.dadr[j] for j in joints]
                qa = [self.qadr[j] for j in joints]
                b = self.feet[leg]
                for _ in range(6):
                    self._fwd()
                    ep = foot_pos[leg] - d.xpos[b]
                    R = d.xmat[b].reshape(3, 3)
                    er = 0.5 * sum(np.cross(R[:, i], np.eye(3)[:, i]) for i in range(3))
                    e = np.concatenate([ep, er])
                    if np.linalg.norm(e) < 1e-7:
                        break
                    mujoco.mj_jacBody(m, d, jacp, jacr, b)
                    J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                    dq = np.linalg.solve(J.T @ J + 1e-8 * np.eye(len(dofs)), J.T @ e)
                    d.qpos[qa] += dq
            self._fwd()
            err = np.asarray(com_xy) - d.subtree_com[self.base][:2]
            d.qpos[:2] += err
            if np.linalg.norm(err) < 1e-6:
                break
        self._fwd()
        for leg, joints in self.legs.items():
            for j in joints:
                lo, hi = self.lim[j]
                q = d.qpos[self.qadr[j]]
                if not lo - 1e-6 <= q <= hi + 1e-6:
                    raise ValueError(f"{j}={q:.3f} outside [{lo:.3f}, {hi:.3f}]")
            err = np.linalg.norm(foot_pos[leg] - d.xpos[self.feet[leg]])
            if err > 1e-4:
                raise ValueError(f"{leg} foot unreachable (error {err * 1000:.2f} mm)")
        return d.qpos.copy()


_CACHE: dict = {}


class BipedGait:
    """``joint_targets(t, vx)`` like ``TrotGait``; t is the time since the gait started."""

    def __init__(
        self, robot, m: mujoco.MjModel | None = None, params: BipedGaitParams | None = None, spec=None
    ):
        """Tabulate on the MuJoCo model ``m``, or load the table of a policy spec (``spec``, see ``to_spec``):
        the runtime needs no MuJoCo and runs exactly the gait the policy was trained on."""
        self.robot = robot
        self.q_stand = dict(robot.poses["stand"])
        if spec is not None:
            self.params = BipedGaitParams.from_dict(spec["params"])
            self.joints = list(spec["joints"])
            self.vx_grid, self.table = np.array(spec["vx_grid"]), np.array(spec["table"])
            self.info = dict(spec.get("info", {}))
        else:
            if m is None:
                raise ValueError("a biped gait needs the MuJoCo model or a tabulated spec")
            self.params = params or BipedGaitParams.from_dict(robot.params.get("gait"))
            self.joints = [j.name for j in robot.joints]
            key = (
                robot.name,
                self.params,
                round(float(np.sum(m.body_mass)), 6),
                tuple(sorted(self.q_stand.items())),
            )
            if key not in _CACHE:
                _CACHE[key] = self._tabulate(m, robot.meta["biped"])
            self.vx_grid, self.table, self.info = _CACHE[key]
        self.period = self.params.period
        self.step_height = self.params.step_height
        legs = [j for js in robot.meta["biped"]["legs"].values() for j in js]
        self.balance = []  # (joint index, pitch?, k_angle, k_rate)
        for name, ka, kr in self.params.balance:
            hit = [self.joints.index(j) for j in legs if j.endswith("_" + name) and j in self.joints]
            if not hit:
                raise ValueError(f"balance gain for {name!r}: no leg joint ends in _{name}")
            self.balance += [(i, "pitch" in name, ka, kr) for i in hit]

    def to_spec(self) -> dict:
        """The table as JSON data (stored in policy files and websim.json)."""
        return {
            "type": "biped_table",
            "params": asdict(self.params),
            "joints": self.joints,
            "vx_grid": self.vx_grid.tolist(),
            "table": np.round(self.table, 6).tolist(),  # [vx][k][joint] rad at t = k * period / samples
            "info": self.info,
        }

    def _tabulate(self, m, b):
        p = self.params
        ik = _WholeBodyIK(m, b["legs"], b["feet"], self.q_stand)
        foot_y = ik.foot_y
        com_z = float(ik.com0[2] - ik.zmp0[2] - p.body_drop)
        base_z = ik.base0[2] - p.body_drop
        grid = p.vx_grid
        names = self.joints
        qadr = [m.joint(j).qposadr[0] for j in names]
        table = np.zeros((len(grid), p.samples, len(names)))
        for gi, vx in enumerate(grid):
            com, feet, _ = plan(p, float(vx), foot_y, com_z, p.samples)
            ik.d.qpos[:] = ik.q0
            for k in range(p.samples):
                fp = {s: ik.foot0[s] + feet[s][k] for s in ("L", "R")}
                q = ik.solve(base_z, ik.zmp0[:2] + com[k], fp)
                table[gi, k] = q[qadr]
        info = {"foot_y": float(foot_y), "com_z": float(com_z), "base_z": float(base_z)}
        return grid, table, info

    def _table_q(self, t: float, vx: float) -> np.ndarray:
        n = self.params.samples
        x = (t / self.period % 1.0) * n
        i0 = int(np.floor(x)) % n
        f = x - np.floor(x)
        v = float(np.clip(vx, self.vx_grid[0], self.vx_grid[-1]))
        g = np.interp(v, self.vx_grid, np.arange(len(self.vx_grid)))
        g0 = int(np.floor(g))
        g1 = min(g0 + 1, len(self.vx_grid) - 1)
        h = g - g0

        def row(gi):
            return (1 - f) * self.table[gi, i0] + f * self.table[gi, (i0 + 1) % n]

        return (1 - h) * row(g0) + h * row(g1)

    def start_factors(self, t: float) -> tuple[float, float]:
        """(pattern amplitude, speed fraction) at time t after the start: the pattern fades in over ``ramp_s``
        (smoothstep), the speed rises linearly over ``2 * ramp_s`` (starting at full speed tips the robot)."""
        r = self.params.ramp_s
        if r <= 0:
            return 1.0, 1.0
        a = float(np.clip(t / r, 0.0, 1.0))
        return a * a * (3 - 2 * a), float(np.clip(t / (2 * r), 0.0, 1.0))

    def balance_offsets(self, gravity_body, gyro_body) -> np.ndarray:
        """Joint offsets of the balance feedback (``self.joints`` order) for one IMU reading."""
        dq = np.zeros(len(self.joints))
        if not self.balance:
            return dq
        g = np.asarray(gravity_body, float)
        pitch = float(np.arcsin(np.clip(g[0], -1.0, 1.0)))
        roll = float(-np.arcsin(np.clip(g[1], -1.0, 1.0)))
        for i, is_pitch, ka, kr in self.balance:
            dq[i] += ka * pitch + kr * gyro_body[1] if is_pitch else ka * roll + kr * gyro_body[0]
        return dq

    def joint_targets(
        self, t: float, vx: float = 0.0, vy: float = 0.0, imu=None, wz: float = 0.0
    ) -> dict[str, float]:
        """``imu``: (gravity in the body frame, gyro rad/s) as the IMU reports them, for the balance feedback;
        None runs the table open loop. Turning (``wz``) is not tabulated."""
        if wz:
            raise NotImplementedError("the biped gait table has no turning")
        a, b = self.start_factors(t)
        q = self._table_q(t, b * vx)
        fb = self.balance_offsets(*imu) if imu is not None else np.zeros(len(self.joints))
        out = {}
        for i, n in enumerate(self.joints):  # the feedback is not faded in: it also balances the start
            qs = self.q_stand.get(n, 0.0)
            out[n] = qs + a * (q[i] - qs) + fb[i]
        return out
