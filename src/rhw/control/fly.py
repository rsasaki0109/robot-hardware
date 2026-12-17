# SPDX-License-Identifier: Apache-2.0
"""Rotor control for multirotors (``meta.aerial``, ``meta.fly``) and the MuJoCo flight checks.

The real vehicle is flown by a person through its own flight firmware (Betaflight on the flight controller); rhw
never arms it. This controller stands in for that pair in simulation only: a pilot holding a position or a
velocity, and the firmware's angle mode. It assumes ideal position and velocity (a whoop has no such sensor).

- position / velocity: PD from the commanded velocity (heading frame) and a position reference that integrates it,
  altitude PID; the result is a desired acceleration, then a thrust vector, its tilt limited to
  ``meta.fly.tilt_max_deg``;
- attitude: geometric (SO(3)) PD to that thrust direction and the yaw reference, scaled by the inertia;
- mixer: the inverse of the allocation matrix [T, Mx, My, Mz] from the rotor poses, spins and drag-torque ratio,
  yaw given up first when a rotor would leave [0, allowed thrust], then clipped and rate-limited
  (``hardware.yaml: safety.max_goal_step``, N per control step).

The browser simulation runs the same controller (``viewer/sim.js``, fed by ``to_json``). Sim only and UNVERIFIED:
ideal sensors, still air, no ground effect, no propeller wash, rotor thrust ~ command squared (``rhw.thrust``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81
# commands of the browser simulation: (name, forward, left, yaw rate (fractions of meta.fly.speed / yaw_rate),
# altitude change (fraction of meta.fly.climb))
COMMANDS = (
    ("hover", 0.0, 0.0, 0.0, 0.0),
    ("forward", 1.0, 0.0, 0.0, 0.0),
    ("back", -1.0, 0.0, 0.0, 0.0),
    ("left", 0.0, 1.0, 0.0, 0.0),
    ("right", 0.0, -1.0, 0.0, 0.0),
    ("turn left", 0.0, 0.0, 1.0, 0.0),
    ("turn right", 0.0, 0.0, -1.0, 0.0),
    ("up", 0.0, 0.0, 0.0, 1.0),
    ("down", 0.0, 0.0, 0.0, -1.0),
    ("forward + turn", 1.0, 0.0, 1.0, 0.0),
)
MODES = ("takeoff", "forward", "side", "turn", "up", "down", "recover")


def _vee(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


@dataclass
class FlyController:
    names: list[str]
    P: np.ndarray  # (n, 4): rotor forces from [T, Mx, My, Mz]
    lo: np.ndarray
    hi: np.ndarray
    max_step: float
    mass: float
    inertia: np.ndarray  # (3,) principal moments about the centre of gravity, body axes
    tilt_max: float  # rad
    gains: dict = field(
        default_factory=lambda: {
            "kp": 6.0,  # 1/s^2: position
            "kv": 4.0,  # 1/s: velocity
            "kpz": 8.0,
            "kvz": 5.0,
            "kiz": 3.0,
            "kR": 225.0,  # 1/s^2: attitude (times the inertia)
            "kw": 24.0,  # 1/s: body rates (times the inertia)
            "kyaw": 36.0,  # 1/s^2: yaw (slower: the drag torque is small)
            "kr": 8.0,  # 1/s: yaw rate
            "pmax": 0.5,  # m: largest position error the reference may run ahead
            "izmax": 2.0,  # m/s^2: altitude integrator authority
            "iwin": 0.1,  # m: altitude error below which the integrator runs
        }
    )

    @classmethod
    def from_robot(cls, robot, cat, cog: np.ndarray, mass: float, inertia: np.ndarray) -> FlyController:
        from ..thrust import command_limits

        names = [t.name for t in robot.thrusters]
        A = np.zeros((4, len(names)))
        for i, t in enumerate(robot.thrusters):
            d = t.pose.R[:, 2]
            r = np.asarray(t.pose.xyz, float) - cog
            m = np.cross(r, d) - t.spin * cat[t.item].get("sim.torque_ratio", 0.0) * d
            A[:, i] = [d[2], m[0], m[1], m[2]]
        P = np.linalg.pinv(A)
        lim = command_limits(robot, cat)
        safety = robot.meta.get("hardware", {}).get("safety", {})
        return cls(
            names,
            P,
            np.array([lim[n][0] for n in names]),
            np.array([lim[n][1] for n in names]),
            float(safety.get("max_goal_step", np.inf)),
            float(mass),
            np.asarray(inertia, float),
            float(np.radians(robot.meta["fly"]["tilt_max_deg"])),
        )

    def reset(self, pos: np.ndarray, yaw: float) -> None:
        self.p_ref = np.array(pos[:2], float)
        self.yaw_ref = float(yaw)
        self.iz = 0.0
        self.last = np.zeros(len(self.names))

    def wrench(self, obs: dict, cmd: dict, dt: float) -> np.ndarray:
        """[T, Mx, My, Mz] (body frame, about the centre of gravity) for ``obs`` (pos, vel: world; R: body to
        world; w: body rates) and ``cmd`` (vx, vy: m/s in the heading frame; yaw_rate rad/s; z: altitude m)."""
        g = self.gains
        R, w = obs["R"], obs["w"]
        c, s = np.cos(self.yaw_ref), np.sin(self.yaw_ref)
        v_ref = np.array([c * cmd["vx"] - s * cmd["vy"], s * cmd["vx"] + c * cmd["vy"]])
        self.p_ref = self.p_ref + v_ref * dt
        e = self.p_ref - obs["pos"][:2]
        n = np.linalg.norm(e)
        if n > g["pmax"]:  # the reference waits for the vehicle
            self.p_ref = obs["pos"][:2] + e * (g["pmax"] / n)
            e = self.p_ref - obs["pos"][:2]
        self.yaw_ref = float(self.yaw_ref + cmd["yaw_rate"] * dt)
        a_xy = g["kp"] * e + g["kv"] * (v_ref - obs["vel"][:2])
        ez = cmd["z"] - obs["pos"][2]
        if abs(ez) < g["iwin"]:  # integrate near the target only (no wind-up on a climb)
            self.iz = float(np.clip(self.iz + g["kiz"] * ez * dt, -g["izmax"], g["izmax"]))
        a_z = g["kpz"] * ez - g["kvz"] * obs["vel"][2] + self.iz
        F = self.mass * np.array([a_xy[0], a_xy[1], max(G + a_z, 0.2 * G)])
        h = np.hypot(F[0], F[1])
        hmax = F[2] * np.tan(self.tilt_max)
        if h > hmax:
            F[:2] *= hmax / h
        b3 = F / np.linalg.norm(F)
        b1c = np.array([np.cos(self.yaw_ref), np.sin(self.yaw_ref), 0.0])
        b2 = np.cross(b3, b1c)
        b2 /= np.linalg.norm(b2)
        Rd = np.column_stack([np.cross(b2, b3), b2, b3])
        eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        ew = w - np.array([0.0, 0.0, cmd["yaw_rate"]])
        kR = np.array([g["kR"], g["kR"], g["kyaw"]])
        kw = np.array([g["kw"], g["kw"], g["kr"]])
        M = self.inertia * (-kR * eR - kw * ew)
        T = float(F @ R[:, 2])
        return np.array([T, *M])

    def mix(self, u: np.ndarray) -> np.ndarray:
        """Rotor forces for the wrench ``u``; yaw is scaled down first if a rotor would leave its range."""
        base = self.P @ np.array([u[0], u[1], u[2], 0.0])
        yaw = self.P @ np.array([0.0, 0.0, 0.0, u[3]])
        k = 1.0
        for b, y, lo, hi in zip(base, yaw, self.lo, self.hi, strict=True):
            if y > 1e-12 and b + y > hi:
                k = min(k, max(hi - b, 0.0) / y)
            elif y < -1e-12 and b + y < lo:
                k = min(k, max(b - lo, 0.0) / -y)
        return np.clip(base + k * yaw, self.lo, self.hi)

    def step(self, obs: dict, cmd: dict, dt: float) -> np.ndarray:
        f = self.mix(self.wrench(obs, cmd, dt))
        f = np.clip(f, self.last - self.max_step, self.last + self.max_step)
        self.last = f
        return f

    def to_json(self) -> dict:
        return {
            "rotors": self.names,
            "P": np.round(self.P, 9).tolist(),
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "max_step": self.max_step,
            "mass": self.mass,
            "inertia": self.inertia.tolist(),
            "tilt_max": self.tilt_max,
            "gains": self.gains,
        }


def observe(d, base: int) -> dict:
    """Ideal sensors: position and velocity (world), attitude, body rates."""
    return {
        "pos": d.qpos[:3].copy(),
        "vel": d.qvel[:3].copy(),
        "R": d.xmat[base].reshape(3, 3).copy(),
        "w": d.qvel[3:6].copy(),
    }


def command(robot, name: str, z: float) -> dict:
    f = robot.meta["fly"]
    _, fx, fy, fr, fz = next(c for c in COMMANDS if c[0] == name)
    return {
        "vx": fx * f["speed"],
        "vy": fy * f["speed"],
        "yaw_rate": fr * f["yaw_rate"],
        "z": z + fz * f["climb"],
    }


def mass_properties(res) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass (kg), centre of gravity (m) and principal moments of inertia (kg m^2, body axes) of the root link."""
    mp = res.props[res.robot.root]
    return float(mp.mass), np.asarray(mp.com, float), np.diag(np.asarray(mp.inertia, float)).copy()


def make_controller(res) -> FlyController:
    m, cog, J = mass_properties(res)
    return FlyController.from_robot(res.robot, res.catalog, cog, m, J)


def _yaw(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


TAKEOFF_S = 2.0  # s the browser simulation hovers after the take-off before it applies the selected command


def fly_run(scene, res, name: str, duration: float, takeoff_s: float = TAKEOFF_S) -> np.ndarray:
    """What the browser simulation runs (``viewer/sim.js``): from the floor, take off to ``hover_z`` and hover for
    ``takeoff_s``, then the command ``name`` (``COMMANDS``). Returns the final qpos."""
    import mujoco

    robot = res.robot
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("rest").id)
    mujoco.mj_forward(m, d)
    base = m.body(robot.root).id
    ctl = make_controller(res)
    act = np.array([m.actuator(n).id for n in ctl.names])
    ctl.reset(d.qpos[:3], _yaw(d.xmat[base].reshape(3, 3)))
    z = float(d.qpos[2]) + float(robot.meta["fly"]["hover_z"])
    hover, cmd = command(robot, "hover", z), command(robot, name, z)
    dt = m.opt.timestep
    for k in range(int(round(duration / dt))):
        d.ctrl[act] = ctl.step(observe(d, base), hover if k * dt < takeoff_s else cmd, dt)
        mujoco.mj_step(m, d)
    return d.qpos.copy()


def fly_test(scene, res, mode: str, duration: float | None = None) -> dict:
    """One flight check on ``scene`` (path), the controller running every physics step (an FC's rate loop is
    faster still). Modes: takeoff (from the floor to ``hover_z``, then hold; 6 s), forward / side (``speed``,
    5 s), turn (``yaw_rate``, 4 s), up / down (``climb`` step, 4 s), recover (hovering, kicked to a roll rate of
    8 rad/s, 3 s). All but takeoff start hovering at ``hover_z``."""
    import mujoco

    robot = res.robot
    f = robot.meta["fly"]
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("rest").id)
    base = m.body(robot.root).id
    ctl = make_controller(res)
    act = np.array([m.actuator(n).id for n in ctl.names])
    dt = m.opt.timestep
    z_floor = float(d.qpos[2])  # resting height of the base frame on the floor
    z_hover = z_floor + float(f["hover_z"])
    if mode != "takeoff":  # start in the air, hovering
        d.qpos[2] = z_hover
        mujoco.mj_forward(m, d)
        ctl.reset(d.qpos[:3], 0.0)
        cmd = command(robot, "hover", z_hover)
        d.act[:] = 0.0
        for _ in range(int(round(1.5 / dt))):
            d.ctrl[act] = ctl.step(observe(d, base), cmd, dt)
            mujoco.mj_step(m, d)
    else:
        mujoco.mj_forward(m, d)
        ctl.reset(d.qpos[:3], 0.0)
    z0 = float(d.qpos[2])
    name = {
        "takeoff": "hover",
        "forward": "forward",
        "side": "left",
        "turn": "turn left",
        "up": "up",
        "down": "down",
        "recover": "hover",
    }[mode]
    cmd = command(robot, name, z_hover)
    duration = (
        duration
        or {"takeoff": 6.0, "forward": 5.0, "side": 5.0, "turn": 4.0, "up": 4.0, "down": 4.0, "recover": 3.0}[
            mode
        ]
    )
    if mode == "recover":
        d.qvel[3] += 8.0
    x0 = d.qpos[:3].copy()
    R0 = d.xmat[base].reshape(3, 3).copy()
    yaw_prev, yaw_total = _yaw(R0), 0.0
    n = int(round(duration / dt))
    tilt_max, f_max, f_sum, samples = 0.0, np.zeros(len(act)), np.zeros(len(act)), []
    floor = m.geom("floor").id
    touched = False
    for k in range(n):
        d.ctrl[act] = ctl.step(observe(d, base), cmd, dt)
        mujoco.mj_step(m, d)
        R = d.xmat[base].reshape(3, 3)
        y = _yaw(R)
        yaw_total += (y - yaw_prev + np.pi) % (2 * np.pi) - np.pi
        yaw_prev = y
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        tilt_max = max(tilt_max, tilt)
        fa = d.actuator_force[act]
        f_max = np.maximum(f_max, fa)
        f_sum += fa
        if mode != "takeoff" and any(floor in (c.geom1, c.geom2) for c in d.contact[: d.ncon]):
            touched = True
        if k % 10 == 0:
            Rh = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])
            vh = Rh.T @ d.qvel[:2]
            samples.append(((k + 1) * dt, *d.qpos[:3], yaw_total, tilt, *vh, d.qvel[2]))
    s = np.array(samples)
    late = s[:, 0] >= duration / 2
    R0h = R0[:2, :2]
    disp = R0h.T @ (d.qpos[:2] - x0[:2])
    return {
        "mode": mode,
        "duration": duration,
        "command": cmd,
        "forward_m": float(disp[0]),
        "left_m": float(disp[1]),
        "speed_mps": float(np.mean(s[late, 6])),
        "side_mps": float(np.mean(s[late, 7])),
        "yaw_rad": float(yaw_total),
        "yaw_rate": float(np.polyfit(s[late, 0], s[late, 4], 1)[0]),
        "z0": z0 - z_floor,
        "z_final": float(d.qpos[2] - z_floor),
        "z_target": float(cmd["z"] - z_floor),
        "z_error": float(d.qpos[2] - cmd["z"]),
        "z_dev_max": float(np.max(np.abs(s[late, 3] - cmd["z"]))),
        "z_min": float(np.min(s[:, 3]) - z_floor),
        "xy_drift_m": float(np.hypot(*(d.qpos[:2] - x0[:2]))),
        "tilt_final_deg": float(s[-1, 5]),
        "max_tilt_deg": tilt_max,
        "max_tilt_late_deg": float(np.max(s[late, 5])),
        "touched_floor": touched,
        "thrust_max_n": {n_: float(v) for n_, v in zip(ctl.names, f_max, strict=True)},
        "thrust_mean_n": {n_: float(v / n) for n_, v in zip(ctl.names, f_sum, strict=True)},
        "thrust_allowed_n": float(np.max(ctl.hi)),
        "qpos": d.qpos.copy(),
    }
