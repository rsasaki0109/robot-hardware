# SPDX-License-Identifier: Apache-2.0
"""Thruster control for underwater robots (``meta.underwater``, ``meta.swim``) and the MuJoCo swim checks.

The vehicle has horizontal thrusters (surge, and yaw by differential thrust) and vertical ones (heave, and roll by
differential thrust); pitch and sway are left to hydrostatics. The controller is what the sensors in the BOM allow:

- surge: open loop, a fraction of the thrust the runtime may command (there is no velocity sensor), at most
  ``meta.swim.surge_max`` of it: pitch is passive, and above some speed the hull's hydrodynamic pitching moment
  beats the hydrostatic righting moment (``sim.swim.forward`` finds the limit);
- yaw rate: PI on the IMU gyro;
- depth: PID on the pressure sensor (feed-forward of the design's net buoyancy);
- roll: PD on the IMU attitude and gyro.

The wrench [Fx, Fz, Mx, Mz] (body frame at the centre of gravity) is turned into thruster forces with the
pseudo-inverse of the allocation matrix built from the thruster poses, clipped to ``hydro.command_limits`` and
rate-limited by ``hardware.yaml: safety.max_goal_step`` (N per command). The browser simulation runs the same
controller (``viewer/sim.js``, fed by ``to_json``). Sim only and UNVERIFIED: ideal sensors, still water.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# commands of the browser simulation: (name, surge fraction, yaw rate fraction of meta.swim.yaw_rate, depth
# change as a fraction of meta.swim.depth_step)
COMMANDS = (
    ("hover", 0.0, 0.0, 0.0),
    ("forward", 1.0, 0.0, 0.0),
    ("back", -1.0, 0.0, 0.0),
    ("turn left", 0.0, 1.0, 0.0),
    ("turn right", 0.0, -1.0, 0.0),
    ("up", 0.0, 0.0, 1.0),
    ("down", 0.0, 0.0, -1.0),
    ("forward + turn", 1.0, 1.0, 0.0),
)
MODES = ("forward", "back", "turn", "up", "down", "hold", "righting")


@dataclass
class SwimController:
    names: list[str]
    P: np.ndarray  # (n, 4): thruster forces from [Fx, Fz, Mx, Mz]
    lo: np.ndarray
    hi: np.ndarray
    max_step: float
    fx_max: tuple[float, float]  # (back, forward) surge force at the limits, N (positive)
    net_buoyancy: float  # N, design value (feed-forward)
    surge_max: float = 1.0  # fraction of fx_max a full surge command asks for (meta.swim.surge_max)
    surge_max_back: float | None = (
        None  # the same going backwards (meta.swim.surge_max_back; default surge_max)
    )
    gains: dict = field(
        default_factory=lambda: {
            "kz": 80.0,  # N/m
            "dz": 60.0,  # N/(m/s)
            "iz": 30.0,  # N/(m s)
            "kr": 3.0,  # N m/(rad/s)
            "ir": 3.0,  # N m/rad
            "kroll": 4.0,  # N m/rad
            "droll": 0.8,  # N m/(rad/s)
            "imax": 0.5,  # integrators clip at this fraction of the axis' authority
        }
    )

    @classmethod
    def from_robot(cls, robot, cat, cog: np.ndarray, net_buoyancy: float) -> SwimController:
        from ..hydro import command_limits

        names = [t.name for t in robot.thrusters]
        A = np.zeros((4, len(names)))
        for i, t in enumerate(robot.thrusters):
            d = t.pose.R[:, 2]
            r = np.asarray(t.pose.xyz, float) - cog
            m = np.cross(r, d)
            A[:, i] = [d[0], d[2], m[0], m[2]]
        P = np.linalg.pinv(A)
        lim = command_limits(robot, cat)
        lo = np.array([lim[n][0] for n in names])
        hi = np.array([lim[n][1] for n in names])
        # surge authority: the largest Fx whose allocation stays inside the limits
        unit = P @ np.array([1.0, 0, 0, 0])
        fwd = min((hi[i] if u > 0 else -lo[i]) / abs(u) for i, u in enumerate(unit) if abs(u) > 1e-9)
        back = min((-lo[i] if u > 0 else hi[i]) / abs(u) for i, u in enumerate(unit) if abs(u) > 1e-9)
        safety = robot.meta.get("hardware", {}).get("safety", {})
        return cls(
            names,
            P,
            lo,
            hi,
            float(safety.get("max_goal_step", np.inf)),
            (back, fwd),
            net_buoyancy,
            float(robot.meta.get("swim", {}).get("surge_max", 1.0)),
            robot.meta.get("swim", {}).get("surge_max_back"),
        )

    @property
    def back_max(self) -> float:
        return self.surge_max if self.surge_max_back is None else float(self.surge_max_back)

    def reset(self) -> None:
        self.iz = 0.0
        self.ir = 0.0
        self.last = np.zeros(len(self.names))

    def wrench(self, obs: dict, cmd: dict, dt: float) -> np.ndarray:
        """[Fx, Fz, Mx, Mz] for ``obs`` (z, zdot: world depth and rate; roll, p, r: attitude and body rates)
        and ``cmd`` (surge in -1..1, yaw_rate rad/s, z target m)."""
        g = self.gains
        s = cmd["surge"]
        fx = s * (self.surge_max * self.fx_max[1] if s >= 0 else self.back_max * self.fx_max[0])
        ez = cmd["z"] - obs["z"]
        izmax = g["imax"] * 30.0 / g["iz"]
        self.iz = float(np.clip(self.iz + ez * dt, -izmax, izmax))
        fz = g["kz"] * ez - g["dz"] * obs["zdot"] + g["iz"] * self.iz - self.net_buoyancy
        er = cmd["yaw_rate"] - obs["r"]
        irmax = g["imax"] * 3.0 / g["ir"]
        self.ir = float(np.clip(self.ir + er * dt, -irmax, irmax))
        mz = g["kr"] * er + g["ir"] * self.ir
        mx = -g["kroll"] * obs["roll"] - g["droll"] * obs["p"]
        return np.array([fx, fz, mx, mz])

    def step(self, obs: dict, cmd: dict, dt: float) -> np.ndarray:
        f = self.P @ self.wrench(obs, cmd, dt)
        f = np.clip(f, self.lo, self.hi)
        f = np.clip(f, self.last - self.max_step, self.last + self.max_step)
        self.last = f
        return f

    def to_json(self) -> dict:
        return {
            "thrusters": self.names,
            "P": np.round(self.P, 9).tolist(),
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "fx_max": list(self.fx_max),
            "surge_max": self.surge_max,
            "surge_max_back": self.back_max,
            "net_buoyancy": self.net_buoyancy,
            "gains": self.gains,
        }


def observe(d, base: int) -> dict:
    """Ideal sensors: depth and its rate (pressure sensor), roll and body rates (IMU)."""
    R = d.xmat[base].reshape(3, 3)
    return {
        "z": float(d.qpos[2]),
        "zdot": float(d.qvel[2]),
        "roll": float(np.arctan2(R[2, 1], R[2, 2])),
        "p": float(d.qvel[3]),
        "r": float(d.qvel[5]),
    }


def command(robot, name: str, z0: float) -> dict:
    s = robot.meta["swim"]
    _, fs, fr, fz = next(c for c in COMMANDS if c[0] == name)
    return {"surge": fs, "yaw_rate": fr * s["yaw_rate"], "z": z0 + fz * s["depth_step"]}


def make_controller(res) -> SwimController:
    from ..hydro import hydrostatics

    hs = hydrostatics(res)
    return SwimController.from_robot(res.robot, res.catalog, hs["cog"], hs["net_buoyancy_n"])


SETTLE_S = 0.5  # s with the thrusters off after the reset (the browser simulation does the same)


def swim_test(
    scene, res, mode: str, control_dt: float = 0.02, settle_s: float = SETTLE_S, duration: float | None = None
) -> dict:
    """One swim check on ``scene`` (path) with the controller above. Modes: forward / back (full allowed surge,
    10 s), turn (yaw rate command, 8 s), up / down (depth step, 8 s), hold (10 s), righting (thrusters off,
    released rolled 90 degrees, 6 s)."""
    import mujoco

    robot = res.robot
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("rest").id)
    base = m.body(robot.root).id
    ctl = make_controller(res)
    ctl.reset()
    act = np.array([m.actuator(n).id for n in ctl.names])
    if mode == "righting":
        a = np.pi / 2
        d.qpos[3:7] = [np.cos(a / 2), np.sin(a / 2), 0, 0]
    mujoco.mj_forward(m, d)
    for _ in range(int(round(settle_s / m.opt.timestep))):
        mujoco.mj_step(m, d)
    z0 = float(d.qpos[2])
    name = {
        "forward": "forward",
        "back": "back",
        "turn": "turn left",
        "up": "up",
        "down": "down",
        "hold": "hover",
        "righting": "hover",
    }[mode]
    cmd = command(robot, name, z0)
    duration = (
        duration
        or {
            "forward": 10.0,
            "back": 10.0,
            "turn": 8.0,
            "up": 8.0,
            "down": 8.0,
            "hold": 10.0,
            "righting": 6.0,
        }[mode]
    )
    substeps = max(1, int(round(control_dt / m.opt.timestep)))
    x0 = d.xpos[base].copy()
    R0 = d.xmat[base].reshape(3, 3).copy()
    yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    yaw_prev, yaw_total = yaw0, 0.0
    tilt_max, f_max, samples = 0.0, np.zeros(len(act)), []
    k, n = 0, int(round(duration / control_dt))
    while k < n:
        if mode != "righting":
            d.ctrl[act] = ctl.step(observe(d, base), cmd, control_dt)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        k += 1
        R = d.xmat[base].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        yaw_total += (yaw - yaw_prev + np.pi) % (2 * np.pi) - np.pi
        yaw_prev = yaw
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        if mode != "righting":
            tilt_max = max(tilt_max, tilt)
        f_max = np.maximum(f_max, np.abs(d.actuator_force[act]))
        samples.append((k * control_dt, *d.xpos[base], yaw_total, tilt, *(R.T @ d.qvel[:3])))
    s = np.array(samples)
    late = s[:, 0] >= duration / 2
    disp = R0.T @ (d.xpos[base] - x0)
    return {
        "mode": mode,
        "duration": duration,
        "command": cmd,
        "forward_m": float(disp[0]),
        "speed_mps": float(np.mean(s[late, 6])),  # body-frame surge speed, second half
        "yaw_rad": float(yaw_total),
        "yaw_rate": float(np.mean(np.diff(s[late, 4]) / control_dt)),
        "z0": z0,
        "z_final": float(d.qpos[2]),
        "z_error": float(d.qpos[2] - cmd["z"]),
        "z_dev_max": float(np.max(np.abs(s[late, 3] - cmd["z"]))),
        "tilt_final_deg": float(s[-1, 5]),
        "max_tilt_deg": tilt_max,
        "thrust_max_n": {n_: float(f) for n_, f in zip(ctl.names, f_max, strict=True)},
        "qpos": d.qpos.copy(),
    }
