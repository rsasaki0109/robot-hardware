# SPDX-License-Identifier: Apache-2.0
"""Open-loop serpenoid gaits for a snake of alternating pitch and yaw joints (``meta.snake``).

Joint i (1-based, head to tail) follows a travelling wave ``A sin(w t - beta i + phi)`` with
``beta = 2 pi / wavelength`` (wavelength in joints). Three classic gaits on a flat floor, none needing
wheels or anisotropic skin friction:

- ``sidewind``: yaw wave plus a pitch wave a quarter period ahead. The body lifts where it moves and rests
  where it does not, so the snake travels sideways (perpendicular to its body).
- ``vertical``: a pitch-only travelling wave; the contact patches shift along the body and the snake inches
  along its own axis.
- ``roll``: every pitch joint ``A cos(w t)``, every yaw joint ``A sin(w t)``: the body bends into an arc whose
  plane turns around the body axis, so the snake rolls sideways like a log.

``direction`` +1 moves the snake to its left (sidewind, roll) or head first (vertical); -1 reverses. Amplitudes ramp in over the first period so the start is gentle.
Sim only and UNVERIFIED: real skin friction and servo bandwidth decide whether these move a printed snake.
"""

from __future__ import annotations

import numpy as np

MODES = ("sidewind", "vertical", "roll")
# direction +1 means: to the snake's left (+y) for sidewind and roll, head first (+x) for vertical.
# The wave direction that achieves it (found in sim, see crawl_test) differs per gait.
WAVE_SIGN = {"sidewind": 1.0, "vertical": -1.0, "roll": -1.0}
EXPECTED_AXIS = {"sidewind": "lateral_m", "vertical": "forward_m", "roll": "lateral_m"}


class SerpenoidGait:
    def __init__(self, robot, mode: str = "sidewind", direction: float = 1.0):
        if mode not in MODES:
            raise ValueError(f"unknown snake gait {mode!r} (one of {', '.join(MODES)})")
        snake = robot.meta["snake"]
        self.mode = mode
        self.direction = 1.0 if direction >= 0 else -1.0
        self.joints = list(snake["joints"])
        pitch = set(snake["pitch"])
        self.is_pitch = np.array([j in pitch for j in self.joints])
        g = snake["gait"]
        self.period = float(g["period"])
        self.beta = 2 * np.pi / float(g["wavelength"])
        self.params = dict(g.get(mode, {}))
        lo = min(j.lower for j in robot.joints if j.name in self.joints)
        hi = max(j.upper for j in robot.joints if j.name in self.joints)
        self.limit = min(-lo, hi)

    def joint_targets(self, t: float, cmd: float | None = None, imu=None) -> dict[str, float]:
        """Joint targets (rad) at time t. ``cmd`` (if given) overrides the direction by its sign."""
        sgn = (self.direction if cmd is None or cmd == 0 else float(np.sign(cmd))) * WAVE_SIGN[self.mode]
        w = 2 * np.pi / self.period
        ramp = min(1.0, t / self.period)
        i = np.arange(1, len(self.joints) + 1)
        ph = sgn * w * t - self.beta * i
        p = self.params
        if self.mode == "sidewind":
            q = np.where(self.is_pitch, p["pitch"] * np.sin(ph + np.pi / 2), p["yaw"] * np.sin(ph))
        elif self.mode == "vertical":
            q = np.where(self.is_pitch, p["pitch"] * np.sin(ph), 0.0)
        else:  # roll
            a = p["amplitude"]
            q = np.where(self.is_pitch, a * np.cos(sgn * w * t), a * np.sin(sgn * w * t)) * np.ones(len(i))
        q = np.clip(ramp * q, -self.limit, self.limit)
        return {name: float(v) for name, v in zip(self.joints, q)}


def crawl_test(
    m,
    robot,
    mode: str,
    direction: float = 1.0,
    duration: float = 8.0,
    control_dt: float = 0.02,
    settle_s: float = 1.0,
) -> dict:
    """Run one gait on the MuJoCo model from the stand (straight) pose under the runtime's limits
    (hardware.yaml ``safety``: torque-limit register, per-command rate clamp; joint ranges) after holding the
    pose for ``settle_s``, as the browser simulation does. Displacement is of the body's centre (mean of the
    link origins) in the frame of the initial head heading: +x along the body, +y to its left."""
    import mujoco

    safety = robot.meta.get("hardware", {}).get("safety", {})
    max_step = float(safety.get("max_goal_step", np.inf))
    force0 = m.actuator_forcerange.copy()
    m.actuator_forcerange[:] *= float(safety.get("torque_limit", 1.0))
    try:
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
        mujoco.mj_forward(m, d)
        for _ in range(int(round(settle_s / m.opt.timestep))):
            mujoco.mj_step(m, d)
        gait = SerpenoidGait(robot, mode, direction)
        act = np.array([m.actuator(n).id for n in gait.joints])
        lo, hi = m.actuator_ctrlrange[act, 0], m.actuator_ctrlrange[act, 1]
        bodies = [m.body(lk.name).id for lk in robot.links]
        substeps = max(1, int(round(control_dt / m.opt.timestep)))
        R0 = d.xmat[bodies[0]].reshape(3, 3).copy()
        c0 = d.xpos[bodies].mean(axis=0)
        last = d.ctrl[act].copy()
        max_tau = np.zeros(m.nu)
        k = 0
        while k * control_dt < duration:
            q = gait.joint_targets(k * control_dt)
            tg = np.clip([q[n] for n in gait.joints], lo, hi)
            last = np.clip(tg, last - max_step, last + max_step)
            d.ctrl[act] = last
            for _ in range(substeps):
                mujoco.mj_step(m, d)
            k += 1
            if k * control_dt > gait.period:
                max_tau = np.maximum(max_tau, np.abs(d.actuator_force))
    finally:
        m.actuator_forcerange[:] = force0
    disp = R0.T @ (d.xpos[bodies].mean(axis=0) - c0)
    progress = gait.direction * disp[0 if EXPECTED_AXIS[mode] == "forward_m" else 1]
    return {
        "mode": mode,
        "direction": gait.direction,
        "duration": duration,
        "forward_m": float(disp[0]),
        "lateral_m": float(disp[1]),
        "progress_m": float(progress),
        "speed_mps": float(progress / duration),
        "qpos": d.qpos.copy(),
        "joint_torque_max": {m.actuator(i).name: float(max_tau[i]) for i in range(m.nu)},
    }
