# SPDX-License-Identifier: Apache-2.0
"""Skid steering for tracked robots (``meta.tracked``): body velocity -> sprocket speeds, and the MuJoCo drive
checks (straight line, turn on the spot, climb a step).

The sprocket servos run in wheel (velocity) mode; ``left``/``right`` name their joints, ``radius`` is the belt's
contact radius on the sprocket and ``track_width`` the distance between the belt centre lines. A real track slips
when it turns, so the checks measure what the simulated robot does rather than trusting the kinematics.
Sim only and UNVERIFIED.
"""

from __future__ import annotations

import numpy as np

# commands of the browser simulation and the checks: (name, forward m/s as a fraction of the test speed,
# yaw rad/s as a fraction of the spin rate)
COMMANDS = (
    ("forward", 1.0, 0.0),
    ("back", -1.0, 0.0),
    ("spin left", 0.0, 1.0),
    ("spin right", 0.0, -1.0),
    ("arc left", 1.0, 0.5),
    ("arc right", 1.0, -0.5),
)


def wheel_speeds(robot, vx: float, wz: float) -> dict[str, float]:
    """Sprocket speeds (rad/s) for a body speed ``vx`` (m/s) and yaw rate ``wz`` (rad/s), clipped to the
    servo's no-load speed by scaling both sides together (keeps the curvature)."""
    t = robot.meta["tracked"]
    half = t["track_width"] / 2
    wl, wr = (vx - wz * half) / t["radius"], (vx + wz * half) / t["radius"]
    w0 = t["max_speed"]
    s = max(1.0, abs(wl) / w0, abs(wr) / w0)
    return {t["left"]: wl / s, t["right"]: wr / s}


def spin_rate(robot) -> float:
    """Yaw rate (rad/s) of a turn on the spot with the tracks at the straight-line test speed."""
    t = robot.meta["tracked"]
    return t["speed"] / (t["track_width"] / 2)


def command(robot, name: str) -> dict[str, float]:
    _, fv, fw = next(c for c in COMMANDS if c[0] == name)
    t = robot.meta["tracked"]
    return wheel_speeds(robot, fv * t["speed"], fw * spin_rate(robot))


def _model_with_step(m_path, height: float, x0: float):
    """The scene with a box step of ``height`` (m) starting at ``x0`` (m) ahead of the robot."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(m_path))
    spec.worldbody.add_geom(
        name="step",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5, 1.0, height / 2],
        pos=[x0 + 0.5, 0, height / 2],
        friction=[0.9, 0.02, 0.001],
    )
    return spec.compile()


def drive_test(
    scene, robot, mode: str, duration: float = 6.0, control_dt: float = 0.02, settle_s: float = 1.0
):
    """Run one drive check on ``scene`` (path to scene.xml) under the runtime's limits (torque limit; the
    rate clamp applied to the speed command, as the driver would). ``mode``: "straight" (forward at the test
    speed), "spin" (turn left on the spot), "step" (forward at full servo speed onto a step of
    ``meta.tracked.step_height`` placed 5 cm ahead of the front of the track)."""
    import mujoco

    t = robot.meta["tracked"]
    if mode == "step":
        m = _model_with_step(scene, t["step_height"], t["front_x"] + 0.05)
    else:
        m = mujoco.MjModel.from_xml_path(str(scene))
    safety = robot.meta.get("hardware", {}).get("safety", {})
    m.actuator_forcerange[:] *= float(safety.get("torque_limit", 1.0))
    max_step = float(safety.get("max_goal_step", np.inf))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    for _ in range(int(round(settle_s / m.opt.timestep))):
        mujoco.mj_step(m, d)
    if mode == "straight":
        target = command(robot, "forward")
    elif mode == "spin":
        target = command(robot, "spin left")
    elif mode == "step":
        target = {t["left"]: t["max_speed"], t["right"]: t["max_speed"]}
    else:
        raise ValueError(mode)
    act = {n: m.actuator(n).id for n in target}
    base = m.body(robot.root).id
    x0, z0 = d.xpos[base].copy(), float(d.xpos[base][2])
    R0 = d.xmat[base].reshape(3, 3).copy()
    yaw0 = np.arctan2(R0[1, 0], R0[0, 0])
    yaw_prev, yaw_total = yaw0, 0.0
    substeps = max(1, int(round(control_dt / m.opt.timestep)))
    max_tau = np.zeros(m.nu)
    tilt = 0.0
    k = 0
    while k * control_dt < duration:
        for n, w in target.items():
            cur = d.ctrl[act[n]]
            d.ctrl[act[n]] = cur + np.clip(w - cur, -max_step, max_step)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        k += 1
        R = d.xmat[base].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        yaw_total += (yaw - yaw_prev + np.pi) % (2 * np.pi) - np.pi
        yaw_prev = yaw
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
        max_tau = np.maximum(max_tau, np.abs(d.actuator_force))
    disp = R0.T @ (d.xpos[base] - x0)
    return {
        "mode": mode,
        "duration": duration,
        "forward_m": float(disp[0]),
        "lateral_m": float(disp[1]),
        "speed_mps": float(disp[0] / duration),
        "yaw_rad": float(yaw_total),
        "yaw_rate": float(yaw_total / duration),
        "rise_m": float(d.xpos[base][2] - z0),
        "max_tilt_deg": tilt,
        "command": target,
        "joint_torque_max": {m.actuator(i).name: float(max_tau[i]) for i in range(m.nu)},
        "qpos": d.qpos.copy(),
    }
