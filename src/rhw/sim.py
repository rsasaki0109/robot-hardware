# SPDX-License-Identifier: Apache-2.0
"""MuJoCo-based verification: stand / walk smoke tests that produce numeric metrics for reports & CI.

These tests check the *model* (mass, geometry, actuator sizing). Passing them says nothing about the
real robot until the actuator model has been identified against hardware.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .control.gait import make_gait
from .model import Robot


def fall_height(robot: Robot) -> float:
    """Base height (m) below which the robot counts as fallen (``meta.fall_height``; 0.04 for Q1-sized robots)."""
    return float(robot.meta.get("fall_height", 0.04))


def load_scene(build_dir: Path | str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(build_dir) / "scene.xml"))


def _tilt_deg(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    # angle between body z axis and world z axis
    zz = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


def _foot_geom_ids(m: mujoco.MjModel) -> set[int]:
    """Geoms allowed to touch the floor: feet, a snake's belly (its whole underside is the contact) and a
    crawler's track wheels (``_tread``)."""
    return {i for i in range(m.ngeom) if m.geom(i).name.endswith(("_foot", "_belly", "_tread"))}


def stand_test(m: mujoco.MjModel, robot: Robot, duration: float = 3.0) -> dict:
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    z0 = float(d.qpos[2])
    feet = _foot_geom_ids(m)
    floor = m.geom("floor").id
    max_tau = np.zeros(m.nu)
    tilt = 0.0
    bad_contacts = set()
    settle = int(0.5 / m.opt.timestep)
    for k in range(int(duration / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if k > settle:
            max_tau = np.maximum(max_tau, np.abs(d.actuator_force))
            tilt = max(tilt, _tilt_deg(d.qpos[3:7]))
        for c in d.contact[: d.ncon]:
            pair = {c.geom1, c.geom2}
            if not (floor in pair and pair & feet):
                bad_contacts.add(tuple(sorted(m.geom(g).name for g in pair)))
    torques = {m.actuator(i).name: float(max_tau[i]) for i in range(m.nu)}
    return {
        "z0": z0,
        "z_final": float(d.qpos[2]),
        "height_drop": z0 - float(d.qpos[2]),
        "max_tilt_deg": tilt,
        "joint_torque_max": torques,
        "non_foot_contacts": sorted(bad_contacts),
    }


def walk_test(
    m: mujoco.MjModel,
    robot: Robot,
    vx: float = 0.1,
    duration: float = 5.0,
    control_dt: float = 0.02,
    period: float = 0.4,
    step_height: float = 0.02,
) -> dict:
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    gait = make_gait(robot, m, period=period, step_height=step_height)
    act_idx = {m.actuator(i).name: i for i in range(m.nu)}
    substeps = max(1, int(round(control_dt / m.opt.timestep)))
    x0 = d.qpos[:3].copy()
    tilt, min_z, max_tau = 0.0, np.inf, np.zeros(m.nu)
    t = 0.0
    ramp = 1.0
    while t < duration:
        cmd = vx * min(1.0, t / ramp)
        R = d.xmat[m.jnt_bodyid[0]].reshape(3, 3)  # base body (free joint): an ideal IMU
        imu = (R.T @ np.array([0.0, 0.0, -1.0]), d.qvel[3:6].copy())
        for name, q in gait.joint_targets(t, cmd, imu=imu).items():
            d.ctrl[act_idx[name]] = q
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        t += control_dt
        tilt = max(tilt, _tilt_deg(d.qpos[3:7]))
        min_z = min(min_z, float(d.qpos[2]))
        max_tau = np.maximum(max_tau, np.abs(d.actuator_force))
    disp = d.qpos[:3] - x0
    return {
        "command_vx": vx,
        "duration": duration,
        "distance_x": float(disp[0]),
        "lateral_drift": float(disp[1]),
        "mean_vx": float(disp[0] / duration),
        "max_tilt_deg": tilt,
        "min_base_z": min_z,
        "fallen": bool(tilt > 45 or min_z < fall_height(robot)),
        "joint_torque_max": {m.actuator(i).name: float(max_tau[i]) for i in range(m.nu)},
    }


def hold_test(m: mujoco.MjModel, robot: Robot, pose: str = "hold", duration: float = 2.0) -> dict:
    """Fixed-base robots: hold a (worst-case gravity) pose and measure torque and tracking error."""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(pose).id)
    settle = int(0.5 / m.opt.timestep)
    max_tau = np.zeros(m.nu)
    max_err = 0.0
    act_q = [m.actuator(i).trnid[0] for i in range(m.nu)]
    for k in range(int(duration / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if k > settle:
            max_tau = np.maximum(max_tau, np.abs(d.actuator_force))
            err = np.abs(d.ctrl - np.array([d.qpos[m.jnt_qposadr[j]] for j in act_q]))
            max_err = max(max_err, float(err.max()))
    return {
        "pose": pose,
        "joint_torque_max": {m.actuator(i).name: float(max_tau[i]) for i in range(m.nu)},
        "max_tracking_error_rad": max_err,
    }
