# SPDX-License-Identifier: Apache-2.0
"""Data for the in-browser MuJoCo simulation (viewer "Simulate" panel).

The browser runs the same scene.xml in MuJoCo's official WebAssembly build and the same controller as
``rhw.rl.env.LocomotionEnv`` with randomization off: open-loop trot targets plus an optional policy residual.
To avoid a second IK implementation in JavaScript, the trot targets are tabulated here with
``rhw.control.gait.TrotGait`` at every control instant of one gait period (the controller only samples
``t = k * control_dt``) for a grid of commanded speeds; the viewer only offers speeds on that grid, so the
browser's targets are the Python ones, not an interpolation.

Committed policies (``robots/<design>/policies/*.json``) are copied next to it with a flag saying whether they
were trained on the current design (the same digest ``check_policies`` compares). Everything here is
simulation of an UNVERIFIED design.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..control.gait import make_gait
from ..rl.env import EnvConfig
from ..rl.policy import design_digest

VX_GRID = tuple(round(0.025 * i, 3) for i in range(13))  # 0 .. 0.30 m/s
YAW_GRID = (-0.6, -0.3, 0.0, 0.3, 0.6)  # rad/s, the browser's turn commands


def has_websim(robot) -> bool:
    """A walking, crawling, driving or swimming robot (legs, a biped gait, a snake, tracks or thrusters; a stand
    pose, a floating base) gets the browser simulation."""
    if robot.meta.get("underwater") or robot.meta.get("aerial"):
        return bool(robot.thrusters)
    walking = any(robot.meta.get(k) for k in ("legs", "biped", "snake", "tracked"))
    return walking and not robot.meta.get("fixed_base") and "stand" in robot.poses


def websim_json(robot, out: Path, res=None) -> dict | None:
    """Write ``websim.json`` (and ``policies/*.json``) into ``out``; None for robots without a walking gait.
    Underwater robots and multirotors need the build result ``res`` (mass properties for their controllers)."""
    biped = bool(robot.meta.get("biped"))
    if not has_websim(robot):
        return None
    if robot.meta.get("underwater"):
        return _underwater_websim(robot, out, res)
    if robot.meta.get("aerial"):
        return _aerial_websim(robot, out, res)
    if robot.meta.get("snake"):
        return _snake_websim(robot, out)
    if robot.meta.get("tracked"):
        return _tracked_websim(robot, out)
    from ..robots import ROBOTS_DIR

    cfg = EnvConfig()
    safety = robot.meta.get("hardware", {}).get("safety", {})
    model = None
    if biped:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    gait = make_gait(robot, model, period=cfg.period, step_height=cfg.step_height)
    period, ramp_s = cfg.period, 0.0
    # a robot can cap the browser's speeds (meta.walk_max_vx: the fastest trot it holds under the torque limit)
    vx_grid = [v for v in VX_GRID if v <= robot.meta.get("walk_max_vx", VX_GRID[-1]) + 1e-9]
    if biped:  # the tabulated LIPM walk: its own period, speeds and fade-in from the stand pose
        period, ramp_s = gait.period, gait.params.ramp_s
        vx_grid = [round(float(v), 6) for v in gait.vx_grid]
        joints = list(gait.joints)
    else:
        joints = [n for leg in robot.meta["legs"].values() for n in leg["joints"]]
    n_steps = int(round(period / cfg.control_dt))

    def table(wz: float) -> list:
        out_ = []
        for vx in vx_grid:
            rows = []
            for k in range(n_steps):
                if biped:  # the periodic part; the browser applies the fade-in itself (ramp_s)
                    q = dict(zip(joints, gait._table_q(k * cfg.control_dt, vx)))
                else:
                    q = gait.joint_targets(k * cfg.control_dt, vx, wz=wz)
                rows.append([round(float(q[n]), 6) for n in joints])
            out_.append(rows)
        return out_

    trot = table(0.0)
    yaw_grid = [] if biped else list(YAW_GRID)  # the trot turns (TrotGait wz); the biped table does not
    trot_yaw = [trot if w == 0 else table(w) for w in yaw_grid]

    policies = []
    pol_dir = ROBOTS_DIR / robot.meta.get("design", robot.name) / "policies"
    cur = design_digest(robot)
    dst = out / "policies"
    if dst.exists():
        shutil.rmtree(dst)
    for path in sorted(pol_dir.glob("*.json")):
        spec = json.loads(path.read_text())
        if spec.get("variant") != robot.meta.get("variant"):
            continue
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, dst / path.name)
        policies.append(
            {
                "name": path.stem,
                "file": f"policies/{path.name}",
                "current_design": spec.get("design_digest") == cur,
                "gate_pass": bool(spec.get("gate", {}).get("pass")),
            }
        )

    data = {
        "status": "UNVERIFIED: simulation of a design that has not been built",
        "scene": "scene.xml",
        "keyframe": "stand",
        "joints": joints,
        "q_nominal": [float(robot.poses["stand"][n]) for n in joints],
        "control_dt": cfg.control_dt,
        "period": period,
        "ramp_s": ramp_s,
        "settle_s": cfg.settle_s,
        "action_scale": cfg.action_scale,
        "torque_limit": float(safety.get("torque_limit", 1.0)),
        "max_goal_step": float(safety.get("max_goal_step", 1e9)),
        "tick": 2 * np.pi / 4096,
        "base_body": robot.root,
        "fall_tilt_deg": 45.0,
        "fall_height_m": float(robot.meta.get("fall_height", 0.04)),
        "vx_grid": vx_grid,
        # bipeds: the gait's IMU balance feedback (rhw.control.biped.BipedGait.balance_offsets), applied by the
        # browser to the leg joints in ``leg_joints`` whose name ends in _<name>; a policy brings its own gains
        "balance": [list(b) for b in gait.params.balance] if biped else [],
        "leg_joints": [j for js in robot.meta["biped"]["legs"].values() for j in js] if biped else [],
        "trot": trot,  # [vx][k][joint] rad at t = k * control_dt
        "yaw_grid": yaw_grid,  # turning commands (rad/s) with a table each: trot_yaw[i] is trot at yaw_grid[i]
        "trot_yaw": trot_yaw,
        "policies": policies,
    }
    (out / "websim.json").write_text(json.dumps(data, separators=(",", ":")))
    return data


SNAKE_COMMANDS = (  # (gait, direction, menu label): the browser's "speed" menu for a snake
    ("sidewind", 1, "sidewind left"),
    ("sidewind", -1, "sidewind right"),
    ("roll", 1, "roll left"),
    ("roll", -1, "roll right"),
    ("vertical", 1, "inch forward"),
    ("vertical", -1, "inch back"),
)


def _command_websim(robot, out: Path, joints: list[str], tables: list, labels: list[str], **extra) -> dict:
    """websim.json for robots driven by a menu of named open-loop commands (one tabulated period each)."""
    cfg = EnvConfig()
    safety = robot.meta.get("hardware", {}).get("safety", {})
    dst = out / "policies"
    if dst.exists():
        shutil.rmtree(dst)
    data = {
        "status": "UNVERIFIED: simulation of a design that has not been built",
        "scene": "scene.xml",
        "keyframe": "stand",
        "joints": joints,
        "q_nominal": extra.pop("q_nominal")
        if "q_nominal" in extra
        else [0.0 if robot.joint(n).wheel else float(robot.poses["stand"][n]) for n in joints],
        "control_dt": cfg.control_dt,
        "ramp_s": 0.0,
        "settle_s": cfg.settle_s,
        "action_scale": cfg.action_scale,
        "torque_limit": float(safety.get("torque_limit", 1.0)),
        "max_goal_step": float(safety.get("max_goal_step", 1e9)),
        "tick": 2 * np.pi / 4096,
        "base_body": robot.root,
        "vx_grid": list(range(len(labels))),
        "vx_labels": labels,
        "balance": [],
        "leg_joints": [],
        "trot": tables,  # [command][k][joint] at t = k * control_dt
        "yaw_grid": [],
        "trot_yaw": [],
        "policies": [],
        **extra,
    }
    (out / "websim.json").write_text(json.dumps(data, separators=(",", ":")))
    return data


def _tracked_websim(robot, out: Path) -> dict:
    """Tracked robots: constant sprocket speeds per command (``rhw.control.skid.COMMANDS``), velocity
    actuators; the servo rate clamp (max_goal_step) ramps the speed as in ``skid.drive_test``."""
    from ..control.skid import COMMANDS, command

    t = robot.meta["tracked"]
    joints = [t["left"], t["right"]]
    tables = []
    for name, _, _ in COMMANDS:
        w = command(robot, name)
        tables.append([[round(float(w[n]), 6) for n in joints]])
    return _command_websim(
        robot,
        out,
        joints,
        tables,
        [c[0] for c in COMMANDS],
        period=EnvConfig().control_dt,
        amp_ramp_s=0.0,
        command_label="drive",
        verb="Drive",
        note="Same scene.xml and controller as <code>rhw.control.skid</code>, nominal model.",
        fall_tilt_deg=float(robot.meta.get("fall_tilt_deg", 60.0)),
        fall_height_m=-1.0,
    )


def _snake_websim(robot, out: Path) -> dict:
    """Snakes: one tabulated period of each serpenoid gait (``rhw.control.serpenoid``), selected by index
    (``vx_grid`` holds 0..n-1 and ``vx_labels`` names them). The browser fades the amplitude in over
    ``amp_ramp_s`` as ``SerpenoidGait.joint_targets`` does. No policies: the snake runs open loop."""
    from ..control.serpenoid import SerpenoidGait

    cfg = EnvConfig()
    safety = robot.meta.get("hardware", {}).get("safety", {})
    joints = list(robot.meta["snake"]["joints"])
    tables = []
    period = None
    for mode, direction, _ in SNAKE_COMMANDS:
        g = SerpenoidGait(robot, mode, direction)
        period = g.period
        n_steps = int(round(g.period / cfg.control_dt))
        # sample after the fade-in (t + period has the same phase), so rows hold the full amplitude
        rows = []
        for k in range(n_steps):
            q = g.joint_targets(k * cfg.control_dt + g.period)
            rows.append([round(float(q[n]), 6) for n in joints])
        tables.append(rows)
    dst = out / "policies"
    if dst.exists():
        shutil.rmtree(dst)
    data = {
        "status": "UNVERIFIED: simulation of a design that has not been built",
        "scene": "scene.xml",
        "keyframe": "stand",
        "joints": joints,
        "q_nominal": [float(robot.poses["stand"][n]) for n in joints],
        "control_dt": cfg.control_dt,
        "period": period,
        "ramp_s": 0.0,
        "amp_ramp_s": period,
        "settle_s": cfg.settle_s,
        "action_scale": cfg.action_scale,
        "torque_limit": float(safety.get("torque_limit", 1.0)),
        "max_goal_step": float(safety.get("max_goal_step", 1e9)),
        "tick": 2 * np.pi / 4096,
        "base_body": robot.root,
        "fall_tilt_deg": 180.0,  # a snake does not fall over (rolling is one of its gaits)
        "fall_height_m": -1.0,
        "vx_grid": list(range(len(SNAKE_COMMANDS))),
        "vx_labels": [c[2] for c in SNAKE_COMMANDS],
        "command_label": "gait",
        "verb": "Crawl",
        "balance": [],
        "leg_joints": [],
        "trot": tables,  # [command][k][joint] rad at t = k * control_dt (after the fade-in)
        "yaw_grid": [],
        "trot_yaw": [],
        "policies": [],
    }
    (out / "websim.json").write_text(json.dumps(data, separators=(",", ":")))
    return data


def _underwater_websim(robot, out: Path, res) -> dict:
    """Underwater robots: the swim controller (``rhw.control.swim``) as data, ported in ``viewer/sim.js``; the
    menu holds its commands (``swim.COMMANDS``). Thrust commands are in newtons, already limited by the
    controller (``torque_limit`` 1: the forcerange is left alone)."""
    from ..control.swim import COMMANDS, SETTLE_S, make_controller

    if res is None:
        raise ValueError("underwater websim needs the build result")
    ctl = make_controller(res)
    s = robot.meta["swim"]
    return _command_websim(
        robot,
        out,
        list(ctl.names),
        [],
        [c[0] for c in COMMANDS],
        keyframe="rest",
        q_nominal=[0.0] * len(ctl.names),
        torque_limit=1.0,
        max_goal_step=ctl.max_step,
        settle_s=SETTLE_S,
        tick=None,
        period=EnvConfig().control_dt,
        amp_ramp_s=0.0,
        command_label="command",
        verb="Swim",
        controller_label="depth/heading hold",
        note="Same scene.xml and controller as <code>rhw.control.swim</code> (still fresh water, MuJoCo's ellipsoid "
        "drag, ideal sensors). Watertightness cannot be simulated.",
        fall_tilt_deg=90.0,
        fall_height_m=-1.0,
        swim={
            **ctl.to_json(),
            # (surge fraction, yaw rate rad/s, depth change m from where the reset leaves it)
            "commands": [[fs, fr * s["yaw_rate"], fz * s["depth_step"]] for _, fs, fr, fz in COMMANDS],
        },
        water_surface_z=robot.meta["underwater"]["surface_z"],
    )


def _aerial_websim(robot, out: Path, res) -> dict:
    """Multirotors: the flight controller (``rhw.control.fly``) as data, ported in ``viewer/sim.js``, run every
    physics step. Each command starts on the floor, takes off and hovers for ``takeoff_s`` (``fly.fly_run``)."""
    from ..control.fly import COMMANDS, TAKEOFF_S, RotorPlant, make_controller

    if res is None:
        raise ValueError("aerial websim needs the build result")
    ctl = make_controller(res)
    f = robot.meta["fly"]
    return _command_websim(
        robot,
        out,
        list(ctl.names),
        [],
        [c[0] for c in COMMANDS],
        keyframe="rest",
        q_nominal=[0.0] * len(ctl.names),
        torque_limit=1.0,
        max_goal_step=ctl.max_step,
        settle_s=0.0,
        tick=None,
        period=0.002,
        control_dt=0.002,
        amp_ramp_s=0.0,
        command_label="command",
        verb="Fly",
        controller_label="position/heading hold (stands in for a pilot)",
        note="Same scene.xml, controller and rotor model as <code>rhw.control.fly</code> (still air, ideal sensors, "
        "thrust ~ command squared and battery voltage squared, ground effect; the battery model is assumed). The "
        "real drone is flown by a person with Betaflight; rhw never arms it.",
        fall_tilt_deg=90.0,
        fall_height_m=-1.0,
        fly={
            **ctl.to_json(),
            # (forward m/s, left m/s, yaw rate rad/s, altitude change m) in the heading frame
            "commands": [
                [fx * f["speed"], fy * f["speed"], fr * f["yaw_rate"], fz * f["climb"]]
                for _, fx, fy, fr, fz in COMMANDS
            ],
            "hover_z": float(f["hover_z"]),
            "plant": RotorPlant(robot, res.catalog).to_json(),
            "takeoff_s": TAKEOFF_S,
        },
    )
