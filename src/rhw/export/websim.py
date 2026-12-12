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

from ..control.gait import TrotGait
from ..control.leg3 import legs_from_robot
from ..rl.env import EnvConfig
from ..rl.policy import design_digest

VX_GRID = tuple(round(0.025 * i, 3) for i in range(13))  # 0 .. 0.30 m/s


def websim_json(robot, out: Path) -> dict | None:
    """Write ``websim.json`` (and ``policies/*.json``) into ``out``; None for robots without a walking gait."""
    if robot.meta.get("fixed_base") or "legs" not in robot.meta or "stand" not in robot.poses:
        return None
    from ..robots import ROBOTS_DIR

    cfg = EnvConfig()
    safety = robot.meta.get("hardware", {}).get("safety", {})
    gait = TrotGait(
        legs_from_robot(robot), robot.poses["stand"], period=cfg.period, step_height=cfg.step_height
    )
    joints = [n for leg in legs_from_robot(robot).values() for n in leg.joints]
    n_steps = int(round(cfg.period / cfg.control_dt))
    trot = []
    for vx in VX_GRID:
        rows = []
        for k in range(n_steps):
            q = gait.joint_targets(k * cfg.control_dt, vx)
            rows.append([round(float(q[n]), 6) for n in joints])
        trot.append(rows)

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
        "period": cfg.period,
        "settle_s": cfg.settle_s,
        "action_scale": cfg.action_scale,
        "torque_limit": float(safety.get("torque_limit", 1.0)),
        "max_goal_step": float(safety.get("max_goal_step", 1e9)),
        "tick": 2 * np.pi / 4096,
        "fall_tilt_deg": 45.0,
        "fall_height_m": 0.04,
        "vx_grid": list(VX_GRID),
        "trot": trot,  # [vx][k][joint] rad at t = k * control_dt
        "policies": policies,
    }
    (out / "websim.json").write_text(json.dumps(data, separators=(",", ":")))
    return data
