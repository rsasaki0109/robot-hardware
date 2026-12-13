# SPDX-License-Identifier: Apache-2.0
"""Policy runtime on the byte-level bus emulator: bring-up sequence, safety stop, parity with the gait."""

import json

import numpy as np
import pytest

from rhw.cli import main
from rhw.control.gait import TrotGait
from rhw.control.leg3 import legs_from_robot
from rhw.runtime import PolicyController, rehearse_once, run

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from rhw.rl.env import make_env

    root = tmp_path_factory.mktemp("rt")
    env = make_env("q1", out_root=root)
    spec = {
        "robot": "q1",
        "actuators": env.act_names,
        "q_nominal": env.q_nom.tolist(),
        "env": {
            "control_dt": 0.02,
            "period": 0.4,
            "step_height": 0.02,
            "action_scale": 0.25,
            "observe_heading": env.cfg.observe_heading,
        },
        "M": np.zeros((env.act_dim, env.obs_dim)).tolist(),
        "mu": np.zeros(env.obs_dim).tolist(),
        "sd": np.ones(env.obs_dim).tolist(),
    }
    return root / "q1", env.robot, json.dumps(spec)


def test_zero_policy_reproduces_the_trot(built):
    _, robot, text = built
    ctrl = PolicyController(robot, text, 0.15)
    gait = TrotGait(legs_from_robot(robot), robot.poses["stand"], period=0.4, step_height=0.02)
    q = dict(robot.poses["stand"])
    for k in range(5):
        tgt = ctrl(q, np.array([0, 0, -1.0]), np.zeros(3), 0.0)
        ref = gait.joint_targets(k * 0.02, 0.15)
        for n in ref:
            lo, hi = robot.joint(n).lower, robot.joint(n).upper
            assert tgt[n] == pytest.approx(min(max(ref[n], lo), hi))


def test_policy_for_other_joints_is_refused(built):
    _, robot, text = built
    d = json.loads(text)
    d["actuators"] = d["actuators"][:-1] + ["elbow"]
    with pytest.raises(ValueError):
        PolicyController(robot, json.dumps(d), 0.1)


def test_emulated_bringup_calibrates_and_walks(built):
    """Hidden mounting offsets (+-0.15 rad) are removed by the jig calibration; then the gait walks."""
    build_dir, robot, text = built
    out = rehearse_once(robot, build_dir, text, seed=1, command_vx=0.15, duration=3.0)
    assert out["stopped"] == "completed" and out["steps"] == 150
    assert out["distance_x_m"] > 0.05


def test_tilt_stop_disables_torque(built):
    from rhw.drivers.bno08x import Bno08x
    from rhw.drivers.emulator import EmulatedBno08x
    from rhw.hw import open_session

    build_dir, robot, text = built
    sess = open_session(robot, build_dir, emulate=True, seed=0, keyframe="stand")
    imu = Bno08x(EmulatedBno08x(sess.plant, robot.root), sess.clock)
    imu.start()
    ctrl = PolicyController(robot, text, 0.15)
    res = run(sess.bus, imu, sess.clock, ctrl, robot.poses["stand"], 2.0, 0.6, ramp_s=0.2, max_tilt_deg=0.5)
    assert res.stopped.startswith("tilt") and "torque disabled" in res.stopped
    assert not any(sess.plant.torque_on.values())


def test_cli_refuses_real_hardware_without_ack_or_gate(built, tmp_path):
    p = tmp_path / "p.json"
    p.write_text(built[2])
    with pytest.raises(SystemExit, match="i-understand"):
        main(["run", "q1", str(p)])
    # acknowledged, but the policy never passed the gate: refused before any port is opened
    with pytest.raises(SystemExit, match="gate_recorded_and_passed"):
        main(["run", "q1", str(p), "--i-understand-this-moves-hardware"])


def test_cli_refuses_hardware_without_imu_interrupt_line(tmp_path):
    from pathlib import Path

    from rhw.robots import ROBOTS_DIR

    pol = Path(ROBOTS_DIR / "q1" / "policies" / "ppo_walk.json")
    with pytest.raises(SystemExit, match="int_gpio"):
        main(["run", "q1", str(pol), "--i-understand-this-moves-hardware"])


def test_gate_rules():
    from rhw.runtime import gate

    trot = {
        "completed": 10,
        "runs": 10,
        "vx_tracking_rmse": 0.07,
        "lateral_drift_rms_m": 0.5,
        "params_match": True,
    }
    good = {
        "completed": 10,
        "runs": 10,
        "vx_tracking_rmse": 0.02,
        "lateral_drift_rms_m": 0.2,
        "params_match": True,
    }
    cond = {"terrain_m": 0.025, "push_dv": 0.5}
    st = {"policy": good, "open_loop_trot": trot, "conditions": cond, "standard": cond}
    assert gate(good, trot, st)["pass"]
    assert not gate(good, trot)["pass"]  # stress runs are required (tests/test_terrain.py)
    assert not gate({**good, "completed": 9}, trot, st)["pass"]
    assert not gate({**good, "vx_tracking_rmse": 0.08}, trot, st)["pass"]
    assert not gate({**good, "params_match": False}, trot, st)["pass"]
    assert not gate({**good, "lateral_drift_rms_m": 0.6}, trot, st)["pass"]


def test_committed_policy_runs_in_the_runtime(built):
    """The committed PPO policy (numpy MLP) loads and walks on an emulated robot through the driver stack."""
    from rhw.catalog import REPO_ROOT

    build_dir, robot, _ = built
    text = (REPO_ROOT / "robots/q1/policies/ppo_walk.json").read_text()
    spec = json.loads(text)
    assert spec["type"] == "mlp_residual" and spec["gate"]["pass"]
    out = rehearse_once(robot, build_dir, text, seed=3, command_vx=0.15, duration=3.0)
    assert out["stopped"] == "completed" and out["policy_params_match"]
    assert out["distance_x_m"] > 0.2


def test_heading_policy_needs_the_imu_heading(built):
    _, robot, text = built
    ctrl = PolicyController(robot, text, 0.15)
    assert ctrl.observe_heading
    with pytest.raises(ValueError, match="heading"):
        ctrl(dict(robot.poses["stand"]), np.array([0, 0, -1.0]), np.zeros(3))
