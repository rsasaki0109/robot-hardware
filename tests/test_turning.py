# SPDX-License-Identifier: Apache-2.0
"""Turning commands (yaw rate): the trot turns, the env observes and rewards the command, the runtime and the
gate handle turning policies, and straight-walking policies keep their observation layout."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from rhw.control.gait import TrotGait
from rhw.control.leg3 import legs_from_robot
from rhw.runtime import PolicyController, gate, turn_command

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def q1(tmp_path_factory):
    from rhw.rl.env import make_env

    root = tmp_path_factory.mktemp("turn")
    env = make_env("q1", out_root=root)
    return root / "q1", env.robot


def _spec(robot, env, command_yaw=(0.0, 0.0)):
    return {
        "robot": "q1",
        "actuators": env.act_names,
        "q_nominal": env.q_nom.tolist(),
        "env": {
            "control_dt": 0.02,
            "period": 0.4,
            "step_height": 0.02,
            "action_scale": 0.25,
            "observe_heading": True,
            "command_yaw": list(command_yaw),
        },
        "M": np.zeros((env.act_dim, env.obs_dim)).tolist(),
        "mu": np.zeros(env.obs_dim).tolist(),
        "sd": np.ones(env.obs_dim).tolist(),
    }


def test_trot_stance_sweeps_turn_about_the_body(q1):
    _, robot = q1
    g = TrotGait(legs_from_robot(robot), robot.poses["stand"])
    t0, t1 = 0.02, 0.08  # FL/RR in stance (phase < duty)
    for name in ("FL", "RR"):
        home = g.home[name][:2]
        d0 = g.foot_targets(t0, 0.0, wz=0.5)[name][:2] - g.foot_targets(t0, 0.0)[name][:2]
        d1 = g.foot_targets(t1, 0.0, wz=0.5)[name][:2] - g.foot_targets(t1, 0.0)[name][:2]
        assert abs(np.dot(d0, home)) < 1e-9 and abs(np.dot(d1, home)) < 1e-9  # tangential to the body
        sweep = d1 - d0
        # during stance the foot sweeps against the turn, along -(wz x p)
        assert home[0] * sweep[1] - home[1] * sweep[0] < 0
    t = 0.05
    assert g.foot_targets(t, 0.1, wz=0.0)["FL"] == pytest.approx(g.foot_targets(t, 0.1)["FL"])


def test_open_loop_trot_turns_in_sim(q1):
    build, robot = q1
    m = mujoco.MjModel.from_xml_path(str(build / "scene.xml"))
    g = TrotGait(legs_from_robot(robot), robot.poses["stand"])
    rates = {}
    for wz in (0.5, -0.5):
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
        act = {m.actuator(i).name: i for i in range(m.nu)}
        sub = int(round(0.02 / m.opt.timestep))
        yaws = []
        for k in range(200):
            t = 0.02 * k
            for n, q in g.joint_targets(t, 0.0, wz=wz * min(1.0, t)).items():
                d.ctrl[act[n]] = q
            for _ in range(sub):
                mujoco.mj_step(m, d)
            R = d.xmat[1].reshape(3, 3)
            yaws.append(np.arctan2(R[1, 0], R[0, 0]))
        y = np.unwrap(yaws)
        rates[wz] = (y[-1] - y[50]) / (0.02 * 149)
    assert rates[0.5] > 0.25 and rates[-0.5] < -0.25


def test_env_observes_the_yaw_command_only_when_trained_with_it(q1):
    from rhw.catalog import load_catalog
    from rhw.rl.env import EnvConfig, LocomotionEnv

    build, robot = q1
    cat = load_catalog()
    straight = LocomotionEnv(build / "scene.xml", robot, cat, EnvConfig(randomize=False))
    turning = LocomotionEnv(
        build / "scene.xml", robot, cat, EnvConfig(randomize=False, command_yaw=(-0.6, 0.6))
    )
    assert turning.obs_dim == straight.obs_dim + 1  # older policies keep their layout
    with pytest.raises(ValueError, match="command_yaw"):
        straight.reset(seed=0, command_vx=0.1, command_yaw=0.3)
    o, info = turning.reset(seed=0, command_vx=0.1, command_yaw=0.3)
    assert info["command_yaw"] == 0.3 and o[7] == pytest.approx(0.3)  # right after the speed command
    o0, _ = straight.reset(seed=0, command_vx=0.1)
    assert np.allclose(np.delete(o, 7), o0)  # the same observation otherwise
    # the reference heading turns: after turning exactly as commanded, the heading error stays ~0
    for _ in range(100):
        o, *_ = turning.step(np.zeros(turning.act_dim))
    psi = 0.3 * turning.t
    assert o[-3] == pytest.approx(
        np.arctan2(np.sin(turning._yaw() - turning.yaw0 - psi), np.cos(turning._yaw() - turning.yaw0 - psi)),
        abs=1e-9,
    )
    assert turning._yaw() - turning.yaw0 > 0.3  # it does turn left (open-loop trot)


def test_runtime_matches_the_env_and_refuses_turning_a_straight_policy(q1):
    from rhw.catalog import load_catalog
    from rhw.rl.env import EnvConfig, LocomotionEnv

    build, robot = q1
    cat = load_catalog()
    env = LocomotionEnv(build / "scene.xml", robot, cat, EnvConfig(randomize=False, command_yaw=(-0.6, 0.6)))
    spec = _spec(robot, env, (-0.6, 0.6))
    ctrl = PolicyController(robot, json.dumps(spec), 0.1, 0.3)
    g = TrotGait(legs_from_robot(robot), robot.poses["stand"], period=0.4, step_height=0.02)
    q = dict(robot.poses["stand"])
    for k in range(5):
        tgt = ctrl(q, np.array([0, 0, -1.0]), np.zeros(3), 0.0)
        ref = g.joint_targets(k * 0.02, 0.1, wz=0.3)
        for n in ref:
            assert tgt[n] == pytest.approx(min(max(ref[n], robot.joint(n).lower), robot.joint(n).upper))
    straight = LocomotionEnv(build / "scene.xml", robot, cat, EnvConfig(randomize=False))
    with pytest.raises(ValueError, match="walk straight"):
        PolicyController(robot, json.dumps(_spec(robot, straight)), 0.1, 0.3)


def test_gate_turn_runs():
    good = {
        "params_match": True,
        "completed": 10,
        "runs": 10,
        "vx_tracking_rmse": 0.01,
        "lateral_drift_rms_m": 0.1,
    }
    trot = {**good, "completed": 8, "vx_tracking_rmse": 0.08, "lateral_drift_rms_m": 0.4}
    cond = {"terrain_m": 0.025, "push_dv": 0.5}
    st = {"policy": good, "open_loop_trot": trot, "conditions": cond, "standard": cond}
    assert gate(good, trot, st)["pass"]  # a straight policy: no turn runs needed
    assert not gate(good, trot, st, turning=True)["pass"]  # a turning policy must be turn-tested
    tr = {
        "command_yaw": 0.45,
        "policy": {"completed": 10, "runs": 10, "yaw_tracking_rmse": 0.05},
        "open_loop_trot": {"completed": 10, "runs": 10, "yaw_tracking_rmse": 0.15},
    }
    assert gate(good, trot, st, turn=tr, turning=True)["pass"]
    worse = {**tr, "policy": {"completed": 10, "runs": 10, "yaw_tracking_rmse": 0.2}}
    assert not gate(good, trot, st, turn=worse, turning=True)["turn_tracks_yaw_at_least_as_well"]
    fell = {**tr, "policy": {"completed": 9, "runs": 10, "yaw_tracking_rmse": 0.05}}
    assert not gate(good, trot, st, turn=fell, turning=True)["turn_completes_all_runs"]
    assert turn_command({"command_yaw": [-0.6, 0.6]}) == 0.45 and turn_command({}) == 0.0


def test_hardware_may_turn_only_as_fast_as_the_gate(q1):
    from rhw.bringup import check_gate
    from rhw.rl.policy import design_digest

    _, robot = q1
    g = {
        "pass": True,
        "stress_tested": True,
        "command_vx": 0.15,
        "duration_s": 10,
        "stress_at_least_standard": True,
    }
    spec = {"design_digest": design_digest(robot), "gate": g}
    assert all(check_gate(spec, robot, 0.15, 10.0).values())
    assert not check_gate(spec, robot, 0.15, 10.0, 0.3)["turn_within_gate"]  # never turned in the gate
    g["turn_yaw"] = 0.45
    assert check_gate(spec, robot, 0.15, 10.0, -0.3)["turn_within_gate"]
    assert not check_gate(spec, robot, 0.15, 10.0, 0.5)["turn_within_gate"]
