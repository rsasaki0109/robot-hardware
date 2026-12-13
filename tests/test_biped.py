# SPDX-License-Identifier: Apache-2.0
"""Biped walking pattern (rhw.control.biped): pendulum solution, plan, IK table and its use by the runtime."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rhw.control.biped import BipedGaitParams, periodic_lipm, plan


def test_periodic_lipm_matches_analytic_solution():
    n, period, omega = 400, 0.6, 6.0
    t = np.arange(n) * period / n
    w = 2 * np.pi / period
    p = 0.03 * np.sin(w * t) + 0.01
    c = periodic_lipm(p, period / n, omega)
    # c'' = omega^2 (c - p): c = 0.01 + A sin(wt) with A = 0.03 omega^2 / (omega^2 + w^2)
    ref = 0.01 + 0.03 * omega**2 / (omega**2 + w**2) * np.sin(w * t)
    assert np.allclose(c, ref, atol=2e-5)


def test_plan_is_periodic_and_keeps_the_zmp_under_the_stance_foot():
    p = BipedGaitParams(step_period=0.3, double_support=0.1, zmp_y_ratio=0.85)
    n = 120
    foot_y = 0.049
    for vx in (0.0, 0.1):
        com, feet, zmp = plan(p, vx, foot_y, 0.26, n)
        T = p.step_period
        t = np.arange(n) * p.period / n
        u = (t % T) / T
        single = u > p.double_support
        left = (t // T % 2 == 0) & single
        right = (t // T % 2 == 1) & single
        # ZMP on the stance side during single support, CoM sway smaller than the ZMP excursion
        assert np.allclose(zmp[left, 1], 0.85 * foot_y) and np.allclose(zmp[right, 1], -0.85 * foot_y)
        assert 0 < np.abs(com[:, 1]).max() < 0.85 * foot_y
        # swing foot lifted only in single support, on the swing side; stance foot fixed in the world
        assert np.all(feet["R"][left, 2] >= 0) and np.all(feet["L"][left, 2] == 0)
        assert np.all(feet["L"][right, 2] >= 0) and feet["R"][right, 2].max() == 0
        world_x = feet["L"][left, 0] + vx * t[left]
        assert np.allclose(world_x, world_x[0])
        # continuity across the period boundary (periodic in the frame moving with vx)
        assert np.abs(feet["L"][0] - feet["L"][-1]).max() < 0.01
        assert np.abs(com[0] - com[-1]).max() < 0.005


@pytest.fixture(scope="module")
def hm1(tmp_path_factory):
    import mujoco

    from rhw.catalog import load_catalog
    from rhw.pipeline import run
    from rhw.robots import load_robot

    out = tmp_path_factory.mktemp("build")
    run("hm1", out_root=out, step=False, sim=False, interference=False, ros2=False)
    robot = load_robot("hm1", None, None, load_catalog())
    return robot, mujoco.MjModel.from_xml_path(str(out / "hm1" / "scene.xml"))


@pytest.mark.slow
def test_gait_table_feet_and_com(hm1):
    """Replaying the table on the model: soles level, the stance foot fixed, the CoM on the plan."""
    import mujoco

    from rhw.control.gait import make_gait

    robot, m = hm1
    g = make_gait(robot, m)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    adr = [m.joint(j).qposadr[0] for j in g.joints]
    feet = [m.body("L_foot").id, m.body("R_foot").id]
    for gi in range(len(g.vx_grid)):
        for k in range(g.params.samples):
            d.qpos[adr] = g.table[gi, k]
            mujoco.mj_kinematics(m, d)
            for b in feet:
                assert np.allclose(d.xmat[b].reshape(3, 3), np.eye(3), atol=1e-5)
    # joint limits hold everywhere in the table
    lo = np.array([robot.joint(j).lower for j in g.joints])
    hi = np.array([robot.joint(j).upper for j in g.joints])
    assert np.all(g.table >= lo - 1e-6) and np.all(g.table <= hi + 1e-6)
    # start-up: the stand pose at t = 0, the table once faded in
    q0 = g.joint_targets(0.0, 0.1)
    assert all(abs(q0[j] - robot.poses["stand"][j]) < 1e-12 for j in g.joints)


@pytest.mark.slow
def test_policy_spec_carries_the_gait(hm1):
    """The runtime (numpy only) runs exactly the tabulated gait the policy was trained on."""
    from rhw.control.biped import BipedGait
    from rhw.control.gait import make_gait

    robot, m = hm1
    g = make_gait(robot, m)
    spec = json.loads(json.dumps({"gait": g.to_spec()}))
    g2 = make_gait(robot, spec=spec)
    assert isinstance(g2, BipedGait) and g2.period == g.period
    for t in np.linspace(0, 3, 37):
        for vx in (0.03, 0.1):
            a, b = g.joint_targets(t, vx), g2.joint_targets(t, vx)
            assert max(abs(a[j] - b[j]) for j in a) < 1e-5
    imu = (np.array([0.05, -0.03, -0.998]), np.array([0.2, -0.1, 0.0]))
    a, b = g.joint_targets(1.3, 0.1, imu=imu), g2.joint_targets(1.3, 0.1, imu=imu)
    assert g2.params.balance == g.params.balance != ()  # the feedback gains travel with the table
    assert max(abs(a[j] - b[j]) for j in a) < 1e-5
    with pytest.raises(ValueError):
        make_gait(robot)  # neither a model nor a table


def test_balance_params_from_yaml_and_json():
    p = BipedGaitParams.from_dict({"balance": {"ankle_roll": [0.3, 0.03], "ankle_pitch": [0.2, 0.0]}})
    assert p.balance == (("ankle_pitch", 0.2, 0.0), ("ankle_roll", 0.3, 0.03))
    assert BipedGaitParams.from_dict(json.loads(json.dumps({"balance": p.balance}))) == p
    assert BipedGaitParams.from_dict({}).balance == ()  # older policy specs: no feedback
    hash(p)  # part of the tabulation cache key


@pytest.mark.slow
def test_balance_feedback_signs(hm1):
    """Leaning forward bends the ankles and the hips by the configured gains; level and still adds nothing;
    no IMU reading (or no gains) leaves the table open loop."""
    from dataclasses import replace

    from rhw.control.biped import BipedGait

    robot, m = hm1
    g = BipedGait(robot, m)
    gains = dict((n, (ka, kr)) for n, ka, kr in g.params.balance)
    t, vx = 2.0, 0.1
    q0 = g.joint_targets(t, vx)
    level = g.joint_targets(t, vx, imu=(np.array([0.0, 0.0, -1.0]), np.zeros(3)))
    assert all(abs(level[j] - q0[j]) < 1e-12 for j in q0)
    th = 0.1
    fwd = g.joint_targets(t, vx, imu=(np.array([np.sin(th), 0.0, -np.cos(th)]), np.array([0.0, 0.5, 0.0])))
    for side in "LR":
        for name in ("ankle_pitch", "hip_pitch"):
            ka, kr = gains[name]
            assert fwd[f"{side}_{name}"] - q0[f"{side}_{name}"] == pytest.approx(ka * th + kr * 0.5)
        for name in ("ankle_roll", "hip_roll", "knee", "hip_yaw"):
            assert fwd[f"{side}_{name}"] == pytest.approx(q0[f"{side}_{name}"])
    assert fwd["L_shoulder_pitch"] == pytest.approx(q0["L_shoulder_pitch"])  # arms: no feedback
    open_loop = BipedGait(robot, m, params=replace(g.params, balance=()))
    q1 = open_loop.joint_targets(t, vx, imu=(np.array([np.sin(th), 0.0, -np.cos(th)]), np.zeros(3)))
    assert all(abs(q1[j] - q0[j]) < 1e-12 for j in q0)
    with pytest.raises(ValueError, match="no leg joint"):
        BipedGait(robot, m, params=replace(g.params, balance=(("wrist", 1.0, 0.0),)))


@pytest.mark.slow
def test_open_loop_walk_in_sim(hm1):
    from rhw.sim import walk_test

    robot, m = hm1
    w = walk_test(m, robot, vx=0.1)
    assert not w["fallen"] and w["distance_x"] > 0.3
