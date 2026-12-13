# SPDX-License-Identifier: Apache-2.0
"""Rough floor and pushes (rhw.terrain), in training and in the gate's stress runs."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from rhw.export.mjcf import scene_xml
from rhw.runtime import Stress, gate
from rhw.terrain import Pushes, _hull, floor_height, rough_floor, support_margin


def _rough_model(tmp_path):
    (tmp_path / "r.xml").write_text(
        '<mujoco><worldbody><body name="base"><freejoint/><geom size="0.05"/></body></worldbody></mujoco>'
    )
    (tmp_path / "scene_rough.xml").write_text(scene_xml("r.xml", "r", rough=True))
    return mujoco.MjModel.from_xml_path(str(tmp_path / "scene_rough.xml"))


def test_rough_floor_is_flat_where_the_robot_is_put_down(tmp_path):
    m = _rough_model(tmp_path)
    assert floor_height(m, 0.3, 0.3) == 0.0  # starts flat
    rough_floor(m, np.random.default_rng(0), 0.02)
    assert floor_height(m, 0.0, 0.0) == 0.0 and floor_height(m, 0.2, -0.1) == 0.0
    far = [floor_height(m, x, y) for x in np.linspace(0.6, 3, 25) for y in np.linspace(-2, 2, 25)]
    assert 0.0 <= min(far) and max(far) <= 0.02 + 1e-9 and np.ptp(far) > 0.01
    rough_floor(m, np.random.default_rng(0), 0.0)
    assert max(floor_height(m, x, 0.0) for x in np.linspace(0.5, 3, 10)) == 0.0


def test_pushes_kick_the_base_on_schedule(tmp_path):
    m = _rough_model(tmp_path)
    d = mujoco.MjData(m)
    p = Pushes(0.5)
    p.start(np.random.default_rng(0), 0.0)
    assert not p.maybe_push(d, 1.9)  # first push after 2-4 s
    t = p.next_t
    assert p.maybe_push(d, t)
    assert 0.25 - 1e-9 <= np.hypot(d.qvel[0], d.qvel[1]) <= 0.5 + 1e-9
    assert p.next_t >= t + 2.0 and p.count == 1
    off = Pushes(0.0)
    off.start(np.random.default_rng(0), 0.0)
    assert not off.maybe_push(d, 100.0)


def test_gate_requires_stress_results():
    good = {
        "params_match": True,
        "completed": 10,
        "runs": 10,
        "vx_tracking_rmse": 0.01,
        "lateral_drift_rms_m": 0.1,
    }
    trot = {**good, "completed": 8, "vx_tracking_rmse": 0.08, "lateral_drift_rms_m": 0.4}
    assert not gate(good, trot)["pass"]  # never stress tested
    cond = {
        "conditions": {"terrain_m": 0.025, "push_dv": 0.33},
        "standard": {"terrain_m": 0.025, "push_dv": 0.33},
    }
    st = {"policy": {**good, "completed": 9}, "open_loop_trot": {**trot, "completed": 5}, **cond}
    assert gate(good, trot, st)["pass"]
    st_bad = {**st, "policy": {**good, "completed": 7}}
    g = gate(good, trot, st_bad)
    assert not g["pass"] and not g["stress_completes_most_runs"]
    st_worse = {**st, "policy": {**good, "completed": 8}, "open_loop_trot": {**trot, "completed": 9}}
    assert not gate(good, trot, st_worse)["stress_no_fewer_completions_than_trot"]
    # milder than the robot's standard (e.g. --stress-push 0.2) does not count
    st_mild = {**st, "conditions": {"terrain_m": 0.025, "push_dv": 0.2}}
    g = gate(good, trot, st_mild)
    assert not g["pass"] and not g["stress_at_least_standard"]
    assert not gate(good, trot, {**st, "conditions": {"terrain_m": 0.01, "push_dv": 0.33}})["pass"]
    assert gate(good, trot, {**st, "conditions": {"terrain_m": 0.03, "push_dv": 0.5}})[
        "pass"
    ]  # harsher: fine


def test_support_margin():
    sq = _hull(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.2, 0.0]]))
    assert len(sq) == 4
    assert support_margin(sq, np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert support_margin(sq, np.array([0.9, 0.5])) == pytest.approx(0.1)
    assert support_margin(sq, np.array([1.5, 0.5])) < 0  # outside


@pytest.mark.slow
def test_standard_push_scales_with_the_robot(tmp_path):
    """Q1 keeps the push the stress test was set with; the taller HM1 on its feet gets a milder one: the same
    capture-point shift relative to its support margin."""
    from rhw.catalog import load_catalog
    from rhw.pipeline import run
    from rhw.robots import load_robot
    from rhw.runtime import standard_stress

    cat = load_catalog()
    out = {}
    for name in ("q1", "hm1"):
        run(name, out_root=tmp_path, step=False, sim=False, interference=False, ros2=False)
        out[name] = standard_stress(load_robot(name, None, None, cat), tmp_path / name)
    (q1, q1_info), (hm1, hm1_info) = out["q1"], out["hm1"]
    assert q1.push_dv == pytest.approx(0.5, abs=0.005) and q1.terrain_m == hm1.terrain_m == 0.025
    assert hm1_info["com_height_m"] > 2 * q1_info["com_height_m"]
    assert 0.25 < hm1.push_dv < 0.4
    for st, info in ((q1, q1_info), (hm1, hm1_info)):
        shift = st.push_dv / np.sqrt(9.81 / info["com_height_m"])
        assert shift / info["support_margin_m"] == pytest.approx(info["capture_ratio"], rel=0.02)


@pytest.mark.slow
def test_stress_run_on_the_emulator(tmp_path):
    from rhw.catalog import load_catalog
    from rhw.pipeline import run
    from rhw.robots import ROBOTS_DIR, load_robot
    from rhw.runtime import rehearse_once

    run("q1", out_root=tmp_path, step=False, sim=False, interference=False, ros2=False)
    robot = load_robot("q1", None, None, load_catalog())
    pol = (ROBOTS_DIR / "q1" / "policies" / "ppo_walk.json").read_text()
    r = rehearse_once(robot, tmp_path / "q1", pol, 0, 0.15, 6.0, stress=Stress())
    assert r["stress"] == {"terrain_m": 0.025, "push_dv": 0.5}
    assert r["stopped"] == "completed", r["stopped"]


@pytest.mark.slow
def test_training_env_with_disturbances(tmp_path):
    from rhw.rl.env import EnvConfig, make_env

    env = make_env("q1", out_root=tmp_path, cfg=EnvConfig(terrain_m=0.02, push_dv=0.4))
    assert env.rough
    env.reset(seed=1, command_vx=0.15)
    for _ in range(250):  # 5 s: at least one push (every 2-4 s)
        env.step(np.zeros(env.act_dim))
    assert env.pushes.count >= 1
