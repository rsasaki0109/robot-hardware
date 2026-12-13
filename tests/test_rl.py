# SPDX-License-Identifier: Apache-2.0
"""RL environment and ARS baseline trainer (CPU, numpy + MuJoCo only)."""

import dataclasses
from functools import partial

import numpy as np
import pytest

from rhw.catalog import load_catalog
from rhw.rl.ars import ARSConfig, LinearPolicy, evaluate, rollout, train
from rhw.rl.env import EnvConfig, make_env, randomization_for
from rhw.robots import load_robot

pytestmark = pytest.mark.slow  # builds q1 (no STEP) once


@pytest.fixture(scope="module")
def out_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl")
    make_env("q1", out_root=root)  # build once
    return root


def test_env_api_and_determinism(out_root):
    env = make_env("q1", out_root=out_root)
    obs, info = env.reset(seed=3)
    assert obs.shape == (env.obs_dim,) and env.act_dim == 12
    traj = []
    for _ in range(20):
        obs, r, term, trunc, inf = env.step(np.full(env.act_dim, 0.1))
        traj.append(obs)
    env.reset(seed=3)
    again = [env.step(np.full(env.act_dim, 0.1))[0] for _ in range(20)]
    np.testing.assert_allclose(np.array(traj), np.array(again))


def test_zero_action_is_the_open_loop_trot(out_root):
    """Without randomization, action 0 reproduces the baseline gait: it stays up and moves forward."""
    env = make_env("q1", out_root=out_root, cfg=EnvConfig(randomize=False))
    r = rollout(env, LinearPolicy.zeros(env.obs_dim, env.act_dim), seed=0, command_vx=0.15)
    assert not r["fallen"] and r["steps"] == round(env.cfg.episode_s / env.cfg.control_dt)
    assert r["mean_vx"] > 0.0


def test_randomization_narrows_after_hardware_identification():
    cat = load_catalog()
    robot = load_robot("q1", None, None, cat)
    wide = randomization_for(robot, cat)
    assert wide.source.startswith("catalog guess")
    act = robot.joints[0].actuator
    item = cat[act]
    patched = dataclasses.replace(
        item, data={**item.data, "sim_identified": {"delay_s": 0.01, "source": "hardware"}}
    )
    cat2 = dataclasses.replace(cat, items={**cat.items, act: patched})
    narrow = randomization_for(robot, cat2)
    assert narrow.kp[1] - narrow.kp[0] < wide.kp[1] - wide.kp[0]
    assert narrow.delay_s[0] <= 0.01 <= narrow.delay_s[1]


def test_ars_runs_and_never_returns_worse_than_baseline_on_validation(out_root):
    factory = partial(make_env, "q1", None, out_root)
    cfg = ARSConfig(iterations=2, directions=2, top=1, workers=1, eval_every=1, eval_episodes=2)
    logs = []
    pol, hist = train(factory, cfg, log=logs.append)
    assert len(hist) == 2
    scores = [float(s.split("return ")[1].split(",")[0]) for s in logs if "validation @" in s]
    assert "validation @ -1" in next(s for s in logs if "validation @" in s)
    if max(scores) == scores[0]:  # nothing beat the baseline: the baseline (all zeros) is returned
        assert not pol.M.any()
    text = pol.to_json({"robot": "q1"})
    pol2, meta = LinearPolicy.from_json(text)
    np.testing.assert_allclose(pol2.M, pol.M)
    assert meta["robot"] == "q1"
    ev = evaluate(factory, pol, episodes=2, workers=1)
    assert 0.0 <= ev["fall_rate"] <= 1.0


def test_calibration_error_moves_targets_and_readings_together(out_root):
    """calib_scale: the joint zeros are off by up to calib_scale x the jig's worst-case error; the policy sees
    readings and sends targets in its (wrong) belief, the plant runs the true angles."""
    from rhw.bringup import jig_seat_errors

    env = make_env("q1", out_root=out_root, cfg=EnvConfig(calib_scale=1.0))
    env.reset(seed=3)
    bound = np.array([jig_seat_errors(env.robot)[n] for n in env.act_names])
    assert np.all(np.abs(env.calib_off) <= bound) and np.any(env.calib_off != 0)
    env.delay_sub = 0  # the command reaches the servos within the step
    env.step(np.zeros(env.act_dim))
    np.testing.assert_allclose(env.d.ctrl, env.last_target + env.calib_off, atol=1e-12)
    belief = env.d.qpos[env.act_qpos] - env.calib_off
    assert np.all(np.abs(env.q_prev - belief) <= 2 * np.pi / 4096)  # readings: belief, quantized
