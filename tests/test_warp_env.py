# SPDX-License-Identifier: Apache-2.0
"""The MuJoCo Warp batched environment (GPU training backend) against the reference environment, on the CPU."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
pytest.importorskip("torch")

from rhw.catalog import load_catalog  # noqa: E402
from rhw.rl.env import EnvConfig, LocomotionEnv  # noqa: E402
from rhw.rl.policy import load_policy  # noqa: E402
from rhw.robots import ROBOTS_DIR, load_robot  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def q1(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build")
    run("q1", out_root=out, step=False, sim=False, interference=False, ros2=False)
    cat = load_catalog()
    return out / "q1", load_robot("q1", None, None, cat), cat


def test_matches_reference_env_without_randomization(q1):
    from rhw.rl.warp_env import WarpVecEnv

    build, robot, cat = q1
    cfg = EnvConfig(randomize=False)
    W = WarpVecEnv(build / "scene.xml", robot, cat, cfg, nworld=2, device="cpu")
    W.cmd_idx[:] = W.vx_grid.index(0.15)
    W.first[:] = True
    W.obs = W._obs().numpy()
    C = LocomotionEnv(build / "scene.xml", robot, cat, cfg)
    o, _ = C.reset(seed=0, command_vx=0.15)
    np.testing.assert_allclose(W.obs[0], o, atol=1e-5)
    pol, _ = load_policy((ROBOTS_DIR / "q1" / "policies" / "ppo_walk.json").read_text())
    for _ in range(50):  # 1 s with the committed policy: float32 vs float64 physics
        a = pol(o)
        o, r, *_ = C.step(a)
        ow, rw, *_ = W.step(np.stack([a, a]))
    np.testing.assert_allclose(W.qpos[0].numpy(), C.d.qpos, atol=1e-4)
    np.testing.assert_allclose(ow[0], o, atol=1e-3)
    assert abs(rw[0] - r) < 1e-4


def test_randomized_batch_stands_and_resets(q1):
    from rhw.rl.warp_env import WarpVecEnv

    build, robot, cat = q1
    W = WarpVecEnv(build / "scene.xml", robot, cat, EnvConfig(push_dv=0.3), nworld=16, device="cpu", seed=3)
    gains = W.gain[:, 0, 0].numpy()
    assert gains.std() > 0  # per-world actuator randomization
    assert (W.delay_sub > 0).any()
    for _ in range(25):
        obs, rew, term, trunc, final, done = W.step(np.zeros((16, W.act_dim)))
    assert obs.shape == (16, W.obs_dim) and np.isfinite(obs).all() and np.isfinite(rew).all()
    assert not term.any()  # the open-loop trot does not fall within 0.5 s
    # forced reset of every world: back to the stand state, step counter 0
    W._reset(W.t >= 0)
    assert int(W.k.max()) == 0 and float(W.t.max()) == 0.0


def test_ppo_trains_with_warp_experience(q1):
    import dataclasses

    from rhw.rl.env import make_env
    from rhw.rl.ppo import PPOConfig, train
    from rhw.rl.warp_env import WarpVecEnv

    build, robot, cat = q1
    out_root = build.parent
    factory = lambda: make_env("q1", out_root=out_root)  # noqa: E731
    vec = WarpVecEnv(build / "scene.xml", robot, cat, EnvConfig(), nworld=16, device="cpu")
    cfg = dataclasses.replace(
        PPOConfig(total_steps=16 * 24 * 2, workers=1, eval_episodes=1), horizon=24, minibatch=128
    )
    pol, hist = train(factory, cfg, log=lambda *_: None, vec=vec)
    assert len(hist) == 2 and pol is not None
