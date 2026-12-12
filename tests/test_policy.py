# SPDX-License-Identifier: Apache-2.0
"""Policy file format, numpy inference and (if PyTorch is installed) a PPO smoke run."""

from functools import partial

import numpy as np
import pytest

from rhw.rl.policy import LinearPolicy, MLPPolicy, load_policy, params_digest


def test_mlp_json_roundtrip_and_inference():
    rng = np.random.default_rng(0)
    W = [rng.normal(size=(8, 5)), rng.normal(size=(3, 8))]
    b = [rng.normal(size=8), rng.normal(size=3) * 0.1]
    pol = MLPPolicy(W, b, np.zeros(5), np.ones(5))
    pol2, spec = load_policy(pol.to_json({"robot": "x"}))
    assert isinstance(pol2, MLPPolicy) and spec == {"robot": "x"}
    x = rng.normal(size=5) * 0.5
    h = W[0] @ x + b[0]
    h = np.where(h > 0, h, np.exp(h) - 1)
    ref = np.clip(W[1] @ h + b[1], -1, 1)
    np.testing.assert_allclose(pol2(x), ref, atol=1e-5)


def test_linear_and_unknown_types():
    pol, _ = load_policy(LinearPolicy.zeros(4, 2).to_json({}))
    assert isinstance(pol, LinearPolicy) and not pol(np.ones(4)).any()
    with pytest.raises(ValueError):
        load_policy('{"type": "transformer", "mu": [], "sd": []}')


def test_params_digest_changes_with_design():
    assert params_digest({"a": 1, "b": 2}) == params_digest({"b": 2, "a": 1})
    assert params_digest({"a": 1}) != params_digest({"a": 2})


@pytest.mark.slow
def test_ppo_smoke(tmp_path):
    pytest.importorskip("torch")
    from rhw.rl.env import make_env
    from rhw.rl.ppo import PPOConfig, train

    cfg = PPOConfig(
        total_steps=2 * 2 * 16 * 2,
        workers=2,
        envs_per_worker=2,
        horizon=16,
        minibatch=32,
        eval_every=1,
        eval_episodes=1,
    )
    pol, hist = train(partial(make_env, "q1", None, tmp_path), cfg, log=lambda s: None)
    assert len(hist) == 2 and "validation" in hist[-1]
    assert pol(np.zeros(46)).shape == (12,)  # 45 + heading
