# SPDX-License-Identifier: Apache-2.0
"""Policy file format and numpy inference (no deep-learning framework needed on the robot).

A policy JSON holds the network, the observation normalisation and a spec (actuator order, nominal pose,
env/gait settings, how it was trained and evaluated). ``load_policy`` dispatches on ``type``:
    linear_residual  a = clip(M z, -1, 1)
    mlp_residual     a = clip(MLP(z), -1, 1), ELU hidden layers
with z = clip((obs - mu) / sd, -5, 5). Actions are residuals on the open-loop trot (see rhw.rl.env).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Policy(Protocol):
    def __call__(self, obs: np.ndarray) -> np.ndarray: ...
    def to_json(self, meta: dict) -> str: ...


def _r(x) -> list:
    """Round for storage: 6 decimals is far below what matters for a 12-bit servo, and halves the file."""
    return np.round(np.asarray(x, float), 6).tolist()


def _norm(obs, mu, sd):
    return np.clip((obs - mu) / sd, -5.0, 5.0)


@dataclass
class LinearPolicy:
    M: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(self.M @ _norm(obs, self.mu, self.sd), -1.0, 1.0)

    @staticmethod
    def zeros(obs_dim: int, act_dim: int) -> LinearPolicy:
        return LinearPolicy(np.zeros((act_dim, obs_dim)), np.zeros(obs_dim), np.ones(obs_dim))

    def to_json(self, meta: dict) -> str:
        return json.dumps(
            {
                "type": "linear_residual",
                **meta,
                "M": self.M.tolist(),
                "mu": self.mu.tolist(),
                "sd": self.sd.tolist(),
            }
        )

    @staticmethod
    def from_json(text: str) -> tuple[LinearPolicy, dict]:
        pol, spec = load_policy(text)
        if not isinstance(pol, LinearPolicy):
            raise ValueError("not a linear policy")
        return pol, spec


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


@dataclass
class MLPPolicy:
    weights: list[np.ndarray]  # (out, in) per layer
    biases: list[np.ndarray]
    mu: np.ndarray
    sd: np.ndarray

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = _norm(obs, self.mu, self.sd)
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = W @ h + b
            if i < len(self.weights) - 1:
                h = _elu(h)
        return np.clip(h, -1.0, 1.0)

    def to_json(self, meta: dict) -> str:
        return json.dumps(
            {
                "type": "mlp_residual",
                **meta,
                "activation": "elu",
                "layers": [{"W": _r(W), "b": _r(b)} for W, b in zip(self.weights, self.biases)],
                "mu": _r(self.mu),
                "sd": _r(self.sd),
            }
        )


def params_digest(params: dict) -> str:
    """Fingerprint of the robot parameters a policy was trained on (a design change means retraining)."""
    import hashlib

    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]


def design_digest(robot) -> str:
    """Fingerprint of everything a policy depends on: the robot parameters and the catalog data (geometry,
    performance, electrical, sim) of the actuators it uses. Prices and sources do not count."""
    from ..catalog import load_catalog

    cat = load_catalog()
    acts = sorted({j.actuator for j in robot.joints if j.actuator})
    keep = ("geometry", "performance", "electrical", "sim", "sim_identified")
    data = {a: {k: cat[a].data.get(k) for k in keep} for a in acts}
    return params_digest({"params": robot.params, "actuators": data})


def load_policy(text: str) -> tuple[Policy, dict]:
    d = json.loads(text)
    kind = d.pop("type", "linear_residual")
    mu, sd = np.array(d.pop("mu")), np.array(d.pop("sd"))
    if kind == "linear_residual":
        return LinearPolicy(np.array(d.pop("M")), mu, sd), d
    if kind == "mlp_residual":
        if d.pop("activation", "elu") != "elu":
            raise ValueError("only ELU MLPs are supported")
        layers = d.pop("layers")
        return MLPPolicy([np.array(x["W"]) for x in layers], [np.array(x["b"]) for x in layers], mu, sd), d
    raise ValueError(f"unknown policy type {kind!r}")
