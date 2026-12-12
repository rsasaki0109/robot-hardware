# SPDX-License-Identifier: Apache-2.0
"""Augmented Random Search (ARS V2-t, Mania et al. 2018) for linear residual policies.

Why ARS rather than PPO here: it needs only numpy, runs on a laptop CPU in minutes, is deterministic for a
seed, and a linear policy (12x45 numbers) is trivially portable to the robot's Raspberry Pi. It is a
baseline: GPU training (MuJoCo Playground / Isaac Lab) remains the path for stronger policies.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .env import LocomotionEnv


@dataclass
class ARSConfig:
    iterations: int = 60
    directions: int = 16
    top: int = 8
    step_size: float = 0.01
    noise: float = 0.01
    seed: int = 0
    workers: int = 0  # 0 = cpu count
    eval_every: int = 10  # validate on fixed seeds and keep the best policy (ARS updates are noisy)
    eval_episodes: int = 16


@dataclass
class LinearPolicy:
    M: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(self.M @ np.clip((obs - self.mu) / self.sd, -5.0, 5.0), -1.0, 1.0)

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
        d = json.loads(text)
        pol = LinearPolicy(np.array(d.pop("M")), np.array(d.pop("mu")), np.array(d.pop("sd")))
        return pol, d


def rollout(env: LocomotionEnv, policy: LinearPolicy, seed: int, command_vx: float | None = None) -> dict:
    obs, info = env.reset(seed=seed, command_vx=command_vx)
    total, n, s1, s2 = 0.0, 0, np.zeros_like(obs), np.zeros_like(obs)
    vxs = []
    fallen = False
    inf = {"y": 0.0}
    while True:
        s1 += obs
        s2 += obs * obs
        obs, r, term, trunc, inf = env.step(policy(obs))
        total += r
        n += 1
        vxs.append(inf["vx"])
        if term or trunc:
            fallen = term
            break
    return {
        "return": total,
        "steps": n,
        "s1": s1,
        "s2": s2,
        "fallen": fallen,
        "mean_vx": float(np.mean(vxs[len(vxs) // 3 :])) if vxs else 0.0,
        "command_vx": info["command_vx"],
        "drift_y": inf["y"],
    }


# ------------------------------------------------------------------------------------ workers
_ENV: LocomotionEnv | None = None


def _init_worker(factory):
    global _ENV
    _ENV = factory()


def _job(args):
    M, mu, sd, seed, cmd = args
    return rollout(_ENV, LinearPolicy(M, mu, sd), seed, cmd)


class _Pool:
    """multiprocessing pool, or in-process execution for workers=1 (tests, debugging)."""

    def __init__(self, factory, workers: int):
        self.workers = workers or mp.cpu_count()
        if self.workers == 1:
            _init_worker(factory)
            self.pool = None
        else:
            self.pool = mp.get_context("fork").Pool(self.workers, _init_worker, (factory,))

    def map(self, jobs):
        return [_job(j) for j in jobs] if self.pool is None else self.pool.map(_job, jobs)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


def train(factory, cfg: ARSConfig, log=print, init: LinearPolicy | None = None) -> tuple[LinearPolicy, list]:
    """``factory()`` -> LocomotionEnv (called once per worker process)."""
    probe = factory()
    pol = init or LinearPolicy.zeros(probe.obs_dim, probe.act_dim)
    rng = np.random.default_rng(cfg.seed)
    n_obs, s1, s2 = 0, np.zeros(probe.obs_dim), np.zeros(probe.obs_dim)
    pool = _Pool(factory, cfg.workers)
    history = []
    best, best_score = None, -np.inf
    val_seeds = [10_000 + i for i in range(cfg.eval_episodes)]

    def validate(it):
        nonlocal best, best_score
        res = pool.map([(pol.M, pol.mu, pol.sd, s, None) for s in val_seeds])
        score = float(np.mean([x["return"] for x in res]))
        falls = float(np.mean([x["fallen"] for x in res]))
        log(
            f"  validation @ {it}: return {score:+.3f}, falls {falls:.0%}"
            + ("  * best" if score > best_score else "")
        )
        if score > best_score:
            best_score = score
            best = LinearPolicy(pol.M.copy(), pol.mu.copy(), pol.sd.copy())
        return score

    try:
        if init is None:  # observation statistics of the baseline gait, before any exploration
            warm = pool.map([(pol.M, pol.mu, pol.sd, int(s), None) for s in rng.integers(0, 2**31 - 1, 8)])
            n_obs = sum(x["steps"] for x in warm)
            s1, s2 = sum(x["s1"] for x in warm), sum(x["s2"] for x in warm)
            pol.mu = s1 / n_obs
            pol.sd = np.maximum(np.sqrt(np.maximum(s2 / n_obs - pol.mu**2, 0.0)), probe.obs_sd_floor)
            validate(-1)  # the baseline gait is the policy to beat
        for it in range(cfg.iterations):
            t0 = time.perf_counter()
            deltas = rng.standard_normal((cfg.directions, *pol.M.shape))
            seeds = rng.integers(0, 2**31 - 1, cfg.directions)
            jobs = []
            for dl, sd_ in zip(deltas, seeds):  # same seed for +/-: common random numbers
                jobs.append((pol.M + cfg.noise * dl, pol.mu, pol.sd, int(sd_), None))
                jobs.append((pol.M - cfg.noise * dl, pol.mu, pol.sd, int(sd_), None))
            res = pool.map(jobs)
            r = np.array([x["return"] for x in res]).reshape(cfg.directions, 2)
            order = np.argsort(-r.max(axis=1))[: cfg.top]
            sigma = r[order].std() + 1e-8
            step = sum((r[k, 0] - r[k, 1]) * deltas[k] for k in order)
            pol.M = pol.M + cfg.step_size / (cfg.top * sigma) * step
            for x in res:
                n_obs += x["steps"]
                s1 += x["s1"]
                s2 += x["s2"]
            mean = s1 / n_obs
            pol.mu = mean
            pol.sd = np.maximum(np.sqrt(np.maximum(s2 / n_obs - mean**2, 0.0)), probe.obs_sd_floor)
            rec = {
                "iter": it,
                "return_mean": float(r.mean()),
                "return_top": float(r[order].max()),
                "fall_rate": float(np.mean([x["fallen"] for x in res])),
                "s": round(time.perf_counter() - t0, 2),
            }
            if (it + 1) % cfg.eval_every == 0 or it == cfg.iterations - 1:
                rec["validation_return"] = validate(it)
            history.append(rec)
            log(
                f"iter {it:3d}  return {rec['return_mean']:+.3f} (best {rec['return_top']:+.3f})  "
                f"falls {rec['fall_rate']:.0%}  {rec['s']:.1f}s"
            )
        if best is None:
            validate(cfg.iterations)
    finally:
        pool.close()
    return best, history


def evaluate(
    factory,
    policy: LinearPolicy,
    episodes: int = 16,
    command_vx: float = 0.15,
    seed: int = 1000,
    workers: int = 0,
) -> dict:
    """Randomized evaluation at a fixed command; seeds are disjoint from training seeds by convention."""
    pool = _Pool(factory, workers)
    try:
        res = pool.map([(policy.M, policy.mu, policy.sd, seed + i, command_vx) for i in range(episodes)])
    finally:
        pool.close()
    vx = np.array([x["mean_vx"] for x in res])
    return {
        "episodes": episodes,
        "command_vx": command_vx,
        "return_mean": float(np.mean([x["return"] for x in res])),
        "fall_rate": float(np.mean([x["fallen"] for x in res])),
        "mean_vx": float(vx.mean()),
        "vx_tracking_rmse": float(np.sqrt(np.mean((vx - command_vx) ** 2))),
        "lateral_drift_rms_m": float(np.sqrt(np.mean([x["drift_y"] ** 2 for x in res]))),
    }


def save_policy(path: Path, policy: LinearPolicy, env: LocomotionEnv, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "robot": env.robot.name,
        "actuators": env.act_names,
        "q_nominal": env.q_nom.tolist(),
        "env": asdict(env.cfg),
        "randomization": asdict(env.rand),
        "observation": "rhw.rl.obs.observation: gravity_body(3), gyro*0.25(3), cmd_vx*4(1), q-q_nominal(n) "
        "(tick-quantized), dq*0.1(n) (finite difference), last_action(n), sin/cos gait phase(2)",
        "action": "residual rad = action_scale * clip(a,-1,1), added to rhw.control.gait.TrotGait targets",
        "status": "UNVERIFIED: trained in simulation only",
        **meta,
    }
    path.write_text(policy.to_json(spec))
