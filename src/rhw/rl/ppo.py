# SPDX-License-Identifier: Apache-2.0
"""PPO (clipped surrogate, GAE) with an MLP residual policy, on CPU.

Training needs PyTorch (``pip install -e ".[rl]"``). The exported policy does not: ``rhw.rl.policy.MLPPolicy``
runs it with numpy. Environments are stepped in worker processes (``envs_per_worker`` each).

Design notes:
- the policy mean starts at exactly 0 (last layer zero-initialised): training starts from the open-loop
  trot, like ARS, instead of from random flailing;
- the episode time limit is a truncation: its value is bootstrapped, falls are true terminations;
- the best policy on fixed validation seeds is kept (the zero policy, or the ``init_from`` policy, included).
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass

import numpy as np

from .ars import evaluate
from .policy import LinearPolicy, MLPPolicy


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000
    workers: int = 0  # 0 = cpu count
    envs_per_worker: int = 4
    horizon: int = 128  # steps per env per update
    epochs: int = 5
    minibatch: int = 1024
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    entropy: float = 0.0
    hidden: tuple[int, ...] = (128, 128)
    init_log_std: float = -1.0
    init_from: str = ""  # policy JSON (same hidden sizes) to fine-tune, e.g. under stronger disturbances
    seed: int = 0
    eval_every: int = 10  # updates
    eval_episodes: int = 16


# ------------------------------------------------------------------------------------- workers
def _worker(conn, factory, n: int, seed: int):
    rng = np.random.default_rng(seed)
    envs = [factory() for _ in range(n)]
    obs = np.stack([e.reset(seed=int(rng.integers(2**31)))[0] for e in envs])
    ep_ret, ep_len = np.zeros(n), np.zeros(n, int)
    conn.send(obs)
    while True:
        cmd, data = conn.recv()
        if cmd == "close":
            break
        rew, term, trunc = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        final_obs = np.zeros_like(obs)
        finished = []
        for i, e in enumerate(envs):
            o, r, te, tr, info = e.step(data[i])
            rew[i], term[i], trunc[i] = r, te, tr
            ep_ret[i] += r
            ep_len[i] += 1
            if te or tr:
                final_obs[i] = o
                finished.append({"return": ep_ret[i], "length": int(ep_len[i]), "fallen": bool(te)})
                ep_ret[i], ep_len[i] = 0.0, 0
                o = e.reset(seed=int(rng.integers(2**31)))[0]
            obs[i] = o
        conn.send((obs.copy(), rew, term, trunc, final_obs, finished))


class VecEnv:
    def __init__(self, factory, workers: int, per_worker: int, seed: int):
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, factory, per_worker, seed * 1000 + w), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.per = per_worker
        self.obs = np.concatenate([c.recv() for c in self.conns])

    def step(self, actions: np.ndarray):
        for k, c in enumerate(self.conns):
            c.send(("step", actions[k * self.per : (k + 1) * self.per]))
        out = [c.recv() for c in self.conns]
        self.obs = np.concatenate([o[0] for o in out])
        cat = [np.concatenate([o[i] for o in out]) for i in range(1, 5)]
        finished = [f for o in out for f in o[5]]
        return (self.obs, *cat, finished)

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


# ----------------------------------------------------------------------------------- training
class _RunningStats:
    def __init__(self, dim, floor):
        self.n, self.mean, self.m2, self.floor = 0, np.zeros(dim), np.zeros(dim), floor

    def update(self, x):
        """Batch update (Chan et al.), equal to adding the rows one by one."""
        x = np.asarray(x, float)
        nb = x.shape[0]
        if nb == 0:
            return
        mb = x.mean(0)
        m2b = ((x - mb) ** 2).sum(0)
        n = self.n + nb
        d = mb - self.mean
        self.mean = self.mean + d * nb / n
        self.m2 = self.m2 + m2b + d**2 * self.n * nb / n
        self.n = n

    @property
    def sd(self):
        return np.maximum(np.sqrt(self.m2 / max(self.n - 1, 1)), self.floor)


def _export(net, stats) -> MLPPolicy:
    lin = [m for m in net.pi if hasattr(m, "weight")]
    return MLPPolicy(
        [m.weight.detach().numpy().astype(float).copy() for m in lin],
        [m.bias.detach().numpy().astype(float).copy() for m in lin],
        stats.mean.copy(),
        stats.sd.copy(),
    )


def train(factory, cfg: PPOConfig, log=print, vec=None):
    """``vec``: a vectorised environment to collect experience with (e.g. ``rhw.rl.warp_env.WarpVecEnv``);
    default: ``factory`` environments in worker processes. Validation always uses ``factory`` environments."""
    import torch
    from torch import nn

    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    probe = factory()
    od, ad = probe.obs_dim, probe.act_dim
    workers = cfg.workers or mp.cpu_count()
    n_env = vec.n if vec is not None else workers * cfg.envs_per_worker

    def mlp(out, zero_last=False):
        layers, last = [], od
        for h in cfg.hidden:
            layers += [nn.Linear(last, h), nn.ELU()]
            last = h
        layers.append(nn.Linear(last, out))
        if zero_last:
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
        return nn.Sequential(*layers)

    class AC(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = mlp(ad, zero_last=True)  # mean 0 = open-loop trot
            self.v = mlp(1)
            self.log_std = nn.Parameter(torch.full((ad,), cfg.init_log_std))

    net = AC()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    stats = _RunningStats(od, probe.obs_sd_floor)
    init = None
    if cfg.init_from:
        from pathlib import Path

        from .policy import load_policy

        init, _ = load_policy(Path(cfg.init_from).read_text())
        lin = [m for m in net.pi if hasattr(m, "weight")]
        if not isinstance(init, MLPPolicy) or [W.shape for W in init.weights] != [
            tuple(m.weight.shape) for m in lin
        ]:
            raise ValueError(f"{cfg.init_from}: not an MLP policy with hidden sizes {cfg.hidden}")
        with torch.no_grad():
            for m, W, b in zip(lin, init.weights, init.biases):
                m.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
                m.bias.copy_(torch.as_tensor(b, dtype=torch.float32))
        # its normaliser, weighted like 100 updates of data, so it drifts slowly
        stats.n = 100 * n_env * cfg.horizon // max(1, n_env // 4)
        stats.mean = np.array(init.mu, float)
        stats.m2 = np.array(init.sd, float) ** 2 * (stats.n - 1)
    if vec is None:
        vec = VecEnv(factory, workers, cfg.envs_per_worker, cfg.seed)
    stats.update(vec.obs)

    def norm(o):
        return torch.as_tensor(np.clip((o - stats.mean) / stats.sd, -5, 5), dtype=torch.float32)

    best, best_score, history = None, -np.inf, []
    eval_vx = float(probe.robot.meta.get("eval_vx", 0.15))
    val_seeds_base = 10_000

    def validate(tag):
        nonlocal best, best_score
        pol = _export(net, stats) if tag >= 0 else (init or LinearPolicy.zeros(od, ad))
        if tag >= 0:  # the numpy export must reproduce the torch policy mean exactly
            o = vec.obs[:8]
            with torch.no_grad():
                ref = np.clip(net.pi(norm(o)).numpy(), -1, 1)
            got = np.stack([pol(x) for x in o])
            assert np.allclose(got, ref, atol=1e-4), f"export mismatch {np.abs(got - ref).max()}"
        ev = evaluate(
            factory, pol, episodes=cfg.eval_episodes, command_vx=eval_vx, seed=val_seeds_base, workers=workers
        )
        score = ev["return_mean"]
        log(
            f"  validation @ {tag}: return {score:+.3f}, falls {ev['fall_rate']:.0%}, "
            f"vx rmse {ev['vx_tracking_rmse']:.3f}" + ("  * best" if score > best_score else "")
        )
        if score > best_score:
            best_score, best = score, pol
        return ev

    validate(-1)
    updates = max(1, cfg.total_steps // (cfg.horizon * n_env))
    recent: list = []
    try:
        for u in range(updates):
            t0 = time.perf_counter()
            O = np.zeros((cfg.horizon, n_env, od), np.float32)
            A = np.zeros((cfg.horizon, n_env, ad), np.float32)
            LP = np.zeros((cfg.horizon, n_env), np.float32)
            R = np.zeros((cfg.horizon, n_env), np.float32)
            V = np.zeros((cfg.horizon + 1, n_env), np.float32)
            DONE = np.zeros((cfg.horizon, n_env), np.float32)
            BOOT = np.zeros((cfg.horizon, n_env), np.float32)
            raw = []
            obs = vec.obs
            for t in range(cfg.horizon):
                with torch.no_grad():
                    x = norm(obs)
                    mean = net.pi(x)
                    std = net.log_std.exp()
                    a = mean + std * torch.randn_like(mean)
                    lp = torch.distributions.Normal(mean, std).log_prob(a).sum(-1)
                    v = net.v(x).squeeze(-1)
                O[t], A[t], LP[t], V[t] = x.numpy(), a.numpy(), lp.numpy(), v.numpy()
                raw.append(obs)
                obs, rew, term, trunc, final_obs, finished = vec.step(a.numpy())
                R[t] = rew
                DONE[t] = term | trunc
                if trunc.any():  # time limit: bootstrap from the value of the final observation
                    with torch.no_grad():
                        vb = net.v(norm(final_obs)).squeeze(-1).numpy()
                    BOOT[t] = np.where(trunc, vb, 0.0)
                recent += finished
            with torch.no_grad():
                V[-1] = net.v(norm(obs)).squeeze(-1).numpy()
            # GAE
            adv = np.zeros_like(R)
            last = np.zeros(n_env, np.float32)
            for t in reversed(range(cfg.horizon)):
                nxt = V[t + 1] * (1 - DONE[t]) + BOOT[t]  # 0 after a fall, V(final obs) after a time limit
                delta = R[t] + cfg.gamma * nxt - V[t]
                last = delta + cfg.gamma * cfg.lam * (1 - DONE[t]) * last
                adv[t] = last
            ret = adv + V[:-1]
            b_o = torch.as_tensor(O.reshape(-1, od))
            b_a = torch.as_tensor(A.reshape(-1, ad))
            b_lp = torch.as_tensor(LP.reshape(-1))
            b_adv = torch.as_tensor(adv.reshape(-1))
            b_ret = torch.as_tensor(ret.reshape(-1))
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            n = b_o.shape[0]
            for _ in range(cfg.epochs):
                perm = torch.randperm(n)
                for k in range(0, n, cfg.minibatch):
                    idx = perm[k : k + cfg.minibatch]
                    mean = net.pi(b_o[idx])
                    dist = torch.distributions.Normal(mean, net.log_std.exp())
                    lp = dist.log_prob(b_a[idx]).sum(-1)
                    ratio = (lp - b_lp[idx]).exp()
                    s1 = ratio * b_adv[idx]
                    s2 = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b_adv[idx]
                    v = net.v(b_o[idx]).squeeze(-1)
                    loss = -torch.min(s1, s2).mean() + 0.5 * ((v - b_ret[idx]) ** 2).mean()
                    loss = loss - cfg.entropy * dist.entropy().sum(-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            stats.update(
                np.concatenate(raw)[:: max(1, n_env // 4)]
            )  # normaliser follows the data (subsampled)
            done_eps, recent = recent, []
            rec = {
                "update": u,
                "steps": (u + 1) * cfg.horizon * n_env,
                "episodes": len(done_eps),
                "return": float(np.mean([e["return"] for e in done_eps])) if done_eps else None,
                "fall_rate": float(np.mean([e["fallen"] for e in done_eps])) if done_eps else None,
                "std": float(net.log_std.detach().exp().mean()),
                "s": round(time.perf_counter() - t0, 2),
            }
            if (u + 1) % cfg.eval_every == 0 or u == updates - 1:
                rec["validation"] = validate(u)
            history.append(rec)
            if done_eps:
                log(
                    f"update {u:4d}  steps {rec['steps']:>9d}  return {rec['return']:+.3f}  "
                    f"falls {rec['fall_rate']:.0%}  std {rec['std']:.3f}  {rec['s']:.1f}s"
                )
    finally:
        vec.close()
    return best, history
