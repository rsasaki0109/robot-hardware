# SPDX-License-Identifier: Apache-2.0
"""Actuator system identification from bench logs (sim2real step 1).

Model: the MuJoCo position-servo model used in every generated MJCF:
    tau = clip(kp * (q_cmd(t - delay) - q), +-stall) - damping * qd - frictionloss * sign(qd)
with reflected rotor inertia ``armature``. The bench load (arm + bolt + nuts) is known from CAD and
catalog/measured masses, so ``armature`` is separable from the load inertia.

Fitting: for each candidate delay (grid), bounded least squares on log(kp, damping, armature,
frictionloss), simulating the bench MJCF with the logged (zero-order-hold) commands. The best delay
is refined on a finer grid. Held-out RMSE (second half of the log) is reported.

Log format (CSV with ``#`` metadata lines): columns ``t_cmd,q_cmd,t_meas,q_meas`` (s, rad, model angles).
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

PARAM_NAMES = ("kp", "damping", "armature", "frictionloss")
BOUNDS = {"kp": (1.0, 200.0), "damping": (1e-4, 2.0), "armature": (1e-5, 0.1), "frictionloss": (1e-5, 0.5)}


# How wrong the catalog's servo model may be before hardware identification (multiplicative ranges, and the
# command delay in seconds). Single source for the emulator's hidden truth and for RL domain randomization,
# so the emulator only ever tests robustness inside the uncertainty the policy was trained for.
PRIOR_UNCERTAINTY = {
    "kp": (0.7, 1.4),
    "damping": (0.6, 1.6),
    "armature": (0.6, 1.6),
    "frictionloss": (0.5, 2.0),
    "delay": (0.0, 0.03),
}


@dataclass
class ServoParams:
    kp: float
    damping: float
    armature: float
    frictionloss: float
    delay: float = 0.0  # s

    def as_dict(self):
        return asdict(self)


@dataclass
class Log:
    t_cmd: np.ndarray
    q_cmd: np.ndarray
    t_meas: np.ndarray
    q_meas: np.ndarray
    meta: dict = field(default_factory=dict)

    def slice(self, t0: float, t1: float) -> Log:
        c = (self.t_cmd >= t0) & (self.t_cmd < t1)
        m = (self.t_meas >= t0) & (self.t_meas < t1)
        return Log(self.t_cmd[c], self.q_cmd[c], self.t_meas[m], self.q_meas[m], dict(self.meta))

    def to_csv(self) -> str:
        buf = io.StringIO()
        for k, v in self.meta.items():
            buf.write(f"# {k}: {v}\n")
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["t_cmd", "q_cmd", "t_meas", "q_meas"])
        for row in zip(self.t_cmd, self.q_cmd, self.t_meas, self.q_meas):
            w.writerow([f"{x:.6f}" for x in row])
        return buf.getvalue()

    @staticmethod
    def from_csv(text: str) -> Log:
        meta, rows = {}, []
        for line in text.splitlines():
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                meta[k.strip()] = v.strip()
            elif line and not line.startswith("t_cmd"):
                rows.append([float(x) for x in line.split(",")])
        a = np.array(rows)
        return Log(a[:, 0], a[:, 1], a[:, 2], a[:, 3], meta)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_csv().encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------- excitation
def excitation(
    duration: float = 12.0,
    rate: float = 50.0,
    center: float = 0.0,
    amp: float = 0.6,
    lower: float = -2.0,
    upper: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Steps of varying size, a frequency chirp and a slow sweep through the gravity range.

    Returns (t, q_cmd). Commands are clipped to [lower, upper]. Designed for a gravity pendulum: the
    slow sweep exposes stiffness (kp) vs. gravity torque and friction, steps expose delay and damping,
    the chirp exposes inertia (armature)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1 / rate)
    q = np.full_like(t, center)
    n = len(t)
    a, b = int(0.35 * n), int(0.7 * n)
    # 1) random steps
    k = 0
    while k < a:
        hold = int(rng.uniform(0.4, 0.9) * rate)
        q[k : min(k + hold, a)] = center + rng.uniform(-amp, amp)
        k += hold
    # 2) chirp 0.3 -> 3 Hz
    tc = t[a:b] - t[a]
    f0, f1, T = 0.3, 3.0, max(tc[-1], 1e-6)
    phase = 2 * np.pi * (f0 * tc + (f1 - f0) / (2 * T) * tc**2)
    q[a:b] = center + 0.5 * amp * np.sin(phase)
    # 3) slow triangle sweep over a wider range (quasi-static)
    ts = (t[b:] - t[b]) / max(t[-1] - t[b], 1e-6)
    q[b:] = center + 1.5 * amp * (1 - 2 * np.abs(2 * ts - 1))
    return t, np.clip(q, lower, upper)


# --------------------------------------------------------------------------------------- simulate
def is_velocity_actuator(m: mujoco.MjModel, i: int) -> bool:
    """A wheel-mode servo (MJCF <velocity>: bias -kv on the joint speed, none on its position)."""
    return bool(m.actuator_biasprm[i, 1] == 0.0 and m.actuator_biasprm[i, 2] < 0.0)


def apply_params(m: mujoco.MjModel, p: ServoParams, joint: str | None = None) -> None:
    for i in range(m.nu):
        jid = m.actuator_trnid[i, 0]
        if joint is not None and m.joint(jid).name != joint:
            continue
        dof = m.jnt_dofadr[jid]
        if not is_velocity_actuator(m, i):  # a wheel's velocity loop has no position gain to identify
            m.actuator_gainprm[i, 0] = p.kp
            m.actuator_biasprm[i, 1] = -p.kp
        m.dof_damping[dof] = p.damping
        m.dof_armature[dof] = p.armature
        m.dof_frictionloss[dof] = p.frictionloss


def stall_torque(m: mujoco.MjModel, joint: str) -> float:
    jid = m.joint(joint).id
    act = next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == jid)
    return float(m.actuator_forcerange[act, 1])


def simulate(m: mujoco.MjModel, p: ServoParams, log: Log, joint: str, stall: float) -> np.ndarray:
    """Replay the logged commands through the model; return q at the log's measurement times.

    The servo torque-limit register used during logging (``torque_limit`` in the log metadata, fraction
    of stall torque) is reproduced: position steps saturate torque, so this matters a lot."""
    apply_params(m, p, joint)
    d = mujoco.MjData(m)
    jid = m.joint(joint).id
    qadr = m.jnt_qposadr[jid]
    act = next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == jid)
    lim = stall * float(log.meta.get("torque_limit", 1.0))
    m.actuator_forcerange[act] = [-lim, lim]
    d.qpos[qadr] = log.q_meas[0]
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    t_end = log.t_meas[-1]
    out = np.empty_like(log.t_meas)
    k_meas, k_cmd = 0, -1
    t = log.t_meas[0]
    q_now = d.qpos[qadr]
    while k_meas < len(log.t_meas):
        tc = t - p.delay
        while k_cmd + 1 < len(log.t_cmd) and log.t_cmd[k_cmd + 1] <= tc:
            k_cmd += 1
        d.ctrl[act] = log.q_cmd[k_cmd] if k_cmd >= 0 else log.q_meas[0]
        while k_meas < len(log.t_meas) and log.t_meas[k_meas] <= t + 1e-12:
            out[k_meas] = q_now
            k_meas += 1
        if t > t_end:
            break
        mujoco.mj_step(m, d)
        q_now = d.qpos[qadr]
        t += dt
    return out


# -------------------------------------------------------------------------------------------- fit
@dataclass
class FitResult:
    params: ServoParams
    rmse_train: float
    rmse_test: float
    rmse_prior: float
    n_samples: int
    delays_tried: list[float]

    def improvement(self) -> float:
        return self.rmse_prior / max(self.rmse_test, 1e-9)


def fit(
    m: mujoco.MjModel,
    log: Log,
    joint: str,
    prior: ServoParams,
    delays=None,
    train_fraction: float = 0.5,
    max_nfev: int = 40,
) -> FitResult:
    from scipy.optimize import least_squares

    stall = stall_torque(m, joint)  # read before simulate() overwrites forcerange
    t_split = log.t_meas[0] + train_fraction * (log.t_meas[-1] - log.t_meas[0])
    # train on the first part (steps + start of chirp), validate on the rest
    train = log.slice(log.t_meas[0], t_split)
    test = log.slice(t_split - 0.5, log.t_meas[-1] + 1)  # 0.5 s overlap so the replay starts consistently
    lo = np.log([BOUNDS[k][0] for k in PARAM_NAMES])
    hi = np.log([BOUNDS[k][1] for k in PARAM_NAMES])

    def unpack(x, delay):
        v = np.exp(x)
        return ServoParams(*v, delay=delay)

    def residual(x, delay, lg):
        return simulate(m, unpack(x, delay), lg, joint, stall) - lg.q_meas

    x0 = np.clip(np.log([getattr(prior, k) for k in PARAM_NAMES]), lo + 1e-6, hi - 1e-6)
    coarse = list(delays) if delays is not None else [0.0, 0.01, 0.02, 0.03, 0.04, 0.06]
    best = None
    tried = []
    for dl in coarse:
        r = least_squares(
            residual, x0, bounds=(lo, hi), args=(dl, train), max_nfev=max_nfev, x_scale=1.0, diff_step=1e-3
        )
        tried.append(dl)
        if best is None or r.cost < best[1].cost:
            best = (dl, r)
    d0 = best[0]
    step = coarse[1] - coarse[0] if len(coarse) > 1 else 0.01
    for dl in (d0 - step / 2, d0 + step / 2):
        if dl < 0:
            continue
        r = least_squares(
            residual, best[1].x, bounds=(lo, hi), args=(dl, train), max_nfev=max_nfev // 2, diff_step=1e-3
        )
        tried.append(dl)
        if r.cost < best[1].cost:
            best = (dl, r)
    p = unpack(best[1].x, best[0])
    rms = lambda lg, prm: float(np.sqrt(np.mean((simulate(m, prm, lg, joint, stall) - lg.q_meas) ** 2)))  # noqa: E731
    return FitResult(p, rms(train, p), rms(test, p), rms(test, prior), len(log.t_meas), sorted(tried))


def result_yaml(actuator: str, res: FitResult, log: Log, robot: str) -> str:
    doc = {
        "actuator": actuator,
        "sim": {k: float(f"{v:.6g}") for k, v in res.params.as_dict().items() if k != "delay"},
        "delay_s": float(f"{res.params.delay:.4g}"),
        "quality": {
            "rmse_train_rad": round(res.rmse_train, 5),
            "rmse_test_rad": round(res.rmse_test, 5),
            "rmse_prior_rad": round(res.rmse_prior, 5),
            "samples": res.n_samples,
        },
        "provenance": {
            "source": log.meta.get("source", "unknown"),
            "bench": robot,
            "log_sha256_16": log.sha256(),
            "date": _dt.date.today().isoformat(),
            **{k: v for k, v in log.meta.items() if k not in ("source",)},
        },
    }
    return yaml.safe_dump(doc, sort_keys=False)


def load_identified(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())
