# SPDX-License-Identifier: Apache-2.0
"""Policy runtime: the control loop that runs a trained policy on the servo bus.

The same code runs against the byte-level bus emulator (CI, rehearsal) and, later, real hardware:
    servo bus (FeetechBus, with joint-limit and rate clamps) + IMU  ->  observation (rhw.rl.obs)
    ->  policy  ->  trot targets + residual  ->  FeetechBus.write_positions

Host-agnostic: numpy only, so a laptop with a USB servo adapter (tethered) or the robot's on-board
computer can run it. Safety: ramp to the stand pose first, stop and disable torque on excessive tilt, stale
IMU data or bus errors. STATUS: exercised only on the emulators (servo bus and BNO08x I2C, both byte level).
The CLI still refuses real hardware: the guided real bring-up (jig, floor, prompts) is not written yet.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

from .control.gait import TrotGait
from .control.leg3 import legs_from_robot
from .model import Robot
from .rl.obs import observation, wrap
from .rl.policy import LinearPolicy, load_policy, params_digest


class PolicyController:
    """Measurements in, joint targets out. Holds the only state the policy needs (time, last action, last q)."""

    def __init__(self, robot: Robot, policy_json: str, command_vx: float):
        self.policy, self.spec = load_policy(policy_json)
        names = [j.name for j in robot.joints]
        if sorted(self.spec["actuators"]) != sorted(names):
            raise ValueError(f"policy was trained for joints {self.spec['actuators']}, robot has {names}")
        trained_on = self.spec.get("params_digest")
        self.params_match = trained_on is None or trained_on == params_digest(robot.params)
        env = self.spec["env"]
        self.names = list(self.spec["actuators"])
        self.q_nom = np.array(self.spec["q_nominal"])
        self.dt, self.period, self.scale = env["control_dt"], env["period"], env["action_scale"]
        self.lo = np.array([robot.joint(n).lower for n in self.names])
        self.hi = np.array([robot.joint(n).upper for n in self.names])
        self.gait = TrotGait(
            legs_from_robot(robot), robot.poses["stand"], period=self.period, step_height=env["step_height"]
        )
        self.observe_heading = bool(env.get("observe_heading", False))
        self.heading0: float | None = None
        self.cmd = float(command_vx)
        self.t = 0.0
        self.last_action = np.zeros(len(self.names))
        self.q_prev: np.ndarray | None = None

    def __call__(
        self, q: dict[str, float], gravity: np.ndarray, gyro: np.ndarray, heading: float | None = None
    ) -> dict[str, float]:
        """``heading``: IMU relative yaw (rad). The heading at the first call is the commanded heading."""
        qa = np.array([q[n] for n in self.names])
        dq = (qa - self.q_prev) / self.dt if self.q_prev is not None else np.zeros_like(qa)
        err = None
        if self.observe_heading:
            if heading is None:
                raise ValueError("this policy observes the heading: the IMU must provide it")
            if self.heading0 is None:
                self.heading0 = heading
            err = wrap(heading - self.heading0)
        obs = observation(
            gravity, gyro, self.cmd, qa, dq, self.last_action, self.t, self.period, self.q_nom, err
        )
        a = self.policy(obs)
        base = self.gait.joint_targets(self.t, self.cmd)
        target = np.clip(np.array([base[n] for n in self.names]) + self.scale * a, self.lo, self.hi)
        self.q_prev, self.last_action = qa, a
        self.t += self.dt
        return dict(zip(self.names, target.tolist()))


@dataclass
class RunResult:
    steps: int = 0
    stopped: str = "completed"
    max_tilt_deg: float = 0.0
    overruns: int = 0
    rows: list = field(default_factory=list)


def tilt_deg(gravity_body: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(-gravity_body[2], -1.0, 1.0))))


def run(
    bus,
    imu,
    clock,
    ctrl: PolicyController,
    stand: dict[str, float],
    duration: float,
    torque_limit: float,
    ramp_s: float = 2.0,
    max_tilt_deg: float = 45.0,
    ground_truth=None,
) -> RunResult:
    """Ramp to ``stand``, then run the policy for ``duration`` seconds at the policy's control rate."""
    res = RunResult()
    dt = ctrl.dt
    q0 = bus.read_positions()
    bus.set_torque(True, torque_limit)
    t0 = clock.now()
    try:
        n_ramp = max(1, int(ramp_s / dt))
        for k in range(1, n_ramp + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n_ramp)
            bus.write_positions({n: q0[n] + s * (stand[n] - q0[n]) for n in q0})
            clock.sleep_until(t0 + k * dt)
            bus.read_positions()
            imu.read()  # keep the IMU drained, and fail before walking if it is not reporting
        t1 = clock.now()
        for k in range(int(round(duration / dt))):
            q = bus.read_positions()
            g, w = imu.read()
            tilt = tilt_deg(g)
            res.max_tilt_deg = max(res.max_tilt_deg, tilt)
            if tilt > max_tilt_deg:
                res.stopped = f"tilt {tilt:.0f} deg > {max_tilt_deg:.0f}: torque disabled"
                bus.set_torque(False)
                break
            heading = imu.heading() if getattr(ctrl, "observe_heading", False) else None
            sent = bus.write_positions(ctrl(q, g, w, heading))
            row = {"t": round(clock.now() - t1, 4), "tilt_deg": round(tilt, 2)}
            if ground_truth is not None:
                row.update(dict(zip(("x", "y", "z"), np.round(ground_truth(), 4))))
            row.update({f"q_{n}": round(v, 4) for n, v in q.items()})
            row.update({f"cmd_{n}": round(v, 4) for n, v in sent.items()})
            res.rows.append(row)
            res.steps += 1
            deadline = t1 + (k + 1) * dt
            if clock.now() > deadline:
                res.overruns += 1
            clock.sleep_until(deadline)
    except Exception as e:  # bus error etc.: make the robot limp, then report
        bus.set_torque(False)
        res.stopped = f"error: {e}: torque disabled"
    return res


def write_log(path: Path, rows: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        for k, v in meta.items():
            f.write(f"# {k}: {v}\n")
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def rehearse_once(
    robot: Robot,
    build_dir: Path,
    policy_json: str,
    seed: int,
    command_vx: float,
    duration: float,
    torque_limit: float | None = None,
    calibrate_on_jig: bool = True,
    log_dir: Path | None = None,
) -> dict:
    """Full bring-up on one emulated robot (hidden servo parameters, delay, mounting offsets):
    calibrate on the jig (in memory) -> place on the floor -> ramp to stand -> run the policy."""
    from .drivers import bno08x as bno
    from .drivers import feetech as ft
    from .drivers.emulator import EmulatedBno08x
    from .hw import calibrate, open_session

    sess = open_session(robot, build_dir, emulate=True, seed=seed, keyframe="calib")
    if calibrate_on_jig and "calib" in robot.poses:
        new = calibrate(sess.bus, robot.poses["calib"])
        sess.bus.joints = {n: ft.JointMap(j.id, j.sign, new[n]) for n, j in sess.bus.joints.items()}
    sess.plant.reset("stand")
    cfg = bno.ImuConfig.from_hardware_yaml(robot.meta["hardware"])
    dev = EmulatedBno08x(sess.plant, robot.root, mount=cfg.mount, seed=seed)
    imu = bno.Bno08x(dev, sess.clock, cfg.mount, cfg.rate_hz)  # the real driver, on the emulated I2C bytes
    imu.start()
    ctrl = PolicyController(robot, policy_json, command_vx)
    tl = torque_limit if torque_limit is not None else robot.meta["hardware"]["safety"]["torque_limit"]
    truth = partial(sess.plant.base_position, robot.root)
    x0 = truth()
    res = run(sess.bus, imu, sess.clock, ctrl, robot.poses["stand"], duration, tl, ground_truth=truth)
    x1 = truth()
    walked = res.steps * ctrl.dt
    summary = {
        "seed": seed,
        "stopped": res.stopped,
        "steps": res.steps,
        "distance_x_m": round(float(x1[0] - x0[0]), 3),
        "mean_vx": round(float(x1[0] - x0[0]) / walked, 3) if walked else 0.0,
        "lateral_drift_m": round(float(x1[1] - x0[1]), 3),
        "max_tilt_deg": round(res.max_tilt_deg, 1),
        "torque_limit": tl,
        "command_vx": command_vx,
        "policy_params_match": ctrl.params_match,
        "imu_packets_dropped": imu.dropped,
    }
    if log_dir is not None:
        write_log(Path(log_dir) / f"emulated_seed{seed}.csv", res.rows, {"source": "emulator", **summary})
    return summary


def _aggregate(runs: list[dict], command_vx: float) -> dict:
    vx = np.array([r["mean_vx"] for r in runs])
    y = np.array([r["lateral_drift_m"] for r in runs])
    return {
        "completed": int(sum(r["stopped"] == "completed" for r in runs)),
        "params_match": all(r["policy_params_match"] for r in runs),
        "runs": len(runs),
        "mean_vx": round(float(vx.mean()), 3),
        "vx_tracking_rmse": round(float(np.sqrt(np.mean((vx - command_vx) ** 2))), 3),
        "lateral_drift_rms_m": round(float(np.sqrt(np.mean(y**2))), 3),
    }


def rehearse(
    robot: Robot,
    build_dir: Path,
    policy_json: str,
    seeds: list[int],
    command_vx: float = 0.15,
    duration: float = 10.0,
    torque_limit: float | None = None,
    calibrate_on_jig: bool = True,
    baseline: bool = False,
) -> dict:
    """``rehearse_once`` over several emulated robots; optionally the zero policy (open-loop trot) too."""

    log_dir = Path(build_dir) / "runs"
    runs = [
        rehearse_once(
            robot, build_dir, policy_json, s, command_vx, duration, torque_limit, calibrate_on_jig, log_dir
        )
        for s in seeds
    ]
    out = {
        "source": "emulator (not evidence about real hardware)",
        "policy": _aggregate(runs, command_vx),
        "runs": runs,
    }
    if baseline:
        _, spec = load_policy(policy_json)
        n = len(spec["actuators"])
        obs_dim = 7 + 3 * n + 2 + int(spec["env"].get("observe_heading", False))
        zero = LinearPolicy.zeros(obs_dim, n).to_json(spec)
        b = [
            rehearse_once(robot, build_dir, zero, s, command_vx, duration, torque_limit, calibrate_on_jig)
            for s in seeds
        ]
        out["open_loop_trot"] = _aggregate(b, command_vx)
        out["gate"] = gate(out["policy"], out["open_loop_trot"])
    return out


def gate(policy: dict, trot: dict) -> dict:
    """A policy may go to hardware only if, on the emulated robots, it never does worse than the open-loop trot:
    it completes every run, tracks the commanded speed at least as well and drifts sideways no more."""
    checks = {
        "trained_on_current_design": policy["params_match"],
        "completes_all_runs": policy["completed"] == policy["runs"],
        "no_fewer_completions_than_trot": policy["completed"] >= trot["completed"],
        "tracks_speed_at_least_as_well": policy["vx_tracking_rmse"] <= trot["vx_tracking_rmse"],
        "drifts_no_more_than_trot": policy["lateral_drift_rms_m"] <= trot["lateral_drift_rms_m"],
    }
    return {"pass": all(checks.values()), **checks}
