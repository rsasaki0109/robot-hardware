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
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .control.gait import make_gait
from .model import Robot
from .rl.obs import observation, wrap
from .rl.policy import LinearPolicy, design_digest, load_policy


class PolicyController:
    """Measurements in, joint targets out. Holds the only state the policy needs (time, last action, last q)."""

    def __init__(self, robot: Robot, policy_json: str, command_vx: float, command_yaw: float = 0.0):
        self.policy, self.spec = load_policy(policy_json)
        names = [j.name for j in robot.joints]
        if sorted(self.spec["actuators"]) != sorted(names):
            raise ValueError(f"policy was trained for joints {self.spec['actuators']}, robot has {names}")
        # policies without a digest (or with the older params-only one) do not count as trained on this design
        self.params_match = self.spec.get("design_digest") == design_digest(robot)
        env = self.spec["env"]
        self.names = list(self.spec["actuators"])
        self.q_nom = np.array(self.spec["q_nominal"])
        self.dt, self.period, self.scale = env["control_dt"], env["period"], env["action_scale"]
        self.lo = np.array([robot.joint(n).lower for n in self.names])
        self.hi = np.array([robot.joint(n).upper for n in self.names])
        # bipeds: the gait table stored in the policy (the runtime has no MuJoCo)
        self.gait = make_gait(robot, spec=self.spec, period=self.period, step_height=env["step_height"])
        self.observe_heading = bool(env.get("observe_heading", False))
        self.heading0: float | None = None
        self.cmd = float(command_vx)
        # turning: only policies trained with a yaw command observe it (env.command_yaw)
        self.observe_yaw = tuple(env.get("command_yaw", (0.0, 0.0))) != (0.0, 0.0)
        self.cmd_yaw = float(command_yaw)
        if self.cmd_yaw and not self.observe_yaw:
            raise ValueError("this policy was trained to walk straight: it cannot follow a yaw command")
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
            err = wrap(heading - self.heading0 - self.cmd_yaw * self.t)  # the reference heading turns
        obs = observation(
            gravity,
            gyro,
            self.cmd,
            qa,
            dq,
            self.last_action,
            self.t,
            self.period,
            self.q_nom,
            err,
            self.cmd_yaw if self.observe_yaw else None,
        )
        a = self.policy(obs)
        kw = {"wz": self.cmd_yaw} if self.cmd_yaw else {}
        base = self.gait.joint_targets(self.t, self.cmd, imu=(gravity, gyro), **kw)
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
    imu_dropped: int = 0
    rows: list = field(default_factory=list)


def tilt_deg(gravity_body: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(-gravity_body[2], -1.0, 1.0))))


def ramp(bus, imu, clock, target: dict[str, float], dt: float, ramp_s: float) -> None:
    """Move smoothly (cosine profile) from the measured position to ``target``. Torque must be on."""
    q0 = bus.read_positions()
    t0 = clock.now()
    n = max(1, int(round(ramp_s / dt)))
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * k / n)
        bus.write_positions({j: q0[j] + s * (target[j] - q0[j]) for j in q0 if j in target})
        clock.sleep_until(t0 + k * dt)
        bus.read_positions()
        imu.read()  # keep the IMU drained, and fail before walking if it is not reporting


def walk(
    bus,
    imu,
    clock,
    ctrl: PolicyController,
    duration: float,
    max_tilt_deg: float = 45.0,
    ground_truth=None,
    res: RunResult | None = None,
    monitor=None,
) -> RunResult:
    """The policy loop at the policy's control rate. Tilt beyond ``max_tilt_deg``, or a reason returned by
    ``monitor(step)`` (e.g. low battery), disables torque. Exceptions propagate (the caller disables torque)."""
    res = res or RunResult()
    dt = ctrl.dt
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
        reason = monitor(k) if monitor is not None else None
        if reason:
            res.stopped = f"{reason}: torque disabled"
            bus.set_torque(False)
            break
        heading = imu.heading() if getattr(ctrl, "observe_heading", False) else None
        sent = bus.write_positions(ctrl(q, g, w, heading))
        row = {"t": round(clock.now() - t1, 4), "tilt_deg": round(tilt, 2)}
        if ground_truth is not None:
            row.update(dict(zip(("x", "y", "z", "yaw"), np.round(ground_truth(), 4))))
        row.update({f"q_{n}": round(v, 4) for n, v in q.items()})
        row.update({f"cmd_{n}": round(v, 4) for n, v in sent.items()})
        res.rows.append(row)
        res.steps += 1
        deadline = t1 + (k + 1) * dt
        if clock.now() > deadline:
            res.overruns += 1
        clock.sleep_until(deadline)
    return res


def drive(
    bus,
    imu,
    clock,
    target: dict[str, float],
    duration: float,
    dt: float = 0.02,
    max_tilt_deg: float = 30.0,
    ground_truth=None,
    res: RunResult | None = None,
    monitor=None,
) -> RunResult:
    """Wheel-mode loop (tracked robots): hold the sprocket speeds ``target`` (rad/s; the driver ramps them up at
    its rate limit) for ``duration`` s, then stop the wheels. Tilt beyond ``max_tilt_deg`` or a ``monitor`` reason
    stops the wheels and disables torque. Exceptions propagate (the caller disables torque)."""
    res = res or RunResult()
    t1 = clock.now()
    h0 = imu.heading()
    try:
        for k in range(int(round(duration / dt))):
            g, _ = imu.read()
            tilt = tilt_deg(g)
            res.max_tilt_deg = max(res.max_tilt_deg, tilt)
            if tilt > max_tilt_deg:
                res.stopped = f"tilt {tilt:.0f} deg > {max_tilt_deg:.0f}: torque disabled"
                break
            reason = monitor(k) if monitor is not None else None
            if reason:
                res.stopped = f"{reason}: torque disabled"
                break
            sent = bus.write_speeds(target)
            w = bus.read_speeds()
            row = {"t": round(clock.now() - t1, 4), "tilt_deg": round(tilt, 2)}
            row["heading"] = round(float(wrap(imu.heading() - h0)), 4)
            if ground_truth is not None:
                row.update(dict(zip(("x", "y", "z", "yaw"), np.round(ground_truth(), 4))))
            row.update({f"w_{n}": round(v, 4) for n, v in w.items()})
            row.update({f"cmd_{n}": round(v, 4) for n, v in sent.items()})
            res.rows.append(row)
            res.steps += 1
            deadline = t1 + (k + 1) * dt
            if clock.now() > deadline:
                res.overruns += 1
            clock.sleep_until(deadline)
    finally:
        bus.stop_wheels()
    if res.stopped != "completed":
        bus.set_torque(False)
    return res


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
    """Ramp to ``stand``, then run the policy for ``duration`` seconds (no operator steps: see rhw.bringup)."""
    res = RunResult()
    bus.read_positions()
    bus.set_torque(True, torque_limit)
    try:
        ramp(bus, imu, clock, stand, ctrl.dt, ramp_s)
        walk(bus, imu, clock, ctrl, duration, max_tilt_deg, ground_truth, res)
    except Exception as e:  # bus error, stale IMU, ...: make the robot limp, then report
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


@dataclass(frozen=True)
class Stress:
    """Disturbances for the gate's stress runs (rhw.terrain): rough floor relief and push kicks. ASSUMPTIONS
    (an indoor floor with thresholds and cables, a firm shove), larger than the trot handles reliably. The
    standard for a robot is ``standard_stress``: the floor is the same for every robot, the shove is scaled to
    its CoM height and support margin (rhw.terrain.standard_push)."""

    terrain_m: float = 0.025
    push_dv: float = 0.5


DEFAULT_STRESS = Stress()  # the floor and, for Q1, the shove: see standard_stress


def standard_stress(robot: Robot, build_dir: Path) -> tuple[Stress, dict]:
    """The gate's stress conditions for this robot, and the derivation of its push."""
    import mujoco

    from .terrain import standard_push

    info = standard_push(robot, mujoco.MjModel.from_xml_path(str(Path(build_dir) / "scene.xml")))
    return Stress(DEFAULT_STRESS.terrain_m, info["push_dv"]), info


def rehearse_once(
    robot: Robot,
    build_dir: Path,
    policy_json: str,
    seed: int,
    command_vx: float,
    duration: float,
    torque_limit: float | None = None,
    log_dir: Path | None = None,
    require_gate: bool = False,
    operator=None,
    stress: Stress | None = None,
    command_yaw: float = 0.0,
) -> dict:
    """The guided bring-up (rhw.bringup) on one emulated robot: hidden servo parameters, delay, mounting
    offsets and IMU errors; an emulated operator does the physical steps (jig, floor). It seats the robot on
    the jig within the jig's worst-case error per joint, so the policy walks with that calibration error. With ``stress``, the
    floor is rough and the operator shoves the robot while it walks."""
    from .bringup import EmulatedOperator, emulate_saved_calibration, guided_run, jig_seat_errors
    from .drivers import bno08x as bno
    from .drivers.emulator import EmulatedBno08x
    from .hw import open_session
    from .terrain import Pushes, rough_floor

    scene = "scene_rough.xml" if stress else "scene.xml"
    sess = open_session(robot, build_dir, emulate=True, seed=seed, keyframe="calib", scene=scene)
    if stress:
        rough_floor(sess.plant.m, np.random.default_rng(seed + 21), stress.terrain_m)
    seat = jig_seat_errors(
        robot
    )  # both seatings on the jig carry its tolerance: the walk runs mis-calibrated
    emulate_saved_calibration(sess, robot, seat, seed + 41)
    cfg = bno.ImuConfig.from_hardware_yaml(robot.meta["hardware"])
    dev = EmulatedBno08x(sess.plant, robot.root, mount=cfg.mount, seed=seed)
    imu = bno.Bno08x(dev, sess.clock, cfg.mount, cfg.rate_hz)  # the real driver, on the emulated I2C bytes
    imu.start()
    op = (operator or EmulatedOperator)(sess.plant)  # factory: plant -> operator
    if getattr(op, "seat_errors", False) is None:
        op.seat_errors, op.seat_seed = seat, seed + 43
    if stress and getattr(op, "pushes", False) is None:
        op.pushes, op.push_seed = Pushes(stress.push_dv), seed + 31
    tl = torque_limit if torque_limit is not None else robot.meta["hardware"]["safety"]["torque_limit"]

    def truth():  # position and heading: reports only
        return np.r_[sess.plant.base_position(robot.root), sess.plant.base_yaw(robot.root)]

    b = guided_run(
        robot,
        policy_json,
        sess.bus,
        imu,
        sess.clock,
        op,
        command_vx,
        duration,
        tl,
        require_gate,
        truth,
        command_yaw=command_yaw,
    )
    w = b.walk or RunResult(stopped=b.stopped)
    x0, x1 = b.x_walk or (truth(), truth())
    walked = w.steps * (PolicyController(robot, policy_json, command_vx, command_yaw).dt)
    yaws = np.unwrap([r["yaw"] for r in w.rows]) if len(w.rows) > 1 else np.zeros(2)
    summary = {
        "seed": seed,
        "stopped": "completed" if b.ok else b.stopped,
        "stage": b.stage,
        "steps": w.steps,
        "distance_x_m": round(float(x1[0] - x0[0]), 3),
        "mean_vx": round(float(x1[0] - x0[0]) / walked, 3) if walked else 0.0,
        "lateral_drift_m": round(float(x1[1] - x0[1]), 3),
        "max_tilt_deg": round(w.max_tilt_deg, 1),
        "torque_limit": tl,
        "command_vx": command_vx,
        "command_yaw": command_yaw,
        "mean_yaw_rate": round(float(yaws[-1] - yaws[0]) / walked, 3) if walked else 0.0,
        "stress": dataclasses.asdict(stress) if stress else None,
        "policy_params_match": PolicyController(robot, policy_json, command_vx, command_yaw).params_match,
        "imu_packets_dropped_walking": getattr(w, "imu_dropped", 0),
        "bringup": b.measured,
        "jig_seat_error_max_deg": round(float(np.degrees(max(seat.values()))), 2),
    }
    if log_dir is not None:
        write_log(Path(log_dir) / f"emulated_seed{seed}.csv", w.rows, {"source": "emulator", **summary})
    return summary


def rehearse_drive(
    robot: Robot,
    build_dir: Path,
    command: str,
    seed: int,
    duration: float,
    torque_limit: float | None = None,
    operator=None,
) -> dict:
    """``rhw.bringup.guided_drive`` on one emulated tracked robot (hidden servo gains, delay, IMU errors); an
    emulated operator puts it on the floor. Reports what it did against what the command asked for."""
    from .bringup import EmulatedOperator, guided_drive
    from .control import skid
    from .drivers import bno08x as bno
    from .drivers.emulator import EmulatedBno08x
    from .hw import open_session

    sess = open_session(robot, build_dir, emulate=True, seed=seed, keyframe="stand")
    cfg = bno.ImuConfig.from_hardware_yaml(robot.meta["hardware"])
    imu = bno.Bno08x(
        EmulatedBno08x(sess.plant, robot.root, mount=cfg.mount, seed=seed), sess.clock, cfg.mount, cfg.rate_hz
    )
    imu.start()
    op = (operator or EmulatedOperator)(sess.plant)
    tl = torque_limit if torque_limit is not None else robot.meta["hardware"]["safety"]["torque_limit"]

    def truth():
        return np.r_[sess.plant.base_position(robot.root), sess.plant.base_yaw(robot.root)]

    b = guided_drive(robot, sess.bus, imu, sess.clock, op, command, duration, tl, truth)
    w = b.walk or RunResult(stopped=b.stopped)
    x0, x1 = b.x_walk or (truth(), truth())
    c, s = np.cos(x0[3]), np.sin(x0[3])
    dx, dy = x1[0] - x0[0], x1[1] - x0[1]
    _, fv, fw = next(cm for cm in skid.COMMANDS if cm[0] == command)
    t = robot.meta["tracked"]
    yaw = float(np.unwrap([r["yaw"] for r in w.rows])[-1] - x0[3]) if w.rows else 0.0
    return {
        "seed": seed,
        "command": command,
        "stopped": "completed" if b.ok else b.stopped,
        "stage": b.stage,
        "steps": w.steps,
        "commanded_mps": round(fv * t["speed"], 3),
        "commanded_yaw_rate": round(fw * skid.spin_rate(robot), 3),
        "forward_m": round(float(c * dx + s * dy), 3),
        "lateral_m": round(float(-s * dx + c * dy), 3),
        "speed_mps": round(float(c * dx + s * dy) / duration, 3),
        "yaw_rate": round(yaw / duration, 3),
        "imu_heading_change_rad": round(float(np.unwrap([r["heading"] for r in w.rows])[-1]), 3)
        if w.rows
        else 0.0,
        "max_tilt_deg": round(w.max_tilt_deg, 1),
        "torque_limit": tl,
        "checks": b.checks,
        "bringup": b.measured,
    }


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
    baseline: bool = False,
    stress: Stress | None | str = "standard",
) -> dict:
    """``rehearse_once`` over several emulated robots; with ``baseline`` the zero policy (open-loop trot) too,
    on the flat floor and, unless ``stress`` is None, under the stress disturbances, and the gate.
    ``stress="standard"`` uses this robot's standard (``standard_stress``); the gate compares any other
    conditions with it."""

    standard, derivation = standard_stress(robot, build_dir)
    if stress == "standard":
        stress = standard
    log_dir = Path(build_dir) / "runs"
    runs = [
        rehearse_once(robot, build_dir, policy_json, s, command_vx, duration, torque_limit, log_dir)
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
        env = spec["env"]
        yaw_obs = tuple(env.get("command_yaw", (0.0, 0.0))) != (0.0, 0.0)
        obs_dim = 7 + int(yaw_obs) + 3 * n + 2 + int(env.get("observe_heading", False))
        zero = LinearPolicy.zeros(obs_dim, n).to_json(spec)
        b = [rehearse_once(robot, build_dir, zero, s, command_vx, duration, torque_limit) for s in seeds]
        out["open_loop_trot"] = _aggregate(b, command_vx)
        st = None
        if stress is not None:
            ps = [
                rehearse_once(
                    robot, build_dir, policy_json, s, command_vx, duration, torque_limit, stress=stress
                )
                for s in seeds
            ]
            bs = [
                rehearse_once(robot, build_dir, zero, s, command_vx, duration, torque_limit, stress=stress)
                for s in seeds
            ]
            st = out["stress"] = {
                "conditions": dataclasses.asdict(stress),
                "standard": {**dataclasses.asdict(standard), "push_derivation": derivation},
                "policy": _aggregate(ps, command_vx),
                "open_loop_trot": _aggregate(bs, command_vx),
            }
        tr = None
        if yaw_obs:  # a turning policy: turn left and right on the flat floor, against the turning trot
            wz = turn_command(env)
            cmds = [(s, wz if i % 2 == 0 else -wz) for i, s in enumerate(seeds)]
            pt = [
                rehearse_once(
                    robot, build_dir, policy_json, s, command_vx, duration, torque_limit, command_yaw=w
                )
                for s, w in cmds
            ]
            bt = [
                rehearse_once(robot, build_dir, zero, s, command_vx, duration, torque_limit, command_yaw=w)
                for s, w in cmds
            ]
            tr = out["turn"] = {
                "command_yaw": wz,
                "policy": _aggregate_turn(pt),
                "open_loop_trot": _aggregate_turn(bt),
            }
        out["gate"] = gate(out["policy"], out["open_loop_trot"], st, turn=tr, turning=yaw_obs)
    return out


TURN_GATE_FRACTION = 0.75  # the gate turns at this fraction of the largest trained yaw command


def turn_command(env: dict) -> float:
    """The gate's turn rate (rad/s) for a policy's training config."""
    lo, hi = env.get("command_yaw", (0.0, 0.0))
    return round(TURN_GATE_FRACTION * max(abs(lo), abs(hi)), 3)


def _aggregate_turn(runs: list[dict]) -> dict:
    err = np.array([r["mean_yaw_rate"] - r["command_yaw"] for r in runs])
    return {
        "completed": int(sum(r["stopped"] == "completed" for r in runs)),
        "runs": len(runs),
        "yaw_tracking_rmse": round(float(np.sqrt(np.mean(err**2))), 3),
    }


STRESS_MIN_COMPLETION = 0.8  # ASSUMPTION: share of stress runs a policy must finish


def gate(
    policy: dict, trot: dict, stress: dict | None = None, turn: dict | None = None, turning: bool = False
) -> dict:
    """A policy may go to hardware only if, on the emulated robots, it never does worse than the open-loop trot:
    it completes every run, tracks the commanded speed at least as well and drifts sideways no more; and under
    the stress disturbances (rough floor, shoves) it finishes most runs and at least as many as the trot.
    Without stress results, or with conditions milder than the robot's standard (``standard_stress``), the gate
    fails (``stress_tested``, ``stress_at_least_standard``). A turning policy (trained with yaw commands) must
    also complete every turn run and track the yaw rate at least as well as the turning trot (``turn``)."""
    checks = {
        "trained_on_current_design": policy["params_match"],
        "completes_all_runs": policy["completed"] == policy["runs"],
        "no_fewer_completions_than_trot": policy["completed"] >= trot["completed"],
        "tracks_speed_at_least_as_well": policy["vx_tracking_rmse"] <= trot["vx_tracking_rmse"],
        "drifts_no_more_than_trot": policy["lateral_drift_rms_m"] <= trot["lateral_drift_rms_m"],
        "stress_tested": stress is not None,
    }
    if stress is not None:
        sp, sb = stress["policy"], stress["open_loop_trot"]
        c, std = stress["conditions"], stress.get("standard") or dataclasses.asdict(DEFAULT_STRESS)
        checks["stress_at_least_standard"] = (
            c["terrain_m"] >= std["terrain_m"] - 1e-9 and c["push_dv"] >= std["push_dv"] - 1e-9
        )
        checks["stress_completes_most_runs"] = sp["completed"] >= STRESS_MIN_COMPLETION * sp["runs"]
        checks["stress_no_fewer_completions_than_trot"] = sp["completed"] >= sb["completed"]
    if turning:
        checks["turn_tested"] = turn is not None
        if turn is not None:
            tp, tb = turn["policy"], turn["open_loop_trot"]
            checks["turn_completes_all_runs"] = tp["completed"] == tp["runs"]
            checks["turn_tracks_yaw_at_least_as_well"] = tp["yaw_tracking_rmse"] <= tb["yaw_tracking_rmse"]
    return {"pass": all(checks.values()), **checks}
