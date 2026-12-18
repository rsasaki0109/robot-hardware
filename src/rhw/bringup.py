# SPDX-License-Identifier: Apache-2.0
"""Guided bring-up: the operator-confirmed sequence that takes a robot from "torque off" to walking a policy.

One sequence for real hardware and for the emulator. Only the operator differs:
    ConsoleOperator   a person types "yes" after doing each physical step (real hardware)
    EmulatedOperator  performs the physical steps on the emulated plant (rehearsal, CI, the policy gate)

Steps, each refused unless its checks pass; any refusal or error leaves torque OFF:
    0 preflight   policy passed the emulator gate for this design, speed and duration (hardware); servos answer;
                  IMU reports; battery charged, servo voltages agree and are within the servo rating
    1 on_jig      robot seated on the calibration jig -> offsets from the jig must agree with hardware.yaml
                  within 2x the jig's worst-case angle error (catches a slipped horn or a badly seated robot)
    2 on_floor    robot on the floor, torque off -> upright-ish, still, joints inside their limits
                  (biped: on_floor_held, a person holds the trunk upright; the legs are limp)
    3 stand       torque on at the hardware.yaml limit, ramp to the stand pose, hold -> joints track, upright
                  (biped: still held, then `release`: the person lets go -> it stands on its own)
    4 walk        policy loop; tilt stop; low-battery stop (voltage read through the servos)
    5 finish      back to stand, operator supports the robot, torque off

Thresholds marked ASSUMPTION are engineering choices for a first run, not measured. STATUS: rehearsed on the
emulator only. UNVERIFIED on hardware: the first real run needs a person, the jig and the kill switch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .drivers import feetech as ft
from .runtime import PolicyController, RunResult, drive, ramp, tilt_deg, walk

FLOOR_MAX_TILT_DEG = 30.0  # ASSUMPTION: lying on its belly; more = on its side / upside down
STILL_GYRO_RAD_S = 0.1  # ASSUMPTION: |mean rate| over MEASURE_S, "nobody is moving it"
LIMIT_MARGIN_RAD = 0.1  # ASSUMPTION: a reading this far outside the joint range means a wrong offset
STAND_MAX_TILT_DEG = 15.0  # ASSUMPTION
STAND_MAX_JOINT_ERROR_RAD = 0.15  # ASSUMPTION, larger than the emulator's worst case (see tests)
# battery, read through the servos' voltage register (0.1 V resolution)
BATTERY_START_MIN_V_PER_CELL = 3.7  # ASSUMPTION: do not start a run on a pack below this (resting)
BATTERY_WALK_MIN_V_PER_CELL = 3.3  # ASSUMPTION: stop when the loaded voltage stays below this
BATTERY_LOW_READS = 3  # consecutive low readings before stopping (load sag is brief)
BATTERY_READ_EVERY = 25  # control steps between voltage reads while walking (one servo each time)
BATTERY_MAX_SPREAD_V = 0.5  # ASSUMPTION: servos disagree more than this = a bad power connection
SETTLE_MAX_S = 5.0  # ASSUMPTION: not at rest by then = someone is holding or moving it
MEASURE_S = 0.5
STILL_JOINT_RAD = 0.02  # ASSUMPTION: ~13 encoder ticks in MEASURE_S
RAMP_S = 2.0
HOLD_S = 1.0


class Operator(Protocol):
    def say(self, msg: str) -> None: ...
    def confirm(self, step: str, msg: str) -> bool: ...


class ConsoleOperator:
    """A person at the keyboard. Only the exact word "yes" continues."""

    def say(self, msg: str) -> None:
        print(msg, flush=True)

    def confirm(self, step: str, msg: str) -> bool:
        print(f"\n[{step}] {msg}", flush=True)
        try:
            return input('  type "yes" to continue, anything else stops: ').strip().lower() == "yes"
        except EOFError:
            return False


@dataclass
class EmulatedOperator:
    """Does what the instructions say, on the emulated plant. ``decline`` refuses at that step;
    ``misseat`` (joint -> rad) puts the robot on the jig with those joints off their seat. ``seat_errors``
    (joint -> rad, see ``jig_seat_errors``) seats it like a real jig would: every joint off the nominal pose by
    a random amount within the jig's worst-case error for it, so the calibration carries that error."""

    plant: object
    decline: str | None = None
    misseat: dict = field(default_factory=dict)
    seat_errors: dict | None = None
    seat_seed: int = 0
    transcript: list = field(default_factory=list)
    pushes: object = None  # rhw.terrain.Pushes: shoves the robot while it walks (stress test)
    push_seed: int = 0

    def say(self, msg: str) -> None:
        self.transcript.append(msg)

    def confirm(self, step: str, msg: str) -> bool:
        self.transcript.append(f"[{step}] {msg}")
        if step == self.decline:
            self.transcript.append("  -> declined")
            return False
        if step == "on_jig":
            self.plant.reset("calib")
            seat_on_jig(self.plant, self.seat_errors, self.seat_seed)
            for joint, d in self.misseat.items():
                self.plant.d.qpos[self.plant.m.jnt_qposadr[self.plant.m.joint(joint).id]] += d
        elif step == "on_floor":
            self.plant.reset("stand")  # put down on its feet, limp: it folds onto its belly during the settle
        elif step == "on_floor_held":  # biped: stood on its feet, the trunk held upright by hand
            plant = self.plant
            plant.reset("stand")
            q0 = plant.d.qpos[:7].copy()

            def hold():
                plant.d.qpos[:7] = q0
                plant.d.qvel[:6] = 0.0

            self._hold = hold
            plant.hooks.append(hold)
        elif step == "release" and getattr(self, "_hold", None) in self.plant.hooks:
            self.plant.hooks.remove(self._hold)
        elif step == "walk" and self.pushes is not None:
            import numpy as np

            p, plant = self.pushes, self.plant
            p.start(np.random.default_rng(self.push_seed), plant.time)
            plant.hooks.append(lambda: p.maybe_push(plant.d, plant.time))
        self.transcript.append("  -> yes")
        return True


@dataclass
class BringupResult:
    stage: str = "preflight"
    stopped: str = ""
    checks: dict = field(default_factory=dict)
    measured: dict = field(default_factory=dict)
    walk: RunResult | None = None
    offsets: dict = field(default_factory=dict)
    x_walk: tuple | None = None  # ground truth at walk start / end (emulator only)

    @property
    def ok(self) -> bool:
        return self.stopped == "completed"


def battery_limits(robot) -> dict | None:
    """Voltage limits from the robot's battery (electrical.yaml -> catalog) and actuator rating."""
    from .catalog import load_catalog

    item = (robot.electrical or {}).get("battery")
    if not item:
        return None
    cat = load_catalog()
    cells = cat[item].data["electrical"]["cells"]
    return {
        "cells": cells,
        "start_min": BATTERY_START_MIN_V_PER_CELL * cells,
        "walk_min": BATTERY_WALK_MIN_V_PER_CELL * cells,
        "servo_max": cat[robot.joints[0].actuator].get("electrical.voltage_max"),
    }


class BatteryMonitor:
    """Reads one servo's voltage every BATTERY_READ_EVERY steps (rotating), returns a stop reason when the
    voltage stays below the walking minimum for BATTERY_LOW_READS readings."""

    def __init__(self, bus, walk_min: float):
        self.bus, self.walk_min = bus, walk_min
        self.ids = [j.id for j in bus.joints.values()]
        self.low = 0
        self.readings: list[float] = []

    def __call__(self, k: int) -> str | None:
        if k % BATTERY_READ_EVERY:
            return None
        v = self.bus.read_voltage(self.ids[(k // BATTERY_READ_EVERY) % len(self.ids)])
        self.readings.append(v)
        self.low = self.low + 1 if v < self.walk_min else 0
        if self.low >= BATTERY_LOW_READS:
            return f"battery {v:.1f} V < {self.walk_min:.1f} V"
        return None


class _Stop(Exception):
    pass


def jig_seat_errors(robot) -> dict[str, float]:
    """Per-joint worst-case angle error (rad) of the robot's calibration jig (checks.fixture_angle_errors)."""
    from .checks import fixture_angle_errors

    fx = [f for f in robot.fixtures if "calib" in f.name]
    if not fx:
        raise ValueError(f"{robot.name} has no calibration fixture")
    return fixture_angle_errors(robot, fx[0])["joints"]


def seat_on_jig(plant, seat_errors: dict | None, seed: int) -> None:
    """Emulator: the robot sits on the jig with each joint off the nominal pose, uniform within its bound."""
    if not seat_errors:
        return
    rng = np.random.default_rng(seed)
    for joint, b in sorted(seat_errors.items()):
        plant.d.qpos[plant.m.jnt_qposadr[plant.m.joint(joint).id]] += rng.uniform(-b, b)


def jig_tolerance(robot) -> float:
    """Two seatings on the jig may differ by twice its worst-case angle error."""
    fx = [f for f in robot.fixtures if "calib" in f.name]
    if not fx:
        raise ValueError(f"{robot.name} has no calibration fixture")
    return 2.0 * fx[0].max_angle_error


def _at_least_fixed_stress(conditions: dict | None) -> bool:
    from .runtime import DEFAULT_STRESS

    if not conditions:
        return False
    return (
        conditions["terrain_m"] >= DEFAULT_STRESS.terrain_m - 1e-9
        and conditions["push_dv"] >= DEFAULT_STRESS.push_dv - 1e-9
    )


def check_gate(spec: dict, robot, command_vx: float, duration: float, command_yaw: float = 0.0) -> dict:
    """A policy may move hardware only within what passed the emulator gate."""
    from .rl.policy import design_digest

    g = spec.get("gate") or {}
    checks = {
        "gate_recorded_and_passed": bool(g.get("pass")),
        "gate_stress_tested": bool(
            g.get("stress_tested")
        ),  # gates recorded before the stress runs do not count
        # gates recorded before the per-robot standard: the fixed conditions of that time count
        "gate_stress_at_least_standard": bool(
            g.get(
                "stress_at_least_standard", _at_least_fixed_stress((g.get("stress") or {}).get("conditions"))
            )
        ),
        "trained_on_current_design": spec.get("design_digest") == design_digest(robot),
        "same_command_as_gate": g.get("command_vx") is not None and abs(command_vx - g["command_vx"]) < 1e-9,
        "no_longer_than_gate": g.get("duration_s") is not None and duration <= g["duration_s"] + 1e-9,
        # turning only as fast as the gate's turn runs (which a straight-walking policy never had)
        "turn_within_gate": abs(command_yaw) <= abs(g.get("turn_yaw", 0.0)) + 1e-9,
    }
    return checks


def guided_run(
    robot,
    policy_json: str,
    bus: ft.FeetechBus,
    imu,
    clock,
    operator: Operator,
    command_vx: float,
    duration: float,
    torque_limit: float,
    require_gate: bool = True,
    ground_truth=None,
    command_yaw: float = 0.0,
) -> BringupResult:
    res = BringupResult()
    ctrl = PolicyController(robot, policy_json, command_vx, command_yaw)
    stand = robot.poses["stand"]
    biped = bool(robot.meta.get("biped"))

    def need(cond: bool, name: str, detail: str = "") -> None:
        res.checks[name] = bool(cond)
        if not cond:
            raise _Stop(f"{res.stage}: {name} failed{': ' + detail if detail else ''}")

    def ask(step: str, msg: str) -> None:
        res.stage = step
        if not operator.confirm(step, msg):
            raise _Stop(f"{step}: operator stopped")
        imu.drain()  # whatever queued up while the person was busy is old

    def settle(wait_s: float, window_s: float) -> tuple[float, float]:
        """Wait (e.g. while the robot folds down), then measure: max tilt and |mean gyro| over the window
        (the mean: gyro noise is ~0.05 rad/s per sample, a single-sample maximum would trip on noise)."""
        t0, gmax, ws = clock.now(), 0.0, []
        while clock.now() - t0 < wait_s + window_s:
            clock.sleep_until(clock.now() + ctrl.dt)
            g, w = imu.read()
            if clock.now() - t0 >= wait_s:
                gmax = max(gmax, tilt_deg(g))
                ws.append(w)
        return gmax, float(np.linalg.norm(np.mean(ws, axis=0)))

    bus.set_torque(False)  # the safe state, whatever the servos were doing before
    try:
        # 0 preflight: nothing moves
        if require_gate:
            for k, v in check_gate(ctrl.spec, robot, command_vx, duration, command_yaw).items():
                need(v, k, "run the emulator gate (rhw run --emulate --seeds 10 --baseline --record)")
        missing = [n for n, j in bus.joints.items() if not bus.ping(j.id)]
        need(not missing, "servos_answer", f"no reply from {missing}")
        imu.read()
        res.checks["imu_reports"] = True
        lim = battery_limits(robot)
        monitor = None
        if lim:
            v = bus.read_voltages()
            lo, hi = min(v.values()), max(v.values())
            res.measured.update(battery_v_min=lo, battery_v_max=hi)
            need(hi - lo <= BATTERY_MAX_SPREAD_V, "servo_voltages_agree", f"{lo:.1f}..{hi:.1f} V")
            need(
                lo >= lim["start_min"],
                "battery_charged",
                f"{lo:.1f} V < {lim['start_min']:.1f} V: charge the battery",
            )
            need(
                hi <= lim["servo_max"] + 0.1,
                "voltage_within_servo_rating",
                f"{hi:.1f} V > {lim['servo_max']:.1f} V (catalog)",
            )
            monitor = BatteryMonitor(bus, lim["walk_min"])

        # 1 jig
        ask(
            "on_jig",
            "Torque is OFF. Seat the robot on the calibration jig (pin in the belly slot, feet in the cups).",
        )
        from .hw import calibrate

        new = calibrate(bus, robot.poses["calib"])
        tol = jig_tolerance(robot)
        dev = {n: new[n] - j.offset for n, j in bus.joints.items()}
        bad = {n: round(float(np.degrees(d)), 1) for n, d in dev.items() if abs(d) > tol}
        res.measured["jig_offset_change_deg"] = round(float(np.degrees(max(map(abs, dev.values())))), 2)
        need(
            not bad,
            "jig_agrees_with_hardware_yaml",
            f"deg {bad} > {np.degrees(tol):.1f}: robot not seated, a horn slipped, or hardware.yaml is not "
            "calibrated yet (rhw hw calibrate <robot> --pose calib --write)",
        )
        bus.joints = {n: ft.JointMap(j.id, j.sign, new[n]) for n, j in bus.joints.items()}
        res.offsets = {n: round(float(v), 5) for n, v in new.items()}

        # 2 floor
        if biped:  # a limp humanoid cannot stand: a person holds the trunk until it stands on its own
            ask(
                "on_floor_held",
                "Lift the robot off the jig and stand it on the floor on its feet, holding the trunk upright with "
                "both hands (the legs are limp). Keep holding until you are asked to let go. Clear 2 m ahead. "
                "Keep the battery switch within reach.",
            )
        else:
            ask(
                "on_floor",
                "Lift the robot off the jig and put it on the floor on its feet; it will fold down. Clear 2 m "
                "ahead. Keep the battery switch within reach.",
            )
        t_floor = clock.now()
        while True:  # it folds down after being put on the floor: wait until body and joints are at rest
            qa = bus.read_positions()
            tilt, rate = settle(0.0, MEASURE_S)
            qb = bus.read_positions()
            moving = max(abs(qb[n] - qa[n]) for n in qa)
            if (
                rate < STILL_GYRO_RAD_S and moving < STILL_JOINT_RAD
            ) or clock.now() - t_floor >= SETTLE_MAX_S:
                break
        need(moving < STILL_JOINT_RAD, "floor_joints_at_rest", f"moved {moving:.3f} rad in {MEASURE_S} s")
        res.measured.update(
            floor_tilt_deg=round(tilt, 1),
            floor_gyro_rad_s=round(rate, 3),
            floor_settle_s=round(clock.now() - t_floor, 2),
            floor_joint_motion_rad=round(moving, 4),
        )
        need(tilt < FLOOR_MAX_TILT_DEG, "floor_upright", f"tilt {tilt:.0f} deg")
        need(rate < STILL_GYRO_RAD_S, "floor_still", f"{rate:.2f} rad/s")
        q = bus.read_positions()
        out = [
            n
            for n in q
            if not (
                robot.joint(n).lower - LIMIT_MARGIN_RAD <= q[n] <= robot.joint(n).upper + LIMIT_MARGIN_RAD
            )
        ]
        need(not out, "joints_inside_limits", f"{out}")

        # 3 stand
        ask(
            "stand",
            f"Torque ON at {torque_limit:.0%} of stall; the robot stands up over {RAMP_S:.0f} s. "
            + ("Keep holding the trunk, fingers clear of the joints." if biped else "Hands clear."),
        )
        bus.set_torque(True, torque_limit)
        ramp(bus, imu, clock, stand, ctrl.dt, RAMP_S)
        tilt, _ = settle(0.0, HOLD_S)
        q = bus.read_positions()
        err = max(abs(q[n] - stand[n]) for n in q)
        res.measured.update(stand_joint_error_rad=round(err, 3), stand_tilt_deg=round(tilt, 1))
        need(err < STAND_MAX_JOINT_ERROR_RAD, "stand_tracks", f"max joint error {err:.2f} rad")
        need(tilt < STAND_MAX_TILT_DEG, "stand_upright", f"tilt {tilt:.0f} deg")
        if biped:
            ask("release", "Let go slowly and keep your hands close: it must stand on its own.")
            tilt, rate = settle(0.0, HOLD_S)
            res.measured.update(release_tilt_deg=round(tilt, 1), release_gyro_rad_s=round(rate, 3))
            need(tilt < STAND_MAX_TILT_DEG, "stands_unsupported", f"tilt {tilt:.0f} deg")

        # 4 walk
        turn = f", turning at {command_yaw:+.2f} rad/s" if command_yaw else ""
        ask(
            "walk",
            f"Walk {duration:.0f} s at {command_vx:.2f} m/s{turn}. It stops itself above 45 deg of tilt.",
        )
        x0 = ground_truth() if ground_truth else None
        dropped0 = imu.dropped
        res.walk = walk(bus, imu, clock, ctrl, duration, ground_truth=ground_truth, monitor=monitor)
        if monitor is not None and monitor.readings:
            res.measured["battery_v_walking_min"] = min(monitor.readings)
        res.walk.imu_dropped = imu.dropped - dropped0
        if ground_truth:
            res.x_walk = (tuple(x0), tuple(ground_truth()))
        if res.walk.stopped != "completed":
            raise _Stop(f"walk: {res.walk.stopped}")

        # 5 finish
        ramp(bus, imu, clock, stand, ctrl.dt, 1.0)
        res.stage = "finish"
        operator.confirm("finish", "Hold the robot by the body: torque goes OFF now (whatever you answer).")
        bus.set_torque(False)
        res.stopped = "completed"
    except _Stop as e:
        bus.set_torque(False)
        res.stopped = f"{e}: torque disabled"
    except KeyboardInterrupt:
        bus.set_torque(False)
        res.stopped = f"{res.stage}: interrupted by the operator: torque disabled"
    except Exception as e:  # bus or IMU error
        bus.set_torque(False)
        res.stopped = f"{res.stage}: error: {e}: torque disabled"
    operator.say(f"bring-up ended at '{res.stage}': {res.stopped}")
    return res


DRIVE_MAX_TILT_DEG = 30.0  # ASSUMPTION: a tracked robot tipping this far is climbing something it should not
DRIVE_MAX_S = 10.0  # ASSUMPTION: the longest drive a person confirms at once
DRIVE_DT = 0.02  # s, command period (as the checks' drive_test)
WHEEL_STOP_S = 0.5


def drive_checks(robot, report: dict | None) -> dict:
    """Hardware drives only a design whose drive checks passed in simulation (there is no learned policy to
    gate: the commands are the skid-steering ones that `sim.drive.*` verify). ``report``: build/<r>/report.json."""
    status = {c["id"]: c["status"] for c in (report or {}).get("checks", [])}
    drive = {k: v for k, v in status.items() if k.startswith("sim.drive.")}
    return {
        "report_present": report is not None,
        "report_is_this_design": bool(report) and report.get("robot") == robot.name,
        "report_ok": bool(report) and bool(report.get("summary", {}).get("ok")),
        "sim_drive_checks_pass": bool(drive) and all(v == "pass" for v in drive.values()),
    }


def guided_drive(
    robot,
    bus: ft.FeetechBus,
    imu,
    clock,
    operator: Operator,
    command: str,
    duration: float,
    torque_limit: float,
    ground_truth=None,
) -> BringupResult:
    """Guided bring-up of a tracked robot (``meta.tracked``): its sprocket servos run in wheel mode.

    0 preflight  servos answer; IMU reports; battery; the wheel servos (only those) put in wheel mode at speed 0
                 and read back
    1 on_floor   on the floor on its tracks, torque off -> level, still
    2 drive      torque on at the hardware.yaml limit; one skid-steering command (rhw.control.skid.COMMANDS) for
                 at most DRIVE_MAX_S; tilt stop; low-battery stop
    3 finish     wheels to 0, torque off
    No jig: a wheel needs no zero."""
    from .control import skid

    res = BringupResult()
    names = [c[0] for c in skid.COMMANDS]
    if command not in names:
        raise ValueError(f"command {command!r}: one of {names}")
    target = skid.command(robot, command)

    def need(cond: bool, name: str, detail: str = "") -> None:
        res.checks[name] = bool(cond)
        if not cond:
            raise _Stop(f"{res.stage}: {name} failed{': ' + detail if detail else ''}")

    def ask(step: str, msg: str) -> None:
        res.stage = step
        if not operator.confirm(step, msg):
            raise _Stop(f"{step}: operator stopped")
        imu.drain()

    def settle(window_s: float) -> tuple[float, float]:
        t0, gmax, ws = clock.now(), 0.0, []
        while clock.now() - t0 < window_s:
            clock.sleep_until(clock.now() + DRIVE_DT)
            g, w = imu.read()
            gmax = max(gmax, tilt_deg(g))
            ws.append(w)
        return gmax, float(np.linalg.norm(np.mean(ws, axis=0)))

    bus.set_torque(False)
    try:
        need(duration <= DRIVE_MAX_S + 1e-9, "duration_within_limit", f"{duration} s > {DRIVE_MAX_S} s")
        missing = [n for n, j in bus.joints.items() if not bus.ping(j.id)]
        need(not missing, "servos_answer", f"no reply from {missing}")
        imu.read()
        res.checks["imu_reports"] = True
        lim = battery_limits(robot)
        monitor = None
        if lim:
            v = bus.read_voltages()
            lo, hi = min(v.values()), max(v.values())
            res.measured.update(battery_v_min=lo, battery_v_max=hi)
            need(hi - lo <= BATTERY_MAX_SPREAD_V, "servo_voltages_agree", f"{lo:.1f}..{hi:.1f} V")
            need(lo >= lim["start_min"], "battery_charged", f"{lo:.1f} V < {lim['start_min']:.1f} V")
            need(hi <= lim["servo_max"] + 0.1, "voltage_within_servo_rating", f"{hi:.1f} V")
            monitor = BatteryMonitor(bus, lim["walk_min"])
        need(set(bus.wheels) == set(target), "wheels_are_the_sprockets", f"{sorted(bus.wheels)}")
        modes = bus.set_wheel_mode()
        need(all(m == ft.MODE_WHEEL for m in modes.values()), "wheel_mode", f"{modes}")

        ask(
            "on_floor",
            "Torque is OFF. Put the robot on the floor on its tracks, on a flat open area: clear 2 m around it. "
            "Keep the battery switch within reach.",
        )
        tilt, rate = settle(MEASURE_S)
        res.measured.update(floor_tilt_deg=round(tilt, 1), floor_gyro_rad_s=round(rate, 3))
        need(tilt < STAND_MAX_TILT_DEG, "floor_level", f"tilt {tilt:.0f} deg")
        need(rate < STILL_GYRO_RAD_S, "floor_still", f"{rate:.2f} rad/s")

        speeds = ", ".join(f"{n} {w:+.1f} rad/s" for n, w in target.items())
        ask(
            "drive",
            f"Torque ON at {torque_limit:.0%} of stall; it drives '{command}' for {duration:.0f} s ({speeds}). "
            f"It stops itself above {DRIVE_MAX_TILT_DEG:.0f} deg of tilt. Hands clear of the tracks.",
        )
        bus.set_torque(True, torque_limit)
        x0 = ground_truth() if ground_truth else None
        res.walk = drive(
            bus, imu, clock, target, duration, DRIVE_DT, DRIVE_MAX_TILT_DEG, ground_truth, monitor=monitor
        )
        if monitor is not None and monitor.readings:
            res.measured["battery_v_walking_min"] = min(monitor.readings)
        if ground_truth:
            res.x_walk = (tuple(x0), tuple(ground_truth()))
        if res.walk.stopped != "completed":
            raise _Stop(f"drive: {res.walk.stopped}")

        res.stage = "finish"
        clock.sleep_until(clock.now() + WHEEL_STOP_S)  # wheels at 0 (drive stopped them): let it come to rest
        operator.confirm("finish", "Torque goes OFF now (whatever you answer).")
        bus.set_torque(False)
        res.stopped = "completed"
    except _Stop as e:
        bus.stop_wheels()
        bus.set_torque(False)
        res.stopped = f"{e}: torque disabled"
    except KeyboardInterrupt:
        bus.stop_wheels()
        bus.set_torque(False)
        res.stopped = f"{res.stage}: interrupted by the operator: torque disabled"
    except Exception as e:  # bus or IMU error
        try:
            bus.stop_wheels()
        finally:
            bus.set_torque(False)
        res.stopped = f"{res.stage}: error: {e}: torque disabled"
    operator.say(f"bring-up ended at '{res.stage}': {res.stopped}")
    return res


def emulate_saved_calibration(sess, robot, seat_errors: dict | None = None, seed: int = 0) -> None:
    """Emulator stand-in for an earlier `rhw hw calibrate <robot> --pose calib --write`: the session's
    hardware.yaml offsets become the jig calibration (in memory only), with ``seat_errors`` as in
    ``EmulatedOperator``."""
    from .hw import calibrate

    sess.plant.reset("calib")
    seat_on_jig(sess.plant, seat_errors, seed)
    new = calibrate(sess.bus, robot.poses["calib"])
    sess.bus.joints = {n: ft.JointMap(j.id, j.sign, new[n]) for n, j in sess.bus.joints.items()}
