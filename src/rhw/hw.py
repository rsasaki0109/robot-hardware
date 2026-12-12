# SPDX-License-Identifier: Apache-2.0
"""Hardware bring-up: scan, read, calibrate, bench logging. Works against real hardware or the emulator.

Safety: every motion goes through ``FeetechBus`` (joint-limit clamp + per-command rate limit) with the
torque limit from hardware.yaml. Real-hardware motion requires an explicit acknowledgement flag in the CLI.
STATUS: UNVERIFIED on hardware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .drivers import feetech as ft
from .sysid import PRIOR_UNCERTAINTY, Log, ServoParams


class WallClock:
    def now(self) -> float:
        return time.perf_counter()

    def sleep_until(self, t: float) -> None:
        ft.sleep_until(t)


@dataclass
class Session:
    bus: ft.FeetechBus
    clock: object
    emulated: bool
    plant: object | None = None


def hidden_truth(robot, seed: int = 0) -> tuple[ServoParams, dict[str, float]]:
    """Emulator ground truth: catalog guesses perturbed (unknown to the code under test), plus mounting
    offset errors that calibration must find."""
    rng = np.random.default_rng(seed)
    a = robot.joints[0].actuator
    from .catalog import load_catalog

    it = load_catalog()[a]
    u = PRIOR_UNCERTAINTY
    p = ServoParams(
        kp=it.get("sim.kp") * rng.uniform(*u["kp"]),
        damping=it.get("sim.damping") * rng.uniform(*u["damping"]),
        armature=it.get("sim.armature") * rng.uniform(*u["armature"]),
        frictionloss=it.get("sim.frictionloss") * rng.uniform(*u["frictionloss"]),
        delay=float(rng.choice([0.01, 0.02, 0.03])),
    )
    offsets = {j.name: float(rng.uniform(-0.15, 0.15)) for j in robot.joints}
    return p, offsets


def open_session(
    robot, build_dir: Path, emulate: bool, port: str | None = None, seed: int = 0, keyframe: str | None = None
) -> Session:
    hw = robot.meta["hardware"]
    joints, limits = ft.from_hardware_yaml(hw, robot)
    max_step = hw.get("safety", {}).get("max_goal_step", 0.15)
    if not emulate:
        bus = ft.FeetechBus.open(port or hw["port"], hw["baudrate"], joints, limits, max_step)
        return Session(bus, WallClock(), False)
    from .drivers.emulator import EmulatedPlant, EmulatedPort, SimClock

    truth, offset_err = hidden_truth(robot, seed)
    phys = {j.id: ft.JointMap(j.id, j.sign, j.offset + offset_err[n]) for n, j in joints.items()}
    names = {j.id: n for n, j in joints.items()}
    plant = EmulatedPlant(Path(build_dir) / "scene.xml", truth, phys, names, keyframe=keyframe)
    return Session(ft.FeetechBus(EmulatedPort(plant), joints, limits, max_step), SimClock(plant), True, plant)


def scan(bus: ft.FeetechBus, ids=range(1, 21)) -> list[int]:
    return [i for i in ids if bus.ping(i)]


def calibrate(bus: ft.FeetechBus, pose: dict[str, float]) -> dict[str, float]:
    """With the robot physically held in ``pose`` (torque off), compute new offsets per joint.

    from_ticks: q = offset + sign * (ticks - C) * k  ->  offset = q_pose - sign * (ticks - C) * k
    """
    new = {}
    k = 2 * np.pi / ft.TICKS_PER_REV
    for name, j in bus.joints.items():
        sid, err, params = ft.parse_status(
            bus._txrx(ft.packet(j.id, ft.READ, bytes([ft.ADDR_PRESENT_POSITION, 2])), 8)
        )
        ticks = params[0] | (params[1] << 8)
        new[name] = float(pose.get(name, 0.0) - j.sign * (ticks - ft.CENTER_TICK) * k)
    return new


def write_offsets(hw_path: Path, offsets: dict[str, float]) -> str:
    """Update offsets in hardware.yaml in place (keeps comments). Returns the new text."""
    import re

    text = Path(hw_path).read_text()
    for name, off in offsets.items():
        pat = re.compile(rf"^(\s*{re.escape(name)}:\s*\{{[^}}]*offset:\s*)(-?[0-9.eE+-]+)", re.M)
        text, n = pat.subn(lambda mt, off=off: f"{mt.group(1)}{off:.4f}", text)
        if n != 1:
            raise ValueError(f"could not update offset for {name}")
    Path(hw_path).write_text(text)
    return text


def run_excitation(
    sess: Session,
    joint: str,
    t: np.ndarray,
    q_cmd: np.ndarray,
    meta: dict,
    settle: float = 1.0,
    torque_limit: float = 0.8,
) -> Log:
    """Move to the first command, then stream the excitation, logging command and measurement."""
    bus, clock = sess.bus, sess.clock
    bus.read_positions()
    bus.set_torque(True, torque_limit)
    t0 = clock.now()
    # ramp to the start position (rate limited by the driver)
    while clock.now() - t0 < settle:
        bus.read_positions()
        bus.write_positions({joint: float(q_cmd[0])})
        clock.sleep_until(clock.now() + 0.02)
    t0 = clock.now()
    tc, qc, tm, qm = [], [], [], []
    for k in range(len(t)):
        clock.sleep_until(t0 + t[k])
        q = bus.read_positions()[joint]
        tm.append(clock.now() - t0)
        qm.append(q)
        sent = bus.write_positions({joint: float(q_cmd[k])})[joint]
        tc.append(clock.now() - t0)
        qc.append(sent)
    bus.set_torque(False)
    meta = {"source": "emulator" if sess.emulated else "hardware", "torque_limit": torque_limit, **meta}
    return Log(np.array(tc), np.array(qc), np.array(tm), np.array(qm), meta)
