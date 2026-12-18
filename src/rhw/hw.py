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


def emulated_battery(robot, seed: int, soc: float | None = None):
    """Hidden state of charge (60-100 %) of the robot's battery (electrical.yaml), or None if it has none."""
    from .catalog import load_catalog
    from .drivers.emulator import EmulatedBattery

    item = (robot.electrical or {}).get("battery")
    if not item:
        return None
    cat = load_catalog()
    b = cat[item]
    a = cat[robot.joints[0].actuator]
    if soc is None:
        soc = float(np.random.default_rng(seed + 11).uniform(0.6, 1.0))
    servo = {
        "idle_current": a.get("electrical.idle_current"),
        "stall_current": a.get("electrical.stall_current"),
        "stall_torque": a.get("performance.stall_torque"),
    }
    e = b.data["electrical"]
    return EmulatedBattery(e["cells"], e["voltage_max"], e["capacity_ah"], soc, servo, len(robot.joints))


def open_session(
    robot,
    build_dir: Path,
    emulate: bool,
    port: str | None = None,
    seed: int = 0,
    keyframe: str | None = None,
    scene: str = "scene.xml",
) -> Session:
    hw = robot.meta["hardware"]
    joints, limits = ft.from_hardware_yaml(hw, robot)
    max_step = hw.get("safety", {}).get("max_goal_step", 0.15)
    wheels = wheel_limits(robot)
    if not emulate:
        bus = ft.FeetechBus.open(port or hw["port"], hw["baudrate"], joints, limits, max_step, wheels)
        return Session(bus, WallClock(), False)
    from .drivers.emulator import EmulatedPlant, EmulatedPort, SimClock

    truth, offset_err = hidden_truth(robot, seed)
    phys = {j.id: ft.JointMap(j.id, j.sign, j.offset + offset_err[n]) for n, j in joints.items()}
    names = {j.id: n for n, j in joints.items()}
    # hidden speed-loop gain of wheel-mode servos, over the same range as the position gain
    kv_scale = float(np.random.default_rng(seed + 5).uniform(*PRIOR_UNCERTAINTY["kp"]))
    plant = EmulatedPlant(
        Path(build_dir) / scene, truth, phys, names, keyframe=keyframe, wheel_kv_scale=kv_scale
    )
    plant.battery = emulated_battery(robot, seed)
    bus = ft.FeetechBus(EmulatedPort(plant), joints, limits, max_step, wheels)
    return Session(bus, SimClock(plant), True, plant)


def wheel_limits(robot) -> dict[str, float]:
    """Wheel-mode joints and their speed limit (rad/s): the actuator's no-load speed (catalog)."""
    from .catalog import load_catalog

    wheels = [j for j in robot.joints if j.wheel]
    if not wheels:
        return {}
    cat = load_catalog()
    return {j.name: float(cat[j.actuator].get("performance.no_load_speed")) for j in wheels}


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


def imu_bench(imu, clock, duration: float, dt: float = 0.02) -> tuple[dict, list[dict]]:
    """Read a STATIONARY IMU (robot level on a table, or on the jig) for ``duration`` seconds.

    Reports what the bench can tell: the tilt the IMU reports for a level robot (mounting + fusion error),
    gyro bias and noise, and heading drift (deg/min, line fit). Read-only: no motion, no torque.
    """
    rows, t0 = [], clock.now()
    k = 0
    while clock.now() - t0 < duration:
        k += 1
        clock.sleep_until(t0 + k * dt)
        g, w = imu.read()
        rows.append({"t": round(clock.now() - t0, 4), "heading": imu.heading(), "g": g, "w": w})
    t = np.array([r["t"] for r in rows])
    h = np.unwrap([r["heading"] for r in rows])
    g = np.array([r["g"] for r in rows])
    w = np.array([r["w"] for r in rows])
    gm = g.mean(0)
    slope = float(np.polyfit(t, h, 1)[0]) if len(t) > 2 else 0.0
    summary = {
        "samples": len(rows),
        "duration_s": round(float(t[-1]) if len(t) else 0.0, 2),
        "gravity_base_mean": np.round(gm, 4).tolist(),
        # for a level robot: roll/pitch the IMU reports (should be ~0; a large value = mount or axis error)
        "level_roll_deg": round(float(np.degrees(np.arctan2(-gm[1], -gm[2]))), 2),
        "level_pitch_deg": round(float(np.degrees(np.arctan2(gm[0], np.hypot(gm[1], gm[2])))), 2),
        "gyro_bias_rad_s": np.round(w.mean(0), 4).tolist(),
        "gyro_sd_rad_s": np.round(w.std(0), 4).tolist(),
        "heading_drift_deg_per_min": round(float(np.degrees(slope) * 60), 3),
        "packets": imu.packets,
        "packets_dropped": imu.dropped,
        "accuracy_status": {hex(k): v for k, v in imu.status.items()},
    }
    flat = [
        {
            "t": r["t"],
            "heading": round(float(r["heading"]), 5),
            **{f"g{a}": round(float(v), 5) for a, v in zip("xyz", r["g"])},
            **{f"w{a}": round(float(v), 5) for a, v in zip("xyz", r["w"])},
        }
        for r in rows
    ]
    return summary, flat


def _take_packets(buf: bytearray) -> list[bytes]:
    """Complete bus packets at the front of ``buf`` (removed from it); a partial packet stays."""
    out = []
    while True:
        i = buf.find(b"\xff\xff")
        if i < 0:
            del buf[: max(0, len(buf) - 1)]  # keep a trailing 0xFF: it may start the next header
            return out
        del buf[:i]
        if len(buf) < 4 or len(buf) < 4 + buf[3]:
            return out
        end = 4 + buf[3]
        out.append(bytes(buf[:end]))
        del buf[:end]


def serve_bus(plant, link: Path, duration: float = 0.0, status_every: float = 0.5, log=print) -> dict:
    """Serve the byte-level bus emulator on a pseudo-terminal, in real time, so programs that open a serial
    port (the ros2_control plugin) can talk to the emulated robot. ``link`` becomes a symlink to the pty.
    Runs until ``duration`` seconds (0 = until interrupted). Returns ground truth for reports only."""
    import os
    import select
    import tty

    from .drivers.emulator import EmulatedPort

    port = EmulatedPort(plant)
    master, slave = os.openpty()
    tty.setraw(slave)
    link = Path(link)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.ttyname(slave))
    x0 = float(plant.base_position()[0])
    t0, sim0 = time.monotonic(), plant.time
    buf = bytearray()
    packets = goal_writes = 0
    torque_ever = False
    next_status = 0.0
    zs: list[float] = []
    zs_torque: list[float] = []  # base height while any servo holds torque
    try:
        while True:
            now = time.monotonic() - t0
            if duration and now >= duration:
                break
            plant.advance_to(sim0 + now)
            r, _, _ = select.select([master], [], [], 0.002)
            if r:
                buf += os.read(master, 4096)
                for pkt in _take_packets(buf):
                    port.write(pkt)
                    packets += 1
                    if (
                        pkt[4] in (ft.WRITE, ft.SYNC_WRITE)
                        and len(pkt) > 5
                        and pkt[5] == ft.ADDR_GOAL_POSITION
                    ):
                        goal_writes += 1
                    torque_ever |= any(plant.torque_on.values())
                    reply = port.read(4096)
                    if reply:
                        os.write(master, reply)
            if now >= next_status:
                z = float(plant.base_position()[2])
                zs.append(z)
                if any(plant.torque_on.values()):
                    zs_torque.append(z)
                log(
                    f"t={now:6.2f}s base_z={z:.3f} m torque={'on' if any(plant.torque_on.values()) else 'off'}"
                )
                next_status += status_every
    except KeyboardInterrupt:
        pass
    finally:
        link.unlink(missing_ok=True)
        os.close(master)
        os.close(slave)
    return {
        "emulated": True,
        "duration_s": round(time.monotonic() - t0, 2),
        "packets": packets,
        "goal_writes": goal_writes,
        "forward_m": float(plant.base_position()[0]) - x0,
        "goal_steps_at_disable": plant.speed_at_disable,
        "goal_steps": plant.speed_goal,
        "torque_ever_on": torque_ever,
        "base_z_m": [round(z, 4) for z in zs],
        "base_z_with_torque_m": [round(z, 4) for z in zs_torque],
        "torque_on": any(plant.torque_on.values()),
    }
