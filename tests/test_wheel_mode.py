# SPDX-License-Identifier: Apache-2.0
"""Servo wheel mode (driver, emulator) and the C1 guided drive. Emulator only: nothing here is evidence about
hardware."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rhw.drivers import feetech as ft


def test_sign_magnitude_roundtrip():
    for v in (0, 1, -1, 1234, -3400, 0x7FFF, -0x7FFF):
        b = ft.sm16(v)
        assert ft.from_sm16(b[0] | (b[1] << 8)) == v
    assert ft.sm16(-50) == bytes([50, 0x80])  # BIT15 = negative, not two's complement
    with pytest.raises(ValueError):
        ft.sm16(0x8000)


def test_speed_conversion_and_register_clamp():
    j = ft.JointMap(1, sign=-1)
    assert j.to_steps(math.pi) == -ft.TICKS_PER_REV // 2
    assert j.from_steps(j.to_steps(1.0)) == pytest.approx(1.0, abs=2 * math.pi / ft.TICKS_PER_REV)
    assert ft.JointMap(1).to_steps(100.0) == ft.SPEED_MAX_STEPS


class FakePort:
    def __init__(self):
        self.sent = []

    def write(self, data):
        self.sent.append(bytes(data))
        return len(data)

    def read(self, n):
        return b""

    def reset_input_buffer(self):
        pass


def test_speed_clamp_rate_limit_and_stop():
    port = FakePort()
    joints = {"w": ft.JointMap(3), "k": ft.JointMap(4)}
    bus = ft.FeetechBus(port, joints, {"k": (-1, 1)}, max_step=0.5, wheels={"w": 2.0})
    with pytest.raises(ValueError):
        bus.write_positions({"w": 0.0})  # a wheel has no position goal
    with pytest.raises(ValueError):
        bus.write_speeds({"k": 1.0})  # a position joint has no speed goal
    assert bus.write_speeds({"w": 9.0})["w"] == pytest.approx(0.5)  # rate limited
    for _ in range(10):
        bus.write_speeds({"w": 9.0})
    assert bus.write_speeds({"w": 9.0})["w"] == pytest.approx(2.0)  # no-load speed
    assert port.sent[-1] == ft.sync_write(ft.ADDR_GOAL_SPEED, 2, {3: ft.sm16(joints["w"].to_steps(2.0))})
    bus.stop_wheels()  # not rate limited
    assert port.sent[-1] == ft.sync_write(ft.ADDR_GOAL_SPEED, 2, {3: ft.sm16(0)})
    assert bus.write_speeds({"w": -9.0})["w"] == pytest.approx(-0.5)


@pytest.fixture(scope="module")
def c1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_c1_wheels")
    run("c1", out_root=out, step=False, interference=False)
    return out / "c1"


@pytest.fixture(scope="module")
def c1():
    from rhw.catalog import load_catalog
    from rhw.robots import load_robot

    return load_robot("c1", None, None, load_catalog())


@pytest.mark.slow
def test_emulator_wheel_mode(c1, c1_build):
    from rhw.hw import open_session

    sess = open_session(c1, c1_build, emulate=True, seed=1, keyframe="stand")
    bus, clock = sess.bus, sess.clock
    assert set(bus.wheels) == {"drive_L", "drive_R"}
    sid = bus.joints["drive_L"].id
    assert bus.read_mode(sid) == ft.MODE_POSITION  # the factory default
    bus.set_torque(True, 0.6)
    bus.write_speeds({"drive_L": 0.4, "drive_R": 0.4})  # ignored: still in position mode
    clock.sleep_until(clock.now() + 0.3)
    assert abs(bus.read_speeds()["drive_L"]) < 0.2
    assert bus.set_wheel_mode() == {"drive_L": ft.MODE_WHEEL, "drive_R": ft.MODE_WHEEL}
    for _ in range(50):
        bus.write_speeds({"drive_L": 2.0, "drive_R": 2.0})
        clock.sleep_until(clock.now() + 0.02)
    w = bus.read_speeds()
    assert w["drive_L"] > 1.0 and w["drive_R"] > 1.0
    bus.stop_wheels()
    clock.sleep_until(clock.now() + 0.5)
    assert abs(bus.read_speeds()["drive_L"]) < 0.2
    # a servo that is not a wheel refuses wheel mode (C1 has only wheel servos: use an id that is not one)
    with pytest.raises(RuntimeError):
        sess.plant.set_mode(99, ft.MODE_WHEEL)


@pytest.mark.slow
@pytest.mark.parametrize("cmd", ["forward", "spin left"])
def test_guided_drive_follows_the_command(c1, c1_build, cmd):
    from rhw.runtime import rehearse_drive

    r = rehearse_drive(c1, c1_build, cmd, seed=3, duration=3.0)
    assert r["stopped"] == "completed", r
    assert all(r["checks"].values()), r["checks"]
    if cmd == "forward":
        assert r["speed_mps"] >= 0.5 * r["commanded_mps"]
        assert abs(r["yaw_rate"]) * 3.0 < math.radians(5)
    else:
        assert r["yaw_rate"] >= 0.5 * r["commanded_yaw_rate"]
        assert r["imu_heading_change_rad"] > 0
    assert r["max_tilt_deg"] < 30


@pytest.mark.slow
def test_declined_drive_leaves_torque_off(c1, c1_build):
    import functools

    from rhw.bringup import EmulatedOperator
    from rhw.runtime import rehearse_drive

    r = rehearse_drive(
        c1,
        c1_build,
        "forward",
        seed=0,
        duration=2.0,
        operator=functools.partial(EmulatedOperator, decline="drive"),
    )
    assert r["stopped"] != "completed" and r["stage"] == "drive"
    assert r["steps"] == 0 and abs(r["forward_m"]) < 0.01


def test_drive_refusals(tmp_path):
    from rhw.bringup import drive_checks
    from rhw.catalog import load_catalog
    from rhw.cli import main
    from rhw.robots import load_robot

    c1 = load_robot("c1", None, None, load_catalog())
    assert not drive_checks(c1, None)["report_present"]
    with pytest.raises(SystemExit, match="i-understand"):
        main(["drive", "c1"])  # hardware without the acknowledgement
    with pytest.raises(SystemExit, match="not a tracked robot"):
        main(["drive", "q1", "--emulate"])
    with pytest.raises(SystemExit, match="rhw drive"):
        main(["run", "c1", "missing.json", "--emulate"])
    np.testing.assert_equal(sorted(drive_checks(c1, None)), sorted(drive_checks(c1, {})))
