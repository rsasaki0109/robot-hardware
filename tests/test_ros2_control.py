# SPDX-License-Identifier: Apache-2.0
"""The ros2_control hardware plugin (integrations/ros2_control/rhw_feetech_hardware).

- Its protocol header (C++, no ROS) produces the same bytes and tick conversions as the Python driver.
- The generated description package selects it with the servo mapping and the bring-up safety limits.
- ``rhw hw emulate-bus`` serves the byte-level emulator on a pseudo-terminal.
- With ROS 2 installed (RHW_ROS2=1, a sourced workspace with the plugin and Q1/C1 descriptions built), the plugin
  runs against that emulator: it drives C1, stands Q1 up, stays read-only by default, and refuses without the
  acknowledgement or on a low battery. CI runs this in a ros:jazzy container. EMULATOR ONLY, UNVERIFIED.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from rhw.catalog import REPO_ROOT
from rhw.drivers import feetech as ft

PLUGIN = REPO_ROOT / "integrations" / "ros2_control" / "rhw_feetech_hardware"


@pytest.mark.skipif(not shutil.which("g++"), reason="needs g++")
def test_cpp_protocol_matches_python(tmp_path):
    exe = tmp_path / "pv"
    subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(PLUGIN / "include"),
         str(PLUGIN / "test" / "protocol_vectors.cpp"), "-o", str(exe)],
        check=True,
    )  # fmt: skip
    cpp = json.loads(subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout)
    assert cpp["ping"] == ft.packet(1, ft.PING).hex()
    assert cpp["read_pos"] == ft.packet(3, ft.READ, bytes([ft.ADDR_PRESENT_POSITION, 2])).hex()
    assert cpp["read_volt"] == ft.packet(12, ft.READ, bytes([ft.ADDR_PRESENT_VOLTAGE, 1])).hex()
    assert cpp["read_mode"] == ft.packet(1, ft.READ, bytes([ft.ADDR_MODE, 1])).hex()
    assert cpp["wheel_mode"] == ft.packet(1, ft.WRITE, bytes([ft.ADDR_MODE, ft.MODE_WHEEL])).hex()
    assert cpp["read_speed"] == ft.packet(2, ft.READ, bytes([ft.ADDR_PRESENT_SPEED, 2])).hex()
    speeds = {2: ft.sm16(-3400), 1: ft.sm16(1234)}
    assert cpp["sync_speed"] == ft.sync_write(ft.ADDR_GOAL_SPEED, 2, speeds).hex()
    for sign, w, steps, encoded, decoded in cpp["speeds"]:
        joint = ft.JointMap(1, sign, 0.3)
        assert joint.to_steps(w) == steps
        assert ft.sm16(steps).hex() == encoded
        raw = int.from_bytes(bytes.fromhex(encoded), "little")
        assert joint.from_steps(ft.from_sm16(raw)) == pytest.approx(decoded, abs=1e-15)
    goals = {2: ft.u16(2100), 1: ft.u16(2048), 3: ft.u16(4095)}
    assert cpp["sync_goal"] == ft.sync_write(ft.ADDR_GOAL_POSITION, 2, goals).hex()
    assert cpp["sync_torque"] == ft.sync_write(ft.ADDR_TORQUE_ENABLE, 1, {1: b"\x01", 2: b"\x01"}).hex()
    for sign, off, q, ticks in cpp["to_ticks"]:  # includes exact half ticks: both round half to even
        assert ft.JointMap(1, sign, off).to_ticks(q) == ticks, (sign, off, q)
    for t, q in cpp["from_ticks"]:
        assert math.isclose(ft.JointMap(1, -1, 0.3).from_ticks(t), q, rel_tol=0, abs_tol=1e-15)
    sid, err, params = ft.parse_status(bytes.fromhex("00ffff0304003408bc"))
    assert cpp["status"] == [sid, err, params.hex()] and cpp["bad_checksum_rejected"]
    wheel_bus = ft.FeetechBus(None, {}, {}, max_step=0.15, wheels={"w": 4.7})
    for (cmd, last), goal in zip(((8, 4.65), (-8, -4.65), (-3, 1)), cpp["wheel_clamp"], strict=True):
        wheel_bus._last_speed["w"] = last
        assert goal == pytest.approx(wheel_bus.safe_speeds({"w": cmd})["w"], abs=1e-15)
    bus = ft.FeetechBus(None, {}, {"j": (-0.5, 0.8)}, max_step=0.15)
    expect = []
    for q, last in ((1.0, 0.75), (1.0, 0.2), (-2.0, -0.45)):
        bus._last = {"j": last}
        expect.append(bus.safe_targets({"j": q})["j"])
    assert cpp["clamp"] == pytest.approx(expect, abs=1e-15)


def test_take_packets_keeps_partial_frames():
    from rhw.hw import _take_packets

    a, b = ft.packet(1, ft.PING), ft.packet(2, ft.READ, bytes([56, 2]))
    buf = bytearray(b"\x00\x13" + a + b[:5])
    assert _take_packets(buf) == [a] and bytes(buf) == b[:5]
    buf += b[5:]
    assert _take_packets(buf) == [b] and not buf
    buf = bytearray(b"\x01\x02\xff")
    assert _take_packets(buf) == [] and bytes(buf) == b"\xff"  # may start the next header


@pytest.mark.slow
def test_description_package_selects_the_plugin(tmp_path):
    import xml.etree.ElementTree as ET

    from rhw.bringup import battery_limits
    from rhw.export.ros2 import feetech_parameters
    from rhw.pipeline import run
    from rhw.robots import load_robot

    run("q1", out_root=tmp_path, step=False, sim=False, interference=False, ros2=True)
    pkg = tmp_path / "q1" / "ros2" / "q1_description"
    robot = load_robot("q1")
    hw = robot.meta["hardware"]
    root = ET.parse(pkg / "urdf" / "q1.urdf").getroot()
    rc = root.find("ros2_control")
    assert rc.find("hardware/plugin").text == "mock_components/GenericSystem"  # the default stays mock
    for je in rc.findall("joint"):
        p = {e.get("name"): e.text for e in je.findall("param")}
        servo = hw["joints"][je.get("name")]
        assert int(p["id"]) == servo["id"] and int(p["sign"]) == servo["sign"]
        assert float(p["offset"]) == servo["offset"]
        j = robot.joint(je.get("name"))
        ci = {e.get("name"): float(e.text) for e in je.find("command_interface").findall("param")}
        assert ci == {"min": pytest.approx(j.lower), "max": pytest.approx(j.upper)}
    params = feetech_parameters(robot)
    b = battery_limits(robot)
    assert params["battery_start_min_v"] == pytest.approx(b["start_min"])
    assert params["battery_walk_min_v"] == pytest.approx(b["walk_min"])
    assert params["max_goal_rate"] == pytest.approx(
        hw["safety"]["max_goal_step"] * 50
    )  # per command at 50 Hz
    assert params["torque_limit"] == hw["safety"]["torque_limit"]
    launch = (pkg / "launch" / "control.launch.py").read_text()
    compile(launch, "control.launch.py", "exec")
    assert '"enable_torque", default_value="false"' in launch
    assert '"i_understand_this_moves_hardware", default_value="false"' in launch
    assert "joint_trajectory_controller" in (pkg / "config" / "controllers.yaml").read_text()
    # robots without a servo bus (bench1 has one; a robot without hardware.yaml gets mock only)
    assert feetech_parameters(type("R", (), {"meta": {}})()) is None


@pytest.mark.slow
def test_emulated_bus_on_a_pty(tmp_path):
    """A program opening the pty talks to the emulated servos (here the Python driver, raw fd)."""
    from rhw.hw import open_session, serve_bus
    from rhw.pipeline import run
    from rhw.robots import load_robot

    run("q1", out_root=tmp_path, step=False, sim=False, interference=False, ros2=False)
    robot = load_robot("q1")
    sess = open_session(robot, tmp_path / "q1", emulate=True, keyframe="stand")
    link = tmp_path / "bus"
    out = {}
    th = threading.Thread(
        target=lambda: out.update(serve_bus(sess.plant, link, duration=3.0, log=lambda s: None))
    )
    th.start()
    while not link.exists():
        time.sleep(0.01)

    class Fd:
        def __init__(self, path):
            import tty

            self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
            tty.setraw(self.fd)

        def write(self, data):
            return os.write(self.fd, data)

        def read(self, n):
            import select

            buf = b""
            t_end = time.monotonic() + 0.2
            while len(buf) < n and select.select([self.fd], [], [], max(0, t_end - time.monotonic()))[0]:
                buf += os.read(self.fd, n - len(buf))
            return buf

        def reset_input_buffer(self):
            pass

    port = Fd(link)
    joints = sess.bus.joints
    bus = ft.FeetechBus(port, joints, sess.bus.limits)
    assert all(bus.ping(j.id) for j in joints.values())
    q = bus.read_positions()
    assert set(q) == set(joints) and all(abs(v) < 4 for v in q.values())
    th.join()
    os.close(port.fd)
    assert out["packets"] >= 2 * len(joints) and out["goal_writes"] == 0 and not out["torque_ever_on"]


ROS2 = os.environ.get("RHW_ROS2") == "1" and shutil.which("ros2")


@pytest.mark.slow
@pytest.mark.skipif(not ROS2, reason="needs ROS 2 with the plugin and Q1/C1 descriptions built (RHW_ROS2=1)")
@pytest.mark.parametrize(
    "robot,mode",
    [
        ("c1", []),
        ("c1", ["--read-only"]),
        ("q1", []),
        ("q1", ["--read-only"]),
        ("q1", ["--no-ack"]),
        ("q1", ["--soc", "0.02"]),
    ],
    ids=str,
)
def test_plugin_on_the_emulator(robot, mode):
    from rhw.control.skid import command
    from rhw.robots import load_robot

    model = load_robot(robot)
    pose = json.dumps(command(model, "forward") if robot == "c1" else model.poses["stand"])
    rhw = shutil.which("rhw")
    if not (REPO_ROOT / "build" / robot / "scene.xml").exists():
        subprocess.run([rhw, "build", robot, "--fast"], check=True)
    py = os.environ.get("RHW_ROS2_PYTHON", "/usr/bin/python3")
    r = subprocess.run(
        [py, str(REPO_ROOT / "integrations" / "ros2_control" / "test" / "emulator_stand.py"), "--robot", robot,
         "--pose", pose, "--rhw", rhw, "--out", str(REPO_ROOT / "build"), *mode],
        capture_output=True, text=True, timeout=240,
    )  # fmt: skip
    out = json.loads(r.stdout[r.stdout.index("{") :]) if "{" in r.stdout else {}
    assert r.returncode == 0 and out.get("pass"), r.stdout[-3000:] + r.stderr[-3000:]
    if robot == "c1" and not mode:
        assert out["forward_m"] > 0.1 and out["truth_torque_ever_on"]
        assert out["truth_goal_writes"] == 0 and not out["truth_torque_on_at_end"]
        assert out["goal_steps_at_disable"] == out["goal_steps"] == {"1": 0, "2": 0}
    elif not mode:
        assert out["max_joint_error_rad"] < 0.15 and out["truth_torque_ever_on"]
    else:
        assert out["goal_steps"] == {}
        assert out["truth_goal_writes"] == 0 and not out["truth_torque_ever_on"]


def test_plugin_sources_exist():
    for f in ("package.xml", "CMakeLists.txt", "rhw_feetech_hardware.xml", "src/feetech_system.cpp"):
        assert (PLUGIN / f).exists()
    assert "UNVERIFIED" in (PLUGIN / "src" / "feetech_system.cpp").read_text()
    assert Path(PLUGIN / "include" / "rhw_feetech_hardware" / "protocol.hpp").exists()
