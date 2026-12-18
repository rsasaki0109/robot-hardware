# SPDX-License-Identifier: Apache-2.0
"""C1 tracked crawler: continuous/mimic joints in the exports, skid steering, drive checks, browser tables."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rhw.catalog import REPO_ROOT, load_catalog
from rhw.control.skid import COMMANDS, command, spin_rate, wheel_speeds
from rhw.robots import load_robot


@pytest.fixture(scope="module")
def c1():
    return load_robot("c1", None, None, load_catalog())


def test_only_the_sprockets_are_driven(c1):
    t = c1.meta["tracked"]
    driven = [j.name for j in c1.joints if j.actuator]
    assert driven == [t["left"], t["right"]]
    assert all(c1.joint(n).wheel for n in driven)
    for j in c1.joints:
        assert j.kind == "continuous"
        if not j.actuator:
            leader, ratio = j.mimic
            assert leader == (t["left"] if j.name.endswith("_L") else t["right"]) and ratio > 0


def test_skid_kinematics(c1):
    t = c1.meta["tracked"]
    w = wheel_speeds(c1, 0.1, 0.0)
    assert w[t["left"]] == pytest.approx(w[t["right"]]) == pytest.approx(0.1 / t["radius"])
    w = command(c1, "spin left")
    assert w[t["left"]] == pytest.approx(-w[t["right"]]) and w[t["right"]] > 0
    assert spin_rate(c1) == pytest.approx(t["speed"] / (t["track_width"] / 2))
    # a command past the servo speed keeps its curvature
    w = wheel_speeds(c1, 10.0, 5.0)
    assert max(abs(v) for v in w.values()) == pytest.approx(t["max_speed"])
    k = (10.0 - 5.0 * t["track_width"] / 2) / (10.0 + 5.0 * t["track_width"] / 2)
    assert w[t["left"]] / w[t["right"]] == pytest.approx(k)


@pytest.fixture(scope="module")
def c1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_c1")
    rep = run("c1", out_root=out, step=False, interference=False, ros2=True)
    return out / "c1", rep


@pytest.mark.slow
def test_exports_wheels_and_mimics(c1, c1_build):
    import xml.etree.ElementTree as ET

    from rhw.hw import wheel_limits

    out, _ = c1_build
    urdf = ET.parse(out / "c1.urdf").getroot()
    joints = {j.get("name"): j for j in urdf.iter("joint")}
    assert joints["drive_L"].get("type") == "continuous"
    assert joints["idler_L"].find("mimic").get("joint") == "drive_L"
    pkg = ET.parse(out / "ros2" / "c1_description" / "urdf" / "c1.urdf").getroot()
    ros2 = {j.get("name"): j for j in pkg.find("ros2_control").iter("joint")}
    assert set(ros2) == {"drive_L", "drive_R"}
    for wheel in ros2.values():
        assert [ci.get("name") for ci in wheel.findall("command_interface")] == ["velocity"]
        assert {si.get("name") for si in wheel.findall("state_interface")} == {"position", "velocity"}
    mjcf = ET.parse(out / "c1.xml").getroot()
    assert {v.get("joint") for v in mjcf.find("actuator").iter("velocity")} == {"drive_L", "drive_R"}
    eq = {e.get("joint1"): e.get("joint2") for e in mjcf.find("equality").iter("joint")}
    assert eq["road2_R"] == "drive_R" and len(eq) == len([j for j in c1.joints if j.mimic])
    # the wheel defaults live in their own class: one class with <position> and <velocity> would let the
    # velocity gains override every position servo of the robot
    vel = mjcf.find("actuator").findall("velocity")
    assert {v.get("class") for v in vel} == {"feetech_sts3215_12v_wheel"}
    assert all(p.get("class") == "feetech_sts3215_12v" for p in mjcf.find("actuator").findall("position"))
    launch = (out / "ros2" / "c1_description" / "launch" / "control.launch.py").read_text()
    assert 'CHOICES = ["mock", "feetech"]' in launch
    step = c1.meta["hardware"]["safety"]["max_goal_step"]
    assert f'"max_speed_step": {step}' in launch
    for name, limit in wheel_limits(c1).items():
        assert f'"wheel_limit.{name}": {limit}' in launch
    ctl = (out / "ros2" / "c1_description" / "config" / "controllers.yaml").read_text()
    assert "wheel_velocity_controller" in ctl and "velocity" in ctl


@pytest.mark.slow
def test_report_drives_and_passes(c1_build):
    out, rep = c1_build
    assert rep["summary"]["fail"] == 0
    status = {c["id"]: c["status"] for c in rep["checks"]}
    for k in ("straight", "spin", "step"):
        assert status[f"sim.drive.{k}"] == "pass"
    assert status["c1.wheel_gap"] == "pass" and status["c1.bay_fit"] == "pass"
    assert rep["metrics"]["dof"] == 2 and rep["metrics"]["drive_speed_mps"] > 0.05
    robot_json = json.loads((out / "robot.json").read_text())
    assert robot_json["kind"] == "crawler" and robot_json["label"].startswith("🚜")


@pytest.mark.slow
def test_websim_tables_are_the_skid_commands(c1, c1_build):
    out, _ = c1_build
    cfg = json.loads((out / "websim.json").read_text())
    assert "rhw.control.skid" in cfg["note"]
    assert cfg["joints"] == ["drive_L", "drive_R"] and cfg["vx_labels"] == [c[0] for c in COMMANDS]
    assert cfg["policies"] == [] and cfg["q_nominal"] == [0.0, 0.0]
    for i, (name, _, _) in enumerate(COMMANDS):
        w = command(c1, name)
        assert cfg["trot"][i] == [
            [pytest.approx(w["drive_L"], abs=1e-6), pytest.approx(w["drive_R"], abs=1e-6)]
        ]


NODE_SCRIPT = """
import loadMujoco from '{pkg}/mujoco.js';
import {{ readFileSync }} from 'fs';
import {{ loadSceneFiles, loadModel, WebSim }} from '{sim}';
const B = '{build}/';
const mj = await loadMujoco();
const files = await loadSceneFiles(async p => readFileSync(B + p, 'utf8'), async p => new Uint8Array(readFileSync(B + p)));
const cfg = JSON.parse(readFileSync(B + 'websim.json'));
const model = loadModel(mj, files);
const sim = new WebSim(mj, model, cfg, null);
sim.reset(0, 0);
for (let i = 0; i < {steps}; i++) sim.step();
console.log(JSON.stringify(Array.from(sim.d.qpos)));
"""


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_sim_matches_drive_test(c1, c1_build, tmp_path):
    """viewer/sim.js drives forward as drive_test("straight") does (settle, torque limit, speed ramp)."""
    from rhw.control.skid import drive_test

    steps = 60
    script = tmp_path / "crawler.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=c1_build[0].as_posix(),
            steps=steps,
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    r = drive_test(c1_build[0] / "scene.xml", c1, "straight", duration=steps * 0.02 - 1e-9)
    np.testing.assert_allclose(js, r["qpos"], atol=1e-5)


def test_runtime_refuses_the_crawler():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="rhw drive"):
        main(["run", "c1", "missing.json", "--emulate"])
