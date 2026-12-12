# SPDX-License-Identifier: Apache-2.0
"""End-to-end: CAD -> exports -> sim -> checks. Marked slow (~10-20 s)."""

import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

pytestmark = pytest.mark.slow


def test_report_has_no_failures(q1_build):
    _, rep = q1_build
    fails = [c for c in rep["checks"] if c["status"] == "fail"]
    assert rep["summary"]["ok"], fails
    assert rep["status"] == "UNVERIFIED"


def test_expected_files(q1_build):
    out, _ = q1_build
    for f in [
        "q1.urdf",
        "q1.xml",
        "scene.xml",
        "bom.csv",
        "bom.md",
        "bom.json",
        "robot.json",
        "report.json",
        "report.md",
        "electrical.mmd",
        "cad/assembly.step",
        "cad/chassis.step",
        "print/chassis.stl",
        "ros2/q1_description/package.xml",
        "ros2/q1_description/urdf/q1.urdf",
        "isaaclab_cfg.py",
        "assembly.md",
        "drawings/chassis.svg",
    ]:
        assert (out / f).exists(), f


def test_mjcf_and_urdf_agree(q1_build):
    out, rep = q1_build
    mj = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    ur = mujoco.MjModel.from_xml_path(str(out / "q1.urdf"))  # MuJoCo's URDF importer (root fixed to world)
    total = rep["metrics"]["total_mass_kg"]
    assert sum(mj.body_mass) == pytest.approx(total, rel=1e-4)
    non_root = total - rep["links"]["base"]["mass_kg"]
    assert sum(ur.body_mass) == pytest.approx(non_root, rel=1e-3)
    assert mj.nu == 12 and ur.njnt == 12


def test_urdf_loads_in_yourdfpy(q1_build):
    yourdfpy = pytest.importorskip("yourdfpy")
    out, _ = q1_build
    u = yourdfpy.URDF.load(str(out / "q1.urdf"), load_meshes=False, build_scene_graph=True)
    assert len(u.actuated_joint_names) == 12


def test_mujoco_fk_matches_model(q1_build):
    from rhw.control.leg3 import legs_from_robot
    from rhw.robots import load_robot

    out, _ = q1_build
    r = load_robot("q1")
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    mujoco.mj_kinematics(m, d)
    for name, leg in legs_from_robot(r).items():
        p = leg.fk([r.poses["stand"][j] for j in leg.joints])
        assert np.allclose(d.site(f"{name}_shank_foot").xpos, p, atol=1e-6)


def test_bom_consistent(q1_build):
    out, rep = q1_build
    bom = json.loads((out / "bom.json").read_text())
    assert sum(ln["total_usd"] for ln in bom["lines"]) == pytest.approx(bom["summary"]["total_usd"], abs=0.05)
    servo = next(ln for ln in bom["lines"] if ln["id"] == "feetech_sts3215_12v")
    assert servo["qty"] == 12
    assert 150 < bom["summary"]["total_usd"] < 1000


def test_exports_are_deterministic(q1_build, tmp_path):
    from rhw.pipeline import run

    out, _ = q1_build
    run("q1", out_root=tmp_path, step=False, sim=False, interference=False, ros2=False)
    for f in ("q1.urdf", "q1.xml", "robot.json", "bom.csv"):
        assert (tmp_path / "q1" / f).read_text() == (out / f).read_text(), f


def test_generated_files_marked(q1_build):
    out, _ = q1_build
    assert "GENERATED" in (out / "q1.urdf").read_text()
    root = ET.parse(out / "q1.xml").getroot()
    assert root.tag == "mujoco"


def test_actuator_variant_builds(tmp_path):
    from rhw.pipeline import run

    rep = run("q1", variant="xl430", out_root=tmp_path, step=False, sim=True, interference=True, ros2=False)
    assert rep["summary"]["ok"], [c for c in rep["checks"] if c["status"] == "fail"]
    bom = json.loads((tmp_path / "q1_xl430" / "bom.json").read_text())
    assert any(ln["id"] == "dynamixel_xl430_w250" and ln["qty"] == 12 for ln in bom["lines"])
