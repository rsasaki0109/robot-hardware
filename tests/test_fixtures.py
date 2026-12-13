# SPDX-License-Identifier: Apache-2.0
"""Fixtures (tooling): calibration jig checks, error model and separation from the robot's BOM."""

import dataclasses
import json

import numpy as np
import pytest

from rhw.catalog import load_catalog
from rhw.checks import fixture_angle_errors
from rhw.robots import load_robot


@pytest.fixture(scope="module")
def q1():
    return load_robot("q1", None, None, load_catalog())


def test_q1_has_calibration_jig(q1):
    fx = q1.fixtures[0]
    assert fx.pose == "calib" and len(fx.locators) == 4
    q1.validate()


def test_angle_error_scales_with_tolerance(q1):
    fx = q1.fixtures[0]
    e1 = fixture_angle_errors(q1, fx)
    assert not e1["unconstrained"]
    tight = dataclasses.replace(
        fx,
        locators=[dataclasses.replace(lc, tol_mm=lc.tol_mm / 2) for lc in fx.locators],
        base_tol_mm=fx.base_tol_mm / 2,
        base_yaw_tol=fx.base_yaw_tol / 2,
    )
    e2 = fixture_angle_errors(q1, tight)
    for n, v in e1["joints"].items():
        assert v > 0
        assert e2["joints"][n] == pytest.approx(v / 2, rel=1e-3)


def test_singular_pose_is_reported_unconstrained(q1):
    """Straight legs (zero pose): pitch and knee move the foot in the same direction, so holding the foot
    cannot determine them. A jig designed for that pose must fail."""
    fx = dataclasses.replace(q1.fixtures[0], pose="zero")
    e = fixture_angle_errors(q1, fx)
    assert {"FL_pitch", "FL_knee"} <= set(e["unconstrained"])


@pytest.mark.slow
def test_jig_checks_pass_and_tooling_is_separate(q1_build):
    out, report = q1_build
    st = {c["id"]: c["status"] for c in report["checks"]}
    for k in ("clearance", "insertion", "angle_error"):
        assert st[f"fixture.calib_jig.{k}"] == "pass"
    assert st["print.calib_jig_half.bed"] == "pass"
    bom = json.loads((out / "bom.json").read_text())
    assert bom["tooling"] and bom["summary"]["tooling_usd"] > 0
    assert all(not ln["kind"].startswith("tool") for ln in bom["lines"])
    assert sum(ln["total_usd"] for ln in bom["lines"]) == pytest.approx(bom["summary"]["total_usd"], abs=0.05)
    assert (out / "print" / "calib_jig_half.stl").exists()
    assert (out / "drawings" / "calib_jig_half.svg").exists()
    viewer = json.loads((out / "robot.json").read_text())
    assert viewer["fixtures"][0]["pose"] == "calib"
    assert "calib" in (out / "assembly.md").read_text()


@pytest.mark.slow
def test_undersized_socket_fails(tmp_path):
    from rhw.pipeline import run

    rep = run(
        "q1", overrides={"calib.foot_clearance": -1.0}, out_root=tmp_path, step=False, sim=False, ros2=False
    )
    st = {c["id"]: c["status"] for c in rep["checks"]}
    assert st["fixture.calib_jig.clearance"] == "fail"
    assert st["fixture.calib_jig.insertion"] == "fail"
    assert not rep["summary"]["ok"]
    assert np.isfinite(rep["metrics"]["cost_usd"])


@pytest.fixture(scope="module")
def hm1():
    return load_robot("hm1", None, None, load_catalog())


def test_base_error_is_one_rigid_motion(q1):
    """A base translation moves every located site the same way: the leg joints absorb it together, so the
    bound is the rigid-body worst case, not a per-site sum (which over-estimated Q1's error)."""
    fx = dataclasses.replace(
        q1.fixtures[0], locators=[dataclasses.replace(lc, tol_mm=0.0) for lc in q1.fixtures[0].locators]
    )
    only_x = dataclasses.replace(fx, base_tol_mm=1.0, base_yaw_tol=0.0, base_tilt_tol=0.0, base_z_tol_mm=0.0)
    e = fixture_angle_errors(q1, only_x)["joints"]
    # moving the base by 1 mm in x moves each foot by -1 mm in x (and the same in y): a foot 2 links away
    # needs well under 1 mm / thigh length of pitch change
    assert 0 < max(e.values()) < np.radians(1.0)


def test_part_error_only_moves_its_sites(hm1):
    from rhw.model import PartError

    fx = hm1.fixtures[0]
    e0 = fixture_angle_errors(hm1, fx)["joints"]
    big = dataclasses.replace(fx, part_errors={"lower": PartError(tol_mm=5.0, tilt=0.05, yaw=0.05)})
    e1 = fixture_angle_errors(hm1, big)["joints"]
    for n in e0:
        if "shoulder" in n or "elbow" in n:  # the hand cups are on the part that seats the pelvis
            assert e1[n] == pytest.approx(e0[n])
        else:
            assert e1[n] > e0[n]


def test_hm1_jig_holds_every_joint(hm1):
    from rhw.model import site_positions

    fx = hm1.fixtures[0]
    assert fx.pose == "calib" and len(fx.locators) == 10
    e = fixture_angle_errors(hm1, fx)
    assert not e["unconstrained"] and set(e["joints"]) == {j.name for j in hm1.joints}
    assert max(e["joints"].values()) <= fx.max_angle_error
    sp = site_positions(hm1, hm1.poses["calib"])
    z = [sp[f"{s}_foot/{c}"][2] for s in "LR" for c in ("toe_in", "toe_out", "heel_in", "heel_out")]
    assert max(z) - min(z) < 1e-9  # soles level in the jig


@pytest.mark.slow
def test_hm1_jig_checks_pass(tmp_path):
    from rhw.pipeline import run

    rep = run("hm1", out_root=tmp_path, step=False, sim=False, ros2=False)
    st = {c["id"]: c["status"] for c in rep["checks"]}
    for k in ("clearance", "insertion", "angle_error"):
        assert st[f"fixture.calib_jig.{k}"] == "pass"
    assert st["print.calib_jig_lower.bed"] == st["print.calib_jig_upper.bed"] == "pass"
