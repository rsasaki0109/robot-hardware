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
