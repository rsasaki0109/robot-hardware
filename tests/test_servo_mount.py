# SPDX-License-Identifier: Apache-2.0
"""Servo case screws: catalog hole data (from the vendor-distributed model) and Q1's mount check."""

import copy
import dataclasses

import pytest

from rhw.catalog import load_catalog
from rhw.checks import CheckResult
from rhw.robots import load_params, robot_module


def test_sts3215_geometry_is_sourced():
    it = load_catalog()["feetech_sts3215_12v"]
    g = it.get("geometry")
    mh = g["mount_holes"]
    assert len(mh["top"]) == 4 and len(mh["bottom"]) == 6
    assert any("ST3215-3D.zip" in s for s in it.data["sources"])
    # drawing: 20.5 across, 20.7 (top) and 24.45 (bottom) along the case
    assert abs(mh["top"][2][0] - mh["top"][0][0] - 20.7) < 1e-6
    assert abs(mh["bottom"][4][0] - mh["bottom"][2][0] - 24.45) < 1e-6
    assert abs(mh["top"][0][1] - mh["top"][1][1] - 20.5) < 1e-6
    assert it.data["verified"] is False


def _checks(cat):
    mod = robot_module("q1")
    g = mod.Q1Geometry(load_params("q1"), cat)
    return {c.id: c for c in mod._mount_screw_checks(g, CheckResult)}


@pytest.mark.slow
def test_q1_servos_are_screwed_down():
    res = _checks(load_catalog())
    assert {c.status for c in res.values()} == {"pass"}


@pytest.mark.slow
def test_holes_outside_the_plates_fail():
    cat = load_catalog()
    it = cat["feetech_sts3215_12v"]
    data = copy.deepcopy(it.data)
    data["geometry"]["mount_holes"]["bottom"] = [
        [x + 60.0, y] for x, y in data["geometry"]["mount_holes"]["bottom"]
    ]
    res = _checks({it.id: dataclasses.replace(it, data=data)})
    assert all(c.status == "fail" for c in res.values())
