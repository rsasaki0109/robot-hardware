# SPDX-License-Identifier: Apache-2.0
"""HX1 hexapod: yaw-pitch-knee leg kinematics against the MJCF, tripod phases, walk check, browser tables."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rhw.catalog import load_catalog
from rhw.control.gait import TrotGait, make_gait
from rhw.control.leg3 import LegYPK, legs_from_robot
from rhw.robots import load_robot


@pytest.fixture(scope="module")
def hx1():
    return load_robot("hx1", None, None, load_catalog())


def test_leg_ik_inverts_fk(hx1):
    rng = np.random.default_rng(0)
    for leg in legs_from_robot(hx1).values():
        assert isinstance(leg, LegYPK)
        for _ in range(200):
            q = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.8, 1.2), rng.uniform(-2.2, -0.1)])
            if leg.coxa + leg.l1 * np.cos(q[1]) + leg.l2 * np.cos(q[1] + q[2]) < 0.01:
                continue  # foot behind the yaw axis: not a pose the gait uses
            assert np.allclose(leg.ik(leg.fk(q)), q, atol=1e-9)


def test_tripods_alternate(hx1):
    gait = make_gait(hx1)
    assert isinstance(gait, TrotGait)
    assert {n for n, o in gait.offsets.items() if o == 0.0} == {"L1", "R2", "L3"}
    assert {n for n, o in gait.offsets.items() if o == 0.5} == {"R1", "L2", "R3"}
    # half a period apart, one tripod lifts while the other stands
    home = gait.home
    up = gait.foot_targets(0.75 * gait.period, vx=0.1)
    lifted = {n for n, p in up.items() if p[2] > home[n][2] + 1e-6}
    assert lifted == {"L1", "R2", "L3"}


@pytest.fixture(scope="module")
def hx1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_hx1")
    rep = run("hx1", out_root=out, step=False, interference=False, ros2=False)
    return out / "hx1", rep


@pytest.mark.slow
def test_mujoco_fk_matches_the_leg_model(hx1, hx1_build):
    import mujoco

    out, _ = hx1_build
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1)
    legs = legs_from_robot(hx1)
    for _ in range(5):
        q = {j.name: rng.uniform(j.lower, j.upper) for j in hx1.joints}
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        for name, v in q.items():
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = v
        mujoco.mj_kinematics(m, d)
        for name, leg in legs.items():
            p = leg.fk([q[j] for j in leg.joints])
            assert np.allclose(d.site(f"{name}_tibia_foot").xpos, p, atol=1e-6), name


@pytest.mark.slow
def test_report_walks_and_passes(hx1_build):
    out, rep = hx1_build
    assert rep["summary"]["fail"] == 0
    status = {c["id"]: c["status"] for c in rep["checks"]}
    assert status["sim.walk"] == "pass" and status["sim.stand.contacts"] == "pass"
    assert rep["metrics"]["dof"] == 18 and rep["metrics"]["walk_mean_vx"] > 0.05
    robot_json = json.loads((out / "robot.json").read_text())
    assert robot_json["kind"] == "hexapod" and robot_json["label"].startswith("🐜")


@pytest.mark.slow
def test_websim_tables_are_the_tripod(hx1, hx1_build):
    out, _ = hx1_build
    cfg = json.loads((out / "websim.json").read_text())
    gait = TrotGait(legs_from_robot(hx1), hx1.poses["stand"], period=cfg["period"])
    assert len(cfg["joints"]) == 18
    for i, w in enumerate(cfg["yaw_grid"]):
        for iv, vx in enumerate(cfg["vx_grid"][::4]):
            for k in (0, 7):
                q = gait.joint_targets(k * cfg["control_dt"], vx, wz=w)
                assert np.allclose(cfg["trot_yaw"][i][4 * iv][k], [q[n] for n in cfg["joints"]], atol=1e-6)


def test_sweep_grids_cover_neighbouring_legs(hx1):
    from rhw.checks import sweep_poses

    names = [n for n, _ in sweep_poses(hx1)]
    assert any(n.startswith("sweep L1_yaw=") and "L2_yaw=" in n for n in names)
    assert any(n.startswith("sweep L3_pitch=") and "L3_knee=" in n for n in names)


def test_runtime_refuses_without_a_calibration_pose():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="calibration"):
        main(["run", "hx1", "missing.json", "--emulate"])
