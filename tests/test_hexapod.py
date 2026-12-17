# SPDX-License-Identifier: Apache-2.0
"""HX1 hexapod: yaw-pitch-knee leg kinematics against the MJCF, tripod phases, walk check, browser tables."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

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


def test_calibration_jig(hx1):
    """The calib pose is the stand pose; one arm part serves all six legs; the error budget meets the requirement."""
    from rhw.checks import fixture_angle_errors

    fx = hx1.fixtures[0]
    assert fx.pose == "calib" and "calib" in fx.name
    for n, v in hx1.poses["calib"].items():
        assert v == pytest.approx(hx1.poses["stand"][n])
    keys = [pp.geometry_key for pp, _ in fx.parts]
    assert keys.count("calib_jig_arm") == 6 and keys.count("calib_jig_plate") == 1
    assert {loc.part for loc in fx.locators} == set(fx.part_errors) and len(fx.locators) == 6
    e = fixture_angle_errors(hx1, fx)
    assert not e["unconstrained"] and len(e["joints"]) == 18
    worst = max(e["joints"].values())
    assert worst <= fx.max_angle_error
    # the arms' own fit errors are the larger part of the budget: without them it is much tighter
    import dataclasses

    rigid_arms = dataclasses.replace(fx, part_errors={})
    assert max(fixture_angle_errors(hx1, rigid_arms)["joints"].values()) < 0.7 * worst


@pytest.mark.slow
def test_jig_parts_do_not_overlap(hx1):
    import itertools

    from rhw.cadlib import place

    fx = hx1.fixtures[0]
    shapes = [place(pp.make(), pose) for pp, pose in fx.parts]
    for a, b in itertools.combinations(shapes, 2):
        assert (a & b).volume < 0.01


@pytest.mark.slow
def test_report_checks_the_jig(hx1_build):
    _, rep = hx1_build
    status = {c["id"]: c["status"] for c in rep["checks"]}
    # (fixture.calib_jig.{clearance,insertion,angle_error} run with the interference sweep: `rhw check hx1` in CI)
    assert status["print.calib_jig_plate.bed"] == "pass" and status["print.calib_jig_arm.bed"] == "pass"
    assert status["policy.ppo_walk"] == "pass"


def test_committed_policy_passed_the_gate(hx1):
    from rhw.bringup import check_gate
    from rhw.rl.policy import design_digest
    from rhw.robots import ROBOTS_DIR

    spec = json.loads((ROBOTS_DIR / "hx1" / "policies" / "ppo_walk.json").read_text())
    assert spec["robot"] == "hx1" and spec["design_digest"] == design_digest(hx1)
    assert len(spec["actuators"]) == 18 and "UNVERIFIED" in spec["status"]
    g = spec["gate"]
    assert g["pass"] and len(g["seeds"]) == 10
    assert all(check_gate(spec, hx1, g["command_vx"], g["duration_s"]).values())


@pytest.mark.slow
def test_committed_policy_runs_in_the_runtime(hx1, hx1_build):
    """Jig calibration, ramp, stand and walk on an emulated HX1 through the servo-bus driver stack."""
    from rhw.robots import ROBOTS_DIR
    from rhw.runtime import rehearse_once

    out, _ = hx1_build
    text = (ROBOTS_DIR / "hx1" / "policies" / "ppo_walk.json").read_text()
    res = rehearse_once(hx1, out, text, seed=5, command_vx=0.15, duration=3.0)
    assert res["stopped"] == "completed" and res["policy_params_match"]
    assert res["distance_x_m"] > 0.2


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_runs_the_committed_policy(hx1, hx1_build, tmp_path):
    """viewer/sim.js runs HX1's policy (18 joints) as the Python environment does."""
    from test_websim import NODE_SCRIPT

    from rhw.catalog import REPO_ROOT
    from rhw.rl.env import EnvConfig, LocomotionEnv
    from rhw.rl.policy import load_policy

    out, _ = hx1_build
    steps, key = 10, "policies/ppo_walk.json"
    script = tmp_path / "parity.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=out.as_posix(),
            steps=steps,
            policies=f"['{key}']",
            vx=0.15,
            yaw=0,
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    env = LocomotionEnv(out / "scene.xml", hx1, load_catalog(), EnvConfig(randomize=False))
    pol, spec = load_policy((out / key).read_text())
    env.q_nom = np.array(spec["q_nominal"])
    obs, _ = env.reset(seed=0, command_vx=0.15)
    for _ in range(steps):
        obs, *_ = env.step(pol(obs))
    np.testing.assert_allclose(js[key], env.d.qpos, atol=1e-5)
