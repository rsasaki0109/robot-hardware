# SPDX-License-Identifier: Apache-2.0
"""U1 underwater ROV: thruster data, hydrostatics, buoyancy/thruster actuators in MJCF, the swim controller and
its browser port."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rhw.catalog import REPO_ROOT, load_catalog
from rhw.hydro import KGF, G, current_at, max_thrust, thrust_table
from rhw.robots import load_robot


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def u1(cat):
    return load_robot("u1", None, None, cat)


def test_thruster_table(cat):
    t200 = cat["t200_thruster"]
    f, i = thrust_table(t200)
    assert np.all(np.diff(f) >= 0) and f.min() < 0 < f.max()
    fwd, rev = max_thrust(t200)
    assert fwd == pytest.approx(4.524 * KGF) and rev == pytest.approx(3.517 * KGF)  # published 14 V table
    assert current_at(t200, 0.0) == 0.0
    assert current_at(t200, fwd) == pytest.approx(20.36) and current_at(t200, -rev) == pytest.approx(20.71)
    assert 0 < current_at(t200, 0.5 * fwd) < current_at(t200, fwd)


def test_thrusters_and_no_joints(u1):
    assert u1.joints == [] and [t.name for t in u1.thrusters] == ["H_L", "H_R", "V_L", "V_R"]
    axes = {t.name: t.pose.R[:, 2] for t in u1.thrusters}
    np.testing.assert_allclose(axes["H_L"], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(axes["V_R"], [0, 0, 1], atol=1e-12)
    # every thruster has its purchased part (mass, BOM, visual) under the same name
    labels = {pp.label: pp.item for pp in u1.link("base").purchased}
    assert all(labels[t.name] == t.item for t in u1.thrusters)


@pytest.fixture(scope="module")
def u1_res(u1, cat, tmp_path_factory):
    from rhw.build import build_robot

    return build_robot(u1, tmp_path_factory.mktemp("u1_cad"), cat, step=False, assembly_step=False)


def test_hydrostatics(u1, u1_res):
    from rhw.hydro import hydrostatics

    hs = hydrostatics(u1_res)
    hull = u1.meta["underwater"]["hull"]
    r, L = 0.1143 / 2, 0.400 + 2 * (0.027 - 0.0191) + 0.010
    assert hull["volume_m3"] == pytest.approx(np.pi * r * r * L + 2 / 3 * np.pi * 0.04725**3, rel=1e-6)
    assert hs["buoyancy_n"] == pytest.approx(1000 * G * hs["volume_m3"])
    assert 0 < hs["net_buoyancy_n"] < 0.05 * hs["weight_n"]  # floats, a little
    assert hs["bg_m"] >= 0.010  # rights itself
    # the foam lifts (negative weight in water), the ballast sinks
    disp = {n: v for n, v, _ in hs["parts"]}
    assert disp["float 1"] == pytest.approx((0.148 + 0.362) / 1000)
    assert disp["ballast 1"] == pytest.approx((0.191 - 0.165) / 1000)


def test_allocation_inverts_the_thruster_geometry(u1_res):
    from rhw.control.swim import make_controller

    ctl = make_controller(u1_res)
    A = np.linalg.pinv(ctl.P)
    np.testing.assert_allclose(A @ ctl.P, np.eye(4), atol=1e-9)
    # surge uses the horizontal pair only, heave the vertical pair only
    surge = ctl.P @ [1, 0, 0, 0]
    heave = ctl.P @ [0, 1, 0, 0]
    assert surge[2:] == pytest.approx([0, 0]) and heave[:2] == pytest.approx([0, 0])
    assert ctl.hi == pytest.approx(
        0.5 * max_thrust(u1_res.catalog["t200_thruster"])[0]
    )  # hardware.yaml limit


def test_power_budget_counts_thrusters_at_the_limit(u1_res):
    from rhw.checks import check_power

    res = {r.id: r for r in check_power(u1_res)}
    cur = res["elec.vbat.current"]
    t200 = u1_res.catalog["t200_thruster"]
    fwd, rev = max_thrust(t200)
    peak = 4 * max(current_at(t200, 0.5 * fwd), current_at(t200, -0.5 * rev))
    assert cur.details["peak_all_stall_A"] == pytest.approx(peak, abs=3.5)  # + the 5 V rail
    assert cur.status == "pass" and peak < 40.0  # the fuse holds every thruster at the limit
    assert res["elec.vbat.besc30_r3.voltage"].status == "pass"


@pytest.fixture(scope="module")
def u1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_u1")
    rep = run("u1", out_root=out, step=False, interference=True, ros2=True)
    return out / "u1", rep


@pytest.mark.slow
def test_report_swims_and_passes(u1_build):
    out, rep = u1_build
    assert rep["summary"]["fail"] == 0
    status = {c["id"]: c["status"] for c in rep["checks"]}
    for k in ("trim", "stability", "trim_angle", "thrust_tilt", "depth"):
        assert status[f"hydro.{k}"] == "pass"
    for k in ("forward", "back", "turn", "up", "down", "hold", "righting"):
        assert status[f"sim.swim.{k}"] == "pass"
    assert status["geom.parts"] == "pass"
    assert all(status[f"thruster.flow.{n}"] == "pass" for n in ("H_L", "H_R", "V_L", "V_R"))
    assert rep["metrics"]["dof"] == 0 and rep["metrics"]["swim_speed_mps"] >= 0.6
    robot_json = json.loads((out / "robot.json").read_text())
    assert robot_json["kind"] == "ROV" and robot_json["label"].startswith("🤿")


@pytest.mark.slow
def test_mjcf_buoyancy_and_thrusters(u1_build):
    import mujoco

    out, _ = u1_build
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    assert m.opt.density == 1000.0 and m.opt.viscosity > 0
    rov = [i for i in range(m.ngeom) if m.geom_bodyid[i] != 0 and m.geom_contype[i]]
    assert rov and all(m.geom_fluid[i, 0] > 0 for i in rov)  # ellipsoid fluid model on
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("rest").id)
    mujoco.mj_forward(m, d)
    b = m.actuator("buoyancy").id
    B = m.actuator_forcerange[b, 1]
    assert d.actuator_force[b] == pytest.approx(B)  # fully submerged
    d.qpos[2] = 1.2 + 1.0  # far above the surface: none
    mujoco.mj_forward(m, d)
    assert d.actuator_force[b] == pytest.approx(0.0)
    # thrusters: force along their site's z, up to the full-throttle table value
    t = m.actuator("H_L").id
    assert m.actuator_ctrlrange[t, 1] == pytest.approx(4.524 * KGF)


@pytest.mark.slow
def test_websim_carries_the_controller(u1_build, u1_res):
    from rhw.control.swim import COMMANDS, make_controller

    out, _ = u1_build
    cfg = json.loads((out / "websim.json").read_text())
    ctl = make_controller(u1_res)
    assert cfg["joints"] == ctl.names and cfg["keyframe"] == "rest" and cfg["torque_limit"] == 1.0
    assert cfg["vx_labels"] == [c[0] for c in COMMANDS] and len(cfg["swim"]["commands"]) == len(COMMANDS)
    np.testing.assert_allclose(cfg["swim"]["P"], ctl.P, atol=1e-8)
    assert cfg["swim"]["surge_max"] == ctl.surge_max < 1.0
    assert cfg["swim"]["surge_max_back"] == ctl.back_max < ctl.surge_max  # the tail leads going backwards


def test_back_cap_scales_the_reverse_surge(u1_res):
    from rhw.control.swim import make_controller

    ctl = make_controller(u1_res)
    ctl.reset()
    obs = {"z": 0.6, "zdot": 0.0, "roll": 0.0, "p": 0.0, "r": 0.0}
    fwd = ctl.wrench(obs, {"surge": 1.0, "yaw_rate": 0.0, "z": 0.6}, 0.02)[0]
    back = ctl.wrench(obs, {"surge": -1.0, "yaw_rate": 0.0, "z": 0.6}, 0.02)[0]
    assert fwd == pytest.approx(ctl.surge_max * ctl.fx_max[1])
    assert back == pytest.approx(-ctl.back_max * ctl.fx_max[0])


@pytest.mark.slow
def test_tail_is_what_keeps_it_level_at_speed(cat, tmp_path):
    """Without the tail, the same forward thrust pitches the model over (the reason for the part)."""
    from rhw.build import build_robot
    from rhw.control.swim import swim_test
    from rhw.export.mjcf import scene_xml, to_mjcf

    r = load_robot("u1", None, {"tail.length": 0.0}, cat)
    res = build_robot(r, tmp_path, cat, step=False, assembly_step=False)
    assert "tail" not in {p.name for p in r.link("base").printed}
    (tmp_path / "u1.xml").write_text(to_mjcf(res))
    (tmp_path / "scene.xml").write_text(
        scene_xml("u1.xml", "u1", water_surface=r.meta["underwater"]["surface_z"])
    )
    assert swim_test(tmp_path / "scene.xml", res, "forward")["max_tilt_deg"] > 30


NODE_SCRIPT = """
import loadMujoco from '{pkg}/mujoco.js';
import {{ readFileSync }} from 'fs';
import {{ loadSceneFiles, loadModel, WebSim }} from '{sim}';
const B = '{build}/';
const mj = await loadMujoco();
const files = await loadSceneFiles(async p => readFileSync(B + p, 'utf8'), async p => new Uint8Array(readFileSync(B + p)));
const cfg = JSON.parse(readFileSync(B + 'websim.json'));
const model = loadModel(mj, files);
const out = {{}};
for (const c of {commands}) {{
  const sim = new WebSim(mj, model, cfg, null);
  sim.reset(c, 0);
  for (let i = 0; i < {steps}; i++) sim.step();
  out[c] = Array.from(sim.d.qpos);
  sim.delete();
}}
console.log(JSON.stringify(out));
"""


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_sim_matches_swim_test(u1_build, u1_res, tmp_path):
    """viewer/sim.js runs the same controller as swim_test (forward, turn, up)."""
    from rhw.control.swim import COMMANDS, swim_test

    steps = 100
    modes = {"forward": "forward", "turn left": "turn", "up": "up"}
    idx = [i for i, c in enumerate(COMMANDS) if c[0] in modes]
    script = tmp_path / "rov.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=u1_build[0].as_posix(),
            steps=steps,
            commands=json.dumps(idx),
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    for i in idx:
        r = swim_test(u1_build[0] / "scene.xml", u1_res, modes[COMMANDS[i][0]], duration=steps * 0.02)
        np.testing.assert_allclose(js[str(i)], r["qpos"], atol=1e-6)


def test_runtime_refuses_the_rov():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="calibration"):
        main(["run", "u1", "missing.json", "--emulate"])
