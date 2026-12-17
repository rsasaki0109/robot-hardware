# SPDX-License-Identifier: Apache-2.0
"""F1 quadcopter: rotor data, rotor actuators in MJCF (thrust and drag torque), the flight controller and its
browser port, the checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rhw.catalog import REPO_ROOT, load_catalog
from rhw.robots import load_robot
from rhw.thrust import KGF, command_limits, current_at, max_thrust, thrust_table


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def f1(cat):
    return load_robot("f1", None, None, cat)


def test_rotor_thrust_from_the_published_point(cat):
    mot = cat["motor_1102_18000kv"]
    fwd, rev = max_thrust(mot)
    assert fwd == pytest.approx(0.0406 * KGF) and rev == 0.0  # 40.6 g, one way only
    f, i = thrust_table(mot)
    assert f[0] == 0.0 and np.all(np.diff(f) > 0)
    # current at the published efficiency (g/W) and the assumed 1S voltage
    assert current_at(mot, fwd) == pytest.approx(40.6 / 2.11 / 3.7)
    assert current_at(mot, 0.5 * fwd) == pytest.approx(0.5 * current_at(mot, fwd))


def test_rotors_spin_in_pairs(f1, cat):
    spins = {t.name: t.spin for t in f1.thrusters}
    assert spins == {"FL": -1, "FR": 1, "RL": 1, "RR": -1}  # Betaflight "props in"
    assert sum(spins.values()) == 0
    assert all(np.allclose(t.pose.R[:, 2], [0, 0, 1]) for t in f1.thrusters)
    lim = command_limits(f1, cat)
    assert all(lo == 0.0 for lo, _ in lim.values())  # rotors do not reverse


@pytest.fixture(scope="module")
def f1_res(f1, cat, tmp_path_factory):
    from rhw.build import build_robot

    return build_robot(f1, tmp_path_factory.mktemp("f1_cad"), cat, step=False, assembly_step=False)


def test_mixer_inverts_the_rotor_geometry(f1_res):
    from rhw.control.fly import G, make_controller

    ctl = make_controller(f1_res)
    hover = ctl.P @ [ctl.mass * G, 0, 0, 0]
    assert np.all(hover > 0) and np.sum(hover) == pytest.approx(ctl.mass * G)
    # yaw left (+z): the clockwise rotors (FL, RR: their drag turns the frame counter-clockwise) speed up
    yaw = dict(zip(ctl.names, ctl.P @ [0, 0, 0, 1e-3], strict=True))
    assert yaw["FL"] > 0 and yaw["RR"] > 0 and yaw["FR"] < 0 and yaw["RL"] < 0
    # roll right (+x): the left rotors speed up
    roll = dict(zip(ctl.names, ctl.P @ [0, 1e-3, 0, 0], strict=True))
    assert roll["FL"] > 0 and roll["RL"] > 0 and roll["FR"] < 0


def test_mixer_gives_up_yaw_first(f1_res):
    from rhw.control.fly import make_controller

    ctl = make_controller(f1_res)
    f = ctl.mix(np.array([0.9 * np.sum(ctl.hi), 0.0, 0.0, 0.05]))  # near full collective plus a large yaw
    assert np.all(f <= ctl.hi + 1e-12) and np.all(f >= ctl.lo - 1e-12)
    assert np.sum(f) == pytest.approx(0.9 * np.sum(ctl.hi))  # collective kept


def test_power_check_allows_bursts_and_a_written_waiver(f1_res):
    from rhw.checks import check_power

    res = {r.id: r for r in check_power(f1_res)}
    assert res["elec.vbat.current"].status == "pass"  # all four at full: within the battery's 60C burst
    assert res["elec.vbat.fc_f4_1s_5a_elrs.current"].status == "warn"  # 5.2 A: above 5 A, within the 6 A peak
    assert res["elec.protection"].status == "warn" and "waived" in res["elec.protection"].message


def test_protection_without_a_waiver_still_fails(f1_res):
    import copy

    from rhw.checks import check_power

    res = copy.copy(f1_res)
    res.robot = copy.deepcopy(f1_res.robot)
    del res.robot.electrical["rails"]["vbat"]["protection_waiver"]
    assert {r.id: r for r in check_power(res)}["elec.protection"].status == "fail"


@pytest.fixture(scope="module")
def f1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_f1")
    rep = run("f1", out_root=out, step=False, interference=True, ros2=True)
    return out / "f1", rep


@pytest.mark.slow
def test_report_flies_and_passes(f1_build):
    out, rep = f1_build
    assert rep["summary"]["fail"] == 0
    status = {c["id"]: c["status"] for c in rep["checks"]}
    for k in ("thrust_to_weight", "hover_throttle", "mass_class", "endurance"):
        assert status[f"flight.{k}"] == "pass"
    for k in ("thrust_low_battery",):
        assert status[f"flight.{k}"] == "pass"
    for k in ("takeoff", "forward", "side", "turn", "up", "down", "recover", "land", "low_battery"):
        assert status[f"sim.fly.{k}"] == "pass"
    assert status["geom.parts"] == "pass"
    assert all(status[f"thruster.flow.{n}"] == "pass" for n in ("FL", "FR", "RL", "RR"))
    assert rep["metrics"]["total_mass_kg"] < 0.1 and rep["metrics"]["fly_speed_mps"] >= 0.8
    robot_json = json.loads((out / "robot.json").read_text())
    assert robot_json["kind"] == "drone" and robot_json["label"].startswith("🚁")


@pytest.mark.slow
def test_mjcf_rotors(f1_build, cat):
    import mujoco

    out, _ = f1_build
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    assert m.opt.density == pytest.approx(1.2)
    mot = cat["motor_1102_18000kv"]
    k = mot.get("sim.torque_ratio")
    for name, spin in (("FL", -1), ("FR", 1)):
        a = m.actuator(name).id
        # room for a full battery (thrust ~ V^2) in full ground effect: the plant scales the controller's command
        top = max_thrust(mot)[0] * (4.35 / 3.7) ** 2 * 4 / 3
        assert m.actuator_ctrlrange[a] == pytest.approx([0, top])
        np.testing.assert_allclose(m.actuator_gear[a], [0, 0, 1, 0, 0, -spin * k])
    # at rest on the floor, the battery underneath
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("rest").id)
    for _ in range(500):
        mujoco.mj_step(m, d)
    R = d.xmat[m.body("base").id].reshape(3, 3)
    assert R[2, 2] > np.cos(np.radians(10)) and abs(d.qvel[:3]).max() < 1e-2


@pytest.mark.slow
def test_websim_carries_the_controller(f1_build, f1_res):
    from rhw.control.fly import COMMANDS, make_controller

    out, _ = f1_build
    cfg = json.loads((out / "websim.json").read_text())
    ctl = make_controller(f1_res)
    assert cfg["joints"] == ctl.names and cfg["control_dt"] == 0.002 and cfg["settle_s"] == 0.0
    assert cfg["vx_labels"] == [c[0] for c in COMMANDS] and len(cfg["fly"]["commands"]) == len(COMMANDS)
    np.testing.assert_allclose(cfg["fly"]["P"], ctl.P, atol=1e-8)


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
  out[c] = [...Array.from(sim.d.qpos), sim.bat ? sim.bat.soc : 0];
  sim.delete();
}}
console.log(JSON.stringify(out));
"""


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_sim_matches_fly_run(f1_build, f1_res, tmp_path):
    """viewer/sim.js runs the same controller as fly_run (take-off, then forward / turn / up)."""
    from rhw.control.fly import COMMANDS, TAKEOFF_S, fly_run

    steps = int(round((TAKEOFF_S + 0.4) / 0.002))
    names = ("forward", "turn left", "up", "left")
    idx = [i for i, c in enumerate(COMMANDS) if c[0] in names]
    script = tmp_path / "fly.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=f1_build[0].as_posix(),
            steps=steps,
            commands=json.dumps(idx),
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    for i in idx:
        q, soc = fly_run(f1_build[0] / "scene.xml", f1_res, COMMANDS[i][0], steps * 0.002)
        np.testing.assert_allclose(js[str(i)][:-1], q, atol=1e-6)
        assert js[str(i)][-1] == pytest.approx(soc, abs=1e-9) and soc < 1.0


def test_ground_effect():
    from rhw.thrust import GROUND_EFFECT_MAX, ground_effect

    R = 0.02
    assert ground_effect(10.0, R) == pytest.approx(1.0, abs=1e-6)  # far from the floor: none
    assert ground_effect(R, R) == pytest.approx(1 / (1 - 1 / 16))  # Cheeseman-Bennett at h = R
    assert ground_effect(0.0, R) == pytest.approx(GROUND_EFFECT_MAX)  # clipped at h = R / 2


def test_battery_sags_under_load(cat):
    from rhw.battery import Battery

    b = Battery(cat["battery_1s_450mah_bt20"])
    assert b.ocv() == pytest.approx(4.35) and b.ocv(0.0) == pytest.approx(3.3)
    v, i = b.terminal(20.0, 0.3)
    assert v < b.ocv() and v == pytest.approx(b.ocv() - b.r * i)  # consistent
    v2, _ = b.terminal(20.0, 0.3, soc=0.2)
    assert v2 < v  # emptier, lower


def test_sag_compensation_restores_the_thrust(f1_res):
    from rhw.control.fly import G, make_controller

    ctl = make_controller(f1_res)
    ctl.max_step = np.inf  # one step from rest: no rate limit
    ctl.reset(np.zeros(3), 0.0)
    obs = {"pos": np.array([0, 0, 1.0]), "vel": np.zeros(3), "R": np.eye(3), "w": np.zeros(3)}
    cmd = {"vx": 0.0, "vy": 0.0, "yaw_rate": 0.0, "z": 1.0}
    f_nom = ctl.step(dict(obs), cmd, 0.002)
    ctl.reset(np.zeros(3), 0.0)
    v = 3.4  # a low battery: the throttle goes up so that the thrust (command x (V / V_ref)^2) is the same
    f_low = ctl.step(dict(obs, vbat=v), cmd, 0.002)
    np.testing.assert_allclose(f_low * (v / ctl.v_ref) ** 2, f_nom, rtol=1e-9)
    assert np.sum(f_nom) == pytest.approx(ctl.mass * G, rel=1e-6)


def test_endurance_and_low_battery_checks(f1_res):
    from rhw.checks import check_flight

    res = {r.id: r for r in check_flight(f1_res)}
    end = res["flight.endurance"]
    assert end.status == "pass" and end.details["soc_end"] == pytest.approx(0.2, abs=0.01)
    low = res["flight.thrust_low_battery"]
    assert low.status == "pass" and low.value < res["flight.thrust_to_weight"].value  # the sag costs thrust


@pytest.mark.slow
def test_without_sag_compensation_the_altitude_is_off(f1_build, f1_res):
    """A full battery pushes ~25 % harder than the reference voltage: without the compensation the take-off
    overshoots by about 20 cm (the altitude integrator removes it only slowly), with it by a few."""
    from rhw.control.fly import Flight, command

    over = {}
    for comp in (True, False):
        fl = Flight(f1_build[0] / "scene.xml", f1_res)
        if not comp:
            fl.ctl.v_ref = None
        z = fl.z_floor + 1.0
        peak = -np.inf
        for _ in range(int(4.0 / fl.dt)):
            fl.step(command(f1_res.robot, "hover", z))
            peak = max(peak, fl.d.qpos[2] - z)
        over[comp] = peak
    assert over[False] > 0.15 and over[True] < 0.05


def test_runtime_refuses_the_drone():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="never arms it"):
        main(["run", "f1", "missing.json", "--emulate"])
