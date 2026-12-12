# SPDX-License-Identifier: Apache-2.0
"""System identification + emulator + bring-up tools, end to end without hardware."""

import shutil

import mujoco
import numpy as np
import pytest

from rhw.catalog import CATALOG_DIR, load_catalog
from rhw.drivers import feetech as ft
from rhw.hw import calibrate, hidden_truth, open_session, run_excitation, write_offsets
from rhw.pipeline import run
from rhw.robots import ROBOTS_DIR, load_robot
from rhw.sysid import Log, ServoParams, excitation, fit, result_yaml


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    rep = run("bench1", out_root=out, step=False, sim=True, interference=True, ros2=False)
    return out / "bench1", rep


def prior():
    it = load_catalog()["feetech_sts3215_12v"]
    return ServoParams(*(it.get(f"sim.{k}") for k in ("kp", "damping", "armature", "frictionloss")))


def test_bench_design_passes(bench):
    _, rep = bench
    assert rep["summary"]["ok"], [c for c in rep["checks"] if c["status"] == "fail"]
    ids = {c["id"]: c for c in rep["checks"]}
    assert ids["act.stand_torque_margin"]["value"] >= 2.0


def test_excitation_respects_limits():
    t, q = excitation(lower=-1.0, upper=1.2, amp=2.0)
    assert q.min() >= -1.0 and q.max() <= 1.2 and len(t) == len(q)
    assert np.all(np.diff(t) > 0)


def test_log_csv_roundtrip():
    lg = Log(
        np.arange(3.0), np.ones(3), np.arange(3.0) + 0.001, np.zeros(3), {"source": "emulator", "a": "b"}
    )
    back = Log.from_csv(lg.to_csv())
    assert (
        back.meta == lg.meta and np.allclose(back.q_cmd, 1) and np.allclose(back.t_meas, lg.t_meas, atol=1e-6)
    )


def test_emulator_speaks_the_protocol(bench):
    out, _ = bench
    r = load_robot("bench1")
    s = open_session(r, out, emulate=True, seed=0, keyframe="zero")
    assert s.bus.ping(1) and not s.bus.ping(2)
    q0 = s.bus.read_positions()["shaft"]
    assert abs(q0) < 0.2  # hanging near zero (+ hidden mounting offset)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 3])
def test_identification_recovers_hidden_truth(bench, seed):
    out, _ = bench
    r = load_robot("bench1")
    s = open_session(r, out, emulate=True, seed=seed, keyframe="zero")
    truth, off = hidden_truth(r, seed)
    s.plant.advance_to(1.0)  # torque off: pendulum hangs at q = 0
    new = calibrate(s.bus, {"shaft": 0.0})["shaft"]
    assert abs(new - off["shaft"]) < 2e-3  # calibration recovers the mounting offset
    s.bus.joints["shaft"] = ft.JointMap(1, 1, new)
    t, q = excitation(seed=seed)
    log = run_excitation(s, "shaft", t, q, {"robot": "bench1", "joint": "shaft"})
    assert log.meta["source"] == "emulator"
    res = fit(mujoco.MjModel.from_xml_path(str(out / "scene.xml")), log, "shaft", prior())
    assert res.params.kp == pytest.approx(truth.kp, rel=0.1)
    assert res.params.armature == pytest.approx(truth.armature, rel=0.15)
    assert res.params.damping == pytest.approx(truth.damping, rel=0.25)
    assert res.params.delay == pytest.approx(truth.delay, abs=0.006)
    assert res.rmse_test < 0.5 * res.rmse_prior
    assert "source: emulator" in result_yaml("feetech_sts3215_12v", res, log, "bench1")


def test_identified_models_only_from_hardware(tmp_path):
    cat_dir = tmp_path / "catalog"
    shutil.copytree(CATALOG_DIR, cat_dir)
    sim = "sim: {kp: 33.0, damping: 0.2, armature: 0.02, frictionloss: 0.04}\n"
    (cat_dir / "sysid" / "a.yaml").write_text(
        "actuator: feetech_sts3215_12v\n" + sim + "provenance: {source: emulator}\n"
    )
    load_catalog.cache_clear()
    assert load_catalog(str(cat_dir))["feetech_sts3215_12v"].get("sim.kp") == 20.0
    (cat_dir / "sysid" / "a.yaml").write_text(
        "actuator: feetech_sts3215_12v\n" + sim + "provenance: {source: hardware, bench: bench1, date: x}\n"
    )
    load_catalog.cache_clear()
    it = load_catalog(str(cat_dir))["feetech_sts3215_12v"]
    assert it.get("sim.kp") == 33.0 and it.get("sim_identified")["bench"] == "bench1"
    load_catalog.cache_clear()


def test_write_offsets_keeps_comments(tmp_path):
    p = tmp_path / "hardware.yaml"
    shutil.copy(ROBOTS_DIR / "q1" / "hardware.yaml", p)
    text = write_offsets(p, {"FL_knee": 0.1234, "RR_roll": -0.05})
    assert "FL_knee:  {id: 3,  sign: 1,  offset: 0.1234}" in text
    assert "offset: -0.0500" in text and text.startswith("# SPDX")


def test_hw_motion_requires_ack():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="moves real hardware"):
        main(["hw", "log", "bench1"])
