# SPDX-License-Identifier: Apache-2.0
"""BNO08x driver (SHTP / SH-2 over I2C) against the byte-level emulator. Not evidence about real hardware."""

import struct

import numpy as np
import pytest

from rhw.catalog import load_catalog
from rhw.drivers import bno08x as bno
from rhw.rl import obs


def test_packet_layout():
    assert bno.header(21, bno.CHAN_CONTROL, 7) == bytes([21, 0, 2, 7])
    assert bno.header(0x105, 3, 0, continuation=True)[1] == 0x81
    sf = bno.set_feature(bno.GAME_ROTATION_VECTOR, 10_000)
    assert len(sf) == 17 and sf[0] == 0xFD and sf[1] == 0x08
    assert struct.unpack_from("<I", sf, 5)[0] == 10_000


@pytest.mark.parametrize("rpy", [(0, 0, 0), (0.3, -0.2, 2.5), (3.0, 0.1, -1.0), (0.0, 1.5, 0.0)])
def test_quaternion_round_trip(rpy):
    R = bno.rpy_matrix(*rpy)
    q = bno.matrix_to_quat(R)
    assert np.allclose(bno.quat_to_matrix(*q), R, atol=1e-9)
    assert q[3] >= 0


def test_config_from_hardware_yaml():
    from rhw.robots import load_robot

    hw = load_robot("q1").meta["hardware"]
    cfg = bno.ImuConfig.from_hardware_yaml(hw)
    assert cfg.address in bno.ADDRESSES and np.allclose(cfg.mount, np.eye(3))
    with pytest.raises(ValueError, match="address"):
        bno.ImuConfig.from_hardware_yaml({"imu": {**hw["imu"], "address": 0x28}})
    with pytest.raises(bno.ImuError, match="int_gpio"):
        bno.open_real(cfg, clock=None)  # H_INTN not wired yet: refuses before touching the bus


def test_error_model_matches_the_catalog():
    perf = load_catalog()["imu_bno085"].data["performance"]
    grv = perf["game_rotation_vector"]
    assert obs.IMU_FUSION_TILT_DEG == grv["non_heading_error_deg_dynamic"]
    assert obs.IMU_LATENCY_S == grv["latency_s_at_100hz"]
    assert np.isclose(np.degrees(obs.IMU_GYRO_NOISE), perf["gyroscope_accuracy_deg_s"])
    assert max(abs(v) for v in obs.HEADING_DRIFT_DEG_PER_MIN) >= grv["heading_drift_deg_per_min"]


@pytest.fixture(scope="module")
def build_dir(tmp_path_factory):
    from rhw.pipeline import run

    root = tmp_path_factory.mktemp("imu")
    run("q1", out_root=root, step=False, sim=False, interference=False, ros2=False)
    return root / "q1"


def _session(build_dir, seed, mount=None):
    from rhw.drivers.emulator import EmulatedBno08x
    from rhw.hw import open_session
    from rhw.robots import load_robot

    robot = load_robot("q1")
    sess = open_session(robot, build_dir, emulate=True, seed=seed, keyframe="stand")
    for sid in sess.plant.act:
        sess.plant.set_torque_enable(sid, True)
    dev = EmulatedBno08x(sess.plant, robot.root, mount=mount, seed=seed)
    return sess, dev


@pytest.mark.slow
def test_driver_reads_the_emulated_imu(build_dir):
    sess, dev = _session(build_dir, seed=4)
    imu = bno.Bno08x(dev, sess.clock)
    imu.start()
    sess.clock.sleep_until(sess.clock.now() + 0.3)
    g, w = imu.read()
    R = sess.plant.d.xmat[sess.plant.m.body("base").id].reshape(3, 3)
    g_true = R.T @ np.array([0, 0, -1.0])
    err = np.degrees(np.arccos(np.clip(g @ g_true, -1, 1)))
    bound = obs.IMU_FUSION_TILT_DEG + np.sqrt(3) * obs.IMU_MOUNT_ERROR_DEG + 0.1
    assert err < bound
    assert np.all(np.abs(w) < 5 * obs.IMU_GYRO_NOISE)  # standing still
    assert imu.status[bno.GAME_ROTATION_VECTOR] == 3 and imu.dropped == 0


@pytest.mark.slow
def test_bench_measures_the_hidden_heading_drift(build_dir):
    from rhw.hw import imu_bench

    sess, dev = _session(build_dir, seed=2)
    imu = bno.Bno08x(dev, sess.clock)
    imu.start()
    s, rows = imu_bench(imu, sess.clock, duration=30.0)
    truth = np.degrees(dev.heading_drift) * 60
    assert abs(s["heading_drift_deg_per_min"] - truth) < 0.1
    assert len(rows) == s["samples"] > 1000 and s["packets_dropped"] == 0


@pytest.mark.slow
def test_mount_rotation_is_undone(build_dir):
    """Board mounted rotated 90 deg about z: with the same mount in hardware.yaml, base-frame outputs agree."""
    mount = bno.rpy_matrix(0, 0, np.pi / 2)
    sess, dev = _session(build_dir, seed=5, mount=mount)
    imu = bno.Bno08x(dev, sess.clock, mount=mount)
    imu.start()
    sess.plant.d.qvel[3:6] = [0.0, 0.0, 0.0]
    sess.clock.sleep_until(sess.clock.now() + 0.2)
    g, _ = imu.read()
    assert g[2] < -0.99  # still "down" in the base frame
    h = imu.heading()
    naive = bno.Bno08x(dev, sess.clock)  # same device, mount forgotten: heading off by 90 deg
    naive.start()
    assert abs(abs(obs.wrap(naive.heading() - h)) - np.pi / 2) < 0.1


@pytest.mark.slow
def test_stale_imu_stops_the_robot(build_dir):
    from rhw.robots import load_robot
    from rhw.runtime import PolicyController, run

    robot = load_robot("q1")
    sess, dev = _session(build_dir, seed=0)
    imu = bno.Bno08x(dev, sess.clock)
    imu.start()
    n = 7 + 3 * 12 + 2 + 1
    spec = {
        "robot": "q1",
        "actuators": [j.name for j in robot.joints],
        "q_nominal": [robot.poses["stand"][j.name] for j in robot.joints],
        "env": {
            "control_dt": 0.02,
            "period": 0.4,
            "step_height": 0.02,
            "action_scale": 0.25,
            "observe_heading": True,
        },
        "M": np.zeros((12, n)).tolist(),
        "mu": np.zeros(n).tolist(),
        "sd": np.ones(n).tolist(),
    }
    import json

    ctrl = PolicyController(robot, json.dumps(spec), 0.15)
    dev.intervals.clear()  # the IMU stops reporting (e.g. a loose wire after start-up)
    dev.next_sample = np.inf
    res = run(sess.bus, imu, sess.clock, ctrl, robot.poses["stand"], 1.0, 0.6, ramp_s=0.4)
    assert "IMU data older" in res.stopped and "torque disabled" in res.stopped
    assert not any(sess.plant.torque_on.values())


@pytest.mark.slow
def test_queue_overflow_is_counted(build_dir):
    sess, dev = _session(build_dir, seed=1)
    imu = bno.Bno08x(dev, sess.clock)
    imu.start()
    sess.clock.sleep_until(sess.clock.now() + 1.0)  # 100 reports, the emulated queue keeps 32
    imu.poll()
    assert imu.dropped > 0


@pytest.mark.slow
def test_hw_imu_cli_emulated(build_dir, capsys):
    from rhw.cli import main

    assert main(["--out", str(build_dir.parent), "hw", "imu", "q1", "--emulate", "--duration", "5"]) == 0
    out = capsys.readouterr().out
    assert '"source": "emulator"' in out and "heading_drift_deg_per_min" in out
