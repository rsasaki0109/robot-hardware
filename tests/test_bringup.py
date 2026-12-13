# SPDX-License-Identifier: Apache-2.0
"""Guided bring-up (rhw.bringup) rehearsed on the emulators: every refusal leaves torque off."""

import json

import numpy as np
import pytest

from rhw.bringup import EmulatedOperator, check_gate, emulate_saved_calibration, guided_run, jig_tolerance
from rhw.drivers import bno08x as bno
from rhw.drivers.emulator import EmulatedBno08x
from rhw.hw import open_session
from rhw.rl.policy import LinearPolicy, design_digest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from rhw.rl.env import make_env

    root = tmp_path_factory.mktemp("bu")
    env = make_env("q1", out_root=root)
    spec = {
        "robot": "q1",
        "actuators": env.act_names,
        "q_nominal": env.q_nom.tolist(),
        "env": {
            "control_dt": 0.02,
            "period": 0.4,
            "step_height": 0.02,
            "action_scale": 0.25,
            "observe_heading": True,
        },
    }
    zero = LinearPolicy.zeros(env.obs_dim, env.act_dim).to_json(spec)
    return root / "q1", env.robot, zero


def _session(setup, seed=0, saved_calibration=True):
    build_dir, robot, _ = setup
    sess = open_session(robot, build_dir, emulate=True, seed=seed, keyframe="calib")
    if saved_calibration:
        emulate_saved_calibration(sess, robot)
    imu = bno.Bno08x(EmulatedBno08x(sess.plant, robot.root, seed=seed), sess.clock)
    imu.start()
    return sess, imu


def _go(setup, sess, imu, op, require_gate=False, policy=None, duration=2.0):
    _, robot, zero = setup
    return guided_run(
        robot, policy or zero, sess.bus, imu, sess.clock, op, 0.15, duration, 0.6, require_gate=require_gate
    )


def test_full_sequence_on_the_emulator(setup):
    sess, imu = _session(setup)
    op = EmulatedOperator(sess.plant)
    res = _go(setup, sess, imu, op)
    assert res.ok and res.stage == "finish" and res.walk.steps == 100
    assert all(res.checks.values())
    assert res.measured["stand_joint_error_rad"] < 0.05
    assert not any(sess.plant.torque_on.values())  # limp at the end
    steps = [t for t in op.transcript if t.startswith("[")]
    assert [s.split("]")[0][1:] for s in steps] == ["on_jig", "on_floor", "stand", "walk", "finish"]


def test_ungated_policy_never_moves(setup):
    sess, imu = _session(setup)
    op = EmulatedOperator(sess.plant)
    res = _go(setup, sess, imu, op, require_gate=True)
    assert res.stage == "preflight" and "gate_recorded_and_passed failed" in res.stopped
    assert not op.transcript[:-1]  # the operator was never asked to do anything
    assert not any(sess.plant.torque_on.values())


def test_robot_not_seated_on_the_jig(setup):
    sess, imu = _session(setup)
    op = EmulatedOperator(sess.plant, misseat={"FL_knee": 0.2})
    res = _go(setup, sess, imu, op)
    assert (
        res.stage == "on_jig" and "jig_agrees_with_hardware_yaml" in res.stopped and "FL_knee" in res.stopped
    )
    assert not any(sess.plant.torque_on.values())


def test_uncalibrated_hardware_yaml_is_refused(setup):
    sess, imu = _session(setup, saved_calibration=False)  # hidden mounting offsets up to 0.15 rad
    res = _go(setup, sess, imu, EmulatedOperator(sess.plant))
    assert res.stage == "on_jig" and "rhw hw calibrate" in res.stopped


@pytest.mark.parametrize("step", ["on_jig", "on_floor", "stand", "walk"])
def test_operator_can_stop_at_every_step(setup, step):
    sess, imu = _session(setup)
    res = _go(setup, sess, imu, EmulatedOperator(sess.plant, decline=step))
    assert res.stage == step and "operator stopped" in res.stopped
    assert not any(sess.plant.torque_on.values())


def test_interrupt_disables_torque(setup):
    class Interrupting(EmulatedOperator):
        def confirm(self, step, msg):
            if step == "walk":
                raise KeyboardInterrupt
            return super().confirm(step, msg)

    sess, imu = _session(setup)
    res = _go(setup, sess, imu, Interrupting(sess.plant))
    assert "interrupted" in res.stopped and not any(sess.plant.torque_on.values())


def test_check_gate(setup):
    _, robot, zero = setup
    spec = json.loads(zero)
    assert not check_gate(spec, robot, 0.15, 10.0)["gate_recorded_and_passed"]
    spec |= {
        "design_digest": design_digest(robot),
        "gate": {"pass": True, "command_vx": 0.15, "duration_s": 10},
    }
    assert not check_gate(spec, robot, 0.15, 10.0)["gate_stress_tested"]  # recorded before the stress runs
    spec["gate"]["stress_tested"] = True
    assert not check_gate(spec, robot, 0.15, 10.0)["gate_stress_at_least_standard"]  # no conditions recorded
    spec["gate"]["stress"] = {
        "conditions": {"terrain_m": 0.025, "push_dv": 0.5}
    }  # before the per-robot standard
    assert all(check_gate(spec, robot, 0.15, 10.0).values())
    spec["gate"]["stress"] = {"conditions": {"terrain_m": 0.025, "push_dv": 0.3}}
    assert not check_gate(spec, robot, 0.15, 10.0)["gate_stress_at_least_standard"]
    spec["gate"]["stress_at_least_standard"] = (
        True  # recorded by a gate that compared with the robot's standard
    )
    assert all(check_gate(spec, robot, 0.15, 10.0).values())
    assert not check_gate(spec, robot, 0.2, 10.0)["same_command_as_gate"]
    assert not check_gate(spec, robot, 0.15, 30.0)["no_longer_than_gate"]
    assert np.isclose(jig_tolerance(robot), 2 * np.radians(1.0))


def test_guided_cli_transcript(setup, capsys):
    from rhw.cli import main
    from rhw.robots import ROBOTS_DIR

    pol = str(ROBOTS_DIR / "q1" / "policies" / "ppo_walk.json")
    out_root = str(setup[0].parent)
    assert main(["--out", out_root, "run", "q1", pol, "--emulate", "--guided", "--decline", "stand"]) == 1
    out = capsys.readouterr().out
    assert "[on_jig]" in out and "[stand]" in out and "operator stopped" in out and "[walk]" not in out


def _battery(robot, soc, capacity_ah=None, v_full=None):
    from rhw.hw import emulated_battery

    b = emulated_battery(robot, 0, soc=soc)
    if capacity_ah is not None:
        b.capacity_c = capacity_ah * 3600.0
    if v_full is not None:
        b.v_full = v_full
    return b


def test_flat_battery_is_refused_before_anything_moves(setup):
    sess, imu = _session(setup)
    sess.plant.battery = _battery(setup[1], soc=0.3)  # ~10.7 V resting on a 3S pack
    op = EmulatedOperator(sess.plant)
    res = _go(setup, sess, imu, op)
    assert (
        res.stage == "preflight" and "battery_charged" in res.stopped and "charge the battery" in res.stopped
    )
    assert not op.transcript[:-1] and not any(sess.plant.torque_on.values())


def test_overvoltage_for_the_servo_is_refused(setup):
    sess, imu = _session(setup)
    sess.plant.battery = _battery(setup[1], soc=1.0, v_full=13.2)  # above the catalog servo rating
    res = _go(setup, sess, imu, EmulatedOperator(sess.plant))
    assert "voltage_within_servo_rating" in res.stopped


def test_battery_running_down_while_walking_stops_the_robot(setup):
    sess, imu = _session(setup)
    # charged enough to start, but a tiny capacity so the walk drains it below 3.3 V/cell
    sess.plant.battery = _battery(setup[1], soc=0.5, capacity_ah=0.004)
    res = _go(setup, sess, imu, EmulatedOperator(sess.plant), duration=10.0)
    assert res.stage == "walk" and "battery" in res.stopped and "torque disabled" in res.stopped
    assert 0 < res.walk.steps < 500
    assert not any(sess.plant.torque_on.values())


def test_voltage_register_on_the_emulated_bus(setup):
    sess, _ = _session(setup)
    sess.plant.battery = _battery(setup[1], soc=1.0)
    v = sess.bus.read_voltages()
    assert len(v) == 12 and all(abs(x - 12.6) <= 0.11 for x in v.values())  # 0.1 V resolution, idle sag


def test_jig_seat_errors_stay_within_the_jig_check(setup):
    """The gate seats the emulated robot on the jig within the jig's worst-case error per joint, twice (saved
    calibration, then on_jig): the seatings may differ by up to twice that, which the jig check allows."""
    from rhw.bringup import jig_seat_errors

    _, robot, _ = setup
    seat = jig_seat_errors(robot)
    sess, imu = _session(setup, saved_calibration=False)
    emulate_saved_calibration(sess, robot, seat, seed=1)
    res = _go(setup, sess, imu, EmulatedOperator(sess.plant, seat_errors=seat, seat_seed=2))
    assert res.ok
    change = res.measured["jig_offset_change_deg"]
    assert 0 < change <= 2 * np.degrees(max(seat.values())) + 1e-6


@pytest.fixture(scope="module")
def hm1_setup(tmp_path_factory):
    from rhw.rl.env import make_env

    root = tmp_path_factory.mktemp("bu_hm1")
    env = make_env("hm1", out_root=root)
    spec = {
        "robot": "hm1",
        "actuators": env.act_names,
        "q_nominal": env.q_nom.tolist(),
        "env": {
            "control_dt": 0.02,
            "period": env.cfg.period,
            "step_height": env.cfg.step_height,
            "action_scale": 0.1,
            "observe_heading": True,
        },
        "gait": env.gait.to_spec(),
    }
    zero = LinearPolicy.zeros(env.obs_dim, env.act_dim).to_json(spec)
    return root / "hm1", env.robot, zero


def test_biped_is_held_until_it_stands(hm1_setup):
    """A limp humanoid cannot stand on the floor: the operator holds the trunk through the stand ramp and lets
    go at `release`; it must then stand on its own."""
    sess, imu = _session(hm1_setup)
    op = EmulatedOperator(sess.plant)
    res = _go(hm1_setup, sess, imu, op, duration=1.0)
    steps = [t.split("]")[0][1:] for t in op.transcript if t.startswith("[")]
    assert steps == ["on_jig", "on_floor_held", "stand", "release", "walk", "finish"]
    assert res.ok and res.checks["stands_unsupported"]
    assert res.measured["release_tilt_deg"] < 5.0


def test_biped_operator_can_refuse_to_let_go(hm1_setup):
    sess, imu = _session(hm1_setup)
    res = _go(hm1_setup, sess, imu, EmulatedOperator(sess.plant, decline="release"))
    assert res.stage == "release" and "operator stopped" in res.stopped
    assert not any(sess.plant.torque_on.values())
