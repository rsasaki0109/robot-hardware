# SPDX-License-Identifier: Apache-2.0
"""Feetech bus emulator backed by a MuJoCo model ("digital twin" of the hardware).

Lets the *unchanged* driver, bring-up tools and the bench logging loop run without hardware:
    rehearsal for builders (``rhw hw ... --emulate``) and end-to-end CI tests
    (excitation -> driver -> emulated servo -> log -> sysid recovers the hidden parameters).

The emulator has its own "true" servo parameters, latency and mounting calibration, which are hidden
from the code under test. It is NOT evidence about real hardware.
"""

from __future__ import annotations

import struct
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from ..rl.obs import (
    HEADING_DRIFT_DEG_PER_MIN,
    IMU_FUSION_TILT_DEG,
    IMU_GYRO_NOISE,
    IMU_LATENCY_S,
    IMU_MOUNT_ERROR_DEG,
)
from ..sysid import ServoParams, apply_params, is_velocity_actuator
from . import bno08x as bno
from . import feetech as ft


class EmulatedBattery:
    """Battery seen through the servos' voltage register. A crude emulator model, every number an ASSUMPTION
    except where noted: open-circuit voltage linear in state of charge from 3.3 V/cell (empty) to the catalog
    full-charge voltage; internal resistance 0.05 ohm; current = idle + stall current x |torque| / stall torque
    per servo (catalog idle/stall values). Exists to exercise the monitoring code, not to predict run time."""

    EMPTY_V_PER_CELL = 3.3
    R_INT = 0.05

    def __init__(self, cells: int, v_full: float, capacity_ah: float, soc: float, servo: dict, n_servos: int):
        self.cells, self.v_full, self.capacity_c = cells, v_full, capacity_ah * 3600.0
        self.soc = float(soc)
        self.idle, self.stall_a, self.stall_nm = (
            servo["idle_current"],
            servo["stall_current"],
            servo["stall_torque"],
        )
        self.n = n_servos
        self.current = self.n * self.idle

    def ocv(self) -> float:
        lo = self.EMPTY_V_PER_CELL * self.cells
        return lo + (self.v_full - lo) * max(0.0, min(1.0, self.soc))

    def step(self, torques: np.ndarray, dt: float) -> None:
        self.current = self.n * self.idle + self.stall_a * float(np.sum(np.abs(torques))) / self.stall_nm
        self.soc -= self.current * dt / self.capacity_c

    def terminal_voltage(self) -> float:
        return self.ocv() - self.R_INT * self.current


class SimClock:
    """Clock whose sleep advances the emulated plant (deterministic, faster than real time)."""

    def __init__(self, plant: EmulatedPlant):
        self.plant = plant

    def now(self) -> float:
        return self.plant.time

    def sleep_until(self, t: float) -> None:
        self.plant.advance_to(t)


class EmulatedPlant:
    def __init__(
        self,
        scene_xml: Path | str,
        true_params: ServoParams,
        servo_joints: dict[int, ft.JointMap],
        joint_names: dict[int, str],
        keyframe: str | None = None,
        read_noise_ticks: int = 0,
        seed: int = 0,
        wheel_kv_scale: float = 1.0,
    ):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        apply_params(self.m, true_params)
        self.d = mujoco.MjData(self.m)
        if keyframe:
            mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key(keyframe).id)
        mujoco.mj_forward(self.m, self.d)
        self.delay = true_params.delay
        self.kp = true_params.kp
        self.maps = servo_joints
        self.rng = np.random.default_rng(seed)
        self.noise = read_noise_ticks
        self.act: dict[int, int] = {}
        self.qadr: dict[int, int] = {}
        for sid, jn in joint_names.items():
            jid = self.m.joint(jn).id
            self.qadr[sid] = self.m.jnt_qposadr[jid]
            self.act[sid] = next(i for i in range(self.m.nu) if self.m.actuator_trnid[i, 0] == jid)
        self.stall = {sid: float(self.m.actuator_forcerange[a, 1]) for sid, a in self.act.items()}
        self.torque_on = {sid: False for sid in self.act}
        self.goal_hist: dict[int, deque] = {sid: deque() for sid in self.act}
        self.hooks: list = []  # called after every physics step (emulated sensors sample here)
        self.battery: EmulatedBattery | None = None
        # wheel-mode servos (velocity actuators in the model). Hidden truth: their speed-loop gain kv (the model's
        # value x wheel_kv_scale). Every servo starts in mode 0 (position), the factory default (register map)
        self.wheel = {sid for sid, a in self.act.items() if is_velocity_actuator(self.m, a)}
        self.kv = {
            sid: -float(self.m.actuator_biasprm[self.act[sid], 2]) * wheel_kv_scale for sid in self.wheel
        }
        self.mode = dict.fromkeys(self.act, ft.MODE_POSITION)
        self.speed_goal: dict[int, int] = {}  # signed steps/s, before the simulated delay
        self.speed_at_disable: dict[int, int | None] = {}
        self.pos_goal: dict[int, float] = {}
        self._rest_ctrl()
        self._apply_torque_state()

    # position mode on a wheel joint (the model only has its velocity loop): ASSUMPTION, a proportional speed
    # command towards the goal, saturated at the no-load speed. Exists so a mode mistake shows up, not to be exact
    WHEEL_POSITION_GAIN = 8.0  # (rad/s) / rad

    def _rest_ctrl(self) -> None:
        for sid, a in self.act.items():
            self.d.ctrl[a] = 0.0 if sid in self.wheel else self.d.qpos[self.qadr[sid]]

    def reset(self, keyframe: str) -> None:
        """Put the emulated robot somewhere else (e.g. from the jig onto the floor). Hidden truth is kept."""
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key(keyframe).id)
        mujoco.mj_forward(self.m, self.d)
        self._rest_ctrl()
        self.pos_goal.clear()
        for sid in self.act:
            self.goal_hist[sid].clear()

    @property
    def time(self) -> float:
        return float(self.d.time)

    def _apply_torque_state(self):
        for sid, a in self.act.items():
            if sid in self.wheel:  # torque off: the motor is free (the joint's damping and friction remain)
                k = self.kv[sid] if self.torque_on[sid] else 0.0
                self.m.actuator_gainprm[a, 0] = k
                self.m.actuator_biasprm[a, 2] = -k
                continue
            k = self.kp if self.torque_on[sid] else 0.0
            self.m.actuator_gainprm[a, 0] = k
            self.m.actuator_biasprm[a, 1] = -k

    def set_goal(self, sid: int, ticks: int):
        q = self.maps[sid].from_ticks(ticks)
        self.goal_hist[sid].append((self.time, ("pos", q)))

    def set_speed(self, sid: int, raw: int):
        """Goal speed register (sign-magnitude steps/s). Only wheel mode runs at it (in position mode it is the
        move speed, which this emulator does not model)."""
        self.speed_goal[sid] = ft.from_sm16(raw)
        speed = self.maps[sid].from_steps(self.speed_goal[sid])
        self.goal_hist[sid].append((self.time, ("speed", speed)))

    def set_mode(self, sid: int, mode: int):
        if mode == ft.MODE_WHEEL and sid not in self.wheel:
            # a leg servo in wheel mode turns without end: the driver must never do this
            raise RuntimeError(f"emulator: servo {sid} drives a position joint, wheel mode would break it")
        self.mode[sid] = int(mode)
        self.pos_goal.pop(sid, None)
        if sid in self.wheel:
            self.d.ctrl[self.act[sid]] = 0.0

    def set_torque_limit(self, sid: int, value: int):
        lim = self.stall[sid] * max(0, min(value, 1000)) / 1000.0
        a = self.act[sid]
        self.m.actuator_forcerange[a] = [-lim, lim]

    def set_torque_enable(self, sid: int, on: bool):
        if sid in self.wheel and self.torque_on[sid] and not on:
            self.speed_at_disable[sid] = self.speed_goal.get(sid)
        self.torque_on[sid] = bool(on)
        self._apply_torque_state()

    def present_ticks(self, sid: int) -> int:
        q = float(self.d.qpos[self.qadr[sid]])
        if sid in self.wheel:  # a turning wheel's encoder wraps around
            j = self.maps[sid]
            t = round(ft.CENTER_TICK + j.sign * (q - j.offset) * ft.TICKS_PER_REV / (2 * np.pi))
            return int(t % ft.TICKS_PER_REV)
        t = self.maps[sid].to_ticks(q)
        if self.noise:
            t += int(self.rng.integers(-self.noise, self.noise + 1))
        return int(np.clip(t, 0, ft.TICKS_PER_REV - 1))

    def present_speed_raw(self, sid: int) -> int:
        w = float(self.d.qvel[self.m.jnt_dofadr[self.m.actuator_trnid[self.act[sid], 0]]])
        return int.from_bytes(ft.sm16(self.maps[sid].to_steps(w)), "little")

    def present_voltage_units(self, sid: int) -> int:
        v = self.battery.terminal_voltage() if self.battery is not None else 12.0
        return int(np.clip(round(v / ft.VOLT_PER_UNIT), 0, 255))

    def advance_to(self, t: float):
        while self.d.time < t - 1e-12:
            for sid, hist in self.goal_hist.items():
                while hist and hist[0][0] <= self.d.time - self.delay + 1e-9:  # float: 0.04 > 0.06 - 0.02
                    kind, v = hist.popleft()[1]
                    if sid not in self.wheel:
                        if kind == "pos":
                            self.d.ctrl[self.act[sid]] = v
                    elif self.mode[sid] == ft.MODE_WHEEL:
                        if kind == "speed":
                            self.d.ctrl[self.act[sid]] = v
                    elif kind == "pos":
                        self.pos_goal[sid] = v
            for sid, goal in self.pos_goal.items():
                a = self.act[sid]
                lo, hi = self.m.actuator_ctrlrange[a]
                q = float(self.d.qpos[self.qadr[sid]])
                self.d.ctrl[a] = np.clip(self.WHEEL_POSITION_GAIN * (goal - q), lo, hi)
            mujoco.mj_step(self.m, self.d)
            if self.battery is not None:
                self.battery.step(self.d.actuator_force, self.m.opt.timestep)
            for h in self.hooks:
                h()

    def base_position(self, body: str = "base") -> np.ndarray:
        """Ground truth for reports only (a real robot does not have it)."""
        return self.d.xpos[self.m.body(body).id].copy()

    def base_yaw(self, body: str = "base") -> float:
        """Ground-truth heading (rad), for reports only."""
        R = self.d.xmat[self.m.body(body).id].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))


class EmulatedBno08x:
    """Byte-level BNO08x on I2C (implements ``bno08x.Transport``), sampling the MuJoCo base body.

    Hidden truth, unknown to the driver: mounting error (per axis, IMU_MOUNT_ERROR_DEG), a constant tilt of the
    reported orientation (fusion error, up to IMU_FUSION_TILT_DEG), heading drift, gyro noise and the report
    latency (rhw.rl.obs). Emulator assumptions, not from the datasheet: reset completes after 50 ms, the output
    queue holds 32 packets (older ones are dropped), a read with nothing queued returns a zero-length header
    (what a BNO086 does; a BNO085 stretches the clock instead, which is why the driver checks H_INTN first).
    The I2C behaviour follows Adafruit's HAL: a 4-byte read returns the next packet's header without consuming
    it; a read of the full length returns and consumes the packet.
    """

    RESET_S = 0.05
    QUEUE = 32

    def __init__(self, plant: EmulatedPlant, body: str = "base", mount=None, seed: int = 0):
        self.plant, self.bid = plant, plant.m.body(body).id
        rng = self.rng = np.random.default_rng(seed + 7)
        nominal = np.eye(3) if mount is None else np.asarray(mount, float)
        err = np.radians(rng.uniform(-IMU_MOUNT_ERROR_DEG, IMU_MOUNT_ERROR_DEG, 3))
        self.mount_true = nominal @ bno.rpy_matrix(*err)  # R_bs as assembled
        lo, hi = HEADING_DRIFT_DEG_PER_MIN
        self.heading_drift = np.radians(rng.uniform(lo, hi)) / 60.0  # rad/s
        axis = np.array([*rng.normal(size=2), 0.0])
        tilt = np.radians(rng.uniform(0, IMU_FUSION_TILT_DEG))
        self.fusion_tilt = bno.rpy_matrix(*(axis / (np.linalg.norm(axis) or 1) * tilt))
        self.out: deque = deque()  # bytes, ready to be read
        self.pending: deque = deque()  # (time available, bytes)
        self.seq = [0] * 6
        self.report_seq = 0
        self.intervals: dict[int, float] = {}
        self.next_sample = np.inf
        self.reset_at: float | None = None
        self.t0 = plant.time
        self._queue(bno.CHAN_COMMAND, bytes([0x00]))  # power-on advertisement (content not emulated)
        self._queue(bno.CHAN_EXECUTABLE, bytes([bno.EXEC_RESET_COMPLETE]))
        plant.hooks.append(self._tick)

    # --- device side -----------------------------------------------------------------------------
    def _packet(self, ch: int, payload: bytes) -> bytes:
        pkt = bno.header(len(payload) + bno.HEADER_LEN, ch, self.seq[ch]) + payload
        self.seq[ch] = (self.seq[ch] + 1) & 0xFF
        return pkt

    def _queue(self, ch: int, payload: bytes, at: float | None = None) -> None:
        self.pending.append((self.plant.time if at is None else at, self._packet(ch, payload)))

    def _sample(self) -> bytes:
        d, t = self.plant.d, self.plant.time
        R_wb = d.xmat[self.bid].reshape(3, 3)
        yaw = self.heading_drift * (t - self.t0)
        drift = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        R_ws = drift @ self.fusion_tilt @ R_wb @ self.mount_true  # sensor -> reported world
        quat = bno.matrix_to_quat(R_ws)
        w = self.mount_true.T @ d.qvel[3:6] + self.rng.normal(0, IMU_GYRO_NOISE, 3)  # sensor frame
        q14 = [int(np.clip(round(v * (1 << 14)), -32768, 32767)) for v in quat]
        q9 = [int(np.clip(round(v * (1 << 9)), -32768, 32767)) for v in w]
        delay = int(round(IMU_LATENCY_S / 1e-4))
        status = 0x03 | ((delay >> 8) << 2) & 0xFC  # accuracy 3 (high); delay upper bits
        out = struct.pack("<Bi", bno.BASE_TIMESTAMP, 0)
        if bno.GAME_ROTATION_VECTOR in self.intervals:
            out += struct.pack(
                "<BBBBhhhh", bno.GAME_ROTATION_VECTOR, self.report_seq, status, delay & 0xFF, *q14
            )
        if bno.GYROSCOPE_CALIBRATED in self.intervals:
            out += struct.pack(
                "<BBBBhhh", bno.GYROSCOPE_CALIBRATED, self.report_seq, status, delay & 0xFF, *q9
            )
        self.report_seq = (self.report_seq + 1) & 0xFF
        return out

    def _tick(self) -> None:
        t = self.plant.time
        if self.reset_at is not None and t >= self.reset_at:
            self.reset_at = None
            self._queue(bno.CHAN_COMMAND, bytes([0x00]))
            self._queue(bno.CHAN_EXECUTABLE, bytes([bno.EXEC_RESET_COMPLETE]))
        if t >= self.next_sample - 1e-9:
            self._queue(bno.CHAN_INPUT, self._sample(), at=t + IMU_LATENCY_S)
            self.next_sample += min(self.intervals.values())
        while self.pending and self.pending[0][0] <= t + 1e-9:
            self.out.append(self.pending.popleft()[1])
            while len(self.out) > self.QUEUE:
                self.out.popleft()

    def _command(self, ch: int, p: bytes) -> None:
        if ch == bno.CHAN_EXECUTABLE and p[:1] == bytes([bno.EXEC_RESET]):
            self.out.clear()
            self.pending.clear()
            self.intervals.clear()
            self.next_sample = np.inf
            self.reset_at = self.plant.time + self.RESET_S
        elif ch == bno.CHAN_CONTROL and len(p) == 17 and p[0] == bno.SET_FEATURE:
            _, rid, _, _, interval_us, _, _ = struct.unpack("<BBBHIII", p)
            if rid in (bno.GAME_ROTATION_VECTOR, bno.GYROSCOPE_CALIBRATED) and interval_us > 0:
                self.intervals[rid] = interval_us * 1e-6
                self.next_sample = min(self.next_sample, self.plant.time + interval_us * 1e-6)
                self._queue(bno.CHAN_CONTROL, bytes([bno.GET_FEATURE_RESPONSE]) + p[1:])

    # --- I2C transport (what the driver sees) ----------------------------------------------------------
    def data_ready(self) -> bool:  # H_INTN asserted
        return bool(self.out)

    def read(self, n: int) -> bytes:
        if not self.out:
            return bytes(n if n < bno.HEADER_LEN else bno.HEADER_LEN)
        pkt = self.out[0]
        if n >= len(pkt):
            self.out.popleft()
            return pkt + bytes(n - len(pkt))
        return pkt[:n]

    def write(self, data: bytes) -> int:
        n = (data[0] | (data[1] << 8)) & ~bno.CONTINUATION
        if len(data) >= n >= bno.HEADER_LEN:
            self._command(data[2], bytes(data[bno.HEADER_LEN : n]))
        return len(data)


class EmulatedPort:
    """Byte-level emulation of the servo bus (implements the driver's ``Port`` protocol)."""

    def __init__(self, plant: EmulatedPlant):
        self.plant = plant
        self.rx = bytearray()

    def reset_input_buffer(self) -> None:
        self.rx.clear()

    def read(self, n: int) -> bytes:
        out, self.rx = bytes(self.rx[:n]), self.rx[n:]
        return out

    def write(self, data: bytes) -> int:
        i = 0
        while (i := data.find(b"\xff\xff", i)) >= 0 and i + 4 <= len(data):
            sid, length, instr = data[i + 2], data[i + 3], data[i + 4]
            end = i + 4 + length
            params = bytes(data[i + 5 : end - 1])
            if ft.checksum(data[i + 2 : end - 1]) == data[end - 1]:
                self._handle(sid, instr, params)
            i = end
        return len(data)

    def _reply(self, sid: int, params: bytes = b""):
        body = bytes([sid, len(params) + 2, 0]) + params
        self.rx += b"\xff\xff" + body + bytes([ft.checksum(body)])

    def _write_reg(self, sid: int, addr: int, payload: bytes):
        if sid not in self.plant.act:
            return
        if addr == ft.ADDR_GOAL_POSITION:
            self.plant.set_goal(sid, payload[0] | (payload[1] << 8))
        elif addr == ft.ADDR_TORQUE_ENABLE:
            self.plant.set_torque_enable(sid, bool(payload[0]))
        elif addr == ft.ADDR_TORQUE_LIMIT:
            self.plant.set_torque_limit(sid, payload[0] | (payload[1] << 8))
        elif addr == ft.ADDR_GOAL_SPEED:
            self.plant.set_speed(sid, payload[0] | (payload[1] << 8))
        elif addr == ft.ADDR_MODE:
            self.plant.set_mode(sid, payload[0])

    def _handle(self, sid: int, instr: int, params: bytes):
        if instr == ft.PING and sid in self.plant.act:
            self._reply(sid)
        elif instr == ft.READ and sid in self.plant.act:
            addr, n = params[0], params[1]
            if addr == ft.ADDR_PRESENT_POSITION and n == 2:
                self._reply(sid, ft.u16(self.plant.present_ticks(sid)))
            elif addr == ft.ADDR_PRESENT_SPEED and n == 2:
                self._reply(sid, ft.u16(self.plant.present_speed_raw(sid)))
            elif addr == ft.ADDR_MODE and n == 1:
                self._reply(sid, bytes([self.plant.mode[sid]]))
            elif addr == ft.ADDR_PRESENT_VOLTAGE and n == 1:
                self._reply(sid, bytes([self.plant.present_voltage_units(sid)]))
        elif instr == ft.WRITE and sid in self.plant.act:
            self._write_reg(sid, params[0], params[1:])
            self._reply(sid)
        elif instr == ft.SYNC_WRITE:
            addr, n = params[0], params[1]
            body = params[2:]
            for k in range(0, len(body), n + 1):
                self._write_reg(body[k], addr, body[k + 1 : k + 1 + n])
