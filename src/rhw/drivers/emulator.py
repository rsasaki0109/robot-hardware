# SPDX-License-Identifier: Apache-2.0
"""Feetech bus emulator backed by a MuJoCo model ("digital twin" of the hardware).

Lets the *unchanged* driver, bring-up tools and the bench logging loop run without hardware:
    rehearsal for builders (``rhw hw ... --emulate``) and end-to-end CI tests
    (excitation -> driver -> emulated servo -> log -> sysid recovers the hidden parameters).

The emulator has its own "true" servo parameters, latency and mounting calibration, which are hidden
from the code under test. It is NOT evidence about real hardware.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from ..rl.obs import HEADING_DRIFT_DEG_PER_MIN, wrap
from ..sysid import ServoParams, apply_params
from . import feetech as ft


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
        for sid in self.act:
            self.d.ctrl[self.act[sid]] = self.d.qpos[self.qadr[sid]]
        self._apply_torque_state()

    def reset(self, keyframe: str) -> None:
        """Put the emulated robot somewhere else (e.g. from the jig onto the floor). Hidden truth is kept."""
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key(keyframe).id)
        mujoco.mj_forward(self.m, self.d)
        for sid, a in self.act.items():
            self.d.ctrl[a] = self.d.qpos[self.qadr[sid]]
            self.goal_hist[sid].clear()

    @property
    def time(self) -> float:
        return float(self.d.time)

    def _apply_torque_state(self):
        for sid, a in self.act.items():
            k = self.kp if self.torque_on[sid] else 0.0
            self.m.actuator_gainprm[a, 0] = k
            self.m.actuator_biasprm[a, 1] = -k

    def set_goal(self, sid: int, ticks: int):
        q = self.maps[sid].from_ticks(ticks)
        self.goal_hist[sid].append((self.time, q))

    def set_torque_limit(self, sid: int, value: int):
        lim = self.stall[sid] * max(0, min(value, 1000)) / 1000.0
        a = self.act[sid]
        self.m.actuator_forcerange[a] = [-lim, lim]

    def set_torque_enable(self, sid: int, on: bool):
        self.torque_on[sid] = bool(on)
        self._apply_torque_state()

    def present_ticks(self, sid: int) -> int:
        q = float(self.d.qpos[self.qadr[sid]])
        t = self.maps[sid].to_ticks(q)
        if self.noise:
            t += int(self.rng.integers(-self.noise, self.noise + 1))
        return int(np.clip(t, 0, ft.TICKS_PER_REV - 1))

    def advance_to(self, t: float):
        while self.d.time < t - 1e-12:
            for sid, hist in self.goal_hist.items():
                while hist and hist[0][0] <= self.d.time - self.delay + 1e-9:  # float: 0.04 > 0.06 - 0.02
                    self.d.ctrl[self.act[sid]] = hist.popleft()[1]
            mujoco.mj_step(self.m, self.d)


class EmulatedImu:
    """IMU of the emulated robot: gravity direction and angular rate in the base frame, with noise."""

    def __init__(
        self,
        plant: EmulatedPlant,
        body: str = "base",
        gyro_noise: float = 0.02,
        gravity_noise: float = 0.01,
        seed: int = 0,
    ):
        self.plant, self.bid = plant, plant.m.body(body).id
        self.gyro_noise, self.gravity_noise = gyro_noise, gravity_noise
        self.rng = np.random.default_rng(seed + 7)
        lo, hi = HEADING_DRIFT_DEG_PER_MIN
        self.heading_drift = np.radians(self.rng.uniform(lo, hi)) / 60.0  # hidden, rad/s

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.plant.d
        R = d.xmat[self.bid].reshape(3, 3)
        g = R.T @ np.array([0.0, 0.0, -1.0]) + self.rng.normal(0, self.gravity_noise, 3)
        w = d.qvel[3:6] + self.rng.normal(0, self.gyro_noise, 3)  # freejoint: body-frame rate
        return g / np.linalg.norm(g), w

    def heading(self) -> float:
        """Relative yaw as a 6-axis fusion (game rotation vector) reports it: arbitrary zero, slow drift."""
        R = self.plant.d.xmat[self.bid].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return wrap(yaw + self.heading_drift * self.plant.time + self.rng.normal(0, 0.003))

    def base_position(self) -> np.ndarray:
        """Ground truth for reports only (a real robot does not have it)."""
        return self.plant.d.xpos[self.bid].copy()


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

    def _handle(self, sid: int, instr: int, params: bytes):
        if instr == ft.PING and sid in self.plant.act:
            self._reply(sid)
        elif instr == ft.READ and sid in self.plant.act:
            addr, n = params[0], params[1]
            if addr == ft.ADDR_PRESENT_POSITION and n == 2:
                self._reply(sid, ft.u16(self.plant.present_ticks(sid)))
        elif instr == ft.WRITE and sid in self.plant.act:
            self._write_reg(sid, params[0], params[1:])
            self._reply(sid)
        elif instr == ft.SYNC_WRITE:
            addr, n = params[0], params[1]
            body = params[2:]
            for k in range(0, len(body), n + 1):
                self._write_reg(body[k], addr, body[k + 1 : k + 1 + n])
