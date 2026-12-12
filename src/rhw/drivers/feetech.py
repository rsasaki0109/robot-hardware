# SPDX-License-Identifier: Apache-2.0
"""Feetech STS/SMS serial-bus servo protocol (Dynamixel-1.0-style framing), pure Python.

Packet: 0xFF 0xFF ID LEN INSTR PARAM... CHECKSUM, LEN = len(params) + 2, CHECKSUM = ~(ID+LEN+INSTR+sum(params)) & 0xFF.
Register addresses follow the STS3215 memory table as published by the vendor SDK.

STATUS: UNVERIFIED on hardware. Unit-tested against the protocol definition only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83
BROADCAST_ID = 0xFE

# STS3215 control table (EEPROM/SRAM). 16-bit values are little-endian.
ADDR_TORQUE_ENABLE = 40
ADDR_ACC = 41
ADDR_GOAL_POSITION = 42
ADDR_TORQUE_LIMIT = 48
ADDR_PRESENT_POSITION = 56
TICKS_PER_REV = 4096
CENTER_TICK = 2048


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def packet(servo_id: int, instr: int, params: bytes = b"") -> bytes:
    if not 0 <= servo_id <= 0xFE:
        raise ValueError("servo id out of range")
    body = bytes([servo_id, len(params) + 2, instr]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


def parse_status(data: bytes) -> tuple[int, int, bytes]:
    """Return (id, error, params) from a status packet; raises ValueError on malformed input."""
    i = data.find(b"\xff\xff")
    if i < 0 or len(data) < i + 6:
        raise ValueError("no status packet")
    sid, length, err = data[i + 2], data[i + 3], data[i + 4]
    end = i + 4 + length
    if len(data) < end:
        raise ValueError("truncated status packet")
    params = data[i + 5 : end - 1]
    if checksum(data[i + 2 : end - 1]) != data[end - 1]:
        raise ValueError("bad checksum")
    return sid, err, bytes(params)


def u16(v: int) -> bytes:
    v = int(v)
    if not 0 <= v <= 0xFFFF:
        raise ValueError("u16 out of range")
    return bytes([v & 0xFF, (v >> 8) & 0xFF])


def sync_write(addr: int, data_len: int, values: dict[int, bytes]) -> bytes:
    params = bytes([addr, data_len])
    for sid, payload in sorted(values.items()):
        if len(payload) != data_len:
            raise ValueError("payload length mismatch")
        params += bytes([sid]) + payload
    return packet(BROADCAST_ID, SYNC_WRITE, params)


@dataclass
class JointMap:
    id: int
    sign: int = 1
    offset: float = 0.0  # model angle (rad) at CENTER_TICK

    def to_ticks(self, q: float) -> int:
        t = CENTER_TICK + self.sign * (q - self.offset) * TICKS_PER_REV / (2 * math.pi)
        return int(min(max(round(t), 0), TICKS_PER_REV - 1))

    def from_ticks(self, ticks: int) -> float:
        return self.offset + self.sign * (ticks - CENTER_TICK) * 2 * math.pi / TICKS_PER_REV


class Port(Protocol):
    def write(self, data: bytes) -> int: ...
    def read(self, n: int) -> bytes: ...
    def reset_input_buffer(self) -> None: ...


class FeetechBus:
    """Joint-level interface with safety clamps (joint limits + per-command rate limit)."""

    def __init__(
        self,
        port: Port,
        joints: dict[str, JointMap],
        limits: dict[str, tuple[float, float]],
        max_step: float = 0.15,
    ):
        self.port, self.joints, self.limits, self.max_step = port, joints, limits, max_step
        self._last: dict[str, float] = {}

    @staticmethod
    def open(device: str, baudrate: int, joints, limits, max_step=0.15) -> FeetechBus:
        import serial  # optional dependency: pip install rhw[hw]

        return FeetechBus(serial.Serial(device, baudrate, timeout=0.02), joints, limits, max_step)

    def _txrx(self, pkt: bytes, expect: int) -> bytes:
        self.port.reset_input_buffer()
        self.port.write(pkt)
        return self.port.read(expect) if expect else b""

    def ping(self, sid: int) -> bool:
        try:
            return parse_status(self._txrx(packet(sid, PING), 6))[0] == sid
        except ValueError:
            return False

    def set_torque(self, enable: bool, torque_limit: float | None = None) -> None:
        if torque_limit is not None:
            lim = u16(int(max(0.0, min(1.0, torque_limit)) * 1000))
            self.port.write(sync_write(ADDR_TORQUE_LIMIT, 2, {j.id: lim for j in self.joints.values()}))
        self.port.write(
            sync_write(ADDR_TORQUE_ENABLE, 1, {j.id: bytes([int(enable)]) for j in self.joints.values()})
        )

    def read_positions(self) -> dict[str, float]:
        out = {}
        for name, j in self.joints.items():
            sid, err, params = parse_status(
                self._txrx(packet(j.id, READ, bytes([ADDR_PRESENT_POSITION, 2])), 8)
            )
            if sid != j.id or len(params) != 2:
                raise OSError(f"bad reply from servo {j.id}")
            out[name] = j.from_ticks(params[0] | (params[1] << 8))
            self._last.setdefault(name, out[name])
        return out

    def safe_targets(self, q: dict[str, float]) -> dict[str, float]:
        safe = {}
        for name, v in q.items():
            lo, hi = self.limits[name]
            v = min(max(v, lo), hi)
            if name in self._last:
                last = self._last[name]
                v = min(max(v, last - self.max_step), last + self.max_step)
            safe[name] = v
        return safe

    def write_positions(self, q: dict[str, float]) -> dict[str, float]:
        if any(n not in self._last for n in q):
            raise RuntimeError("read_positions() must be called before the first write (rate limiter seed)")
        safe = self.safe_targets(q)
        self.port.write(
            sync_write(
                ADDR_GOAL_POSITION,
                2,
                {self.joints[n].id: u16(self.joints[n].to_ticks(v)) for n, v in safe.items()},
            )
        )
        self._last.update(safe)
        return safe


def from_hardware_yaml(hw: dict, robot) -> tuple[dict[str, JointMap], dict[str, tuple[float, float]]]:
    joints = {n: JointMap(**cfg) for n, cfg in hw["joints"].items()}
    limits = {j.name: (j.lower, j.upper) for j in robot.joints}
    missing = set(limits) - set(joints)
    if missing:
        raise ValueError(f"hardware.yaml lacks joints: {sorted(missing)}")
    return joints, limits


def sleep_until(t_next: float) -> None:
    dt = t_next - time.perf_counter()
    if dt > 0:
        time.sleep(dt)
