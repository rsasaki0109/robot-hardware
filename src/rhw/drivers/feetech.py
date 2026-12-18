# SPDX-License-Identifier: Apache-2.0
"""Feetech STS/SMS serial-bus servo protocol (Dynamixel-1.0-style framing), pure Python.

Packet: 0xFF 0xFF ID LEN INSTR PARAM... CHECKSUM, LEN = len(params) + 2, CHECKSUM = ~(ID+LEN+INSTR+sum(params)) & 0xFF.
Register addresses and units: Waveshare "ST3215 memory register map" (STS3215 memory table V3.7,
https://files.waveshare.com/upload/2/27/ST3215%20memory%20register%20map-EN.xls), cross-checked against the
vendor SDK constants (github.com/ftservo/FTServo_Python, scservo_sdk/sms_sts.py) where it defines them.

Wheel mode (operating mode 1, "motor constant speed mode"): the goal speed register (46) sets the speed in
steps/s ("50 steps per second = 0.732 RPM", register map), BIT15 is the direction (the SDK's ``scs_toscs`` /
``scs_tohost``: sign and magnitude, not two's complement); present speed (58) is read the same way. The mode
register (33) is in EEPROM: it keeps its value after power-off. Only joints the model declares as wheels are
ever put in mode 1 (a leg servo in mode 1 would turn without end).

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
ADDR_MODE = 33  # EEPROM: 0 position servo, 1 constant speed (wheel), 2 PWM, 3 step
ADDR_TORQUE_ENABLE = 40
ADDR_ACC = 41
ADDR_GOAL_POSITION = 42
ADDR_GOAL_SPEED = 46  # steps/s, BIT15 = direction
ADDR_TORQUE_LIMIT = 48
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_SPEED = 58  # steps/s, BIT15 = direction
ADDR_PRESENT_VOLTAGE = 62  # 1 byte, 0.1 V per unit
MODE_POSITION, MODE_WHEEL = 0, 1
SPEED_MAX_STEPS = 3400  # goal speed register range (register map)
VOLT_PER_UNIT = 0.1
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


def sm16(v: int) -> bytes:
    """Signed value as the servo's sign-magnitude 16-bit word (BIT15 = negative)."""
    v = int(v)
    if abs(v) > 0x7FFF:
        raise ValueError("sm16 out of range")
    return u16(abs(v) | 0x8000 if v < 0 else v)


def from_sm16(raw: int) -> int:
    return -(raw & 0x7FFF) if raw & 0x8000 else raw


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

    def to_steps(self, w: float) -> int:
        """Joint speed (rad/s) -> goal speed (steps/s, signed), clamped to the register range."""
        s = round(self.sign * w * TICKS_PER_REV / (2 * math.pi))
        return int(min(max(s, -SPEED_MAX_STEPS), SPEED_MAX_STEPS))

    def from_steps(self, steps: int) -> float:
        return self.sign * steps * 2 * math.pi / TICKS_PER_REV


class Port(Protocol):
    def write(self, data: bytes) -> int: ...
    def read(self, n: int) -> bytes: ...
    def reset_input_buffer(self) -> None: ...


class FeetechBus:
    """Joint-level interface with safety clamps (joint limits + per-command rate limit).

    ``wheels`` (joint -> max speed, rad/s) are the servos in wheel mode: they take speeds (``write_speeds``,
    clamped to the max speed and rate limited by ``max_step`` rad/s per command), never positions, and are
    left out of ``read_positions``."""

    def __init__(
        self,
        port: Port,
        joints: dict[str, JointMap],
        limits: dict[str, tuple[float, float]],
        max_step: float = 0.15,
        wheels: dict[str, float] | None = None,
    ):
        self.port, self.joints, self.limits, self.max_step = port, joints, limits, max_step
        self.wheels = dict(wheels or {})
        self._last: dict[str, float] = {}
        self._last_speed: dict[str, float] = dict.fromkeys(self.wheels, 0.0)

    @staticmethod
    def open(device: str, baudrate: int, joints, limits, max_step=0.15, wheels=None) -> FeetechBus:
        import serial  # optional dependency: pip install rhw[hw]

        return FeetechBus(serial.Serial(device, baudrate, timeout=0.02), joints, limits, max_step, wheels)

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
            if name in self.wheels:
                continue
            sid, err, params = parse_status(
                self._txrx(packet(j.id, READ, bytes([ADDR_PRESENT_POSITION, 2])), 8)
            )
            if sid != j.id or len(params) != 2:
                raise OSError(f"bad reply from servo {j.id}")
            out[name] = j.from_ticks(params[0] | (params[1] << 8))
            self._last.setdefault(name, out[name])
        return out

    def read_voltage(self, sid: int) -> float:
        """Supply voltage measured by one servo (V)."""
        rid, err, params = parse_status(self._txrx(packet(sid, READ, bytes([ADDR_PRESENT_VOLTAGE, 1])), 7))
        if rid != sid or len(params) != 1:
            raise OSError(f"bad voltage reply from servo {sid}")
        return round(params[0] * VOLT_PER_UNIT, 1)

    def read_voltages(self) -> dict[str, float]:
        return {n: self.read_voltage(j.id) for n, j in self.joints.items()}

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
        if any(n in self.wheels for n in q):
            raise ValueError("wheels take speeds (write_speeds), not positions")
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

    # ---- wheel mode -------------------------------------------------------------------------------
    def _write1(self, sid: int, addr: int, payload: bytes) -> None:
        rid, err, _ = parse_status(self._txrx(packet(sid, WRITE, bytes([addr]) + payload), 6))
        if rid != sid:
            raise OSError(f"no write acknowledgement from servo {sid}")

    def read_mode(self, sid: int) -> int:
        rid, err, params = parse_status(self._txrx(packet(sid, READ, bytes([ADDR_MODE, 1])), 7))
        if rid != sid or len(params) != 1:
            raise OSError(f"bad mode reply from servo {sid}")
        return params[0]

    def set_wheel_mode(self) -> dict[str, int]:
        """Put the wheel servos (and only those) in wheel mode at speed 0, then read the mode back."""
        out = {}
        for name in self.wheels:
            sid = self.joints[name].id
            self._write1(sid, ADDR_GOAL_SPEED, sm16(0))
            if self.read_mode(sid) != MODE_WHEEL:
                self._write1(sid, ADDR_MODE, bytes([MODE_WHEEL]))
            out[name] = self.read_mode(sid)
            self._last_speed[name] = 0.0
        return out

    def safe_speeds(self, w: dict[str, float]) -> dict[str, float]:
        safe = {}
        for name, v in w.items():
            if name not in self.wheels:
                raise ValueError(f"{name} is not a wheel")
            vmax = self.wheels[name]
            v = min(max(v, -vmax), vmax)
            last = self._last_speed[name]
            safe[name] = min(max(v, last - self.max_step), last + self.max_step)
        return safe

    def write_speeds(self, w: dict[str, float]) -> dict[str, float]:
        safe = self.safe_speeds(w)
        self.port.write(
            sync_write(
                ADDR_GOAL_SPEED,
                2,
                {self.joints[n].id: sm16(self.joints[n].to_steps(v)) for n, v in safe.items()},
            )
        )
        self._last_speed.update(safe)
        return safe

    def stop_wheels(self) -> None:
        """Speed 0 on every wheel at once (stopping is never rate limited)."""
        if self.wheels:
            self.port.write(sync_write(ADDR_GOAL_SPEED, 2, {self.joints[n].id: sm16(0) for n in self.wheels}))
            self._last_speed = dict.fromkeys(self.wheels, 0.0)

    def read_speeds(self) -> dict[str, float]:
        out = {}
        for name in self.wheels:
            j = self.joints[name]
            sid, err, params = parse_status(self._txrx(packet(j.id, READ, bytes([ADDR_PRESENT_SPEED, 2])), 8))
            if sid != j.id or len(params) != 2:
                raise OSError(f"bad speed reply from servo {j.id}")
            out[name] = j.from_steps(from_sm16(params[0] | (params[1] << 8)))
        return out


def from_hardware_yaml(hw: dict, robot) -> tuple[dict[str, JointMap], dict[str, tuple[float, float]]]:
    joints = {n: JointMap(**cfg) for n, cfg in hw["joints"].items()}
    limits = {j.name: (j.lower, j.upper) for j in robot.joints if j.actuator}  # passive joints have no servo
    missing = set(limits) - set(joints)
    if missing:
        raise ValueError(f"hardware.yaml lacks joints: {sorted(missing)}")
    return joints, limits


def sleep_until(t_next: float) -> None:
    dt = t_next - time.perf_counter()
    if dt > 0:
        time.sleep(dt)
