# SPDX-License-Identifier: Apache-2.0
"""BNO08x (BNO085 / BNO086) IMU driver: SHTP / SH-2 protocol over I2C. numpy and the standard library only.

What the runtime needs from the IMU, in the robot's base frame:
    read()    -> (gravity direction, angular rate)   from the game rotation vector + calibrated gyroscope
    heading() -> relative yaw (rad, arbitrary zero, drifts slowly: no magnetometer)

Protocol facts and their sources (nothing here is from memory):
    CEVA sh2 reference library (github.com/ceva-dsp/sh2: shtp.c, sh2.c, sh2_SensorValue.c), Apache-2.0
    CEVA BNO08X datasheet 1000-3927 v1.17: I2C address 0x4A/0x4B (SA0), SCL <= 400 kHz,
        "If the BNO085 is polled and it has no data to send it will stretch the clock",
        H_INTN signals data to read; game rotation vector: no heading reference, drifts in yaw
    Adafruit_BNO08x i2chal_read: read the 4-byte header, then the whole packet (header sent again)

Because a BNO085 stretches the clock when it has nothing to send, the driver reads only while the device's
interrupt line (H_INTN, active low) says data is ready: the transport's ``data_ready()``.

STATUS: UNVERIFIED on hardware. Exercised only against ``drivers.emulator.EmulatedBno08x``, which implements
the same byte protocol from the same sources (so it cannot catch a misreading of them). Check the axes on the
bench with ``rhw hw imu`` before trusting it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Protocol

import numpy as np

ADDRESSES = (0x4A, 0x4B)  # 7-bit, SA0 low / high (datasheet 1.2.2.1)
HEADER_LEN = 4
CONTINUATION = 0x8000

# SHTP channels (sh2.c)
CHAN_COMMAND = 0  # SHTP command / advertisement: not used by this driver
CHAN_EXECUTABLE = 1
CHAN_CONTROL = 2
CHAN_INPUT = 3

EXEC_RESET = 1  # host -> device; device -> host 1 = reset complete
EXEC_RESET_COMPLETE = 1

SET_FEATURE = 0xFD
GET_FEATURE_RESPONSE = 0xFC
PRODUCT_ID_REQUEST = 0xF9
PRODUCT_ID_RESPONSE = 0xF8
TIMESTAMP_REBASE = 0xFA
BASE_TIMESTAMP = 0xFB

ACCELEROMETER = 0x01
GYROSCOPE_CALIBRATED = 0x02
ROTATION_VECTOR = 0x05
GRAVITY = 0x06
GAME_ROTATION_VECTOR = 0x08

# record lengths in an input packet (sh2.c sh2ReportLens); an unknown id ends parsing of that packet
REPORT_LEN = {
    ACCELEROMETER: 10,
    GYROSCOPE_CALIBRATED: 10,
    ROTATION_VECTOR: 14,
    GRAVITY: 10,
    GAME_ROTATION_VECTOR: 12,
    TIMESTAMP_REBASE: 5,
    BASE_TIMESTAMP: 5,
}
Q = {GYROSCOPE_CALIBRATED: 9, GAME_ROTATION_VECTOR: 14}  # fixed-point Q points (sh2_SensorValue.c)


class ImuError(RuntimeError):
    pass


class Transport(Protocol):
    """One I2C transaction per call, to the device's address."""

    def read(self, n: int) -> bytes: ...
    def write(self, data: bytes) -> int: ...
    def data_ready(self) -> bool: ...


def header(length: int, channel: int, seq: int, continuation: bool = False) -> bytes:
    n = length | (CONTINUATION if continuation else 0)
    return bytes([n & 0xFF, (n >> 8) & 0xFF, channel, seq & 0xFF])


def set_feature(report_id: int, interval_us: int) -> bytes:
    """Set Feature command (17 bytes, little-endian as the device's packed struct)."""
    return struct.pack("<BBBHIII", SET_FEATURE, report_id, 0, 0, interval_us, 0, 0)


def quat_to_matrix(i: float, j: float, k: float, r: float) -> np.ndarray:
    """Rotation taking sensor-frame vectors to the reference (world) frame."""
    n = np.sqrt(i * i + j * j + k * k + r * r) or 1.0
    i, j, k, r = i / n, j / n, k / n, r / n
    return np.array(
        [
            [1 - 2 * (j * j + k * k), 2 * (i * j - k * r), 2 * (i * k + j * r)],
            [2 * (i * j + k * r), 1 - 2 * (i * i + k * k), 2 * (j * k - i * r)],
            [2 * (i * k - j * r), 2 * (j * k + i * r), 1 - 2 * (i * i + j * j)],
        ]
    )


def matrix_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Inverse of ``quat_to_matrix``: (i, j, k, real) with real >= 0."""
    r = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    i = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    j = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    k = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    i = np.copysign(i, R[2, 1] - R[1, 2])
    j = np.copysign(j, R[0, 2] - R[2, 0])
    k = np.copysign(k, R[1, 0] - R[0, 1])
    return float(i), float(j), float(k), float(r)


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


@dataclass
class ImuConfig:
    """``imu:`` block of hardware.yaml."""

    port: str = "/dev/i2c-1"
    address: int = 0x4A
    rate_hz: float = 100.0
    mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)  # sensor axes in the base frame
    int_gpio: str | None = None  # "<chip>:<line>" of H_INTN, e.g. "/dev/gpiochip0:4"

    @property
    def mount(self) -> np.ndarray:
        """R_bs: sensor-frame vectors -> base-frame vectors."""
        return rpy_matrix(*np.radians(self.mount_rpy_deg))

    @classmethod
    def from_hardware_yaml(cls, hw: dict) -> ImuConfig:
        if "imu" not in hw:
            raise ValueError("hardware.yaml has no `imu:` block")
        d = dict(hw["imu"])
        if d.pop("driver", "bno08x") != "bno08x":
            raise ValueError("only the bno08x IMU driver exists")
        if "mount_rpy_deg" in d:
            d["mount_rpy_deg"] = tuple(float(v) for v in d["mount_rpy_deg"])
        cfg = cls(**d)
        if cfg.address not in ADDRESSES:
            raise ValueError(f"BNO08x I2C address must be one of {[hex(a) for a in ADDRESSES]}")
        return cfg


class Bno08x:
    """Polls input reports and keeps the latest of each. ``clock`` has ``now()`` and ``sleep_until(t)``."""

    def __init__(self, port: Transport, clock, mount: np.ndarray | None = None, rate_hz: float = 100.0):
        self.port, self.clock = port, clock
        self.mount = np.eye(3) if mount is None else np.asarray(mount, float)
        self.interval_us = int(round(1e6 / rate_hz))
        self.stale_s = max(0.05, 5.0 / rate_hz)  # no fresh orientation for this long -> ImuError
        self.out_seq = [0] * 6
        self.in_seq: dict[int, int] = {}
        self.dropped = 0  # packets missed (sequence gaps)
        self.packets = 0
        self.quat: tuple[float, float, float, float] | None = None
        self.gyro_sensor: np.ndarray | None = None
        self.status = {GAME_ROTATION_VECTOR: -1, GYROSCOPE_CALIBRATED: -1}  # 2-bit accuracy, -1 = none yet
        self.t_quat = self.t_gyro = -np.inf
        self.reset_seen = False

    # --- transport ---------------------------------------------------------------------------------
    def _send(self, channel: int, payload: bytes) -> None:
        self.port.write(header(len(payload) + HEADER_LEN, channel, self.out_seq[channel]) + payload)
        self.out_seq[channel] = (self.out_seq[channel] + 1) & 0xFF

    def _read_packet(self) -> tuple[int, bytes] | None:
        hdr = self.port.read(HEADER_LEN)
        if len(hdr) < HEADER_LEN:
            raise ImuError("short read: I2C transaction failed")
        n = (hdr[0] | (hdr[1] << 8)) & ~CONTINUATION
        if n == 0:
            return None  # BNO086 answers an empty poll with a zero-length packet
        if n < HEADER_LEN:
            raise ImuError(f"bad SHTP length {n}")
        if hdr[1] & 0x80:
            raise ImuError("fragmented SHTP packet: not expected for the reports this driver enables")
        data = self.port.read(n)
        if len(data) < n or data[2] != hdr[2]:
            raise ImuError("SHTP packet changed between header read and packet read")
        ch, seq = data[2], data[3]
        if ch in self.in_seq and seq != (self.in_seq[ch] + 1) & 0xFF:
            self.dropped += (seq - self.in_seq[ch] - 1) & 0xFF
        self.in_seq[ch] = seq
        self.packets += 1
        return ch, bytes(data[HEADER_LEN:n])

    # --- protocol ----------------------------------------------------------------------------------
    def _handle(self, ch: int, p: bytes) -> None:
        if ch == CHAN_EXECUTABLE and p[:1] == bytes([EXEC_RESET_COMPLETE]):
            self.reset_seen = True
        elif ch == CHAN_INPUT:
            self._parse_input(p)
        # channel 0 (advertisement) and 2 (feature/product responses) are not needed

    def _parse_input(self, p: bytes) -> None:
        now = self.clock.now()
        i = 0
        while i < len(p):
            rid = p[i]
            n = REPORT_LEN.get(rid)
            if n is None or i + n > len(p):
                return  # unknown record: lengths of the rest are unknown, skip the packet's remainder
            rec = p[i : i + n]
            if rid == GAME_ROTATION_VECTOR:
                v = struct.unpack_from("<hhhh", rec, 4)
                self.quat = tuple(x / (1 << Q[rid]) for x in v)
                self.status[rid], self.t_quat = rec[2] & 0x03, now
            elif rid == GYROSCOPE_CALIBRATED:
                v = struct.unpack_from("<hhh", rec, 4)
                self.gyro_sensor = np.array(v, float) / (1 << Q[rid])
                self.status[rid], self.t_gyro = rec[2] & 0x03, now
            i += n

    def poll(self, max_packets: int = 64) -> int:
        """Read what the device has (only while H_INTN says so). Returns the number of packets read."""
        k = 0
        while k < max_packets and self.port.data_ready():
            pkt = self._read_packet()
            if pkt is None:
                break
            self._handle(*pkt)
            k += 1
        return k

    def drain(self) -> int:
        """Read everything queued (after the host was busy elsewhere, e.g. waiting for a person)."""
        return self.poll(max_packets=100_000)

    def start(self, timeout_s: float = 1.0) -> None:
        """Soft reset, wait for "reset complete", enable the two reports, wait for both."""
        self._send(CHAN_EXECUTABLE, bytes([EXEC_RESET]))
        self._wait(lambda: self.reset_seen, timeout_s, "no reset-complete from the IMU (wiring, address?)")
        for rid in (GAME_ROTATION_VECTOR, GYROSCOPE_CALIBRATED):
            self._send(CHAN_CONTROL, set_feature(rid, self.interval_us))
        self._wait(
            lambda: self.quat is not None and self.gyro_sensor is not None, timeout_s, "no IMU reports"
        )

    def _wait(self, cond, timeout_s: float, msg: str) -> None:
        t0 = self.clock.now()
        while True:
            self.poll()
            if cond():
                return
            if self.clock.now() - t0 > timeout_s:
                raise ImuError(msg)
            self.clock.sleep_until(self.clock.now() + 0.001)

    # --- what the runtime uses ------------------------------------------------------------------------
    def orientation(self) -> np.ndarray:
        """R_wb: base-frame vectors -> IMU reference frame (z up, arbitrary heading). Raises if stale."""
        self.poll()
        now = self.clock.now()
        if self.quat is None or now - self.t_quat > self.stale_s or now - self.t_gyro > self.stale_s:
            raise ImuError(f"IMU data older than {self.stale_s * 1e3:.0f} ms")
        return quat_to_matrix(*self.quat) @ self.mount.T

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """(gravity direction, angular rate rad/s), both in the base frame."""
        R = self.orientation()
        return R.T @ np.array([0.0, 0.0, -1.0]), self.mount @ self.gyro_sensor

    def heading(self) -> float:
        R = self.orientation()
        return float(np.arctan2(R[1, 0], R[0, 0]))


class LinuxI2C:
    """/dev/i2c-N transport (i2c-dev ioctl, no extra package). H_INTN through ``int_line`` (callable that
    returns True while the line is low). UNVERIFIED on hardware."""

    I2C_SLAVE = 0x0703

    def __init__(self, path: str, address: int, int_line):
        import fcntl
        import os

        self._os = os
        self.fd = os.open(path, os.O_RDWR)
        fcntl.ioctl(self.fd, self.I2C_SLAVE, address)
        self.int_line = int_line

    def read(self, n: int) -> bytes:
        return self._os.read(self.fd, n)

    def write(self, data: bytes) -> int:
        return self._os.write(self.fd, data)

    def data_ready(self) -> bool:
        return bool(self.int_line())

    def close(self) -> None:
        self._os.close(self.fd)


def gpiod_int_line(spec: str):
    """``"/dev/gpiochip0:4"`` -> callable, True while H_INTN is low. Needs the ``gpiod`` (v2) package."""
    import gpiod  # optional dependency, imported only on real hardware

    chip, line = spec.rsplit(":", 1)
    req = gpiod.request_lines(
        chip,
        consumer="rhw-bno08x",
        config={int(line): gpiod.LineSettings(direction=gpiod.line.Direction.INPUT)},
    )
    return lambda: req.get_value(int(line)) == gpiod.line.Value.INACTIVE


def open_real(cfg: ImuConfig, clock) -> Bno08x:
    if not cfg.int_gpio:
        raise ImuError(
            "hardware.yaml imu.int_gpio is not set: the driver reads only when H_INTN is low, because a BNO085 "
            "stretches the I2C clock when it has nothing to send"
        )
    imu = Bno08x(LinuxI2C(cfg.port, cfg.address, gpiod_int_line(cfg.int_gpio)), clock, cfg.mount, cfg.rate_hz)
    imu.start()
    return imu
