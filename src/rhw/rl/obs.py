# SPDX-License-Identifier: Apache-2.0
"""The policy observation, defined once and used by the training environment and the runtime.

Joint signals are what the servo bus delivers: positions quantized to encoder ticks, velocities as finite
differences over one control period (the servos do not report a filtered velocity we rely on). Training
with exactly these signals removes one sim2real gap by construction.
"""

from __future__ import annotations

import numpy as np

TICK = 2 * np.pi / 4096  # rad per encoder tick (Feetech STS / Dynamixel X: 12 bit)

# IMU error model (BNO08x, used by the training randomization and by the emulator's hidden truth).
# BNO08X datasheet 1000-3927 v1.17, Fig. 6-14 (nominal values, obtained by simulating 210 characterized
# devices; not bounds): game rotation vector heading drift 0.5 deg/min and non-heading error 2.5 deg
# (dynamic), 1.5 deg (static); calibrated gyroscope accuracy 3.1 deg/s (dynamic). Margins on top of those:
HEADING_DRIFT_DEG_PER_MIN = (-2.0, 2.0)  # 4x the nominal drift, either direction
IMU_FUSION_TILT_DEG = 2.5  # constant tilt error of the reported orientation (dynamic nominal)
IMU_MOUNT_ERROR_DEG = 1.0  # ASSUMPTION: printed mount + board, per axis; check with `rhw hw imu`
GYRO_OBS_SCALE = 0.25  # the observation holds gyro * this
IMU_GYRO_NOISE = np.radians(3.1)  # rad/s, white noise with the datasheet accuracy as its SD
IMU_LATENCY_S = 0.0066  # typical game rotation vector latency at 100 Hz (datasheet Fig. 6-15)


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def quantize(q: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(q, float) / TICK) * TICK


def observation(
    gravity_body: np.ndarray,
    gyro_body: np.ndarray,
    command_vx: float,
    q: np.ndarray,
    dq: np.ndarray,
    last_action: np.ndarray,
    t: float,
    period: float,
    q_nominal: np.ndarray,
    heading_error: float | None = None,
    command_yaw: float | None = None,
) -> np.ndarray:
    """``heading_error`` (rad, IMU yaw relative to the commanded heading) is appended before the phase when the
    policy observes it (policies with ``env.observe_heading``). ``command_yaw`` (rad/s) follows the speed
    command in policies trained with turning (``env.command_yaw`` not (0, 0)); None leaves it out."""
    ph = 2 * np.pi * (t / period)
    parts = [
        gravity_body,
        np.asarray(gyro_body) * GYRO_OBS_SCALE,
        [command_vx * 4],
        [] if command_yaw is None else [command_yaw],
        np.asarray(q) - q_nominal,
        np.asarray(dq) * 0.1,
        last_action,
    ]
    if heading_error is not None:
        parts.append([wrap(heading_error)])
    parts.append([np.sin(ph), np.cos(ph)])
    return np.concatenate(parts)
