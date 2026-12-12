# SPDX-License-Identifier: Apache-2.0
"""The policy observation, defined once and used by the training environment and the runtime.

Joint signals are what the servo bus delivers: positions quantized to encoder ticks, velocities as finite
differences over one control period (the servos do not report a filtered velocity we rely on). Training
with exactly these signals removes one sim2real gap by construction.
"""

from __future__ import annotations

import numpy as np

TICK = 2 * np.pi / 4096  # rad per encoder tick (Feetech STS / Dynamixel X: 12 bit)

# Heading comes from the IMU's relative orientation (no magnetometer, e.g. a BNO085 "game rotation vector"),
# which drifts slowly in yaw. ASSUMPTION, not a datasheet value: up to 2 deg/min either way. Randomized in
# training and in the emulator; replace with a measured bound once an IMU has been logged on the bench.
HEADING_DRIFT_DEG_PER_MIN = (-2.0, 2.0)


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
) -> np.ndarray:
    """``heading_error`` (rad, IMU yaw relative to the commanded heading) is appended before the phase when the
    policy observes it (policies with ``env.observe_heading``)."""
    ph = 2 * np.pi * (t / period)
    parts = [
        gravity_body,
        np.asarray(gyro_body) * 0.25,
        [command_vx * 4],
        np.asarray(q) - q_nominal,
        np.asarray(dq) * 0.1,
        last_action,
    ]
    if heading_error is not None:
        parts.append([wrap(heading_error)])
    parts.append([np.sin(ph), np.cos(ph)])
    return np.concatenate(parts)
