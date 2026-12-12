# SPDX-License-Identifier: Apache-2.0
"""The policy observation, defined once and used by the training environment and the runtime.

Joint signals are what the servo bus delivers: positions quantized to encoder ticks, velocities as finite
differences over one control period (the servos do not report a filtered velocity we rely on). Training
with exactly these signals removes one sim2real gap by construction.
"""

from __future__ import annotations

import numpy as np

TICK = 2 * np.pi / 4096  # rad per encoder tick (Feetech STS / Dynamixel X: 12 bit)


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
) -> np.ndarray:
    ph = 2 * np.pi * (t / period)
    return np.concatenate(
        [
            gravity_body,
            np.asarray(gyro_body) * 0.25,
            [command_vx * 4],
            np.asarray(q) - q_nominal,
            np.asarray(dq) * 0.1,
            last_action,
            [np.sin(ph), np.cos(ph)],
        ]
    )
