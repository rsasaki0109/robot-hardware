# SPDX-License-Identifier: Apache-2.0
"""Analytic IK/FK for a 3-DoF leg: roll (x) -> pitch (y) -> knee (y), with a constant lateral offset.

Kinematic constants come from ``robot.meta["legs"][<leg>]`` which the robot design generates, so the
controller never hard-codes dimensions. Consistency with the generated MJCF is tested in CI.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Leg3:
    roll_origin: np.ndarray
    pitch_offset_x: float
    lateral: float
    l1: float
    l2: float
    knee_dir: int
    joints: list[str]

    @staticmethod
    def from_meta(meta: dict) -> Leg3:
        return Leg3(
            np.asarray(meta["roll_origin"], float),
            meta["pitch_offset_x"],
            meta["lateral"],
            meta["l1"],
            meta["l2"],
            int(meta["knee_dir"]),
            list(meta["joints"]),
        )

    def fk(self, q) -> np.ndarray:
        q1, q2, q3 = q
        x = self.pitch_offset_x - self.l1 * np.sin(q2) - self.l2 * np.sin(q2 + q3)
        z = -self.l1 * np.cos(q2) - self.l2 * np.cos(q2 + q3)
        y = self.lateral
        c, s = np.cos(q1), np.sin(q1)
        return self.roll_origin + np.array([x, c * y - s * z, s * y + c * z])

    def ik(self, p) -> np.ndarray:
        """Foot centre position (base frame) -> joint angles. Raises ValueError if unreachable."""
        t = np.asarray(p, float) - self.roll_origin
        r = np.hypot(t[1], t[2])
        if r < abs(self.lateral):
            raise ValueError("target too close to roll axis")
        alpha = np.arctan2(t[2], t[1])
        # in the roll-rotated frame the foot is at (lateral, zp) with zp < 0 (leg below the roll axis)
        zp = -np.sqrt(max(r * r - self.lateral**2, 0.0))
        q1 = _wrap(alpha - np.arctan2(zp, self.lateral))
        a = -zp
        b = -(t[0] - self.pitch_offset_x)
        d2 = a * a + b * b
        cos_q3 = (d2 - self.l1**2 - self.l2**2) / (2 * self.l1 * self.l2)
        if cos_q3 > 1 + 1e-9 or cos_q3 < -1 - 1e-9:
            raise ValueError("target out of reach")
        q3 = self.knee_dir * np.arccos(np.clip(cos_q3, -1, 1))
        q2 = np.arctan2(b, a) - np.arctan2(self.l2 * np.sin(q3), self.l1 + self.l2 * np.cos(q3))
        return np.array([q1, q2, q3])


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def legs_from_robot(robot) -> dict[str, Leg3]:
    return {name: Leg3.from_meta(m) for name, m in robot.meta["legs"].items()}
