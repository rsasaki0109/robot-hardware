# SPDX-License-Identifier: Apache-2.0
"""Analytic IK/FK for 3-DoF legs: ``Leg3`` is roll (x) -> pitch (y) -> knee (y) with a constant lateral offset
(Q1's mammal-like legs); ``LegYPK`` is yaw (z) -> pitch -> knee in a vertical plane that the yaw turns
(the sprawled legs of a hexapod).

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


@dataclass
class LegYPK:
    """Yaw -> pitch -> knee leg (``meta.legs[<leg>]["type"] == "yaw_pitch_knee"``).

    The yaw axis is vertical at ``hip_origin``; at yaw 0 the leg points along ``mount_yaw`` (rad, from +x). In
    that leg frame (x' outward, y' left of the leg, z up) the pitch axis is at (coxa, 0, pitch_z), the knee at
    distance l1 along the femur and the foot at l2 along the tibia, the femur/tibia plane being ``lateral``
    (y') from the yaw axis. Positive pitch raises the femur; the knee bends the tibia down (q3 < 0).
    ``phase`` is the leg's offset in the gait cycle (0 or 0.5 for a tripod)."""

    hip_origin: np.ndarray
    mount_yaw: float
    coxa: float
    pitch_z: float
    lateral: float
    l1: float
    l2: float
    joints: list[str]
    phase: float = 0.0

    @staticmethod
    def from_meta(meta: dict) -> LegYPK:
        return LegYPK(
            np.asarray(meta["hip_origin"], float),
            float(meta["mount_yaw"]),
            meta["coxa"],
            meta["pitch_z"],
            meta["lateral"],
            meta["l1"],
            meta["l2"],
            list(meta["joints"]),
            float(meta.get("phase", 0.0)),
        )

    def fk(self, q) -> np.ndarray:
        q1, q2, q3 = q
        x = self.coxa + self.l1 * np.cos(q2) + self.l2 * np.cos(q2 + q3)
        z = self.pitch_z + self.l1 * np.sin(q2) + self.l2 * np.sin(q2 + q3)
        c, s = np.cos(self.mount_yaw + q1), np.sin(self.mount_yaw + q1)
        return self.hip_origin + np.array([c * x - s * self.lateral, s * x + c * self.lateral, z])

    def ik(self, p) -> np.ndarray:
        """Foot centre position (base frame) -> joint angles. Raises ValueError if unreachable."""
        t = np.asarray(p, float) - self.hip_origin
        rho = np.hypot(t[0], t[1])
        if rho <= abs(self.lateral):
            raise ValueError("target too close to the yaw axis")
        x = np.sqrt(rho * rho - self.lateral**2)
        q1 = _wrap(np.arctan2(t[1], t[0]) - np.arctan2(self.lateral, x) - self.mount_yaw)
        r, z = x - self.coxa, t[2] - self.pitch_z
        cos_q3 = (r * r + z * z - self.l1**2 - self.l2**2) / (2 * self.l1 * self.l2)
        if cos_q3 > 1 + 1e-9 or cos_q3 < -1 - 1e-9:
            raise ValueError("target out of reach")
        q3 = -np.arccos(np.clip(cos_q3, -1, 1))
        q2 = np.arctan2(z, r) - np.arctan2(self.l2 * np.sin(q3), self.l1 + self.l2 * np.cos(q3))
        return np.array([q1, q2, q3])


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


LEG_TYPES = {"roll_pitch_knee": Leg3, "yaw_pitch_knee": LegYPK}


def legs_from_robot(robot) -> dict[str, Leg3 | LegYPK]:
    return {
        name: LEG_TYPES[m.get("type", "roll_pitch_knee")].from_meta(m)
        for name, m in robot.meta["legs"].items()
    }
