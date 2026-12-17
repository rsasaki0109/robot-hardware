# SPDX-License-Identifier: Apache-2.0
"""Open-loop trot gait from analytic leg IK. A baseline for testing the hardware and the sim model,
not a locomotion controller: RL policies (MuJoCo Playground / Isaac Lab) are the intended path."""

from __future__ import annotations

import numpy as np

from .leg3 import Leg3

TROT_OFFSETS = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}  # quadruped trot; other legs carry ``phase``


class TrotGait:
    def __init__(
        self,
        legs: dict[str, Leg3],
        stand_q: dict[str, float],
        period: float = 0.4,
        duty: float = 0.5,
        step_height: float = 0.02,
        body_drop: float = 0.0,
    ):
        self.legs = legs
        self.period, self.duty, self.step_height = period, duty, step_height
        self.home = {}
        # gait phase per leg: a leg's own ``phase`` (hexapod tripod), else the quadruped trot pairs
        self.offsets = {n: float(getattr(leg, "phase", TROT_OFFSETS.get(n, 0.0))) for n, leg in legs.items()}
        for name, leg in legs.items():
            p = leg.fk([stand_q[j] for j in leg.joints])
            p[2] += body_drop
            self.home[name] = p

    def foot_targets(
        self, t: float, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0
    ) -> dict[str, np.ndarray]:
        """Foot positions in the body frame. ``wz`` (rad/s) turns: each foot's stance sweep is the ground's
        velocity under it in the body frame, v + wz x p (a turn about the body origin)."""
        out = {}
        for name, home in self.home.items():
            v = np.array([vx - wz * home[1], vy + wz * home[0]])
            stride = v * self.period * self.duty
            ph = (t / self.period + self.offsets[name]) % 1.0
            p = home.copy()
            if ph < self.duty:  # stance: sweep backwards
                s = ph / self.duty
                p[:2] += stride * (0.5 - s)
            else:  # swing: move forward with a smooth bump
                s = (ph - self.duty) / (1 - self.duty)
                blend = 0.5 - 0.5 * np.cos(np.pi * s)
                p[:2] += stride * (blend - 0.5)
                p[2] += self.step_height * np.sin(np.pi * s)
            out[name] = p
        return out

    def joint_targets(
        self, t: float, vx: float = 0.0, vy: float = 0.0, imu=None, wz: float = 0.0
    ) -> dict[str, float]:
        """``imu`` is accepted for the same call as ``BipedGait`` and ignored: the trot has no feedback.
        ``wz``: yaw rate (rad/s), see ``foot_targets``."""
        q = {}
        for name, p in self.foot_targets(t, vx, vy, wz).items():
            leg = self.legs[name]
            q.update(dict(zip(leg.joints, leg.ik(p))))
        return q


def make_gait(robot, model=None, spec: dict | None = None, period: float = 0.4, step_height: float = 0.02):
    """The open-loop baseline gait of a robot: ``TrotGait`` for quadrupeds (``meta.legs``), the tabulated
    ``rhw.control.biped.BipedGait`` for bipeds (``meta.biped``; from ``spec["gait"]`` of a policy if given,
    else tabulated on the MuJoCo ``model``). All have ``joint_targets(t, vx)`` and ``period``."""
    if robot.meta.get("biped"):
        from .biped import BipedGait

        if spec is not None and spec.get("gait"):
            return BipedGait(robot, spec=spec["gait"])
        return BipedGait(robot, model)
    from .leg3 import legs_from_robot

    return TrotGait(legs_from_robot(robot), robot.poses["stand"], period=period, step_height=step_height)
