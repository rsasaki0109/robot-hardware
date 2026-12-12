# SPDX-License-Identifier: Apache-2.0
"""Open-loop trot gait from analytic leg IK. A baseline for testing the hardware and the sim model,
not a locomotion controller: RL policies (MuJoCo Playground / Isaac Lab) are the intended path."""

from __future__ import annotations

import numpy as np

from .leg3 import Leg3

TROT_OFFSETS = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}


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
        for name, leg in legs.items():
            p = leg.fk([stand_q[j] for j in leg.joints])
            p[2] += body_drop
            self.home[name] = p

    def foot_targets(self, t: float, vx: float = 0.0, vy: float = 0.0) -> dict[str, np.ndarray]:
        out = {}
        stride = np.array([vx, vy]) * self.period * self.duty
        for name, home in self.home.items():
            ph = (t / self.period + TROT_OFFSETS.get(name, 0.0)) % 1.0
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

    def joint_targets(self, t: float, vx: float = 0.0, vy: float = 0.0) -> dict[str, float]:
        q = {}
        for name, p in self.foot_targets(t, vx, vy).items():
            leg = self.legs[name]
            q.update(dict(zip(leg.joints, leg.ik(p))))
        return q
