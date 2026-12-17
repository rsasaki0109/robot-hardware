# SPDX-License-Identifier: Apache-2.0
"""A battery cell pack for simulation: open-circuit voltage against state of charge and an internal resistance
(catalog ``sim.ocv``, ``sim.internal_resistance``, both ASSUMPTIONS unless measured). The load is given as a
power (rotors: thrust over the motor's published efficiency) plus a constant current (electronics), so the current
rises as the voltage sags. Sim only and UNVERIFIED."""

from __future__ import annotations

import numpy as np


class Battery:
    def __init__(self, item, soc: float = 1.0):
        e = item.get("electrical")
        self.cells = int(e.get("cells", 1))
        self.capacity_c = float(e["capacity_ah"]) * 3600.0
        self.v_min = float(e["voltage_min"]) * self.cells
        ocv = np.asarray(item.get("sim.ocv"), float)
        self.soc_pts, self.ocv_pts = ocv[:, 0], ocv[:, 1] * self.cells
        self.r = float(item.get("sim.internal_resistance"))
        self.soc = float(soc)
        self.current = 0.0

    def ocv(self, soc: float | None = None) -> float:
        return float(np.interp(self.soc if soc is None else soc, self.soc_pts, self.ocv_pts))

    def terminal(
        self, power_w: float, current_a: float = 0.0, soc: float | None = None
    ) -> tuple[float, float]:
        """(voltage, current) under a load of ``power_w`` plus ``current_a``: V = ocv - R (P / V + I0), the larger
        root. None of a real cell's dynamics (no RC polarisation, no temperature)."""
        a = self.ocv(soc) - self.r * current_a
        disc = a * a - 4.0 * self.r * power_w
        if disc < 0:  # the cell cannot deliver that power: it collapses (half its open-circuit voltage)
            return a / 2, power_w / (a / 2) + current_a
        v = (a + np.sqrt(disc)) / 2
        return float(v), float(power_w / v + current_a)

    def voltage(self) -> float:
        """Terminal voltage under the last step's current (what the next step's rotors see)."""
        return self.ocv() - self.r * self.current

    def step(self, current_a: float, dt: float) -> None:
        self.current = float(current_a)
        self.soc -= self.current * dt / self.capacity_c
