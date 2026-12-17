# SPDX-License-Identifier: Apache-2.0
"""Thrust and current of propeller thrusters and rotors (``Robot.thrusters``) from catalog data.

Two kinds of catalog data:

- a published table ``performance.curve`` of [command, current A, thrust kgf] rows, forward and reverse
  (underwater thrusters);
- one published point, ``performance.max_thrust_g`` at ``performance.efficiency_g_per_w`` (small drone motors).
  Thrust is then taken to scale with the square of the command (ASSUMPTION: thrust ~ rpm^2, rpm ~ command) and
  current is the thrust over that efficiency at ``performance.voltage`` (over-estimates part-throttle current).
  Rotors push one way only.

Sim only and UNVERIFIED.
"""

from __future__ import annotations

import numpy as np

KGF = 9.80665


def _rotor(item) -> bool:
    return item.get("performance.curve") is None


def thrust_table(item) -> tuple[np.ndarray, np.ndarray]:
    """(thrust N, current A), sorted by thrust."""
    if _rotor(item):
        tmax = item.get("performance.max_thrust_g") * 1e-3 * KGF
        f = np.linspace(0.0, tmax, 21)
        i = f / KGF * 1e3 / item.get("performance.efficiency_g_per_w") / item.get("performance.voltage")
        return f, i
    pts = np.asarray(item.get("performance.curve"), float)
    f, i = pts[:, 2] * KGF, pts[:, 1]
    order = np.argsort(f, kind="stable")
    return f[order], i[order]


def max_thrust(item) -> tuple[float, float]:
    """(forward, reverse) full-throttle thrust in N, both >= 0 (reverse 0 for a rotor)."""
    f, _ = thrust_table(item)
    return float(f.max()), float(-f.min())


def current_at(item, thrust_n: float) -> float:
    """Current (A) drawn for a thrust (N, negative = reverse), interpolated in the table."""
    f, i = thrust_table(item)
    sel = f >= 0 if thrust_n >= 0 else f <= 0
    return float(np.interp(thrust_n, f[sel], i[sel]))


def command_limits(robot, cat) -> dict[str, tuple[float, float]]:
    """Per thruster (reverse, forward) thrust in N the runtime may command: the full-throttle thrust times
    ``hardware.yaml: safety.thrust_limit``."""
    lim = float(robot.meta.get("hardware", {}).get("safety", {}).get("thrust_limit", 1.0))
    out = {}
    for t in robot.thrusters:
        fwd, rev = max_thrust(cat[t.item])
        out[t.name] = (-lim * rev, lim * fwd)
    return out
