# SPDX-License-Identifier: Apache-2.0
"""Disturbances for training and for the emulator's stress test: an uneven floor and pushes.

The rough scene (``scene_rough.xml``, written by ``rhw build``) replaces the flat floor with a height field
named ``terrain`` whose data starts at zero; ``rough_floor`` fills it with smooth random bumps (upwards only,
local relief ``height_m``), flat near the origin so the robot can be put down and stand up as on the flat floor.
``Pushes`` changes the base velocity at random times, as a shove from a person or a collision would.

The amplitudes are ASSUMPTIONS about an indoor floor (thresholds, cables, rugs) and a gentle shove, not
measurements. The shove is scaled to the robot (``standard_push``): the same push is much harder for a tall robot
on small feet than for a low one on a wide stance, so the gate's stress push is the one that moves the capture
point by the same multiple (``CAPTURE_RATIO``) of the robot's support margin.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

HFIELD = "terrain"


def rough_floor(
    m: mujoco.MjModel,
    rng: np.random.Generator,
    height_m: float,
    corr_m: float = 0.06,
    flat_radius_m: float = 0.25,
) -> None:
    """Fill the ``terrain`` height field with bumps of peak ``height_m`` and correlation length ``corr_m``."""
    hid = m.hfield(HFIELD).id
    nr, nc = int(m.hfield_nrow[hid]), int(m.hfield_ncol[hid])
    sx, sy, sz, _ = m.hfield_size[hid]
    adr = int(m.hfield_adr[hid])
    if height_m <= 0:
        m.hfield_data[adr : adr + nr * nc] = 0.0
        return
    # white noise smoothed with a Gaussian in the frequency domain (numpy only)
    noise = rng.normal(size=(nr, nc))
    ky = np.fft.fftfreq(nr, d=2 * sy / (nr - 1))
    kx = np.fft.rfftfreq(nc, d=2 * sx / (nc - 1))
    g = np.exp(-2 * (np.pi * corr_m) ** 2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    h = np.fft.irfft2(np.fft.rfft2(noise) * g, s=(nr, nc))
    # height_m ~ 4 standard deviations: the local peak-to-peak relief, clipped into [0, height_m]
    h = np.clip((h - h.mean()) / (h.std() or 1.0) * height_m / 4, -height_m / 2, height_m / 2) + height_m / 2
    y = np.linspace(-sy, sy, nr)[:, None]
    x = np.linspace(-sx, sx, nc)[None, :]
    r = np.hypot(x, y)
    h *= np.clip((r - flat_radius_m) / 0.2, 0.0, 1.0)  # flat (at 0) where the robot is put down
    m.hfield_data[adr : adr + nr * nc] = (h / sz).ravel()  # row-major, rows along y


def floor_height(m: mujoco.MjModel, x: float, y: float) -> float:
    """Height of the rough floor at (x, y) (nearest sample), 0 for scenes without one."""
    try:
        hid = m.hfield(HFIELD).id
    except KeyError:
        return 0.0
    nr, nc = int(m.hfield_nrow[hid]), int(m.hfield_ncol[hid])
    sx, sy, sz, _ = m.hfield_size[hid]
    i = int(np.clip(round((y + sy) / (2 * sy) * (nr - 1)), 0, nr - 1))
    j = int(np.clip(round((x + sx) / (2 * sx) * (nc - 1)), 0, nc - 1))
    return float(m.hfield_data[int(m.hfield_adr[hid]) + i * nc + j] * sz)


@dataclass
class Pushes:
    """Horizontal kicks to the base: every ``interval_s`` (uniform), a velocity change of
    ``dv_mps * uniform(0.5, 1)`` in a random horizontal direction. ``dv_mps = 0`` disables them."""

    dv_mps: float = 0.0
    interval_s: tuple[float, float] = (2.0, 4.0)

    def start(self, rng: np.random.Generator, t0: float) -> None:
        self.rng = rng
        self.next_t = t0 + rng.uniform(*self.interval_s)
        self.count = 0

    def maybe_push(self, d: mujoco.MjData, t: float) -> bool:
        if self.dv_mps <= 0 or t < self.next_t:
            return False
        ang = self.rng.uniform(0, 2 * np.pi)
        dv = self.dv_mps * self.rng.uniform(0.5, 1.0)
        d.qvel[0] += dv * np.cos(ang)
        d.qvel[1] += dv * np.sin(ang)
        self.next_t = t + self.rng.uniform(*self.interval_s)
        self.count += 1
        return True


# ASSUMPTION: the gate's stress push moves the instantaneous capture point (dv / omega0, omega0 = sqrt(g / h))
# by this multiple of the support margin (distance from the CoM to the nearest edge of the support polygon in
# the stand pose). Chosen so that Q1, on which the stress test was first set (0.5 m/s), keeps 0.5 m/s.
CAPTURE_RATIO = 0.966


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2D points, Andrew's monotone chain."""
    pts = sorted(map(tuple, np.round(points, 9)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo: list = []
    up: list = []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def support_margin(polygon: np.ndarray, point: np.ndarray) -> float:
    """Distance from ``point`` (inside) to the nearest edge of the convex ``polygon`` (counter-clockwise)."""
    d = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        e = b - a
        d.append(float((e[0] * (point[1] - a[1]) - e[1] * (point[0] - a[0])) / np.linalg.norm(e)))
    return min(d)


def standard_push(robot, m: mujoco.MjModel, base_dv_ratio: float = CAPTURE_RATIO) -> dict:
    """The gate's stress push for this robot (m/s) and how it was derived: CoM height h and position in the
    ``stand`` keyframe of the MuJoCo model, the support polygon of the ground-contact sites (``foot``, ``toe_*``,
    ``heel_*`` at the lowest level) in the stand pose. push = CAPTURE_RATIO * omega0 * margin."""
    from .model import site_positions

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.mj_forward(m, d)
    base = int(m.jnt_bodyid[0])
    com = d.subtree_com[base] - d.xpos[base]  # base frame (the stand pose is level)
    h = float(d.subtree_com[base][2] - floor_height(m, *d.subtree_com[base][:2]))
    sites = site_positions(robot, robot.poses["stand"])
    pts = {
        k: v
        for k, v in sites.items()
        if k.split("/")[-1] == "foot" or k.split("/")[-1].startswith(("toe", "heel"))
    }
    if not pts:
        raise ValueError(f"{robot.name}: no foot/toe/heel sites to define the support polygon")
    zmin = min(v[2] for v in pts.values())
    poly = _hull(np.array([v[:2] for v in pts.values() if v[2] < zmin + 0.003]))
    if len(poly) < 3:
        raise ValueError(f"{robot.name}: the ground-contact sites do not span a support polygon")
    margin = support_margin(poly, com[:2])
    if margin <= 0:
        raise ValueError(f"{robot.name}: the CoM is outside the support polygon in the stand pose")
    omega0 = float(np.sqrt(9.81 / h))
    return {
        "push_dv": round(base_dv_ratio * omega0 * margin, 3),
        "com_height_m": round(h, 4),
        "support_margin_m": round(margin, 4),
        "capture_ratio": base_dv_ratio,
    }
