# SPDX-License-Identifier: Apache-2.0
"""Disturbances for training and for the emulator's stress test: an uneven floor and pushes.

The rough scene (``scene_rough.xml``, written by ``rhw build``) replaces the flat floor with a height field
named ``terrain`` whose data starts at zero; ``rough_floor`` fills it with smooth random bumps (upwards only,
local relief ``height_m``), flat near the origin so the robot can be put down and stand up as on the flat floor.
``Pushes`` changes the base velocity at random times, as a shove from a person or a collision would.

The amplitudes are ASSUMPTIONS about an indoor floor (thresholds, cables, rugs) and a gentle shove, not
measurements.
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
