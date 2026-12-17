# SPDX-License-Identifier: Apache-2.0
"""Hydrostatics and thrusters for underwater robots (``meta.underwater``).

Displacement is summed from three kinds of part, each at its own centroid (link frame of the root; underwater
robots are single rigid bodies here):

- printed parts: the plastic itself, mass / material density. ASSUMPTION: infill floods (no trapped air);
- purchased parts with a published weight in water (``mass_in_water``): (mass - mass_in_water) / rho_fresh;
- the sealed hull (``meta.underwater.hull``: outer volume and centroid, computed by robot.py from the
  enclosure's published dimensions). Everything inside it displaces nothing of its own.

Penetrators, screws and cables outside the hull are left out (a few grams).

Thrust is a force along each thruster's axis, in newtons, from the catalog's published thrust/current table.
Sim only and UNVERIFIED.
"""

from __future__ import annotations

import numpy as np

G = 9.81
RHO_FRESH = 1000.0  # kg/m^3, the medium the catalog's "weight in water" figures refer to
KGF = 9.80665


def thrust_table(item) -> tuple[np.ndarray, np.ndarray]:
    """(thrust N, current A) from the catalog curve, sorted by thrust."""
    pts = np.asarray(item.get("performance.curve"), float)
    f, i = pts[:, 2] * KGF, pts[:, 1]
    order = np.argsort(f, kind="stable")
    return f[order], i[order]


def max_thrust(item) -> tuple[float, float]:
    """(forward, reverse) full-throttle thrust in N, both positive."""
    f, _ = thrust_table(item)
    return float(f.max()), float(-f.min())


def current_at(item, thrust_n: float) -> float:
    """Current (A) drawn for a thrust (N, negative = reverse), interpolated in the published table."""
    f, i = thrust_table(item)
    if thrust_n >= 0:
        sel = f >= 0
    else:
        sel = f <= 0
    fs, is_ = f[sel], i[sel]
    return float(np.interp(thrust_n, fs, is_))


def command_limits(robot, cat) -> dict[str, tuple[float, float]]:
    """Per thruster (reverse, forward) thrust in N the runtime may command: the full-throttle thrust times
    ``hardware.yaml: safety.thrust_limit``."""
    lim = float(robot.meta.get("hardware", {}).get("safety", {}).get("thrust_limit", 1.0))
    out = {}
    for t in robot.thrusters:
        fwd, rev = max_thrust(cat[t.item])
        out[t.name] = (-lim * rev, lim * fwd)
    return out


def hydrostatics(res) -> dict:
    """Mass, displacement, centre of gravity and centre of buoyancy (root link frame, metres)."""
    from .checks import _link_shapes

    robot, cat = res.robot, res.catalog
    uw = robot.meta["underwater"]
    rho = float(uw.get("water_density", RHO_FRESH))
    root = robot.root
    if len(robot.links) != 1:
        raise ValueError("hydrostatics: underwater robots are single rigid bodies for now")
    parts: list[tuple[str, float, np.ndarray]] = []  # (name, displaced m^3, centroid m)
    shapes = dict(_link_shapes(res)[root])
    lk = robot.link(root)
    for pp in lk.printed:
        mat = cat.material(pp.material)
        info = next(i for i in res.printed if i.geometry_key == pp.geometry_key)
        c = shapes[pp.geometry_key].center()
        parts.append((pp.name, info.mass_kg / mat.density, np.array([c.X, c.Y, c.Z]) * 1e-3))
    for pp in lk.purchased:
        item = cat[pp.item]
        miw = item.get("mass_in_water")
        if miw is None:
            continue
        m = pp.mass if pp.mass is not None else item.mass
        parts.append((pp.label or pp.item, (m - miw) / RHO_FRESH, np.asarray(pp.pose.xyz, float)))
    hull = uw["hull"]
    parts.append(("hull", float(hull["volume_m3"]), np.asarray(hull["center"], float)))
    vol = sum(v for _, v, _ in parts)
    cob = sum(v * c for _, v, c in parts) / vol
    mp = res.props[root]
    mass, cog = float(mp.mass), np.asarray(mp.com, float)
    buoy = rho * vol * G
    return {
        "water_density": rho,
        "volume_m3": vol,
        "mass_kg": mass,
        "weight_n": mass * G,
        "buoyancy_n": buoy,
        "net_buoyancy_n": buoy - mass * G,  # > 0: floats up
        "cob": cob,
        "cog": cog,
        "bg_m": float(cob[2] - cog[2]),  # centre of buoyancy above the centre of gravity: righting
        "parts": [(n, v, c.tolist()) for n, v, c in parts],
    }
