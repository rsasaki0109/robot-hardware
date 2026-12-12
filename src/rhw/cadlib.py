# SPDX-License-Identifier: Apache-2.0
"""Reusable build123d helpers (millimetres). Robot-specific parts live in robots/<name>/."""

from __future__ import annotations

import numpy as np
from build123d import Axis, Box, Cylinder, Matrix, Pos, Shape

from .catalog import Item
from .geometry import Pose


def to_mm_matrix(pose: Pose) -> Matrix:
    T = pose.matrix().copy()
    T[:3, 3] *= 1000.0
    return Matrix(T.tolist())


def place(shape: Shape, pose: Pose) -> Shape:
    """Move a mm-shape defined in a local frame into its parent frame (pose in metres)."""
    return shape.transform_shape(to_mm_matrix(pose))


def servo_geometry(item: Item) -> dict:
    g = item.get("geometry")
    if not g:
        raise ValueError(f"{item.id} has no geometry block")
    return g


def servo_visual(item: Item) -> Shape:
    """Simplified servo envelope in the servo frame (see catalog/actuators.yaml)."""
    g = servo_geometry(item)
    L, W, H, off = g["length"], g["width"], g["height"], g["shaft_offset"]
    case = Pos(-off, 0, -H / 2) * Box(L, W, H)
    horn = Pos(0, 0, g["horn_thickness"] / 2) * Cylinder(g["horn_diameter"] / 2, g["horn_thickness"])
    return case + horn


def servo_case_box(item: Item, clearance: float = 0.0) -> Shape:
    g = servo_geometry(item)
    L, W, H, off = g["length"], g["width"], g["height"], g["shaft_offset"]
    return Pos(-off, 0, -H / 2) * Box(L + 2 * clearance, W + 2 * clearance, H + 2 * clearance)


def horn_bolt_holes(item: Item, depth: float, z0: float) -> Shape:
    """Through-holes on the horn bolt circle plus a centre clearance hole, starting at z0, along +z."""
    g = servo_geometry(item)
    r = g["horn_bolt_circle"] / 2
    n = int(g["horn_bolt_count"])
    d = g["horn_bolt_diameter"]
    holes = Pos(0, 0, z0 + depth / 2) * Cylinder(3.0, depth + 0.2)  # centre screw access
    a0 = np.radians(g["horn_bolt_angle0_deg"]) if "horn_bolt_angle0_deg" in g else np.pi / n
    for k in range(n):
        a = 2 * np.pi * k / n + a0
        holes += Pos(r * np.cos(a), r * np.sin(a), z0 + depth / 2) * Cylinder(d / 2, depth + 0.2)
    return holes


def servo_mount_holes(item: Item, face: str, depth: float, diameter: float) -> Shape | None:
    """Screw clearance holes through a plate of thickness ``depth`` lying against the case face ``face``
    ("top" = horn side at z = 0, "bottom" at z = -height), servo frame, at the catalog's case-hole positions.
    None if the catalog has no hole data for this servo."""
    g = servo_geometry(item)
    mh = g.get("mount_holes")
    if not mh:
        return None
    z = depth / 2 if face == "top" else -g["height"] - depth / 2
    holes = None
    for x, y in mh[face]:
        h = Pos(-x, y, z) * Cylinder(
            diameter / 2, depth + 0.4
        )  # catalog x points away from the shaft = -x here
        holes = h if holes is None else holes + h
    return holes


def servo_mount_hole_axes(item: Item, face: str) -> list[tuple[float, float, float]]:
    """(x, y, z_face) of each case hole in the servo frame (for checks)."""
    g = servo_geometry(item)
    mh = g.get("mount_holes") or {}
    z = 0.0 if face == "top" else -g["height"]
    return [(-x, y, z) for x, y in mh.get(face, [])]


def box_visual(item: Item) -> Shape:
    if not item.dims:
        raise ValueError(f"{item.id} has no dims for a box visual")
    return Box(*item.dims)


def rounded_bar(p0, p1, width: float, thickness: float, axis_normal: str = "y") -> Shape:
    """A flat bar with round ends between two points lying in the plane normal to `axis_normal`.

    Points are 2D (u, v) in that plane; thickness spans [-t/2, t/2] along the normal.
    Used for planar leg links.
    """
    (u0, v0), (u1, v1) = p0, p1
    length = float(np.hypot(u1 - u0, v1 - v0))
    ang = float(np.degrees(np.arctan2(v1 - v0, u1 - u0)))
    # Build in XZ plane (normal y): long axis along +x from origin
    bar = Pos(length / 2, 0, 0) * Box(length, thickness, width)
    cap0 = Cylinder(width / 2, thickness).rotate(Axis.X, 90)
    cap1 = Pos(length, 0, 0) * Cylinder(width / 2, thickness).rotate(Axis.X, 90)
    shape = bar + cap0 + cap1
    if axis_normal != "y":
        raise NotImplementedError
    # rotate about y so +x points from p0 to p1 (u=x, v=z); rotation about +y by -ang maps x->(cos, -sin)
    shape = shape.rotate(Axis.Y, -ang)
    return Pos(u0, 0, v0) * shape
