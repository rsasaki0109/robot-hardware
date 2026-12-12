# SPDX-License-Identifier: Apache-2.0
"""Small rigid-transform helpers. All model-level quantities are SI (m, kg, rad)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rpy_to_matrix(rpy) -> np.ndarray:
    """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R)
    sp = -R[2, 0]
    if abs(sp) < 1 - 1e-9:
        p = np.arcsin(sp)
        r = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        p = np.pi / 2 * np.sign(sp)
        r = 0.0
        y = np.arctan2(-R[0, 1], R[1, 1])
    return np.array([r, p, y])


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def frame_from_xz(x_axis, z_axis) -> np.ndarray:
    """Rotation whose columns are (x, y, z) given desired x and z axes (orthogonal)."""
    x = np.asarray(x_axis, float)
    z = np.asarray(z_axis, float)
    x = x / np.linalg.norm(x)
    z = z / np.linalg.norm(z)
    if abs(np.dot(x, z)) > 1e-9:
        raise ValueError("x and z axes must be orthogonal")
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


@dataclass
class Pose:
    """Rigid transform: p_parent = R @ p_child + xyz."""

    xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    R: np.ndarray = field(default_factory=lambda: np.eye(3))

    @staticmethod
    def from_rpy(xyz=(0, 0, 0), rpy=(0, 0, 0)) -> Pose:
        return Pose(np.asarray(xyz, float), rpy_to_matrix(rpy))

    @property
    def rpy(self) -> np.ndarray:
        return matrix_to_rpy(self.R)

    @property
    def quat(self) -> np.ndarray:
        return matrix_to_quat_wxyz(self.R)

    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.xyz
        return T

    def __matmul__(self, other: Pose) -> Pose:
        return Pose(self.R @ other.xyz + self.xyz, self.R @ other.R)

    def apply(self, p) -> np.ndarray:
        return self.R @ np.asarray(p, float) + self.xyz


def box_inertia(mass: float, size) -> np.ndarray:
    a, b, c = size
    return mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def fmt(v, digits: int = 6) -> str:
    """Deterministic, compact number formatting for XML output."""
    arr = np.atleast_1d(np.asarray(v, float))
    out = []
    for x in arr:
        x = float(x)
        if abs(x) < 1e-12:
            x = 0.0  # avoid "-0" and float noise
        out.append(f"{x:.{digits}g}")
    return " ".join(out)


def axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
