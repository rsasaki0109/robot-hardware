# SPDX-License-Identifier: Apache-2.0
import numpy as np

from rhw.geometry import Pose, axis_angle, frame_from_xz, matrix_to_quat_wxyz, matrix_to_rpy, rpy_to_matrix


def test_rpy_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        rpy = rng.uniform([-3, -1.5, -3], [3, 1.5, 3])
        assert np.allclose(rpy_to_matrix(matrix_to_rpy(rpy_to_matrix(rpy))), rpy_to_matrix(rpy))


def test_quat_matches_axis_angle():
    R = axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(matrix_to_quat_wxyz(R), [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])


def test_frame_is_rotation():
    R = frame_from_xz([0, 1, 0], [1, 0, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)


def test_pose_compose():
    a = Pose(np.array([1.0, 0, 0]), axis_angle([0, 0, 1], np.pi / 2))
    b = Pose(np.array([1.0, 0, 0]))
    assert np.allclose((a @ b).xyz, [1, 1, 0])
