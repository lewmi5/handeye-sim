from __future__ import annotations

import mujoco
import numpy as np


def rotation_matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """Convert (3,3) rotation matrix to [w, x, y, z] quaternion."""
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, r.flatten())
    return q


def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to (3,3) rotation matrix."""
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def axis_angle_to_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Convert unit axis + angle (radians) to [w, x, y, z]."""
    q = np.empty(4)
    mujoco.mju_axisAngle2Quat(q, axis, angle)
    return q


def compose(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 (both [w, x, y, z])."""
    q = np.empty(4)
    mujoco.mju_mulQuat(q, q1, q2)
    return q
