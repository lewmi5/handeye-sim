from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def find_body(root: ET.Element, name: str) -> ET.Element | None:
    """Find a `<body name="...">` element anywhere under `root`."""
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    return None


def tcp_offset_in_mount(mount: ET.Element) -> np.ndarray:
    """Local position of the `tcp` site inside the given mount body."""
    for site in mount.findall("site"):
        if site.get("name") == "tcp":
            return np.array([float(v) for v in site.get("pos", "0 0 0").split()])
    raise ValueError(
        f"Mount body '{mount.get('name')}' has no child site named 'tcp' — "
        f"cannot resolve TCP frame for camera placement."
    )


def fmt_vec(v: np.ndarray) -> str:
    """Format a 1-D vector as a space-separated MuJoCo XML attribute."""
    return " ".join(f"{x:.6f}" for x in v)


def add_camera_visual_geoms(
    mount: ET.Element,
    name_prefix: str,
    position: np.ndarray,
    quaternion: np.ndarray,
    rotation_matrix: np.ndarray,
    color: str,
    *,
    box_size: tuple[float, float, float] = (0.015, 0.015, 0.01),
    ray_length: float = 0.3,
    ray_radius: float = 0.002,
) -> None:
    """Append the camera-body box + optical-axis cylinder for one camera.

    Positions are already in the mount body's local frame; the caller is
    responsible for any TCP→mount offset.
    """
    sx, sy, sz = box_size
    end = position + ray_length * (-rotation_matrix[:, 2])
    ET.SubElement(mount, "geom", {
        "name": f"{name_prefix}_body",
        "type": "box",
        "pos": fmt_vec(position),
        "quat": fmt_vec(quaternion),
        "size": f"{sx} {sy} {sz}",
        "rgba": color,
        "contype": "0",
        "conaffinity": "0",
    })
    ET.SubElement(mount, "geom", {
        "name": f"{name_prefix}_axis",
        "type": "cylinder",
        "fromto": f"{fmt_vec(position)} {fmt_vec(end)}",
        "size": f"{ray_radius}",
        "rgba": color,
        "contype": "0",
        "conaffinity": "0",
    })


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
