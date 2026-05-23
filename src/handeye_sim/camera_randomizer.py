from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from handeye_sim import utils
from handeye_sim.types import CameraConfig, CameraPose

# Quaternion that makes the camera look along the parent frame's +Z
# (i.e., camera local -Z aligned with parent +Z). 180° rotation about +X.
_BASE_OUTWARD_QUAT = np.array([0.0, 1.0, 0.0, 0.0])

# Visualization parameters
_RAY_LENGTH = 0.3   # m — optical-axis ray length
# Per-camera visualization colors (body + axis ray): cam_0 left=blue, cam_1 right=red.
_BLUE = "0.1 0.3 0.9 0.95"
_RED = "0.9 0.1 0.1 0.95"
_CAMERA_COLORS = (_BLUE, _RED)
_FALLBACK_COLOR = "0.5 0.5 0.5 0.95"


class CameraRandomizer:
    """Owns camera-pose sampling and robot-XML injection.

    Sampled poses are expressed in the **TCP frame** — the frame of the
    ``tcp`` site that ``RobotController`` uses for IK (the yellow site at the
    tool tip, co-located with the red IK-target ball when IK has converged).
    Cameras are injected into ``mount_body`` (default ``"tool"``); MuJoCo
    interprets ``pos`` in that body's local frame, so the TCP site's local
    offset is added on injection. The TCP site is rotation-aligned with the
    mount body, so quaternions need no transformation.
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._poses: list[CameraPose] | None = None

    @property
    def poses(self) -> list[CameraPose]:
        if self._poses is None:
            raise RuntimeError("Call sample() before accessing poses.")
        return self._poses

    def sample(self, rng: np.random.Generator) -> None:
        cfg = self._config
        a, b = cfg.x_offset_bounds
        max_angle = np.deg2rad(cfg.max_rotation_deg)
        poses: list[CameraPose] = []
        for i in range(cfg.count):
            # All offsets are in the TCP frame. Even index → left (TCP -x side),
            # odd → right (TCP +x side).
            x = rng.uniform(-b, -a) if i % 2 == 0 else rng.uniform(a, b)
            y = rng.uniform(*cfg.y_bounds)
            z = rng.uniform(*cfg.z_bounds)
            pos = np.array([x, y, z])

            axis = rng.standard_normal(3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(0.0, max_angle)
            quat = utils.compose(_BASE_OUTWARD_QUAT, utils.axis_angle_to_quat(axis, angle))

            focal_length = rng.uniform(*cfg.focal_length_bounds)

            poses.append(CameraPose(
                name=f"cam_{i}",
                position=pos,
                quaternion=quat,
                rotation_matrix=utils.quat_to_rotation_matrix(quat),
                focal_length=focal_length,
            ))
        self._poses = poses

    def inject_into_robot(self, robot_root: ET.Element) -> None:
        """Append cameras and their visualization geoms to ``mount_body``."""
        if self._poses is None:
            raise RuntimeError("Call sample() before inject_into_robot().")
        cfg = self._config
        mount = utils.find_body(robot_root, cfg.mount_body)
        if mount is None:
            raise ValueError(
                f"Mount body '{cfg.mount_body}' not found in robot XML — "
                f"is the scene including ur10e_with_tool.xml?"
            )
        # Sampled positions are in TCP frame; translate to mount-body frame
        # by adding the TCP site's local offset.
        tcp_offset = utils.tcp_offset_in_mount(mount)

        res_x, res_y = cfg.resolution
        res = f"{res_x} {res_y}"
        for i, pose in enumerate(self._poses):
            p = pose.position + tcp_offset
            color = _CAMERA_COLORS[i] if i < len(_CAMERA_COLORS) else _FALLBACK_COLOR
            fovy_deg = float(np.degrees(2.0 * np.arctan(res_y / (2.0 * pose.focal_length))))
            ET.SubElement(mount, "camera", {
                "name": pose.name,
                "pos": utils.fmt_vec(p),
                "quat": utils.fmt_vec(pose.quaternion),
                "fovy": f"{fovy_deg:.6f}",
                "resolution": res,
            })
            utils.add_camera_visual_geoms(
                mount,
                name_prefix=pose.name,
                position=p,
                quaternion=pose.quaternion,
                rotation_matrix=pose.rotation_matrix,
                color=color,
                ray_length=_RAY_LENGTH,
            )
