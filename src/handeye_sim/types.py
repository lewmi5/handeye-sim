from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BoardConfig:
    rows: int = 5
    cols: int = 7
    marker_size: float = 0.04
    square_size: float = 0.06
    aruco_dict_id: int = cv2.aruco.DICT_6X6_250
    image_px: int = 1000


@dataclass
class SpatialBounds:
    x: tuple[float, float] = (-0.3, 0.3)
    y: tuple[float, float] = (0.5, 0.8)
    z: tuple[float, float] = (0.0, 0.3)
    max_tilt_deg: float = 0.0
    # Optional [w, x, y, z] quaternion used as the board's base orientation.
    # When None, the board is auto-oriented so its +Z normal faces the world origin.
    # Default (1, 0, 0, 0) makes the board lie flat with its +Z normal pointing up.
    board_quat: tuple[float, float, float, float] | None = (1.0, 0.0, 0.0, 0.0)


@dataclass
class BoardPose:
    position: np.ndarray
    quaternion: np.ndarray       # [w, x, y, z] MuJoCo convention
    rotation_matrix: np.ndarray  # (3, 3)


@dataclass
class CameraConfig:
    count: int = 2
    # Body inside the robot XML whose local frame is the TCP frame.
    # Defaults to the `tool` body baked into ur10e_with_tool.xml.
    mount_body: str = "tool"
    resolution: tuple[int, int] = (640, 480)
    # Per-camera focal length in pixels, sampled uniformly from this range.
    # MuJoCo's `fovy` (vertical FOV) is derived from focal length and the
    # vertical resolution: fovy_rad = 2 * atan(res_y / (2 * focal_length)).
    # Default ~415.7 px gives a 60° vertical FOV at 480-px height.
    focal_length_bounds: tuple[float, float] = (415.7, 415.7)
    # All position bounds below are expressed in the TCP frame.
    # Symmetric offset along TCP +x. Given (a, b), the left camera (cam_0)
    # samples x from [-b, -a] and the right camera (cam_1) from [a, b].
    # Even-index cameras are treated as left.
    x_offset_bounds: tuple[float, float] = (0.0, 0.05)
    # Uniform position bounds along TCP +y / +z.
    y_bounds: tuple[float, float] = (-0.05, 0.05)
    z_bounds: tuple[float, float] = (-0.05, 0.05)
    # Max random rotation from the nominal "look outward along TCP +Z" orientation
    max_rotation_deg: float = 30.0


@dataclass
class CameraPose:
    name: str
    position: np.ndarray         # (3,)  in mount-body frame
    quaternion: np.ndarray       # (4,)  [w, x, y, z]
    rotation_matrix: np.ndarray  # (3, 3)
    focal_length: float          # pixels (along the y-axis resolution)
