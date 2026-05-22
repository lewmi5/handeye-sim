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
    x: tuple[float, float] = (-0.8, 0.8)
    y: tuple[float, float] = (-0.8, 0.8)
    z: tuple[float, float] = (0.3, 1.2)
    max_tilt_deg: float = 45.0


@dataclass
class BoardPose:
    position: np.ndarray
    quaternion: np.ndarray       # [w, x, y, z] MuJoCo convention
    rotation_matrix: np.ndarray  # (3, 3)
