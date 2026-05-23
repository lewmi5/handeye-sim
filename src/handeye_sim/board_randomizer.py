from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from handeye_sim import utils
from handeye_sim.types import BoardConfig, BoardPose, SpatialBounds


class BoardRandomizer:
    """Owns ChArUco board generation, random-pose sampling, and scene-XML injection."""

    TEXTURE_NAME = "aruco_board_tex"
    MATERIAL_NAME = "aruco_board_mat"
    BODY_NAME = "aruco_board"

    def __init__(self, config: BoardConfig, spatial_bounds: SpatialBounds) -> None:
        self._config = config
        self._bounds = spatial_bounds
        self._image: np.ndarray = self._generate_image()
        self._pose: BoardPose | None = None

    @property
    def pose(self) -> BoardPose:
        if self._pose is None:
            raise RuntimeError("Call sample() before accessing pose.")
        return self._pose

    def sample(self, rng: np.random.Generator) -> None:
        """Draw a new random pose and store it as ground truth."""
        bounds = self._bounds
        pos = np.array([
            rng.uniform(*bounds.x),
            rng.uniform(*bounds.y),
            rng.uniform(*bounds.z),
        ])

        if bounds.board_quat is not None:
            base_quat = np.asarray(bounds.board_quat, dtype=float)
        else:
            # Base orientation: board +Z normal faces the world origin.
            z_axis = -pos / np.linalg.norm(pos)
            up = np.array([0.0, 0.0, 1.0])
            # If z_axis is nearly parallel to world-up, cross(up, z_axis) is
            # near-zero and the frame is ill-defined — fall back to world-X.
            if abs(np.dot(z_axis, up)) > 0.9:
                up = np.array([1.0, 0.0, 0.0])
            x_axis = np.cross(up, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            base_quat = utils.rotation_matrix_to_quat(np.column_stack([x_axis, y_axis, z_axis]))

        tilt_angle = rng.uniform(0.0, np.deg2rad(bounds.max_tilt_deg))
        tilt_axis = rng.standard_normal(3)
        tilt_axis /= np.linalg.norm(tilt_axis)
        quat = utils.compose(base_quat, utils.axis_angle_to_quat(tilt_axis, tilt_angle))

        self._pose = BoardPose(
            position=pos,
            quaternion=quat,
            rotation_matrix=utils.quat_to_rotation_matrix(quat),
        )

    def write_texture(self, path: Path) -> None:
        cv2.imwrite(str(path), self._image)

    def inject_into_scene(self, scene_root: ET.Element, texture_path: Path) -> None:
        """Add the ChArUco texture, material, and the board body+geom to the scene tree."""
        if self._pose is None:
            raise RuntimeError("Call sample() before inject_into_scene().")
        cfg = self._config
        half_w = cfg.cols * cfg.square_size / 2
        half_h = cfg.rows * cfg.square_size / 2

        asset = scene_root.find("asset")
        if asset is None:
            asset = ET.SubElement(scene_root, "asset")
        ET.SubElement(asset, "texture", {
            "type": "2d",
            "name": self.TEXTURE_NAME,
            "file": str(texture_path),
        })
        ET.SubElement(asset, "material", {
            "name": self.MATERIAL_NAME,
            "texture": self.TEXTURE_NAME,
            "texuniform": "false",
        })

        worldbody = scene_root.find("worldbody")
        if worldbody is None:
            worldbody = ET.SubElement(scene_root, "worldbody")
        pos = self._pose.position
        quat = self._pose.quaternion
        board_body = ET.SubElement(worldbody, "body", {
            "name": self.BODY_NAME,
            "pos": f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
            "quat": f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}",
        })
        ET.SubElement(board_body, "geom", {
            "type": "box",
            "size": f"{half_w:.6f} {half_h:.6f} 0.001",
            "material": self.MATERIAL_NAME,
            "contype": "0",
            "conaffinity": "0",
        })

    # ------------------------------------------------------------------

    def _generate_image(self) -> np.ndarray:
        cfg = self._config
        dictionary = cv2.aruco.getPredefinedDictionary(cfg.aruco_dict_id)
        board = cv2.aruco.CharucoBoard(
            (cfg.cols, cfg.rows),
            cfg.square_size,
            cfg.marker_size,
            dictionary,
        )
        return board.generateImage((cfg.image_px, cfg.image_px))
