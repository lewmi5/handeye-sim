from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np

from camcalib import utils
from camcalib.types import BoardConfig, BoardPose, SpatialBounds


class SceneRandomizer:
    """Randomizes a MuJoCo scene by placing objects at random poses.

    Currently places a ChArUco board. Designed to be extended with more
    randomizable scene elements (other objects, lighting, robot joints, etc.).
    """

    def __init__(
        self,
        base_scene_path: str | Path,
        board_config: BoardConfig | None = None,
        spatial_bounds: SpatialBounds | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._base_scene_path = Path(base_scene_path).resolve()
        self._board_config = board_config or BoardConfig()
        self._spatial_bounds = spatial_bounds or SpatialBounds()
        self._rng = rng or np.random.default_rng()
        self._board_pose: BoardPose | None = None
        self._board_image: np.ndarray = self._generate_board_image()

    def randomize(self, seed: int | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Build a new MuJoCo model with the board at a random pose.

        Passing a seed resets the internal RNG so the same seed always
        produces the same scene. The ground-truth pose is available via
        ``board_pose`` immediately after this call.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        pos, quat = self._sample_pose()
        self._board_pose = BoardPose(
            position=pos,
            quaternion=quat,
            rotation_matrix=utils.quat_to_rotation_matrix(quat),
        )
        model = self._build_model(pos, quat)
        data = mujoco.MjData(model)
        return model, data

    @property
    def board_pose(self) -> BoardPose:
        if self._board_pose is None:
            raise RuntimeError("Call randomize() before accessing board_pose.")
        return self._board_pose

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_board_image(self) -> np.ndarray:
        cfg = self._board_config
        dictionary = cv2.aruco.getPredefinedDictionary(cfg.aruco_dict_id)
        board = cv2.aruco.CharucoBoard(
            (cfg.cols, cfg.rows),
            cfg.square_size,
            cfg.marker_size,
            dictionary,
        )
        return board.generateImage((cfg.image_px, cfg.image_px))

    def _sample_pose(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = self._spatial_bounds
        pos = np.array([
            self._rng.uniform(*bounds.x),
            self._rng.uniform(*bounds.y),
            self._rng.uniform(*bounds.z),
        ])

        # Base orientation: board +Z normal faces the world origin.
        z_axis = -pos / np.linalg.norm(pos)
        # Choose a stable up vector; fall back if z_axis is nearly vertical.
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(z_axis, up)) > 0.9:
            up = np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        base_quat = utils.rotation_matrix_to_quat(np.column_stack([x_axis, y_axis, z_axis]))

        # Random tilt up to max_tilt_deg.
        tilt_angle = self._rng.uniform(0.0, np.deg2rad(bounds.max_tilt_deg))
        tilt_axis = self._rng.standard_normal(3)
        tilt_axis /= np.linalg.norm(tilt_axis)
        return pos, utils.compose(base_quat, utils.axis_angle_to_quat(tilt_axis, tilt_angle))

    def _build_model(self, pos: np.ndarray, quat: np.ndarray) -> mujoco.MjModel:
        cfg = self._board_config
        half_w = cfg.cols * cfg.square_size / 2
        half_h = cfg.rows * cfg.square_size / 2

        scene_dir = self._base_scene_path.parent
        tex_path = scene_dir / "_aruco_board_tex.png"
        tmp_xml_path = scene_dir / "_scene_randomizer_tmp.xml"
        try:
            cv2.imwrite(str(tex_path), self._board_image)
            tmp_xml_path.write_text(self._make_xml(pos, quat, str(tex_path), half_w, half_h))
            model = mujoco.MjModel.from_xml_path(str(tmp_xml_path))
        finally:
            tex_path.unlink(missing_ok=True)
            tmp_xml_path.unlink(missing_ok=True)
        return model

    def _make_xml(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        tex_path: str,
        half_w: float,
        half_h: float,
    ) -> str:
        tree = ET.parse(self._base_scene_path)
        root = tree.getroot()

        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "texture", {
            "type": "2d",
            "name": "aruco_board_tex",
            "file": tex_path,
        })
        ET.SubElement(asset, "material", {
            "name": "aruco_board_mat",
            "texture": "aruco_board_tex",
            "texuniform": "false",
        })

        worldbody = root.find("worldbody")
        if worldbody is None:
            worldbody = ET.SubElement(root, "worldbody")
        board_body = ET.SubElement(worldbody, "body", {
            "name": "aruco_board",
            "pos": f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
            "quat": f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}",
        })
        ET.SubElement(board_body, "geom", {
            "type": "box",
            "size": f"{half_w:.6f} {half_h:.6f} 0.001",
            "material": "aruco_board_mat",
            "contype": "0",
            "conaffinity": "0",
        })

        return ET.tostring(root, encoding="unicode", xml_declaration=False)
