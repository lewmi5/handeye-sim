from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from handeye_sim.board_randomizer import BoardRandomizer
from handeye_sim.camera_randomizer import CameraRandomizer
from handeye_sim.types import BoardConfig, BoardPose, CameraConfig, CameraPose, SpatialBounds


class SceneRandomizer:
    """Orchestrates per-feature randomizers and compiles the final MuJoCo model.

    Holds a `BoardRandomizer` plus an optional `CameraRandomizer`. On each
    ``randomize()`` call it asks each component to sample new state, then
    parses the scene (and robot) XML, lets the components inject their
    elements, writes temp files, and compiles.
    """

    _IK_TARGET_BODY = "ik_target"
    # Initial spawn point for the IK-target mocap sphere. simulate.py overrides
    # this immediately with the home TCP pose, so it only matters as a fallback.
    _IK_TARGET_SPAWN_POS = (0.0, 0.5, 0.8)
    _TEXTURE_FILE = "_aruco_board_tex.png"
    _SCENE_TMP_FILE = "_scene_randomizer_tmp.xml"
    _ROBOT_TMP_FILE = "_robot_randomizer_tmp.xml"

    def __init__(
        self,
        base_scene_path: str | Path,
        board_config: BoardConfig | None = None,
        spatial_bounds: SpatialBounds | None = None,
        camera_config: CameraConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._scene_path = Path(base_scene_path).resolve()
        self._board = BoardRandomizer(
            board_config or BoardConfig(),
            spatial_bounds or SpatialBounds(),
        )
        self._cameras = CameraRandomizer(camera_config) if camera_config else None
        self._rng = rng or np.random.default_rng()

    def randomize(self, seed: int | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Sample new random state for every component and return a compiled model."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._board.sample(self._rng)
        if self._cameras is not None:
            self._cameras.sample(self._rng)
        model = self._compile_model()
        return model, mujoco.MjData(model)

    @property
    def board_pose(self) -> BoardPose:
        return self._board.pose

    @property
    def camera_poses(self) -> list[CameraPose]:
        return self._cameras.poses if self._cameras is not None else []

    # ------------------------------------------------------------------
    # Compilation
    # ------------------------------------------------------------------

    def _compile_model(self) -> mujoco.MjModel:
        scene_dir = self._scene_path.parent
        tex_path = scene_dir / self._TEXTURE_FILE
        scene_tmp = scene_dir / self._SCENE_TMP_FILE
        robot_tmp: Path | None = None
        try:
            self._board.write_texture(tex_path)

            scene_tree = ET.parse(self._scene_path)
            scene_root = scene_tree.getroot()
            self._board.inject_into_scene(scene_root, tex_path)
            self._inject_ik_target(scene_root)

            if self._cameras is not None:
                robot_tmp = self._build_robot_with_cameras(scene_root)

            scene_tmp.write_text(ET.tostring(scene_root, encoding="unicode"))
            model = mujoco.MjModel.from_xml_path(str(scene_tmp))
        finally:
            tex_path.unlink(missing_ok=True)
            scene_tmp.unlink(missing_ok=True)
            if robot_tmp is not None:
                robot_tmp.unlink(missing_ok=True)
        return model

    def _build_robot_with_cameras(self, scene_root: ET.Element) -> Path:
        """Parse the included robot XML, let cameras inject, write a temp copy,
        and rewrite the scene's <include> to point at it.

        Returns the path of the temp robot XML so the caller can clean it up.
        """
        include_elem = scene_root.find("include")
        if include_elem is None or "file" not in include_elem.attrib:
            raise RuntimeError("Base scene has no <include file=...> for the robot XML.")
        original_robot_path = (self._scene_path.parent / include_elem.attrib["file"]).resolve()

        robot_tree = ET.parse(original_robot_path)
        assert self._cameras is not None
        self._cameras.inject_into_robot(robot_tree.getroot())

        robot_tmp = original_robot_path.parent / self._ROBOT_TMP_FILE
        robot_tmp.write_text(ET.tostring(robot_tree.getroot(), encoding="unicode"))

        # Update the scene's <include> to point at the temp robot file
        # (path relative to the scene file).
        include_elem.set("file", os.path.relpath(robot_tmp, self._scene_path.parent))
        return robot_tmp

    @staticmethod
    def _inject_ik_target(scene_root: ET.Element) -> None:
        """Add the (non-random) mocap body used by the IK target sphere."""
        worldbody = scene_root.find("worldbody")
        if worldbody is None:
            worldbody = ET.SubElement(scene_root, "worldbody")
        ik_body = ET.SubElement(worldbody, "body", {
            "name": SceneRandomizer._IK_TARGET_BODY,
            "mocap": "true",
            "pos": " ".join(f"{v}" for v in SceneRandomizer._IK_TARGET_SPAWN_POS),
        })
        ET.SubElement(ik_body, "geom", {
            "type": "sphere",
            "size": "0.03",
            "rgba": "1 0 0 0.7",
            "contype": "0",
            "conaffinity": "0",
        })
