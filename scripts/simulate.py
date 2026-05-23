"""Launch a randomized MuJoCo scene with interactive IK control.

The red sphere marks the IK target. Move and rotate it with the keyboard to
drive the robot end-effector (TCP) in real time via full 6-DOF inverse kinematics.

Keyboard controls (viewer window must have focus):
  Arrow keys        — translate target in X / Y (world frame)
  Page Up / Down    — translate target in Z (world frame)
  Numpad 9 / 7      — translate target up / down in world Z
  Numpad 5 / 8      — rotate target around world X (+ / -)
  Numpad 4 / 6      — rotate target around world Z (+ / -)
  U / O             — rotate target around world Y (+ / -)
  [ / ]             — cycle through cameras (free / cam_0 / cam_1)
  Space             — capture frame from each camera, save TCP pose
  Close window      — exit

Usage:
    uv run scripts/simulate.py
    uv run scripts/simulate.py --seed 42
    uv run scripts/simulate.py --seed 42 --board-config configs/board.json
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

import cv2
import mujoco
import numpy as np

from camcalib import BoardConfig, CameraConfig, RobotController, SceneRandomizer, SpatialBounds
from camcalib import utils
from camcalib.types import CameraPose

PROJECT_ROOT = Path(__file__).parent.parent
SCENE_PATH = PROJECT_ROOT / "src" / "scenes" / "scene.xml"
DEFAULT_BOARD_CONFIG = PROJECT_ROOT / "configs" / "board.json"
DEFAULT_CAMERA_CONFIG = PROJECT_ROOT / "configs" / "cameras.json"
RESULTS_ROOT = PROJECT_ROOT / "results"

# GLFW key codes (stable across platforms; same constants used by MuJoCo viewer).
_GLFW_KEY_RIGHT     = 262
_GLFW_KEY_LEFT      = 263
_GLFW_KEY_DOWN      = 264
_GLFW_KEY_UP        = 265
_GLFW_KEY_PAGE_UP   = 266
_GLFW_KEY_PAGE_DOWN = 267
_GLFW_KEY_O = 79
_GLFW_KEY_U = 85
_GLFW_KEY_KP_4 = 324
_GLFW_KEY_KP_5 = 325
_GLFW_KEY_KP_6 = 326
_GLFW_KEY_KP_7 = 327
_GLFW_KEY_KP_8 = 328
_GLFW_KEY_KP_9 = 329

_POS_STEP = 0.05  # m per keypress
_ROT_STEP = np.deg2rad(5.0)  # rad per keypress

_POS_DELTA: dict[int, np.ndarray] = {
    _GLFW_KEY_RIGHT:     np.array([ _POS_STEP,  0.0,        0.0]),
    _GLFW_KEY_LEFT:      np.array([-_POS_STEP,  0.0,        0.0]),
    _GLFW_KEY_UP:        np.array([ 0.0,        _POS_STEP,  0.0]),
    _GLFW_KEY_DOWN:      np.array([ 0.0,       -_POS_STEP,  0.0]),
    _GLFW_KEY_PAGE_UP:   np.array([ 0.0,        0.0,        _POS_STEP]),
    _GLFW_KEY_PAGE_DOWN: np.array([ 0.0,        0.0,       -_POS_STEP]),
    _GLFW_KEY_KP_9:      np.array([ 0.0,        0.0,        _POS_STEP]),
    _GLFW_KEY_KP_7:      np.array([ 0.0,        0.0,       -_POS_STEP]),
}

# (world-frame axis, sign) per key. Axes are fixed in world space so each key
# always rotates the tool about the same direction regardless of the tool's
# current orientation.
_ROT_AXIS: dict[int, tuple[np.ndarray, float]] = {
    _GLFW_KEY_KP_5: (np.array([1.0, 0.0, 0.0]),  1.0),
    _GLFW_KEY_KP_8: (np.array([1.0, 0.0, 0.0]), -1.0),
    _GLFW_KEY_KP_6: (np.array([0.0, 0.0, 1.0]),  1.0),
    _GLFW_KEY_KP_4: (np.array([0.0, 0.0, 1.0]), -1.0),
    _GLFW_KEY_U:    (np.array([0.0, 1.0, 0.0]),  1.0),
    _GLFW_KEY_O:    (np.array([0.0, 1.0, 0.0]), -1.0),
}


class Recorder:
    """Per-run results folder: writes camera→TCP extrinsics once, then captures
    images + TCP pose when ``process_pending()`` drains requests scheduled by
    ``request()``.

    The renderer and ``mj_forward`` must run on the main thread, so the GLFW
    key callback only calls ``request()`` (cheap, thread-safe). The IK loop's
    ``frame_callback`` calls ``process_pending()`` to do the actual work.
    """

    def __init__(
        self,
        root: Path,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_poses: list[CameraPose],
        resolution: tuple[int, int],
    ) -> None:
        self._root = root
        self._model = model
        self._data = data
        self._poses = list(camera_poses)
        self._cam_names = [p.name for p in self._poses]
        self._resolution = resolution
        width, height = resolution
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        # Folder + cameras.json are created lazily on the first capture, so a
        # session with zero snapshots leaves nothing behind on disk.
        self.run_dir: Path | None = None
        self._snapshots: list[dict] = []
        self._pending_lock = threading.Lock()
        self._pending = 0

    @staticmethod
    def _next_run_dir(root: Path) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        i = 0
        while (root / f"run_{i:03d}").exists():
            i += 1
        return root / f"run_{i:03d}"

    def _ensure_run_dir(self) -> None:
        """Allocate the next run_NNN folder and write cameras.json. Idempotent —
        only runs once, on the first capture."""
        if self.run_dir is not None:
            return
        self.run_dir = self._next_run_dir(self._root)
        self.run_dir.mkdir(parents=True)
        self._write_camera_info(self._resolution)
        print(f"\nRecording to {self.run_dir}")

    def _write_camera_info(self, resolution: tuple[int, int]) -> None:
        assert self.run_dir is not None
        info = {
            "resolution": list(resolution),
            "cameras": [
                {
                    "name": p.name,
                    "position_in_tcp": p.position.tolist(),
                    "quaternion_in_tcp": p.quaternion.tolist(),
                    "focal_length_px": p.focal_length,
                }
                for p in self._poses
            ],
        }
        (self.run_dir / "cameras.json").write_text(json.dumps(info, indent=2))

    def request(self) -> None:
        """Schedule a capture on the next ``process_pending()`` call. Safe to
        invoke from the viewer's key thread."""
        with self._pending_lock:
            self._pending += 1

    def process_pending(self, robot: RobotController) -> None:
        """Drain pending capture requests. MUST be called from the main thread
        (the one that owns the MuJoCo data and the Renderer's GL context)."""
        with self._pending_lock:
            n = self._pending
            self._pending = 0
        for _ in range(n):
            self._capture(robot)

    def _capture(self, robot: RobotController) -> None:
        self._ensure_run_dir()
        assert self.run_dir is not None
        idx = len(self._snapshots)
        pos, quat = robot.get_ee_pose()
        images: list[str] = []
        for name in self._cam_names:
            self._renderer.update_scene(self._data, camera=name)
            img_rgb = self._renderer.render()
            fname = f"snap_{idx:03d}_{name}.png"
            cv2.imwrite(str(self.run_dir / fname), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            images.append(fname)
        self._snapshots.append({
            "index": idx,
            "tcp_position": pos.tolist(),
            "tcp_quaternion": quat.tolist(),
            "images": images,
        })
        (self.run_dir / "snapshots.json").write_text(
            json.dumps({"snapshots": self._snapshots}, indent=2)
        )
        print(f"[snap {idx:03d}] TCP pos={np.round(pos, 4).tolist()}, saved {len(images)} image(s)")


def make_key_callback(robot: RobotController, recorder: Recorder):
    def on_key(keycode: int) -> None:
        pos_delta = _POS_DELTA.get(keycode)
        if pos_delta is not None:
            robot.ik_target_pos = robot.ik_target_pos + pos_delta
            return
        rot = _ROT_AXIS.get(keycode)
        if rot is not None:
            axis, sign = rot
            delta_q = utils.axis_angle_to_quat(axis, sign * _ROT_STEP)
            # World-frame rotation: compose on the left so the axis stays fixed
            # in world space, independent of the tool's current orientation.
            robot.ik_target_quat = utils.compose(delta_q, robot.ik_target_quat)
            return
        if keycode == ord(' '):
            recorder.request()
    return on_key


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible scene (default: random)")
    p.add_argument("--board-config", type=Path, default=DEFAULT_BOARD_CONFIG, help=f"Path to ChArUco board JSON config (default: {DEFAULT_BOARD_CONFIG})")
    p.add_argument("--camera-config", type=Path, default=DEFAULT_CAMERA_CONFIG, help=f"Path to cameras JSON config (default: {DEFAULT_CAMERA_CONFIG})")
    p.add_argument("--max-tilt", type=float, default=0.0, help="Max board tilt from base orientation in degrees (default: 0)")
    return p.parse_args()


def load_board_config(path: Path) -> BoardConfig:
    with path.open() as f:
        return BoardConfig(**json.load(f))


def load_camera_config(path: Path) -> CameraConfig:
    with path.open() as f:
        data = json.load(f)
    if "resolution" in data:
        data["resolution"] = tuple(data["resolution"])
    for key in ("x_offset_bounds", "y_bounds", "z_bounds", "focal_length_bounds"):
        if key in data:
            data[key] = tuple(data[key])
    return CameraConfig(**data)


def main() -> None:
    args = parse_args()

    camera_cfg = load_camera_config(args.camera_config)
    randomizer = SceneRandomizer(
        SCENE_PATH,
        board_config=load_board_config(args.board_config),
        spatial_bounds=SpatialBounds(max_tilt_deg=args.max_tilt),
        camera_config=camera_cfg,
    )
    model, data = randomizer.randomize(seed=args.seed)
    board_pose = randomizer.board_pose

    seed_str = str(args.seed) if args.seed is not None else "random (no seed)"
    print(f"\nScene randomized  (seed: {seed_str})")
    print(f"  Board position   : {np.array2string(board_pose.position, precision=4, suppress_small=True)}")
    print(f"  Board quaternion : {np.array2string(board_pose.quaternion, precision=4, suppress_small=True)}  [w x y z]")
    print(f"  Board rotation   :\n{np.array2string(board_pose.rotation_matrix, precision=4, suppress_small=True)}")

    if randomizer.camera_poses:
        print(f"\nCameras ({len(randomizer.camera_poses)}) attached to wrist (random extrinsics):")
        for cp in randomizer.camera_poses:
            print(f"  {cp.name}")
            print(f"    position     : {np.array2string(cp.position, precision=4, suppress_small=True)}")
            print(f"    quaternion   : {np.array2string(cp.quaternion, precision=4, suppress_small=True)}  [w x y z]")
            print(f"    focal length : {cp.focal_length:.2f} px")

    robot = RobotController(model, data)
    robot.home()
    # Seed the IK target with the home TCP pose so the IK loop starts stable.
    home_pos, home_quat = robot.get_ee_pose()
    robot.ik_target_pos = home_pos
    robot.ik_target_quat = home_quat

    recorder = Recorder(
        root=RESULTS_ROOT,
        model=model,
        data=data,
        camera_poses=randomizer.camera_poses,
        resolution=camera_cfg.resolution,
    )

    print("\nViewer controls (window must have focus):")
    print("  Arrow keys      — translate TCP target in X / Y")
    print("  Page Up / Down  — translate TCP target in Z")
    print("  Numpad 9 / 7    — translate TCP target up / down in world Z")
    print("  Numpad 5 / 8    — rotate around world X (+ / -)")
    print("  Numpad 4 / 6    — rotate around world Z (+ / -)")
    print("  U / O           — rotate around world Y (+ / -)")
    print("  [ / ]           — cycle through cameras (free / cam_0 / cam_1)")
    print("  Space           — capture frame from each camera, save TCP pose")
    print("  Close window    — exit\n")

    robot.run_ik_loop(
        key_callback=make_key_callback(robot, recorder),
        frame_callback=lambda: recorder.process_pending(robot),
    )


if __name__ == "__main__":
    main()
