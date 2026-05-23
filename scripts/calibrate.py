"""Calibrate every camera in a results/run_NNN folder.

For each camera independently the script:
  1. Detects ChArUco corners in every image taken by that camera.
  2. Solves intrinsics + per-image board pose with ``cv2.aruco.calibrateCameraCharuco``.
  3. Combines the per-image board-in-camera poses with the TCP poses from
     ``snapshots.json`` to estimate the camera's position / orientation in
     the TCP frame via ``cv2.calibrateHandEye`` (eye-in-hand).

Outputs are written to ``<run_dir>/calibration.json`` and also printed,
side-by-side with the ground-truth values stored in ``cameras.json``.

Usage:
    uv run scripts/calibrate.py results/run_000
    uv run scripts/calibrate.py results/run_000 --board-config configs/board.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from handeye_sim import utils
from handeye_sim.types import BoardConfig

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_BOARD_CONFIG = PROJECT_ROOT / "configs" / "board.json"

# OpenCV's camera frame: +X right, +Y down, +Z forward (into scene).
# MuJoCo's camera frame: +X right, +Y up,   -Z forward (out of scene).
# Converting from OpenCV to MuJoCo means flipping Y and Z — a 180° rotation
# about the camera-local X axis. Quaternion (w, x, y, z) = (0, 1, 0, 0).
_OPENCV_TO_MUJOCO_CAM = np.array([0.0, 1.0, 0.0, 0.0])


@dataclass
class ImageDetection:
    """A successful ChArUco detection in one image."""
    snap_index: int
    image_size: tuple[int, int]  # (width, height)
    charuco_corners: np.ndarray
    charuco_ids: np.ndarray


def load_board_config(path: Path) -> BoardConfig:
    with path.open() as f:
        return BoardConfig(**json.load(f))


def build_board(cfg: BoardConfig) -> cv2.aruco.CharucoBoard:
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.aruco_dict_id)
    return cv2.aruco.CharucoBoard(
        (cfg.cols, cfg.rows),
        cfg.square_size,
        cfg.marker_size,
        dictionary,
    )


def detect_for_camera(
    run_dir: Path,
    snapshots: list[dict],
    cam_name: str,
    board: cv2.aruco.CharucoBoard,
) -> list[ImageDetection]:
    """Run ChArUco detection on every image for ``cam_name``."""
    detector = cv2.aruco.CharucoDetector(board)
    detections: list[ImageDetection] = []
    for snap in snapshots:
        image_name = next(
            (img for img in snap["images"] if img.endswith(f"_{cam_name}.png")),
            None,
        )
        if image_name is None:
            continue
        img = cv2.imread(str(run_dir / image_name))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
        if ch_corners is None or ch_ids is None or len(ch_corners) < 4:
            continue
        h, w = gray.shape
        detections.append(ImageDetection(
            snap_index=snap["index"],
            image_size=(w, h),
            charuco_corners=ch_corners,
            charuco_ids=ch_ids,
        ))
    return detections


def calibrate_intrinsics(
    detections: list[ImageDetection],
    board: cv2.aruco.CharucoBoard,
) -> dict:
    image_size = detections[0].image_size
    rms, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        [d.charuco_corners for d in detections],
        [d.charuco_ids for d in detections],
        board,
        image_size,
        None,
        None,
    )
    return {
        "rms": float(rms),
        "K": K,
        "dist": dist,
        "rvecs": list(rvecs),  # (3,1) each, Rodrigues form, board pose in cam frame
        "tvecs": list(tvecs),  # (3,1) each, in meters
    }


def calibrate_hand_eye(
    detections: list[ImageDetection],
    intrinsics: dict,
    tcp_pose_by_index: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Run eye-in-hand calibration. Returns (R_cam2gripper, t_cam2gripper)."""
    R_gripper2base: list[np.ndarray] = []
    t_gripper2base: list[np.ndarray] = []
    R_target2cam: list[np.ndarray] = []
    t_target2cam: list[np.ndarray] = []
    for d, rv, tv in zip(detections, intrinsics["rvecs"], intrinsics["tvecs"]):
        R, t = tcp_pose_by_index[d.snap_index]
        R_gripper2base.append(R)
        t_gripper2base.append(t.reshape(3, 1))
        R_target2cam.append(cv2.Rodrigues(rv)[0])
        t_target2cam.append(tv.reshape(3, 1))
    R_c2g, t_c2g = cv2.calibrateHandEye(
        R_gripper2base, t_gripper2base,
        R_target2cam, t_target2cam,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )
    return R_c2g, t_c2g.reshape(3)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="Path to results/run_NNN folder")
    p.add_argument("--board-config", type=Path, default=DEFAULT_BOARD_CONFIG,
                   help=f"ChArUco board JSON config (default: {DEFAULT_BOARD_CONFIG})")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    snapshots_path = run_dir / "snapshots.json"
    cameras_path = run_dir / "cameras.json"
    if not snapshots_path.exists() or not cameras_path.exists():
        raise SystemExit(f"Missing snapshots.json or cameras.json in {run_dir}")

    snapshots = json.loads(snapshots_path.read_text())["snapshots"]
    ground_truth = json.loads(cameras_path.read_text())
    gt_by_name = {c["name"]: c for c in ground_truth["cameras"]}

    board_cfg = load_board_config(args.board_config)
    board = build_board(board_cfg)

    # TCP pose (gripper-in-base) keyed by snapshot index.
    tcp_pose_by_index: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for snap in snapshots:
        R = utils.quat_to_rotation_matrix(np.asarray(snap["tcp_quaternion"], dtype=float))
        t = np.asarray(snap["tcp_position"], dtype=float)
        tcp_pose_by_index[snap["index"]] = (R, t)

    output: dict[str, object] = {"cameras": []}
    for cam_name in gt_by_name:
        print(f"\n=== {cam_name} ===")
        detections = detect_for_camera(run_dir, snapshots, cam_name, board)
        total_for_cam = sum(1 for snap in snapshots
                            for img in snap["images"] if img.endswith(f"_{cam_name}.png"))
        print(f"  Detections: {len(detections)}/{total_for_cam} images with valid ChArUco corners")
        if len(detections) < 4:
            print(f"  Need at least 4 valid detections, skipping.")
            output["cameras"].append({"name": cam_name, "skipped": True,
                                      "reason": f"only {len(detections)} valid detections"})
            continue

        intr = calibrate_intrinsics(detections, board)
        K = intr["K"]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        print(f"  Intrinsics  (RMS reprojection: {intr['rms']:.4f} px)")
        print(f"    fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
        print(f"    distortion = {intr['dist'].flatten().round(5).tolist()}")
        gt = gt_by_name[cam_name]
        if "focal_length_px" in gt:
            print(f"    ground-truth focal length: {gt['focal_length_px']:.2f} px")

        R_c2g, t_c2g = calibrate_hand_eye(detections, intr, tcp_pose_by_index)
        # Convert from OpenCV camera frame (returned by calibrateHandEye) to
        # MuJoCo camera frame so the result is directly comparable to the
        # quaternion stored by camera_randomizer in cameras.json.
        quat_cv = utils.rotation_matrix_to_quat(R_c2g)
        quat_c2g = utils.compose(quat_cv, _OPENCV_TO_MUJOCO_CAM)
        print(f"  Hand-eye result")
        print(f"    position_in_tcp   = {t_c2g.round(5).tolist()}")
        print(f"    quaternion_in_tcp = {np.round(quat_c2g, 5).tolist()}  [w x y z]")
        if "position_in_tcp" in gt and "quaternion_in_tcp" in gt:
            pos_err = np.linalg.norm(t_c2g - np.asarray(gt["position_in_tcp"]))
            print(f"    ground truth position   = {np.round(gt['position_in_tcp'], 5)}  (err: {pos_err*1000:.2f} mm)")
            print(f"    ground truth quaternion = {np.round(gt['quaternion_in_tcp'], 5)}")

        output["cameras"].append({
            "name": cam_name,
            "n_detections": len(detections),
            "rms_reprojection_px": intr["rms"],
            "intrinsics": {
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "distortion": intr["dist"].flatten().tolist(),
            },
            "position_in_tcp": t_c2g.tolist(),
            "quaternion_in_tcp": quat_c2g.tolist(),
        })

    out_path = run_dir / "calibration.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
