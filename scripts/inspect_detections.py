"""Walk through ChArUco detections in a results/run_NNN folder.

Each saved image is shown with marker outlines and ChArUco corner IDs
overlaid. Navigate with the keyboard.

Controls (window must have focus):
  SPACE / d / n   — next image
  a / p           — previous image
  c               — cycle camera filter (all / cam_0 / cam_1 / …)
  ESC / q         — quit

Usage:
    uv run scripts/inspect_detections.py results/run_000
    uv run scripts/inspect_detections.py results/run_000 --camera cam_0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from handeye_sim.types import BoardConfig

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_BOARD_CONFIG = PROJECT_ROOT / "configs" / "board.json"
WINDOW_NAME = "ChArUco detections"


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


def annotate(
    img: np.ndarray, detector: cv2.aruco.CharucoDetector
) -> tuple[np.ndarray, int, int]:
    """Return (annotated_image, num_markers, num_charuco_corners)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ch_corners, ch_ids, marker_corners, marker_ids = detector.detectBoard(gray)
    n_markers = 0 if marker_ids is None else len(marker_ids)
    n_corners = 0 if ch_corners is None else len(ch_corners)
    out = img.copy()
    if n_markers:
        cv2.aruco.drawDetectedMarkers(out, marker_corners, marker_ids)
    if n_corners:
        cv2.aruco.drawDetectedCornersCharuco(out, ch_corners, ch_ids)
    return out, n_markers, n_corners


def draw_label(img: np.ndarray, text: str) -> None:
    """Two-pass text so it's readable on light and dark backgrounds."""
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


def parse_camera_from_name(name: str) -> str | None:
    """`snap_NNN_cam_X.png` → `cam_X` (or None if pattern doesn't match)."""
    stem = name.rsplit(".", 1)[0]
    parts = stem.split("_", 2)
    if len(parts) < 3:
        return None
    return parts[2]


def filter_images(images: list[Path], camera: str | None) -> list[Path]:
    if camera is None:
        return images
    return [p for p in images if parse_camera_from_name(p.name) == camera]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="Path to results/run_NNN folder")
    p.add_argument("--board-config", type=Path, default=DEFAULT_BOARD_CONFIG,
                   help=f"ChArUco board JSON config (default: {DEFAULT_BOARD_CONFIG})")
    p.add_argument("--camera", default=None,
                   help="Initial camera filter (e.g. cam_0). 'c' cycles at runtime.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    all_images = sorted(run_dir.glob("snap_*.png"))
    if not all_images:
        raise SystemExit(f"No snap_*.png images in {run_dir}")

    cameras = sorted({parse_camera_from_name(p.name) for p in all_images
                      if parse_camera_from_name(p.name) is not None})
    camera_filters: list[str | None] = [None, *cameras]  # cycles via 'c'
    filter_idx = camera_filters.index(args.camera) if args.camera in camera_filters else 0

    board_cfg = load_board_config(args.board_config)
    board = build_board(board_cfg)
    detector = cv2.aruco.CharucoDetector(board)

    print(f"Found {len(all_images)} images across cameras: {cameras}")
    print("Controls: SPACE / d / n = next, a / p = previous, c = cycle camera, "
          "ESC / q = quit")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    idx = 0
    shown_signature: tuple[int, int] | None = None  # (filter_idx, idx)
    images = filter_images(all_images, camera_filters[filter_idx])

    while True:
        if not images:
            print(f"No images for filter '{camera_filters[filter_idx]}', "
                  f"reverting to all cameras.")
            filter_idx = 0
            images = filter_images(all_images, None)
            idx = 0

        idx %= len(images)
        signature = (filter_idx, idx)
        if signature != shown_signature:
            path = images[idx]
            img = cv2.imread(str(path))
            if img is None:
                print(f"Failed to load {path}, skipping.")
                idx = (idx + 1) % len(images)
                continue
            annotated, n_markers, n_corners = annotate(img, detector)
            filt = camera_filters[filter_idx] or "all cameras"
            draw_label(
                annotated,
                f"[{idx + 1}/{len(images)} | {filt}] {path.name}  "
                f"markers: {n_markers}  corners: {n_corners}",
            )
            cv2.imshow(WINDOW_NAME, annotated)
            shown_signature = signature

        raw = cv2.waitKey(20)
        # Window closed via the 'X' button
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
        if raw == -1:
            continue
        key = raw & 0xFF
        if key in (27, ord("q")):
            break
        if key in (32, ord("d"), ord("n")):
            idx = (idx + 1) % len(images)
        elif key in (ord("a"), ord("p")):
            idx = (idx - 1) % len(images)
        elif key == ord("c"):
            filter_idx = (filter_idx + 1) % len(camera_filters)
            images = filter_images(all_images, camera_filters[filter_idx])
            idx = 0
            shown_signature = None

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
