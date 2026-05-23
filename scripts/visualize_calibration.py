"""Visualize ground-truth vs calibrated camera poses on the UR10e robot.

Loads ``src/robots/universal_robots_ur10e/ur10e_with_tool.xml``, injects two
sets of camera visualizations into the ``tool`` body (ground truth from
``cameras.json`` in cyan, calibrated from ``calibration.json`` in orange),
and opens an interactive MuJoCo viewer with the robot at its home pose.

Usage:
    uv run scripts/visualize_calibration.py results/run_000
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from camcalib import utils

PROJECT_ROOT = Path(__file__).parent.parent
ROBOT_XML_PATH = PROJECT_ROOT / "src" / "robots" / "universal_robots_ur10e" / "ur10e_with_tool.xml"
TOOL_BODY_NAME = "tool"
TMP_XML_NAME = "_visualize_calibration_tmp.xml"

_RAY_LENGTH = 0.15
_CAM_BOX_SIZE = (0.015, 0.015, 0.01)
_RAY_RADIUS = 0.002

_GT_COLOR = "0.05 0.75 0.95 0.95"   # cyan  — cameras.json (ground truth)
_EST_COLOR = "1.0 0.45 0.1 0.95"    # orange — calibration.json (estimated)


def _fmt(v) -> str:
    return " ".join(f"{x:.6f}" for x in v)


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    return None


def _tcp_offset_in_mount(mount: ET.Element) -> np.ndarray:
    for site in mount.findall("site"):
        if site.get("name") == "tcp":
            return np.array([float(v) for v in site.get("pos", "0 0 0").split()])
    raise ValueError(
        f"Mount body '{mount.get('name')}' has no child site named 'tcp' — "
        f"cannot resolve TCP frame for camera placement."
    )


def _inject_camera_geoms(
    mount: ET.Element,
    name_prefix: str,
    cameras: list[dict],
    color: str,
    tcp_offset: np.ndarray,
) -> None:
    """Append a box + optical-axis ray for each camera to the mount body."""
    sx, sy, sz = _CAM_BOX_SIZE
    for cam in cameras:
        pos_tcp = np.asarray(cam["position_in_tcp"], dtype=float)
        quat = np.asarray(cam["quaternion_in_tcp"], dtype=float)
        p = pos_tcp + tcp_offset
        R = utils.quat_to_rotation_matrix(quat)
        end = p + _RAY_LENGTH * (-R[:, 2])
        ET.SubElement(mount, "geom", {
            "name": f"{name_prefix}_{cam['name']}_body",
            "type": "box",
            "pos": _fmt(p),
            "quat": _fmt(quat),
            "size": f"{sx} {sy} {sz}",
            "rgba": color,
            "contype": "0",
            "conaffinity": "0",
        })
        ET.SubElement(mount, "geom", {
            "name": f"{name_prefix}_{cam['name']}_axis",
            "type": "cylinder",
            "fromto": f"{_fmt(p)} {_fmt(end)}",
            "size": str(_RAY_RADIUS),
            "rgba": color,
            "contype": "0",
            "conaffinity": "0",
        })


def _quat_angle_error_deg(q_a, q_b) -> float:
    a = np.asarray(q_a, dtype=float)
    b = np.asarray(q_b, dtype=float)
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return float(np.rad2deg(2.0 * np.arccos(dot)))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="Path to results/run_NNN folder")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    cameras_path = run_dir / "cameras.json"
    calib_path = run_dir / "calibration.json"
    if not cameras_path.exists() or not calib_path.exists():
        raise SystemExit(f"Need both cameras.json and calibration.json in {run_dir}")

    gt = json.loads(cameras_path.read_text())["cameras"]
    est = [c for c in json.loads(calib_path.read_text())["cameras"]
           if not c.get("skipped", False)]

    print(f"\nLoaded {len(gt)} ground-truth and {len(est)} calibrated cameras.")
    print(f"  ground truth (cameras.json)    : cyan")
    print(f"  calibrated   (calibration.json): orange\n")

    gt_by_name = {c["name"]: c for c in gt}
    for est_cam in est:
        gt_cam = gt_by_name.get(est_cam["name"])
        if gt_cam is None:
            print(f"  {est_cam['name']}: no ground-truth match")
            continue
        pos_err_mm = float(np.linalg.norm(
            np.asarray(est_cam["position_in_tcp"], dtype=float)
            - np.asarray(gt_cam["position_in_tcp"], dtype=float)
        )) * 1000.0
        ang_err_deg = _quat_angle_error_deg(
            est_cam["quaternion_in_tcp"], gt_cam["quaternion_in_tcp"]
        )
        print(f"  {est_cam['name']:>8}: Δposition = {pos_err_mm:6.2f} mm, "
              f"Δorientation = {ang_err_deg:5.2f}°")

    # Parse robot XML, inject both camera sets into the tool body.
    tree = ET.parse(ROBOT_XML_PATH)
    root = tree.getroot()
    mount = _find_body(root, TOOL_BODY_NAME)
    if mount is None:
        raise SystemExit(f"Tool body '{TOOL_BODY_NAME}' not found in {ROBOT_XML_PATH}")
    tcp_offset = _tcp_offset_in_mount(mount)
    _inject_camera_geoms(mount, "gt", gt, _GT_COLOR, tcp_offset)
    _inject_camera_geoms(mount, "est", est, _EST_COLOR, tcp_offset)

    # Write the temp XML alongside the original so that meshdir="assets" resolves.
    tmp_xml = ROBOT_XML_PATH.parent / TMP_XML_NAME
    tmp_xml.write_text(ET.tostring(root, encoding="unicode"))
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp_xml))
        data = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)  # "home"
        mujoco.mj_forward(model, data)
        print("\nOpening viewer (close window to exit)…")
        mujoco.viewer.launch(model, data)
    finally:
        tmp_xml.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
