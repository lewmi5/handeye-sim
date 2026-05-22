"""Launch a randomized MuJoCo scene and display the ground-truth board pose.

Usage:
    uv run scripts/simulate.py
    uv run scripts/simulate.py --seed 42
    uv run scripts/simulate.py --seed 42 --rows 4 --cols 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from camcalib import SceneRandomizer, BoardConfig, SpatialBounds

SCENE_PATH = Path(__file__).parent.parent / "src" / "scenes" / "scene.xml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible scene (default: random)")
    p.add_argument("--rows", type=int, default=5, help="ChArUco board rows (default: 5)")
    p.add_argument("--cols", type=int, default=7, help="ChArUco board cols (default: 7)")
    p.add_argument("--marker-size", type=float, default=0.04, help="ArUco marker size in metres (default: 0.04)")
    p.add_argument("--square-size", type=float, default=0.06, help="ChArUco square size in metres (default: 0.06)")
    p.add_argument("--max-tilt", type=float, default=45.0, help="Max board tilt from origin-facing direction in degrees (default: 45)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    board_config = BoardConfig(
        rows=args.rows,
        cols=args.cols,
        marker_size=args.marker_size,
        square_size=args.square_size,
    )
    spatial_bounds = SpatialBounds(max_tilt_deg=args.max_tilt)

    randomizer = SceneRandomizer(SCENE_PATH, board_config=board_config, spatial_bounds=spatial_bounds)
    model, data = randomizer.randomize(seed=args.seed)
    pose = randomizer.board_pose

    seed_str = str(args.seed) if args.seed is not None else "random (no seed)"
    print(f"\nScene randomized  (seed: {seed_str})")
    print(f"  Board position   : {np.array2string(pose.position, precision=4, suppress_small=True)}")
    print(f"  Board quaternion : {np.array2string(pose.quaternion, precision=4, suppress_small=True)}  [w x y z]")
    print(f"  Board rotation   :\n{np.array2string(pose.rotation_matrix, precision=4, suppress_small=True)}")
    print("\nLaunching viewer — close the window to exit.\n")

    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
