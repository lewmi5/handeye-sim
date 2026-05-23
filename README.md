# handeye-sim

Simulated eye-in-hand camera calibration for a UR10e in MuJoCo. A randomized
ChArUco board is placed in the scene, two cameras are bolted to the tool with
randomized extrinsics, and you drive the arm by hand to collect snapshots and
recover intrinsics + camera→TCP poses.

![Simulated scene with UR10e, ChArUco board, and tool-mounted cameras](docs/scene.png)

## Setup

```bash
uv sync
```

Requires Python 3.14. All MuJoCo, OpenCV (contrib), and numpy dependencies are
declared in [pyproject.toml](pyproject.toml).

## Workflow

1. **Collect** — open the interactive viewer and capture snapshots:

   ```bash
   uv run scripts/simulate.py --seed 42
   ```

   Drag (or keyboard-drive) the red sphere to move the TCP via live IK. Press
   `Space` to capture an image from each camera plus the current TCP pose.
   Output is written to `results/run_NNN/` (images, `snapshots.json`,
   `cameras.json` with ground-truth extrinsics).

2. **Inspect** (optional) — flip through the saved frames with ChArUco
   detections overlaid:

   ```bash
   uv run scripts/inspect_detections.py results/run_000
   ```

3. **Calibrate** — solve intrinsics per camera and run hand-eye calibration
   against the recorded TCP poses:

   ```bash
   uv run scripts/calibrate.py results/run_000
   ```

   Writes `calibration.json` next to the snapshots and prints estimated vs
   ground-truth values.

4. **Visualize** — render both ground-truth (cyan) and calibrated (orange)
   camera frames on the robot side by side:

   ```bash
   uv run scripts/visualize_calibration.py results/run_000
   ```

## Layout

```
configs/                board + camera sampling configs
scripts/                CLI entry points (simulate, calibrate, …)
src/handeye_sim/        library: scene/board/camera randomizers, robot IK
src/scenes/scene.xml    MuJoCo scene
src/robots/             UR10e + tool model
```

## Configuration

- [configs/board.json](configs/board.json) — ChArUco geometry (rows, cols,
  square size, marker size). Fields map to `BoardConfig`.
- [configs/cameras.json](configs/cameras.json) — camera count, resolution, and
  the TCP-frame bounds used to sample random extrinsics. Fields map to
  `CameraConfig`.
