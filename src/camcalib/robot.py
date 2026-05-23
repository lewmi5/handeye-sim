from __future__ import annotations

import numpy as np
import mujoco
import mujoco.viewer

from camcalib import utils

_JOINT_NAMES: list[str] = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
_ACTUATOR_NAMES: list[str] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]
_HOME_QPOS = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])


class RobotController:
    """Controls a UR10e in MuJoCo via direct joint setting or Jacobian IK.

    If the scene contains a mocap body named ``ik_target`` (added automatically
    by SceneRandomizer), ``run_ik_loop`` opens a passive viewer where dragging
    that red sphere with Ctrl+mouse drives the robot via live IK.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ee_site: str = "tcp",
    ) -> None:
        self._model = model
        self._data = data

        jnt_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in _JOINT_NAMES
        ]
        self._qpos_ids = np.array([model.jnt_qposadr[j] for j in jnt_ids])
        self._dof_ids  = np.array([model.jnt_dofadr[j]  for j in jnt_ids])
        self._act_ids  = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in _ACTUATOR_NAMES
        ])
        self._site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site)

        # Joint limits precomputed for IK clamping
        self._jnt_lo = np.array([model.jnt_range[j, 0] for j in jnt_ids])
        self._jnt_hi = np.array([model.jnt_range[j, 1] for j in jnt_ids])

        # Optional mocap body used as the live IK target.
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ik_target")
        self._mocap_id: int | None = (
            int(model.body_mocapid[body_id]) if body_id >= 0 else None
        )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def qpos(self) -> np.ndarray:
        """Current joint positions (6,)."""
        return self._data.qpos[self._qpos_ids].copy()

    @qpos.setter
    def qpos(self, values: np.ndarray) -> None:
        """Set joint positions and sync actuator targets."""
        self._data.qpos[self._qpos_ids] = values
        self._data.ctrl[self._act_ids] = values
        mujoco.mj_forward(self._model, self._data)

    def home(self) -> None:
        """Move to the UR10e home configuration."""
        self.qpos = _HOME_QPOS.copy()

    # ------------------------------------------------------------------
    # Mocap IK target
    # ------------------------------------------------------------------

    @property
    def ik_target_pos(self) -> np.ndarray:
        """Position of the draggable IK target sphere (3,)."""
        if self._mocap_id is None:
            raise RuntimeError("Scene has no 'ik_target' mocap body.")
        return self._data.mocap_pos[self._mocap_id].copy()

    @ik_target_pos.setter
    def ik_target_pos(self, pos: np.ndarray) -> None:
        if self._mocap_id is None:
            raise RuntimeError("Scene has no 'ik_target' mocap body.")
        self._data.mocap_pos[self._mocap_id] = pos

    @property
    def ik_target_quat(self) -> np.ndarray:
        """Orientation of the IK target (4,) [w,x,y,z]."""
        if self._mocap_id is None:
            raise RuntimeError("Scene has no 'ik_target' mocap body.")
        return self._data.mocap_quat[self._mocap_id].copy()

    @ik_target_quat.setter
    def ik_target_quat(self, quat: np.ndarray) -> None:
        if self._mocap_id is None:
            raise RuntimeError("Scene has no 'ik_target' mocap body.")
        self._data.mocap_quat[self._mocap_id] = quat

    # ------------------------------------------------------------------
    # FK
    # ------------------------------------------------------------------

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (position (3,), quaternion [w,x,y,z] (4,)) of the EE site."""
        mujoco.mj_forward(self._model, self._data)
        pos = self._data.site_xpos[self._site_id].copy()
        mat = self._data.site_xmat[self._site_id].reshape(3, 3)
        return pos, utils.rotation_matrix_to_quat(mat)

    # ------------------------------------------------------------------
    # IK
    # ------------------------------------------------------------------

    def move_to_pose(
        self,
        target_pos: np.ndarray | None = None,
        target_quat: np.ndarray | None = None,
        *,
        max_iter: int = 200,
        tol: float = 1e-4,
        step: float = 0.5,
        damping: float = 1e-4,
    ) -> bool:
        """Jacobian IK toward a target EE pose. Returns True if converged.

        Either target_pos or target_quat (or both) may be supplied.
        After the loop, ctrl is synced so the actuators hold the pose.

        Args:
            target_pos:  Desired EE position (3,). None = unconstrained.
            target_quat: Desired EE orientation [w,x,y,z] (4,). None = unconstrained.
            max_iter:    Maximum Jacobian update steps.
            tol:         Convergence threshold on the error norm.
            step:        Fraction of the full DLS step to take each iteration.
            damping:     Tikhonov regularisation added to J J^T (λ² term).
        """
        if target_pos is None and target_quat is None:
            raise ValueError("Supply at least target_pos or target_quat.")

        use_pos = target_pos is not None
        use_rot = target_quat is not None
        if use_rot:
            target_mat = utils.quat_to_rotation_matrix(target_quat)

        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))

        for _ in range(max_iter):
            mujoco.mj_forward(self._model, self._data)

            curr_pos = self._data.site_xpos[self._site_id]
            curr_mat = self._data.site_xmat[self._site_id].reshape(3, 3)

            err_parts: list[np.ndarray] = []
            jac_parts: list[np.ndarray] = []

            if use_pos:
                err_parts.append(target_pos - curr_pos)
                mujoco.mj_jacSite(self._model, self._data, jacp, jacr, self._site_id)
                jac_parts.append(jacp[:, self._dof_ids])

            if use_rot:
                R_err = target_mat @ curr_mat.T
                err_parts.append(0.5 * np.array([
                    R_err[2, 1] - R_err[1, 2],
                    R_err[0, 2] - R_err[2, 0],
                    R_err[1, 0] - R_err[0, 1],
                ]))
                if not use_pos:
                    mujoco.mj_jacSite(self._model, self._data, jacp, jacr, self._site_id)
                jac_parts.append(jacr[:, self._dof_ids])

            err = np.concatenate(err_parts)
            if np.linalg.norm(err) < tol:
                self._sync_ctrl()
                return True

            J = np.vstack(jac_parts)
            n = J.shape[0]
            dq = step * J.T @ np.linalg.solve(J @ J.T + damping * np.eye(n), err)

            self._data.qpos[self._qpos_ids] = np.clip(
                self._data.qpos[self._qpos_ids] + dq,
                self._jnt_lo,
                self._jnt_hi,
            )

        self._sync_ctrl()
        return False

    def move_to_position(
        self,
        target_pos: np.ndarray,
        *,
        max_iter: int = 200,
        tol: float = 1e-4,
    ) -> bool:
        """IK for position only — orientation is unconstrained."""
        return self.move_to_pose(target_pos, max_iter=max_iter, tol=tol)

    def run_ik_loop(
        self,
        key_callback: object = None,
        frame_callback: object = None,
    ) -> None:
        """Open a passive viewer and track the ``ik_target`` mocap sphere via IK.

        ``[`` and ``]`` cycle the active viewer camera through the free camera
        and every named camera in the model. All other keys are forwarded to
        ``key_callback`` (if provided).

        ``frame_callback`` (if provided) is invoked once per main-loop tick
        after ``mj_step`` and before ``viewer.sync()``. Use it to run work that
        must happen on the main thread (e.g. ``mujoco.Renderer.render`` from
        a deferred capture request) — calling those APIs from inside
        ``key_callback`` is not safe because that runs in the viewer thread.
        """
        if self._mocap_id is None:
            raise RuntimeError("Scene has no 'ik_target' mocap body.")

        # Camera cycle: -1 = free, followed by every model camera id.
        cam_cycle: list[int] = [-1, *range(self._model.ncam)]
        cycle_idx = [0]
        viewer_ref: list = [None]

        def step_camera(direction: int) -> None:
            viewer = viewer_ref[0]
            if viewer is None or len(cam_cycle) <= 1:
                return
            cycle_idx[0] = (cycle_idx[0] + direction) % len(cam_cycle)
            sel = cam_cycle[cycle_idx[0]]
            if sel < 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            else:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = sel

        def on_key(keycode: int) -> None:
            if keycode == ord('['):
                step_camera(-1)
                return
            if keycode == ord(']'):
                step_camera(+1)
                return
            if key_callback is not None:
                key_callback(keycode)

        with mujoco.viewer.launch_passive(self._model, self._data, key_callback=on_key) as viewer:
            viewer_ref[0] = viewer
            while viewer.is_running():
                target_pos = self._data.mocap_pos[self._mocap_id].copy()
                target_quat = self._data.mocap_quat[self._mocap_id].copy()
                self.move_to_pose(target_pos, target_quat, max_iter=30)
                mujoco.mj_step(self._model, self._data)
                if frame_callback is not None:
                    frame_callback()
                viewer.sync()

    # ------------------------------------------------------------------

    def _sync_ctrl(self) -> None:
        self._data.ctrl[self._act_ids] = self._data.qpos[self._qpos_ids]
