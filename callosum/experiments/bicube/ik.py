"""Damped least squares IK for the SO-101 arms in the assembled scene.

The IK runs directly on the compiled scene model (on a scratch `MjData`; the
simulation data is never touched): for each arm only the 5 revolute joints are
solved; the EE site pose depends on the arm chain alone. The 6-D task
(position + full site orientation) is generally achievable because the base
yaw fixes the approach azimuth and the wrist roll fixes the jaw opening
direction.
"""

from __future__ import annotations

import math

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.scene_config import SIDES

# The 5 revolute arm joints (unprefixed); the two prismatic gripper joints are
# NOT part of the IK: the EE site sits on link5 and does not move with the jaws.
ARM_JOINT_NAMES: tuple[str, ...] = (
    "base_link_to_link1",
    "link1_to_link2",
    "link2_to_link3",
    "link3_to_link4",
    "link4_to_link5",
)


def wrap_into_range(value: float, lo: float, hi: float) -> float | None:
    """Return the equivalent angle ``value + 2*pi*k`` inside ``[lo, hi]``.

    Revolute joints are periodic, but the URDF limits are a hard ``[lo, hi]``
    window. The analytic seed derives joint angles from a planar model and may
    legitimately overshoot by a multiple of 2*pi (e.g. q2 = 5.19 rad is the
    same posture as q2 = -1.09 rad). Without this wrap the branch is discarded
    as "out of limits" and the seed ladder loses the only good basin — measured
    on the E0 side grasp (2026-12-13).
    """
    if not (hi - lo < 2.0 * math.pi):
        raise ValueError(f"joint range [{lo}, {hi}] is not narrower than 2*pi")
    for k in (-2, -1, 0, 1, 2):
        candidate = value + 2.0 * math.pi * k
        if lo <= candidate <= hi:
            return candidate
    return None


def rotation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """Rotation error vector (axis-angle) of ``r_target @ r_current.T`` (log3).

    This is the world-frame angular displacement that, applied as
    ``exp([e]) @ r_current``, yields ``r_target`` — matching the world-frame
    rotational Jacobian from ``mj_jacSite``.
    """
    r = r_target @ r_current.T
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    cos_theta = float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    sin_theta = float(np.linalg.norm(w)) / 2.0
    if theta < 1e-9:
        return np.zeros(3)
    if sin_theta < 1e-6:
        # theta ~ pi: the axis comes from the diagonal part of (R - I).
        diag = np.diag(r) + 1.0
        k = int(np.argmax(diag))
        axis = np.zeros(3)
        axis[k] = math.sqrt(max(diag[k], 0.0) / 2.0)
        sign = 1.0 if (r[1, 2] - r[2, 1] + (r[2, 0] - r[0, 2]) + (r[0, 1] - r[1, 0])) >= 0 else -1.0
        return axis * sign * theta
    axis = w / (2.0 * sin_theta)
    return axis * theta


class ArmIK:
    """DLS IK solver for one arm of the scene model."""

    def __init__(
        self,
        model,
        prefix: str,
        damping: float = 0.08,
        max_iters: int = 60,
        step_limit: float = 0.3,
        tol_pos: float = 3e-3,
        tol_rot: float = 0.14,
        pos_weight: float = 1.0,
        rot_weight: float = 0.15,
    ) -> None:
        import mujoco  # lazy: callers are mujoco-gated

        self._mj = mujoco
        self.model = model
        prefix = prefix if prefix.endswith("_") else prefix + "_"
        if prefix[:-1] not in SIDES:
            raise ValueError(f"prefix must be one of {SIDES} + '_', got {prefix!r}")
        self.prefix = prefix
        # The mount yaw of this arm's base (from the compiled model, so any
        # base azimuth works): the seed math below is expressed in the base
        # frame by undoing this yaw.
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + "base_link")
        if base_bid < 0:
            raise ValueError(f"body {prefix + 'base_link'!r} not found in the model")
        mount_quat = np.asarray(model.body_quat[base_bid], dtype=float)  # (w, x, y, z)
        self.base_yaw = 2.0 * math.atan2(float(mount_quat[3]), float(mount_quat[0]))
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, prefix + "ee")
        if self.site_id < 0:
            raise ValueError(f"site {prefix + 'ee'!r} not found in the model")
        self.joint_ids = []
        for name in ARM_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
            if jid < 0:
                raise ValueError(f"joint {prefix + name!r} not found in the model")
            self.joint_ids.append(jid)
        self.qpos_adr = [int(model.jnt_qposadr[j]) for j in self.joint_ids]
        self.dof_adr = [int(model.jnt_dofadr[j]) for j in self.joint_ids]
        self.jnt_range = np.asarray([model.jnt_range[j] for j in self.joint_ids])
        self.damping = damping
        self.max_iters = max_iters
        self.step_limit = step_limit
        self.tol_pos = tol_pos
        self.tol_rot = tol_rot
        # DLS objective weights: the side-grasp pose is a few mm outside the
        # exact 6-D reachable set, and the closest pose with a small legal hand
        # yaw is a valid grasp while the equal-weight optimum (a ~8 mm jaw-axis
        # offset) is not. Position therefore outranks rotation.
        self.pos_weight = pos_weight
        self.rot_weight = rot_weight
        # base-frame geometry for the analytic seed: shoulder joint position and
        # the wrist-pitch joint offset along the forearm (from the model).
        self._seed_geom = self._extract_seed_geometry()
        self.data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def site_pose(self, q_full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics of the EE site at the given full-model qpos."""
        self.data.qpos[:] = q_full
        self._mj.mj_kinematics(self.model, self.data)
        self._mj.mj_comPos(self.model, self.data)
        return (
            self.data.site_xpos[self.site_id].copy(),
            self.data.site_xmat[self.site_id].reshape(3, 3).copy(),
        )

    def _extract_seed_geometry(self) -> dict:
        """Shoulder/wrist geometry for the analytic seed (world frame at qpos=0).

        Joint positions come from one kinematics pass at qpos=0 (exact: it
        includes the mount rotation, unlike naive ``body_pos`` accumulation up
        the tree, which drops every ``body_quat``). The joint of each link body
        sits at its frame origin (default MJCF joint pos). ``phi*`` are the
        fixed sagittal-plane angle offsets of each link vector at qpos=0 (the
        URDF links are not perpendicular to their joint axes), measured in the
        arm's base frame with the convention ``dir(a) = (cos a, -sin a)`` in
        (y, z) — rotation about the -x axis.
        """
        model = self.model
        mujoco = self._mj
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)

        def body_origin(name: str) -> np.ndarray:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ValueError(f"body {name!r} not found in the model")
            return np.asarray(data.xpos[bid], dtype=float).copy()

        base = body_origin(f"{self.prefix}base_link")
        shoulder = body_origin(f"{self.prefix}link2_1")  # joint2 frame origin
        elbow = body_origin(f"{self.prefix}link3_1")  # joint3
        wrist = body_origin(f"{self.prefix}link4_1")  # joint4 (wrist pitch)
        site0 = np.asarray(data.site_xpos[self.site_id], dtype=float).copy()
        v1 = elbow - shoulder
        v2 = wrist - elbow
        v3 = site0 - wrist
        return {
            "base": base,
            "shoulder": shoulder,
            "l1": float(np.linalg.norm(v1)),
            "l2": float(np.linalg.norm(v2)),
            "l3": float(np.linalg.norm(v3)),
            "phi1": self._sagittal_angle(self._to_local(v1)),
            "phi2": self._sagittal_angle(self._to_local(v2)),
            "phi3": self._sagittal_angle(self._to_local(v3)),
        }

    @staticmethod
    def _sagittal_angle(v: np.ndarray) -> float:
        """Angle of a vector in the (y, z) plane, ``dir(a) = (cos a, -sin a)``."""
        return math.atan2(-v[2], v[1])

    @staticmethod
    def _sagittal_dir(angle: float) -> tuple[float, float]:
        """Unit vector (y, z) at the given sagittal angle."""
        return math.cos(angle), -math.sin(angle)

    def _to_local(self, v: np.ndarray) -> np.ndarray:
        """World vector into the arm's base frame (undo the mount yaw)."""
        c, s = math.cos(-self.base_yaw), math.sin(-self.base_yaw)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def analytic_seed(self, p_target: np.ndarray, quat_target: np.ndarray) -> np.ndarray:
        """Closed-form seed for the 5 arm joints at the site pose target.

        The hand direction is known from the target orientation, so the
        wrist->site vector is known; the remaining planar 2R chain (upper arm
        + forearm) to the wrist joint has the closed-form solution below,
        including the fixed link-angle offsets the URDF links carry at
        qpos=0. The DLS refinement in :meth:`solve` cleans up the residuals
        (the planar model ignores the small x components and axis tilts), but
        the seed lands inside the correct basin, which random restarts rarely
        do. Returns the full-model qpos vector with this arm's joints set.
        """
        q_full = np.zeros(self.model.nq)
        hand_w = logic.quat_rotate(np.asarray(quat_target, dtype=float), np.array([0.0, 1.0, 0.0]))
        hand = self._to_local(hand_w)
        hand = hand / np.linalg.norm(hand)
        site_local = self._to_local(np.asarray(p_target, dtype=float))
        geom = self._seed_geom
        beta = math.atan2(-hand[2], hand[1])  # hand-direction sagittal angle

        base_local = self._to_local(geom["base"])
        shoulder_local = self._to_local(geom["shoulder"])
        yaw_dir = site_local - base_local
        q1 = float(np.arctan2(yaw_dir[0], -yaw_dir[1]))  # 0 when straight ahead (-y)
        q1 = float(np.clip(q1, self.jnt_range[0, 0], self.jnt_range[0, 1]))

        # wrist joint target: the site plus the (straight-wrist) hand vector —
        # joint4 sits 0.06 (forearm) + 0.119 (palm) BEHIND the site along +y_site
        wrist_local = site_local + geom["l3"] * hand
        delta = wrist_local - shoulder_local
        dy, dz = float(delta[1]), float(delta[2])
        l1, l2 = geom["l1"], geom["l2"]
        dist = float(np.clip(float(np.hypot(dy, dz)), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
        cos_dq3 = (dist**2 - l1**2 - l2**2) / (2.0 * l1 * l2)
        dq3_mag = float(np.arccos(np.clip(cos_dq3, -1.0, 1.0)))
        alpha_w = math.atan2(-dz, dy)  # angle of the shoulder->wrist vector
        beta_wrist = math.atan2(l2 * math.sin(dq3_mag), l1 + l2 * math.cos(dq3_mag))

        def limit_margin(q2: float, q3: float, q4: float) -> float:
            """Min distance to the joint limits; -inf if any limit is violated."""
            vals = np.array([q2, q3, q4])
            lo, hi = self.jnt_range[1:4, 0], self.jnt_range[1:4, 1]
            if np.any(vals < lo) or np.any(vals > hi):
                return float("-inf")
            return float(np.min(np.minimum(vals - lo, hi - vals)))

        candidates = []
        for sign in (+1.0, -1.0):
            u = alpha_w - sign * beta_wrist  # upper-arm direction angle
            v = u + sign * dq3_mag  # forearm direction angle
            # Absolute link direction = zero-pose offset + accumulated joint
            # angles: u = phi1 + q2, v = phi2 + q2 + q3, beta = phi3 + q2 + q3
            # + q4 — the elbow mapping must carry the zero-pose offsets.
            raw = (
                u - geom["phi1"],
                (v - u) + (geom["phi1"] - geom["phi2"]),
                beta - v + geom["phi2"],
            )
            # Revolute joints are periodic: wrap each derived angle into its
            # hard limit window before the feasibility check (without this the
            # only feasible side-grasp branch is rejected as "out of limits").
            wrapped = tuple(
                wrap_into_range(value, lo, hi)
                for value, (lo, hi) in zip(raw, self.jnt_range[1:4], strict=True)
            )
            if all(value is not None for value in wrapped):
                candidates.append(tuple(float(value) for value in wrapped))
        best = max(candidates, key=lambda c: limit_margin(*c)) if candidates else None
        if best is None:  # both branches outside the limits: take the closest
            clipped = []
            for sign in (+1.0, -1.0):
                u = alpha_w - sign * beta_wrist
                v = u + sign * dq3_mag
                clipped.append(
                    (
                        u - geom["phi1"],
                        (v - u) + (geom["phi1"] - geom["phi2"]),
                        beta - v + geom["phi2"],
                    )
                )
            best = min(
                clipped,
                key=lambda c: float(
                    np.sum(np.clip(np.asarray(c) - self.jnt_range[1:4, 1], 0, None))
                    + np.sum(np.clip(self.jnt_range[1:4, 0] - np.asarray(c), 0, None))
                ),
            )
        q_arm = np.array([q1, *best, 0.0])
        # The sagittal chain fixes the hand direction but not the wrist roll:
        # roll the site about the hand axis so the jaw axis matches the
        # target orientation (the roll amount depends on the base azimuth).
        q_full0 = np.zeros(self.model.nq)
        q_full0[self.qpos_adr] = q_arm
        _, r0 = self.site_pose(q_full0)
        hand_w = r0[:, 1]
        jaw0 = r0[:, 0]
        jaw_t = logic.quat_rotate(np.asarray(quat_target, dtype=float), np.array([1.0, 0.0, 0.0]))
        delta = math.atan2(float(np.dot(np.cross(jaw0, jaw_t), hand_w)), float(np.dot(jaw0, jaw_t)))
        r_target = np.empty(9)
        self._mj.mju_quat2Mat(r_target, np.asarray(quat_target, dtype=float))
        r_target = r_target.reshape(3, 3)
        best_q5 = float(q_arm[4])
        best_err = None
        for cand in (delta, -delta):
            q_try = q_arm.copy()
            q_try[4] = float(np.clip(q_arm[4] + cand, self.jnt_range[4, 0], self.jnt_range[4, 1]))
            q_full_try = np.zeros(self.model.nq)
            q_full_try[self.qpos_adr] = q_try
            _, r_try = self.site_pose(q_full_try)
            err = float(np.linalg.norm(rotation_error(r_target, r_try)))
            if best_err is None or err < best_err:
                best_err, best_q5 = err, float(q_try[4])
        q_arm[4] = best_q5
        q_arm = np.clip(q_arm, self.jnt_range[:, 0], self.jnt_range[:, 1])
        q_full[self.qpos_adr] = q_arm
        return q_full

    def solve_with_seeds(
        self,
        p_target: np.ndarray,
        quat_target: np.ndarray,
        q_seed_full: np.ndarray,
        extra_seeds: list[np.ndarray] | None = None,
    ) -> tuple[bool, np.ndarray, float, float]:
        """Solve trying the analytic seed, the caller's warm start, then extras.

        ``extra_seeds`` entries may be full-model qpos vectors or bare 5-joint
        vectors (embedded into a copy of ``q_seed_full``).
        """

        def as_full(seed: np.ndarray) -> np.ndarray:
            seed = np.asarray(seed, dtype=float)
            if seed.shape == (len(self.qpos_adr),):
                full = np.array(q_seed_full, dtype=float)
                full[self.qpos_adr] = seed
                return full
            return seed

        q_full = self.analytic_seed(p_target, quat_target)
        ok, q, ep, er = self.solve(p_target, quat_target, q_full)
        if ok:
            return ok, q, ep, er
        ok, q, ep, er = self.solve(p_target, quat_target, q_seed_full)
        if ok:
            return ok, q, ep, er
        for seed in extra_seeds or []:
            ok, q, ep, er = self.solve(p_target, quat_target, as_full(seed))
            if ok:
                return ok, q, ep, er
        return False, q, ep, er

    def solve(
        self,
        p_target: np.ndarray,
        quat_target: np.ndarray,
        q_seed_full: np.ndarray,
        max_iters: int | None = None,
    ) -> tuple[bool, np.ndarray, float, float]:
        """Solve for the 5 arm joints reaching the site pose target.

        Returns ``(converged, q_arm, pos_err, rot_err)`` where ``q_arm`` are
        the 5 solved joint angles (radians) and the errors are the residuals
        at the final iterate. The DLS objective weights the position error above
        the rotation error (``pos_weight`` / ``rot_weight``): the E0 side-grasp
        pose is a few mm outside the exact 6-D reachable set, and the closest
        pose with a small legal hand yaw (~1.4 deg) is a valid grasp while the
        equal-weight optimum is not. The step is accepted only when the weighted
        error decreases (backtracking line search), which keeps the descent
        monotone near the folded, near-singular postures this arm works in.
        """
        mujoco = self._mj
        max_iters = self.max_iters if max_iters is None else max_iters
        r_target = np.empty(9)
        mujoco.mju_quat2Mat(r_target, np.asarray(quat_target, dtype=float))
        r_target = r_target.reshape(3, 3)

        self.data.qpos[:] = q_seed_full
        q = self.data.qpos[self.qpos_adr].copy()
        identity6 = np.eye(6)
        backtracks = (1.0, 0.5, 0.25, 0.125, 0.03125)
        converged = False
        err_p = err_r = float("inf")
        for _ in range(max_iters):
            self.data.qpos[self.qpos_adr] = q
            self._mj.mj_kinematics(self.model, self.data)
            self._mj.mj_comPos(self.model, self.data)
            site_xpos = self.data.site_xpos[self.site_id]
            site_xmat = self.data.site_xmat[self.site_id].reshape(3, 3)
            err_p_vec = np.asarray(p_target) - site_xpos
            err_r_vec = rotation_error(r_target, site_xmat)
            err_p = float(np.linalg.norm(err_p_vec))
            err_r = float(np.linalg.norm(err_r_vec))
            if err_p < self.tol_pos and err_r < self.tol_rot:
                converged = True
                break
            # strong damping while far (stability near singularities), light
            # damping once close (the lambda floor otherwise caps convergence)
            err_now = self.pos_weight * err_p + self.rot_weight * err_r
            lam2 = self.damping**2 if err_now > 0.05 else 0.015**2
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            jac = np.vstack(
                [
                    self.pos_weight * self._jacp[:, self.dof_adr],
                    self.rot_weight * self._jacr[:, self.dof_adr],
                ]
            )
            err6 = np.concatenate([self.pos_weight * err_p_vec, self.rot_weight * err_r_vec])
            dq_full = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * identity6, err6)
            step = float(np.linalg.norm(dq_full))
            if step > self.step_limit:
                dq_full *= self.step_limit / step
            improved = False
            for factor in backtracks:
                q_cand = np.clip(q + factor * dq_full, self.jnt_range[:, 0], self.jnt_range[:, 1])
                self.data.qpos[self.qpos_adr] = q_cand
                self._mj.mj_kinematics(self.model, self.data)
                self._mj.mj_comPos(self.model, self.data)
                cand_p = float(
                    np.linalg.norm(np.asarray(p_target) - self.data.site_xpos[self.site_id])
                )
                cand_r = float(
                    np.linalg.norm(
                        rotation_error(r_target, self.data.site_xmat[self.site_id].reshape(3, 3))
                    )
                )
                if self.pos_weight * cand_p + self.rot_weight * cand_r < err_now:
                    q = q_cand
                    err_p, err_r = cand_p, cand_r
                    improved = True
                    break
            if not improved:  # no decreasing step: stop instead of wandering off
                break
        return converged, q, err_p, err_r
