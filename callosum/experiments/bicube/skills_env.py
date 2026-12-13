"""Batched GPU skill-level environment for the bicube learning stage (step A1).

PLAN.md step 4 trains two policies over *discrete primitives* of the verified E1
side-layer-turn plan.  This module is the A1 environment: `mujoco_warp` holds
``num_envs`` copies of the E1 unified scene (two SO-101 arms, the table and the
2x2 bicube with its welds) and each world executes one scripted primitive per arm
and decision round.  The design follows the A0 measurements
(`scripts/experiments/bicube/probe_gpu_batch.py`, commit 64b1347): one batched
model/data pair, CUDA-graph replay of the physics, per-world ``ctrl``,
``eq_active`` and ``qpos`` writes through zero-copy torch views, and
``njmax=512``/``nconmax=128``.

Execution model
---------------
A *decision round* is ``decision_ticks`` control ticks (default 20 = 0.2 s, the
5 Hz target-refresh level of `oracle_e1`).  At every decision both agents pick one
token of their role's registry (`skills_actions`); a token is a named robot pose,
a gripper action and a fixed length in rounds.  The environment interpolates the
commanded joints from wherever the arm is to the token's target over that length
(smoothstep in joint space, the same single-phase joint move the verified E1 plan
uses), then steps the physics.  Re-issuing a token continues it, a different token
retargets smoothly and ``WAIT`` holds the current command.

The joint targets of the named poses are solved once at construction with the same
DLS IK and the same seed ladder as the single-world executor (`env_e1` pass 1 over
`oracle_e1.build_e1_plan`), so the primitives are the verified E1 poses.  The cube
reset pose is randomized over ``num_variants`` variants sampled from the E1 reset
jitter (+-5 mm xy, +-3 deg yaw); one variant is assigned per world and episode.
Only the holder's table grasp depends on the variant -- the presentation, layer and
roll poses are jitter-free by `oracle_e1` construction.

Logical cube state
------------------
The executor does not read the noisy physical cubelet poses for the task state: it
reads the passive layer hinge angle, quantizes it to a quarter turn
(`skills_obs.quarter_index_from_hinge`) and applies that quarter turn to the pure
combinatorial model (`cube_logic`).  The raw measurements stay in ``info`` for the
gates and for a small continuous hinge shaping; the *progress* term of the reward
is the solved-layer fraction of the logical state, so a policy cannot farm a noisy
hinge signal.

Success / failure
-----------------
Success is the E1 gate (`oracle_e1.final_success`) evaluated on the batch
measurements: layer on its 90 deg stop, cubelet deviation under tolerance, cube in
the holder's hand at the working height, turner pads off the cube, welds intact,
forbidden contacts absent, torques not saturated, state finite and the cubelet
speeds settled.  "Turner pads off the cube" is enforced at the force level: a pad
resting with less than ``SkillsEnvConfig.release_force_tol`` (0.25 N) counts as off,
because the float32 batch holds the cube ~0.7 mm lower than the CPU reference and a
released pad can rest on the layer with ~0.16 N.  Hard failures are a non-finite
state, a dropped or off-table cube, a forbidden contact (cubelet-cubelet /
cross-arm, the single-world rules), a lost latched grip and the ``max_ticks``
timeout.  Episodes end early on success; every episode starts from a full
``mujoco_warp.reset_data`` plus the per-world reset state, so no constraint/sleep
warm-start can leak between episodes.

Contacts
--------
Pad contacts come from the batched contact arrays
(``data.contact.geom``/``worldid``) and the per-contact normal force read from
``data.efc`` (the arrays the A0 probe validated for the full scene).  A pad is
*touching* when it has a contact row with any cubelet; the grip latches and the
E1 gate require *touching* pads, because the single-world force threshold
(``cfg.grip_contact_min_force``) cannot be reproduced from the batched force rows
exactly (the contact block holds several constraint rows per contact and this env
only uses their presence; see ``holder_pads_press``/``turner_pads_press`` in
``info`` for the force read-out).  The physics is untouched: if the contact is too
weak to hold the cube, the lift turns into the ordinary ``dropped`` failure.

The module imports without mujoco/torch/warp (CI-safe): the simulator stack is
imported in the constructor.  All runs happen on the GPU pod (user rule: no local
runs); the smoke/eval driver is ``scripts/experiments/bicube/smoke_skills.py``.
"""

from __future__ import annotations

import dataclasses
import math
import time
import warnings
from typing import Any

import numpy as np

from callosum.experiments.bicube import logic, oracle_e1, skills_actions, skills_obs
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e1_config import E1Config

DEFAULT_NJMAX = 512
"""Constraint rows per world; A0 measured the E1 scene needs ~50 equality rows + headroom."""
DEFAULT_NCONMAX = 128
"""Contact slots per world (the E1 scene develops a handful of pad/table contacts)."""
GRIP_LOST_GRACE_ROUNDS = 3
"""Rounds a latched grip may report no pad contact before the episode hard-fails."""
EE_POSE_TOL_M = 0.012
"""EE distance to a skill pose below which the arm counts as "at" that pose (12 mm)."""


@dataclasses.dataclass(frozen=True)
class SkillsEnvConfig:
    """Batched-environment tunables (the plant side of the A-stage experiment)."""

    num_envs: int = 64
    decision_ticks: int = 20  # control ticks per decision round (5 Hz at control_dt)
    max_ticks: int = 800  # control ticks per episode (the oracle schedule needs ~660)
    partner_obs: str = "oracle"
    num_variants: int = 8  # cube reset-jitter variants (variant 0 is canonical)
    seed: int = 0
    device: str = "cuda"
    use_cuda_graph: bool = True
    batch_eq_data: bool = False  # per-world eq_data array (A0 form); not needed by this task
    njmax: int = DEFAULT_NJMAX
    nconmax: int = DEFAULT_NCONMAX
    settle: bool = True  # run the E1 reset settle before the first decision
    release_force_tol: float = 0.25  # N; a turner pad below this counts as "off the cube"

    def validate(self) -> None:
        """Raise ValueError on an inconsistent configuration."""
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs}")
        if self.decision_ticks < 1:
            raise ValueError(f"decision_ticks must be >= 1, got {self.decision_ticks}")
        if self.max_ticks < self.decision_ticks:
            raise ValueError(
                f"max_ticks ({self.max_ticks}) must be >= decision_ticks ({self.decision_ticks})"
            )
        if self.num_variants < 1:
            raise ValueError(f"num_variants must be >= 1, got {self.num_variants}")
        if self.njmax < 1 or self.nconmax < 1:
            raise ValueError("njmax and nconmax must be >= 1")
        skills_obs.validate_partner_obs(self.partner_obs)


# --- pure measurement helpers (unit-testable without the simulator) ---------------------------


def cubelet_deviation_mm(
    cubelet_geom_pos: np.ndarray,
    root_pos: np.ndarray,
    root_mat: np.ndarray,
    layer_pos: np.ndarray,
    layer_mat: np.ndarray,
    layer_mask: np.ndarray,
    nominal: np.ndarray,
) -> np.ndarray:
    """Max cubelet deviation (mm) from its welded nominal pose, per world.

    Each cubelet is expected at ``base_pos + base_mat @ nominal`` where the base is
    the cube root for the static cubelets and the layer frame for the turned layer
    (the E1 metric of `env_e1.cubelet_deviation_mm`, vectorized).  An assembled cube
    reads ~0 whatever the hinge angle is.

    Args:
        cubelet_geom_pos: ``(n, c, 3)`` cubelet mesh-geom positions.
        root_pos: ``(n, 3)`` cube root position; ``root_mat``: ``(n, 3, 3)`` rotation.
        layer_pos: ``(n, 3)`` layer-frame position; ``layer_mat``: ``(n, 3, 3)``.
        layer_mask: ``(c,)`` bool, True for the turned layer's cubelets.
        nominal: ``(c, 3)`` cubelet centres in the cube frame.

    Returns:
        ``(n,)`` worst deviation in millimetres.
    """
    base_pos = np.where(layer_mask[None, :, None], layer_pos[:, None, :], root_pos[:, None, :])
    base_mat = np.where(layer_mask[None, :, None, None], layer_mat[:, None], root_mat[:, None])
    expected = base_pos + np.einsum("ncij,cj->nci", base_mat, nominal)
    error = np.linalg.norm(cubelet_geom_pos - expected, axis=-1)
    return 1000.0 * error.max(axis=-1)


def pad_contact_counts(
    contact_geom: np.ndarray,
    contact_world: np.ndarray,
    contact_force: np.ndarray,
    pad_geoms: np.ndarray,
    cube_geoms: np.ndarray,
    num_worlds: int,
    pressing_force: float,
    contact_active: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pad contact state of one side from the batched contact arrays.

    Args:
        contact_geom: ``(s, 2)`` int geom-id pairs of the contact slots.
        contact_world: ``(s,)`` world id of each slot (-1 or out of range = unused).
        contact_force: ``(s,)`` absolute normal force of each slot.
        pad_geoms: ``(p,)`` geom ids of the side's pads.
        cube_geoms: ``(c,)`` cubelet geom ids.
        num_worlds: number of worlds.
        pressing_force: force threshold of a "pressing" pad.
        contact_active: optional ``(s,)`` bool mask of the contacts that are real
            touches (the caller drops margin-only contacts, ``dist > 0``).

    Returns:
        ``(touching, pressing, max_force)``: ``(n, p)`` bool arrays telling whether
        each pad has a contact with any cubelet (above 0 N / above
        ``pressing_force``) and the ``(n, p)`` largest force of that pad's cube
        contacts (0 where there is none).
    """
    num_pads = len(pad_geoms)
    touching = np.zeros((num_worlds, num_pads), dtype=bool)
    pressing = np.zeros((num_worlds, num_pads), dtype=bool)
    max_force = np.zeros((num_worlds, num_pads), dtype=np.float64)
    if contact_geom.size == 0:
        return touching, pressing, max_force
    valid = (contact_world >= 0) & (contact_world < num_worlds)
    if contact_active is not None:
        valid = valid & np.asarray(contact_active, dtype=bool).reshape(-1)
    geom_count = int(np.max(contact_geom, initial=0)) + 1
    cube_set = np.zeros(geom_count, dtype=bool)
    cube_set[cube_geoms[(cube_geoms >= 0) & (cube_geoms < geom_count)]] = True
    geom_in_range = (contact_geom >= 0) & (contact_geom < geom_count)
    for index, pad_geom in enumerate(pad_geoms):
        pair_a = geom_in_range[:, 0] & (contact_geom[:, 0] == pad_geom) & geom_in_range[:, 1]
        pair_b = geom_in_range[:, 1] & (contact_geom[:, 1] == pad_geom) & geom_in_range[:, 0]
        other = np.where(pair_a, contact_geom[:, 1], np.where(pair_b, contact_geom[:, 0], -1))
        hit = valid & (other >= 0) & (other < geom_count) & cube_set[np.clip(other, 0, None)]
        if not hit.any():
            continue
        worlds = contact_world[hit]
        forces = contact_force[hit]
        touching[:, index] = np.bincount(worlds, minlength=num_worlds)[:num_worlds] > 0
        strong = worlds[forces >= float(pressing_force)]
        if strong.size:
            pressing[:, index] = np.bincount(strong, minlength=num_worlds)[:num_worlds] > 0
        np.maximum.at(max_force[:, index], worlds, np.abs(forces))
    return touching, pressing, max_force


class BatchedSkillsEnv:
    """``num_envs`` copies of the E1 scene executing discrete skill tokens in batch."""

    _warp_ready = False

    def __init__(
        self,
        cfg: E1Config | None = None,
        config: SkillsEnvConfig | None = None,
    ) -> None:
        """Load the scene, solve the skill pose library, build the batch and capture the step."""
        self.cfg = E1Config() if cfg is None else cfg
        if not isinstance(self.cfg, E1Config):
            raise TypeError(f"BatchedSkillsEnv needs an E1Config, got {type(self.cfg).__name__}")
        self.config = SkillsEnvConfig() if config is None else config
        if not isinstance(self.config, SkillsEnvConfig):
            raise TypeError("config must be a SkillsEnvConfig")
        self.config.validate()
        cfg = self.cfg
        env_config = self.config
        self._timings: dict[str, float] = {}
        self._warnings: list[str] = []
        self._mujoco, self._mw, self._torch, self._wp = self._import_stack()
        self.device = "cuda:0" if env_config.device == "cuda" else env_config.device
        self._torch_device = self._torch.device(self.device)
        self._init_warp(self._wp, self.device)
        self._substeps = max(1, round(float(cfg.control_dt) / float(BiCubeConfig().timestep)))
        self._gripper_ramp_s = max(float(cfg.gripper_ramp_s), 1e-6)
        self._visibility = skills_obs.WristVisibility()
        self.num_worlds = int(env_config.num_envs)
        self.partner_obs = skills_obs.validate_partner_obs(env_config.partner_obs)
        self._host_model = self._load_host_scene()
        self._resolve_ids()
        self._solve_pose_library()
        self._build_warp_batch()
        self._reset_count = 0
        self._round = 0
        self.reset()

    # -- construction ----------------------------------------------------------------------

    @staticmethod
    def _import_stack() -> tuple[Any, Any, Any, Any]:
        """Import the GPU stack lazily (the module import stays CI-safe)."""
        import mujoco
        import mujoco_warp
        import torch
        import warp as wp

        return mujoco, mujoco_warp, torch, wp

    @classmethod
    def _init_warp(cls, wp: Any, device: str) -> None:
        """Initialise warp once per process and select the compute device."""
        if not cls._warp_ready:
            wp.init()
            cls._warp_ready = True
        wp.set_device(device)

    def _load_host_scene(self) -> Any:
        """Build the E1 scene MJCF, compile it and return the surgically modified model.

        The disposable MJCF is compiled by a throwaway single-world `E1CubeEnv`: that
        is the verified scene surgery (passive layer hinge) and the same IK / seed
        ladder whose phase-boundary solves produce the skill pose library.  Its host
        model is then used for the batched warp model, so the single-world and the
        batched paths share one compiled scene.
        """
        from callosum.experiments.bicube.e0_config import temp_scene
        from callosum.experiments.bicube.env_e1 import E1CubeEnv

        started = time.perf_counter()
        with temp_scene(self.cfg, "skills") as scene_path:
            self._cpu_env = E1CubeEnv(cfg=self.cfg, xml_path=scene_path)
        self._timings["load_s"] = time.perf_counter() - started
        return self._cpu_env.model

    def _resolve_ids(self) -> None:
        """Resolve every body/joint/geom/actuator/equality id and the index tables."""
        mujoco = self._mujoco
        host = self._host_model
        roles = skills_actions.ROLES
        from callosum.experiments.bicube import ik
        from callosum.experiments.bicube.scene_config import (
            CONT_CUBE,
            CONT_LEFT_ARM,
            CONT_LEFT_FINGER,
            CONT_RIGHT_ARM,
            CONT_RIGHT_FINGER,
        )

        def obj_id(kind: Any, name: str) -> int:
            oid = int(mujoco.mj_name2id(host, kind, name))
            if oid < 0:
                raise ValueError(f"scene object {name!r} not found")
            return oid

        self._cubelet_names = logic.cubelet_names()
        self._cubelet_bodies = [
            obj_id(mujoco.mjtObj.mjOBJ_BODY, name) for name in self._cubelet_names
        ]
        self._cubelet_geoms = np.array(
            [
                obj_id(mujoco.mjtObj.mjOBJ_GEOM, logic.geom_name(name))
                for name in self._cubelet_names
            ],
            dtype=np.int64,
        )
        self._root_body = obj_id(mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
        self._layer_frame = obj_id(mujoco.mjtObj.mjOBJ_BODY, logic.LAYER_FRAME)
        self._layer_cubelets = oracle_e1.layer_cubelets(self.cfg)
        self._layer_mask = np.array([name in self._layer_cubelets for name in self._cubelet_names])
        nominal = logic.nominal_positions(BiCubeConfig().pitch)
        self._nominal_positions = np.array([nominal[name] for name in self._cubelet_names])
        hinge = obj_id(mujoco.mjtObj.mjOBJ_JOINT, logic.LAYER_HINGE)
        self._hinge_qadr = int(host.jnt_qposadr[hinge])
        self._arm_qpos_adr: dict[str, np.ndarray] = {}
        self._arm_ctrl_ids: dict[str, np.ndarray] = {}
        self._grip_ctrl_ids: dict[str, int] = {}
        self._grip_qadr: dict[str, int] = {}
        for side in roles:
            addresses: list[int] = []
            actuators: list[int] = []
            for name in ik.ARM_JOINT_NAMES:
                joint = obj_id(mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{name}")
                addresses.append(int(host.jnt_qposadr[joint]))
                actuators.append(obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_{name}"))
            self._arm_qpos_adr[side] = np.array(addresses, dtype=np.int64)
            self._arm_ctrl_ids[side] = np.array(actuators, dtype=np.int64)
            self._grip_ctrl_ids[side] = obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_right_clamp")
            clamp = obj_id(mujoco.mjtObj.mjOBJ_JOINT, f"{side}_right_clamp")
            self._grip_qadr[side] = int(host.jnt_qposadr[clamp])
        self._sites = np.array(
            [obj_id(mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee") for side in roles], dtype=np.int64
        )
        # the wrist body is the child body of the wrist-roll joint (the URDF body
        # names are not stable across the MJCF conversion, the joint names are)
        wrist_joints = [
            obj_id(mujoco.mjtObj.mjOBJ_JOINT, f"{side}_link4_to_link5") for side in roles
        ]
        self._wrist_bodies = np.array(
            [int(host.jnt_bodyid[joint]) for joint in wrist_joints], dtype=np.int64
        )
        self._pad_geoms = {
            side: np.array(
                [
                    obj_id(mujoco.mjtObj.mjOBJ_GEOM, f"{side}_clamp_1_pad"),
                    obj_id(mujoco.mjtObj.mjOBJ_GEOM, f"{side}_clamp_2_pad"),
                ],
                dtype=np.int64,
            )
            for side in roles
        }
        # equalities: the 16 cubelet welds (8 to the root, 8 to the layer frame)
        root_welds = np.array(
            [
                obj_id(mujoco.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(name))
                for name in self._cubelet_names
            ],
            dtype=np.int64,
        )
        layer_welds = np.array(
            [
                obj_id(mujoco.mjtObj.mjOBJ_EQUALITY, logic.layer_weld_name(name))
                for name in self._cubelet_names
            ],
            dtype=np.int64,
        )
        self._root_weld_ids = root_welds
        self._layer_weld_ids = layer_welds
        self._layer_root_ids = root_welds[self._layer_mask]
        self._layer_weld_layer_ids = layer_welds[self._layer_mask]
        # contype masks of the single-world forbidden-contact rules
        self._contype = np.asarray(host.geom_contype, dtype=np.int64)
        self._left_mask = CONT_LEFT_ARM | CONT_LEFT_FINGER
        self._right_mask = CONT_RIGHT_ARM | CONT_RIGHT_FINGER
        self._cube_contype = CONT_CUBE
        # probe/index tables for the per-round measurements and ctrl writes
        self._probe_qpos_idx = np.concatenate(
            [
                self._arm_qpos_adr[skills_actions.HOLDER],
                self._arm_qpos_adr[skills_actions.TURNER],
                np.array(
                    [
                        self._grip_qadr[skills_actions.HOLDER],
                        self._grip_qadr[skills_actions.TURNER],
                    ]
                ),
                np.array([self._hinge_qadr]),
            ]
        )
        self._arm_ctrl_idx = np.stack([self._arm_ctrl_ids[side] for side in roles])  # (2, 5)
        self._grip_ctrl_idx = np.array(
            [self._grip_ctrl_ids[side] for side in roles], dtype=np.int64
        )  # (2,)
        self._ctrl_idx = np.concatenate(
            [self._arm_ctrl_idx, self._grip_ctrl_idx[:, None]], axis=1
        )  # (2, 6)
        self._cubelet_dof_adr = np.array(
            [int(host.jnt_dofadr[int(host.body_jntadr[body])]) for body in self._cubelet_bodies],
            dtype=np.int64,
        )
        self._arm_act_ids = np.stack([self._arm_ctrl_ids[side] for side in roles]).reshape(-1)
        self._arm_forcerange = np.abs(
            np.asarray(host.actuator_forcerange[self._arm_act_ids], dtype=np.float64)
        ).max(axis=1)

    def _solve_pose_library(self) -> None:
        """Solve the named skill poses and sample the cube reset variants (host numpy).

        The phase-boundary solves replicate the verified single-world executor
        (`env_e1.run_episode` pass 1): same plan order, same warm chaining, same seed
        ladder, so the skill targets are the E1 targets.  Only the holder's table
        grasp depends on the variant; every other target is solved once per variant
        and reads identically across variants.
        """
        started = time.perf_counter()
        cpu_env = self._cpu_env
        cfg = self.cfg
        roles = skills_actions.ROLES
        poses = skills_actions.POSE_KEYS
        home_joints = {side: np.array(cpu_env._home_q[side], dtype=np.float64) for side in roles}
        self._home_joints = home_joints
        home_targets = oracle_e1.home_targets(cfg)
        variant_poses = self._sample_variant_poses()
        num_variants = len(variant_poses)
        library = np.zeros((num_variants, len(poses), len(roles), 5), dtype=np.float64)
        target_pos = np.zeros((num_variants, len(poses), len(roles), 3), dtype=np.float64)
        for variant, pose in enumerate(variant_poses):
            for pose_index in range(len(poses)):
                for role_index, side in enumerate(roles):
                    library[variant, pose_index, role_index] = home_joints[side]
                    target_pos[variant, pose_index, role_index] = np.asarray(
                        home_targets[side].pos, dtype=np.float64
                    )
            boundaries = self._plan_boundaries(pose, cfg)
            plan = oracle_e1.build_e1_plan(pose, cfg)
            phases = {
                skills_actions.POSE_HOLDER_TABLE: (1, skills_actions.HOLDER, plan[0]),
                skills_actions.POSE_HOLDER_PRESENTED: (4, skills_actions.HOLDER, plan[3]),
                skills_actions.POSE_TURNER_LAYER: (5, skills_actions.TURNER, plan[4]),
                skills_actions.POSE_TURNER_ROLL_PLUS: (8, skills_actions.TURNER, plan[7]),
            }
            for key, (boundary_index, side, phase) in phases.items():
                pose_index = poses.index(key)
                role_index = roles.index(side)
                library[variant, pose_index, role_index] = boundaries[boundary_index][side]
                target_pos[variant, pose_index, role_index] = np.asarray(
                    phase.side_cmds[side].pos, dtype=np.float64
                )
            minus_index = poses.index(skills_actions.POSE_TURNER_ROLL_MINUS)
            turner_index = roles.index(skills_actions.TURNER)
            minus_joints, minus_pos = self._solve_roll_minus(boundaries[5][skills_actions.TURNER])
            library[variant, minus_index, turner_index] = minus_joints
            target_pos[variant, minus_index, turner_index] = minus_pos
        self._variant_poses = variant_poses
        self._joint_library = library
        self._target_positions = target_pos
        self._timings["pose_library_s"] = time.perf_counter() - started

    def _sample_variant_poses(self) -> list[oracle_e1.CubeLay]:
        """Cube reset poses of the variants: canonical first, then E1-style jitter.

        Variant 0 is the canonical pose (no jitter), so a test or smoke run can use a
        fully deterministic world; the others sample the same ranges as the E1 reset
        (`cfg.cube_jitter_xy`, `cfg.cube_jitter_yaw_deg`) from the env seed.
        """
        cfg = self.cfg
        rng = np.random.default_rng(int(self.config.seed))
        poses = [oracle_e1.nominal_table_pose(cfg)]
        for _ in range(int(self.config.num_variants) - 1):
            jitter = rng.uniform(-cfg.cube_jitter_xy, cfg.cube_jitter_xy, size=2)
            yaw = math.radians(rng.uniform(-cfg.cube_jitter_yaw_deg, cfg.cube_jitter_yaw_deg))
            poses.append(
                oracle_e1.CubeLay(
                    (float(jitter[0]), float(jitter[1]), float(cfg.table_cube_center_z)),
                    float(yaw),
                    float(cfg.cube_lay_tilt_rad),
                )
            )
        return poses

    def _plan_boundaries(
        self, pose: oracle_e1.CubeLay, cfg: E1Config
    ) -> list[dict[str, np.ndarray]]:
        """Phase-boundary joint targets of the E1 plan for one cube pose.

        Mirrors the pass-1 IK loop of `env_e1.run_episode` (which is private to that
        class): the plan, the warm chaining and the seed ladder are the verified ones.
        """
        cpu_env = self._cpu_env
        plan = oracle_e1.build_e1_plan(pose, cfg)
        homes = oracle_e1.home_targets(cfg)
        home_joints = self._home_joints
        boundaries: list[dict[str, np.ndarray]] = [
            {side: np.array(home_joints[side], dtype=np.float64) for side in skills_actions.ROLES}
        ]
        prev_cmd = {side: homes[side] for side in skills_actions.ROLES}
        for phase in plan:
            targets = {side: boundaries[-1][side].copy() for side in skills_actions.ROLES}
            for side in skills_actions.ROLES:
                command = phase.side_cmds[side]
                if prev_cmd[side] == command:
                    continue  # parked arm: hold the current joints
                warm = np.array(cpu_env.data.qpos, dtype=np.float64)
                warm[cpu_env.iks[side].qpos_adr] = boundaries[-1][side]
                ok, solution, error_pos, error_rot = cpu_env.iks[side].solve_with_seeds(
                    np.asarray(command.pos),
                    np.asarray(command.quat),
                    warm,
                    cpu_env._seed_fallbacks(side, warm),
                )
                if not ok:
                    raise RuntimeError(
                        f"IK failed for the {side} arm at phase {phase.name!r} "
                        f"(ep={1000.0 * error_pos:.1f} mm, "
                        f"er={np.degrees(error_rot):.1f} deg); adjust the E1 target or the "
                        "reset jitter"
                    )
                targets[side] = np.array(solution, dtype=np.float64)
            boundaries.append(targets)
            prev_cmd = {side: phase.side_cmds[side] for side in skills_actions.ROLES}
        return boundaries

    def _solve_roll_minus(self, warm_joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Solve the turner's opposite-quarter roll pose (``-roll_deg``)."""
        cfg = self.cfg
        cpu_env = self._cpu_env
        cfg_minus = dataclasses.replace(cfg, roll_sign=-float(cfg.roll_sign))
        grasp = oracle_e1.rotator_grasp(oracle_e1.presentation_pose(cfg), cfg)
        closed = oracle_e1.with_gripper(grasp, oracle_e1.rotator_close_q(cfg))
        target = oracle_e1.roll_target(closed, cfg_minus)
        solver = cpu_env.iks[skills_actions.TURNER]
        warm = np.array(cpu_env.data.qpos, dtype=np.float64)
        warm[solver.qpos_adr] = warm_joints
        ok, solution, error_pos, error_rot = solver.solve_with_seeds(
            np.asarray(target.pos),
            np.asarray(target.quat),
            warm,
            cpu_env._seed_fallbacks(skills_actions.TURNER, warm),
        )
        if not ok:
            raise RuntimeError(
                "IK failed for the turner's -roll_deg pose "
                f"(ep={1000.0 * error_pos:.1f} mm, er={np.degrees(error_rot):.1f} deg)"
            )
        return np.array(solution, dtype=np.float64), np.asarray(target.pos, dtype=np.float64)

    def _build_warp_batch(self) -> None:
        """Create the warp model/data pair, the torch views, the graph and the reset snapshots."""
        mujoco, mw, torch, wp = self._mujoco, self._mw, self._torch, self._wp
        host = self._host_model
        env_config = self.config
        host_data = mujoco.MjData(host)
        host_data.qpos[:] = self._initial_qpos(np.zeros(1, dtype=np.int64))[0]
        mujoco.mj_forward(host, host_data)
        started = time.perf_counter()
        batch_sizes = {"eq_data": env_config.num_envs} if env_config.batch_eq_data else None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.model = mw.put_model(host, batch_sizes=batch_sizes)
        self._warnings += [str(warning.message) for warning in caught]
        self._timings["put_model_s"] = time.perf_counter() - started
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.data = mw.put_data(
                host,
                host_data,
                nworld=int(env_config.num_envs),
                nconmax=int(env_config.nconmax),
                njmax=int(env_config.njmax),
            )
        self._warnings += [str(warning.message) for warning in caught]
        self._timings["put_data_s"] = time.perf_counter() - started
        if not hasattr(self.data, "contact"):
            raise RuntimeError(
                "this mujoco_warp build has no data.contact; the skill env needs the "
                "contact/efc arrays of the A0-verified stack (mujoco_warp 4.0.1)"
            )
        self._make_views()
        # full per-world data reset (sleep flags, constraint solver state, contacts)
        # so no warm-start carry-over between episodes can change a marginal outcome
        self._reset_data = getattr(self._mw, "reset_data", None)
        if self._reset_data is None:
            self._warnings.append(
                "mujoco_warp.reset_data is missing; episodes only reset the state fields"
            )
        self._eq_data_snapshot = np.array(host.eq_data, dtype=np.float32, copy=True)
        self._build_reset_equalities()
        self._make_device_tensors()
        self._graph = None
        self._graph_error: str | None = None
        started = time.perf_counter()
        if env_config.use_cuda_graph and wp.get_device().is_cuda:
            self._graph, self._graph_error = self._capture_step_graph()
        elif env_config.use_cuda_graph:
            self._graph_error = "cpu warp device: CUDA graph not applicable"
        self._timings["capture_s"] = time.perf_counter() - started
        _ = torch

    def _make_views(self) -> None:
        """Zero-copy torch views of every device array the environment touches."""
        wp = self._wp
        data = self.data
        self.t_qpos = wp.to_torch(data.qpos)
        self.t_qvel = wp.to_torch(data.qvel)
        self.t_ctrl = wp.to_torch(data.ctrl)
        self.t_qacc = wp.to_torch(data.qacc)
        self.t_warmstart = wp.to_torch(data.qacc_warmstart)
        self.t_time = wp.to_torch(data.time)
        self.t_eq_active = wp.to_torch(data.eq_active)
        self.t_eq_data = wp.to_torch(self.model.eq_data)
        self.t_xpos = wp.to_torch(data.xpos)
        self.t_xmat = wp.to_torch(data.xmat)
        self.t_geom_xpos = wp.to_torch(data.geom_xpos)
        self.t_site_xpos = wp.to_torch(data.site_xpos)
        self.t_site_xmat = wp.to_torch(data.site_xmat)
        self.t_actuator_force = wp.to_torch(data.actuator_force)
        self.t_efc_force = wp.to_torch(data.efc.force)
        self.t_contact_geom = wp.to_torch(data.contact.geom)
        self.t_contact_world = wp.to_torch(data.contact.worldid)
        self.t_contact_efc = wp.to_torch(data.contact.efc_address)
        self.t_contact_dist = wp.to_torch(data.contact.dist)

    def _build_reset_equalities(self) -> None:
        """Per-world ``eq_active`` snapshots: assembled (reset) and post-unlock states."""
        host = self._host_model
        base = np.asarray(host.eq_active0, dtype=bool).copy()
        if base.shape != (int(host.neq),):
            raise AssertionError("eq_active0 has an unexpected shape")
        assembled = base.copy()
        assembled[self._root_weld_ids] = True
        assembled[self._layer_weld_ids] = False
        unlocked = assembled.copy()
        unlocked[self._layer_root_ids] = False
        unlocked[self._layer_weld_layer_ids] = True
        torch = self._torch
        device = self._torch_device
        self._t_eq_active_assembled = torch.as_tensor(assembled, device=device)
        self._t_eq_active_unlocked = torch.as_tensor(unlocked, device=device)

    def _make_device_tensors(self) -> None:
        """Cache the device tensors of the per-tick ctrl writes and the trajectory buffers."""
        torch = self._torch
        device = self._torch_device
        self._t_arm_ctrl_idx = torch.as_tensor(self._arm_ctrl_idx, dtype=torch.long, device=device)
        self._t_grip_ctrl_idx = torch.as_tensor(
            self._grip_ctrl_idx, dtype=torch.long, device=device
        )
        self._t_ctrl_idx = torch.as_tensor(self._ctrl_idx, dtype=torch.long, device=device)
        self._t_probe_qpos_idx = torch.as_tensor(
            self._probe_qpos_idx, dtype=torch.long, device=device
        )
        self._t_sites = torch.as_tensor(self._sites, dtype=torch.long, device=device)
        self._t_wrist_bodies = torch.as_tensor(self._wrist_bodies, dtype=torch.long, device=device)
        self._t_cubelet_geoms = torch.as_tensor(
            self._cubelet_geoms, dtype=torch.long, device=device
        )
        self._t_arm_act_ids = torch.as_tensor(self._arm_act_ids, dtype=torch.long, device=device)
        self._t_layer_root_ids = torch.as_tensor(
            self._layer_root_ids, dtype=torch.long, device=device
        )
        self._t_layer_weld_ids = torch.as_tensor(
            self._layer_weld_layer_ids, dtype=torch.long, device=device
        )
        num_roles = len(skills_actions.ROLES)
        self._t_qstart = torch.zeros(
            (self.num_worlds, num_roles, 6), dtype=torch.float32, device=device
        )
        self._t_qgoal = torch.zeros_like(self._t_qstart)
        self._t_duration = torch.ones(
            (self.num_worlds, num_roles), dtype=torch.float32, device=device
        )
        self._t_offset = torch.zeros(
            (self.num_worlds, num_roles), dtype=torch.float32, device=device
        )

    def _capture_step_graph(self) -> tuple[Any | None, str | None]:
        """Capture ``substeps`` physics steps into one CUDA graph (or fail soft)."""
        wp = self._wp
        try:
            self._physics_step()  # eager warm-up: compiles the warp kernels
            self._sync()
            with wp.ScopedCapture() as capture:
                for _ in range(self._substeps):
                    self._mw.step(self.model, self.data)
            return capture.graph, None
        except Exception as exc:  # noqa: BLE001 - report the capture failure, never hide it
            return None, f"{type(exc).__name__}: {exc}"

    # -- device/state helpers ----------------------------------------------------------------

    def _sync(self) -> None:
        """Block until the warp device finished all queued work."""
        self._wp.synchronize()

    def _physics_step(self) -> None:
        """Advance every world by ``substeps`` physics steps (graph replay or eager)."""
        if self._graph is not None:
            self._wp.capture_launch(self._graph)
        else:
            for _ in range(self._substeps):
                self._mw.step(self.model, self.data)

    def _initial_qpos(self, variant_ids: np.ndarray) -> np.ndarray:
        """Host qpos ``(n, nq)`` for the given reset variants (assembled cube, arms home)."""
        host = self._host_model
        n = len(variant_ids)
        qpos = np.tile(np.asarray(host.qpos0, dtype=np.float64), (n, 1))
        open_q = float(self.cfg.gripper_open_q)
        left_clamp_adr = {
            side: int(
                host.jnt_qposadr[
                    int(
                        self._mujoco.mj_name2id(
                            host, self._mujoco.mjtObj.mjOBJ_JOINT, f"{side}_left_clamp"
                        )
                    )
                ]
            )
            for side in skills_actions.ROLES
        }
        root_joint = int(host.body_jntadr[self._root_body])
        root_adr = int(host.jnt_qposadr[root_joint])
        cubelet_adr = [
            int(host.jnt_qposadr[int(host.body_jntadr[body])]) for body in self._cubelet_bodies
        ]
        for index, variant in enumerate(np.asarray(variant_ids, dtype=np.int64)):
            pose = self._variant_poses[int(variant)]
            centre = np.asarray(pose.center, dtype=np.float64)
            quat = oracle_e1.cube_quat(pose)
            qpos[index, root_adr : root_adr + 3] = centre
            qpos[index, root_adr + 3 : root_adr + 7] = quat
            for slot, adr in enumerate(cubelet_adr):
                qpos[index, adr : adr + 3] = centre + logic.quat_rotate(
                    quat, self._nominal_positions[slot]
                )
                qpos[index, adr + 3 : adr + 7] = quat
            for side in skills_actions.ROLES:
                qpos[index, self._arm_qpos_adr[side]] = self._home_joints[side]
                qpos[index, self._grip_qadr[side]] = open_q
                qpos[index, left_clamp_adr[side]] = -open_q
        return qpos

    def _initial_ctrl(self, qpos: np.ndarray) -> np.ndarray:
        """Hold ctrl ``(n, nu)`` matching ``qpos``: each joint actuator targets its joint angle."""
        host = self._host_model
        n = len(qpos)
        ctrl = np.zeros((n, int(host.nu)), dtype=np.float64)
        for actuator in range(int(host.nu)):
            if int(host.actuator_trntype[actuator]) != int(self._mujoco.mjtTrn.mjTRN_JOINT):
                continue
            joint = int(host.actuator_trnid[actuator, 0])
            adr = int(host.jnt_qposadr[joint])
            lo, hi = (float(value) for value in host.actuator_ctrlrange[actuator])
            ctrl[:, actuator] = np.clip(qpos[:, adr], lo, hi)
        return ctrl

    @staticmethod
    def _to_numpy_action(value: Any, torch: Any, device: Any, num: int, role: str) -> np.ndarray:
        """Normalize an action input (numpy or torch) to an int64 ``(num,)`` array."""
        if isinstance(value, torch.Tensor):
            array = value.detach().to(device="cpu", dtype=torch.long).reshape(-1).numpy()
        else:
            array = np.asarray(value).reshape(-1).astype(np.int64)
        if array.shape != (num,):
            raise ValueError(f"action for {role!r} must have shape ({num},), got {array.shape}")
        return array

    # -- reset / step API ---------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        """Reset every world to the assembled E1 state and return the observation dict.

        Args:
            seed: Reset seed; ``None`` uses ``config.seed + reset_count``.  The same
                seed reproduces the same variant assignment and qpos, which the reset
                determinism test relies on.

        Returns:
            ``{role: (num_envs, obs_dim) float32}`` observations (same layout as
            `observe`).
        """
        torch = self._torch
        device = self._torch_device
        cfg = self.cfg
        env_config = self.config
        if seed is None:
            seed = int(env_config.seed) + int(self._reset_count)
        self._reset_count += 1
        if self._reset_data is not None:
            self._reset_data(self.model, self.data)
        rng = np.random.default_rng(int(seed))
        num_variants = len(self._variant_poses)
        self._variant_ids = rng.integers(0, num_variants, size=self.num_worlds).astype(np.int64)
        qpos = self._initial_qpos(self._variant_ids)
        ctrl = self._initial_ctrl(qpos)
        self.t_qpos.copy_(torch.as_tensor(qpos, dtype=torch.float32, device=device))
        self.t_qvel.zero_()
        self.t_qacc.zero_()
        self.t_warmstart.zero_()
        self.t_time.zero_()
        self.t_ctrl.copy_(torch.as_tensor(ctrl, dtype=torch.float32, device=device))
        self.t_eq_active.copy_(self._t_eq_active_assembled.unsqueeze(0).expand(self.num_worlds, -1))
        # model.eq_data always carries a leading batch dim in mujoco_warp: 1 for a
        # shared array, num_envs when it was built with batch_sizes={"eq_data": n}
        eq_data = torch.as_tensor(self._eq_data_snapshot, dtype=torch.float32, device=device)
        if self.t_eq_data.shape[0] == self.num_worlds:
            self.t_eq_data.copy_(eq_data.unsqueeze(0).expand(self.num_worlds, -1, -1))
        else:
            self.t_eq_data.copy_(eq_data)
        self._sync()
        settle_ticks = (
            math.ceil(float(cfg.settle_steps) / float(self._substeps)) if env_config.settle else 0
        )
        started = time.perf_counter()
        for _ in range(settle_ticks):
            self._physics_step()
        if settle_ticks == 0:
            self._mw.forward(self.model, self.data)
        self._sync()
        self._timings["settle_s"] = time.perf_counter() - started
        self._round = 0
        self._ticks = np.zeros(self.num_worlds, dtype=np.int64)
        self._done = np.zeros(self.num_worlds, dtype=bool)
        self._success = np.zeros(self.num_worlds, dtype=bool)
        self._reason = np.full(self.num_worlds, "", dtype=object)
        self._holder_latched = np.zeros(self.num_worlds, dtype=bool)
        self._turner_latched = np.zeros(self.num_worlds, dtype=bool)
        self._layer_unlocked = np.zeros(self.num_worlds, dtype=bool)
        self._holder_lifted = np.zeros(self.num_worlds, dtype=bool)
        self._latch_lost = {
            role: np.zeros(self.num_worlds, dtype=np.int64) for role in skills_actions.ROLES
        }
        self._last_skill = {
            role: np.full(self.num_worlds, skills_actions.wait_index(role), dtype=np.int64)
            for role in skills_actions.ROLES
        }
        self._rounds_in = {
            role: np.zeros(self.num_worlds, dtype=np.int64) for role in skills_actions.ROLES
        }
        self._final: dict[str, np.ndarray] = {
            key: np.zeros(self.num_worlds, dtype=np.float64)
            for key in (
                "ticks",
                "layer_angle_deg",
                "cube_dev_mm",
                "cube_z",
                "layer_match",
                "rounds",
                "holder_pads",
                "turner_pads",
            )
        }
        self._final["success"] = np.zeros(self.num_worlds, dtype=bool)
        self._final["reason"] = np.full(self.num_worlds, "", dtype=object)
        ctrl_now = self.t_ctrl[:, self._t_ctrl_idx].cpu().numpy().astype(np.float64)
        self._host_qstart = ctrl_now.copy()
        self._host_qgoal = ctrl_now.copy()
        self._host_duration = np.full(
            (self.num_worlds, len(skills_actions.ROLES)),
            float(self.config.decision_ticks),
            dtype=np.float64,
        )
        self._host_offset = np.zeros_like(self._host_duration)
        measurements = self._measure()
        self._potential = skills_obs.reward_potential(
            measurements["layer_match"], measurements["layer_angle_deg"], cfg
        )
        self._masks = self._compute_masks(measurements)
        return self._build_obs(measurements)

    def step(
        self, actions: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute one decision round for all worlds.

        Args:
            actions: ``{role: (num_envs,) int}`` token indices (numpy or torch); the
                caller is expected to sample from `action_masks`, illegal tokens are
                replaced by ``WAIT`` and counted in ``info["invalid_actions"]``.

        Returns:
            ``(obs, reward, done, info)``: observation dict, ``(n,)`` float32 reward,
            ``(n,)`` bool done and an info dict with the per-world measurements,
            masks, success/failure flags, reasons and the invalid-action count.
        """
        torch = self._torch
        device = self._torch_device
        num = self.num_worlds
        resolved: dict[str, np.ndarray] = {}
        invalid = 0
        for role in skills_actions.ROLES:
            if role not in actions:
                raise KeyError(f"step() needs an action for role {role!r}")
            action = self._to_numpy_action(actions[role], torch, device, num, role)
            mask = self._masks[role]
            bad = (action < 0) | (action >= mask.shape[1])
            illegal = np.zeros(num, dtype=bool)
            legal_rows = ~bad
            illegal[legal_rows] = ~mask[np.arange(num)[legal_rows], action[legal_rows]]
            invalid += int(bad.sum() + illegal.sum())
            wait = skills_actions.wait_index(role)
            resolved[role] = np.where(bad | illegal | self._done, wait, action)
        self._start_round(resolved)
        for tick in range(int(self.config.decision_ticks)):
            self._write_tick_ctrl(tick)
            self._physics_step()
        self._sync()
        measurements = self._measure()
        self._ticks += int(self.config.decision_ticks)
        self._round += 1
        reward, done, success_now, failed_now = self._finish_round(measurements)
        obs = self._build_obs(measurements)
        self._masks = self._compute_masks(measurements)
        info = dict(measurements)
        info["success"] = success_now
        info["failed"] = failed_now
        info["reason"] = self._reason.copy()
        info["invalid_actions"] = invalid
        info["masks"] = {role: mask.copy() for role, mask in self._masks.items()}
        info["round"] = int(self._round)
        return obs, reward, done, info

    def _start_round(self, actions: dict[str, np.ndarray]) -> None:
        """Resolve the decided tokens into the per-world ctrl trajectories of this round.

        A re-issued token **continues** its trajectory (the original start, goal and
        duration are kept and the tick offset advances by the rounds already spent on
        it); a new token restarts from the current commanded joints, which is the
        smooth hand-over that makes every token issuable from any state.
        """
        torch = self._torch
        device = self._torch_device
        cfg = self.cfg
        decision_ticks = int(self.config.decision_ticks)
        ctrl_now = self.t_ctrl[:, self._t_ctrl_idx].cpu().numpy().astype(np.float64)
        qstart = self._host_qstart.copy()
        goal = self._host_qgoal.copy()
        duration = self._host_duration.copy()
        offset = self._host_offset.copy()
        for role_index, role in enumerate(skills_actions.ROLES):
            token_ids = actions[role]
            previous_skill = self._last_skill[role].copy()
            previous_count = self._rounds_in[role].copy()
            for index in range(skills_actions.num_skills(role)):
                rows = np.nonzero(token_ids == index)[0]
                if rows.size == 0:
                    continue
                spec = skills_actions.skill(role, index)
                repeated = previous_skill[rows] == index
                fresh = ~repeated
                # ``rounds_in`` counts the rounds *started* on the current token,
                # including this one; the tick offset is what was already executed
                # before this round, so a continued token resumes its motion.
                self._rounds_in[role][rows] = np.where(repeated, previous_count[rows] + 1, 1)
                offset[rows, role_index] = np.where(
                    repeated, previous_count[rows] * decision_ticks, 0.0
                )
                fresh_rows = rows[fresh]
                if fresh_rows.size == 0:
                    continue
                qstart[fresh_rows, role_index, :] = ctrl_now[fresh_rows, role_index, :]
                goal[fresh_rows, role_index, :] = ctrl_now[fresh_rows, role_index, :]
                duration[fresh_rows, role_index] = float(spec.rounds * decision_ticks)
                if spec.pose is not None:
                    pose_index = skills_actions.POSE_KEYS.index(spec.pose)
                    goal[fresh_rows, role_index, :5] = self._joint_library[
                        self._variant_ids[fresh_rows], pose_index, role_index
                    ]
                grip = skills_actions.gripper_target(role, spec, cfg)
                if grip is not None:
                    goal[fresh_rows, role_index, 5] = float(grip)
                self._last_skill[role][rows] = index
        self._host_qstart = qstart
        self._host_qgoal = goal
        self._host_duration = duration
        self._host_offset = offset
        self._t_qstart.copy_(torch.as_tensor(qstart, dtype=torch.float32, device=device))
        self._t_qgoal.copy_(torch.as_tensor(goal, dtype=torch.float32, device=device))
        self._t_duration.copy_(torch.as_tensor(duration, dtype=torch.float32, device=device))
        self._t_offset.copy_(torch.as_tensor(offset, dtype=torch.float32, device=device))
        self._sync()

    def _write_tick_ctrl(self, tick: int) -> None:
        """Interpolate the commanded joints of every world to ``tick`` and write ctrl.

        The tick counter is per world and role: ``_t_offset`` is the number of ticks
        already spent on the current token, so a continued token picks the trajectory
        up where it left off instead of restarting it.
        """
        elapsed = self._t_offset + (float(tick) + 1.0)
        u = (elapsed / self._t_duration).clamp(max=1.0)
        eased = u * u * (3.0 - 2.0 * u)
        arm = self._t_qstart[:, :, :5] + eased.unsqueeze(-1) * (
            self._t_qgoal[:, :, :5] - self._t_qstart[:, :, :5]
        )
        ramp = (elapsed * float(self.cfg.control_dt) / self._gripper_ramp_s).clamp(max=1.0)
        grip_eased = ramp * ramp * (3.0 - 2.0 * ramp)
        grip = self._t_qstart[:, :, 5] + grip_eased * (
            self._t_qgoal[:, :, 5] - self._t_qstart[:, :, 5]
        )
        self.t_ctrl[:, self._t_arm_ctrl_idx] = arm
        self.t_ctrl[:, self._t_grip_ctrl_idx] = grip

    # -- measurements --------------------------------------------------------------------------

    def _measure(self) -> dict[str, np.ndarray]:
        """Download and assemble every per-world measurement the environment logic needs."""
        torch = self._torch
        device = self._torch_device
        cfg = self.cfg
        num = self.num_worlds
        num_roles = len(skills_actions.ROLES)
        with torch.no_grad():
            finite = (
                (torch.isfinite(self.t_qpos).all(dim=1) & torch.isfinite(self.t_qvel).all(dim=1))
                .cpu()
                .numpy()
            )
            probe = self.t_qpos[:, self._t_probe_qpos_idx].cpu().numpy().astype(np.float64)
            qvel_idx = torch.as_tensor(
                (self._cubelet_dof_adr[:, None] + np.arange(6)[None, :]).reshape(-1),
                dtype=torch.long,
                device=device,
            )
            qvel_cubelets = (
                self.t_qvel[:, qvel_idx]
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(num, len(self._cubelet_names), 6)
            )
            sites_pos = self.t_site_xpos[:, self._t_sites].cpu().numpy().astype(np.float64)
            sites_mat = (
                self.t_site_xmat[:, self._t_sites]
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(num, num_roles, 3, 3)
            )
            wrist_pos = self.t_xpos[:, self._t_wrist_bodies].cpu().numpy().astype(np.float64)
            root_pos = self.t_xpos[:, self._root_body].cpu().numpy().astype(np.float64)
            root_mat = (
                self.t_xmat[:, self._root_body].cpu().numpy().astype(np.float64).reshape(num, 3, 3)
            )
            layer_pos = self.t_xpos[:, self._layer_frame].cpu().numpy().astype(np.float64)
            layer_mat = (
                self.t_xmat[:, self._layer_frame]
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(num, 3, 3)
            )
            cubelet_geom_pos = self.t_geom_xpos[:, self._t_cubelet_geoms].cpu().numpy()
            arm_force = self.t_actuator_force[:, self._t_arm_act_ids].cpu().numpy()
            ctrl_now = self.t_ctrl[:, self._t_ctrl_idx].cpu().numpy()
            contact_geom = self.t_contact_geom.cpu().numpy()
            contact_world = self.t_contact_world.cpu().numpy()
            contact_dist = self.t_contact_dist.cpu().numpy()
            contact_valid = (self.t_contact_geom[:, 0] >= 0) & (self.t_contact_world >= 0)
            world_index = self.t_contact_world.long().clamp(0, max(num - 1, 0))
            address_index = self.t_contact_efc[:, 0].long().clamp(0, self.t_efc_force.shape[1] - 1)
            contact_force = (
                (self.t_efc_force[world_index, address_index].abs() * contact_valid.float())
                .cpu()
                .numpy()
            )
            contact_valid_np = contact_valid.cpu().numpy()
        # a real touch penetrates (dist <= 0); margin-only contacts (dist > 0) are
        # reported by the broadphase but are not physical contact
        contact_active = contact_valid_np & (contact_dist <= 0.0)
        contact_geom = np.where(contact_valid_np[:, None], contact_geom, np.int32(-1))
        contact_world = np.where(contact_valid_np, contact_world, np.int32(-1))
        arm_qpos = probe[:, : num_roles * 5].reshape(num, num_roles, 5)
        grip_q = probe[:, num_roles * 5 : num_roles * 5 + num_roles]
        hinge = probe[:, -1]
        ee_pos = sites_pos
        ee_forward = sites_mat[:, :, :, 2]
        camera_axis = ee_pos - wrist_pos
        cube_dev_mm = cubelet_deviation_mm(
            cubelet_geom_pos,
            root_pos,
            root_mat,
            layer_pos,
            layer_mat,
            self._layer_mask,
            self._nominal_positions,
        )
        touching: dict[str, np.ndarray] = {}
        pressing: dict[str, np.ndarray] = {}
        pad_force: dict[str, np.ndarray] = {}
        for role in skills_actions.ROLES:
            touching[role], pressing[role], pad_force[role] = pad_contact_counts(
                contact_geom,
                contact_world,
                contact_force,
                self._pad_geoms[role],
                self._cubelet_geoms,
                num,
                float(cfg.grip_contact_min_force),
                contact_active=contact_active,
            )
        holder_press = pressing[skills_actions.HOLDER].sum(axis=1)
        holder_touch = touching[skills_actions.HOLDER].sum(axis=1)
        turner_touch = touching[skills_actions.TURNER].sum(axis=1)
        turner_pads_press = pressing[skills_actions.TURNER].sum(axis=1)
        holder_pad_force = pad_force[skills_actions.HOLDER].max(axis=1)
        turner_pad_force = pad_force[skills_actions.TURNER].max(axis=1)
        forbidden = self._forbidden_contacts(contact_geom, contact_world, contact_active)
        angle_deg = np.degrees(hinge)
        quarter = np.array(
            [
                skills_obs.quarter_index_from_hinge(float(value), float(cfg.roll_deg))
                for value in angle_deg
            ],
            dtype=np.int64,
        )
        layer_match = skills_obs.quarter_match_table(cfg.layer_axis, cfg.layer_sign)[quarter + 1]
        speed = np.abs(qvel_cubelets[:, :, :3]).max(axis=(1, 2))
        wspeed = np.abs(qvel_cubelets[:, :, 3:]).max(axis=(1, 2))
        saturated = (
            np.abs(arm_force) >= (float(cfg.torque_saturation_frac) * self._arm_forcerange[None, :])
        ).any(axis=1)
        return {
            "finite": finite,
            "arm_qpos": arm_qpos,
            "gripper_q": grip_q,
            "ctrl": ctrl_now,
            "ee_pos": ee_pos,
            "ee_forward": ee_forward,
            "camera_axis": camera_axis,
            "cube_center": root_pos,
            "layer_angle_deg": angle_deg,
            "cube_dev_mm": cube_dev_mm,
            "quarter_index": quarter,
            "layer_match": layer_match,
            "holder_pads": holder_touch,
            "holder_pads_press": holder_press,
            "holder_pads_any": holder_touch,
            "turner_pads": turner_touch,
            "turner_pads_any": turner_touch,
            "turner_pads_press": turner_pads_press,
            "holder_pad_force": holder_pad_force,
            "turner_pad_force": turner_pad_force,
            "forbidden": forbidden,
            "cubelet_speed": speed,
            "cubelet_wspeed": wspeed,
            "torque_saturated": saturated,
        }

    def _forbidden_contacts(
        self,
        contact_geom: np.ndarray,
        contact_world: np.ndarray,
        contact_active: np.ndarray | None = None,
    ) -> np.ndarray:
        """Per-world forbidden-contact flag (cubelet-cubelet and cross-arm pairs)."""
        num = self.num_worlds
        if contact_geom.size == 0:
            return np.zeros(num, dtype=bool)
        valid = (contact_world >= 0) & (contact_world < num)
        if contact_active is not None:
            valid = valid & np.asarray(contact_active, dtype=bool).reshape(-1)
        geom_count = len(self._contype)
        geo_a = np.clip(contact_geom[:, 0], 0, geom_count - 1)
        geo_b = np.clip(contact_geom[:, 1], 0, geom_count - 1)
        type_a = self._contype[geo_a]
        type_b = self._contype[geo_b]
        cube_cube = (type_a == self._cube_contype) & (type_b == self._cube_contype)
        cross = (((type_a & self._left_mask) != 0) & ((type_b & self._right_mask) != 0)) | (
            ((type_b & self._left_mask) != 0) & ((type_a & self._right_mask) != 0)
        )
        hit = valid & (cube_cube | cross) & (contact_geom[:, 0] >= 0) & (contact_geom[:, 1] >= 0)
        if not hit.any():
            return np.zeros(num, dtype=bool)
        return np.bincount(contact_world[hit], minlength=num)[:num] > 0

    # -- executor ------------------------------------------------------------------------------

    def _token_rounds(self, role: str) -> np.ndarray:
        """Token length in rounds of every world's current token."""
        return np.array(
            [skills_actions.skill(role, int(index)).rounds for index in self._last_skill[role]],
            dtype=np.int64,
        )

    def _finish_round(
        self, measurements: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Update the executor, terminations and rewards after one decision round."""
        cfg = self.cfg
        num = self.num_worlds
        already_done = self._done.copy()
        holder = skills_actions.HOLDER
        turner = skills_actions.TURNER
        completed = {
            role: self._rounds_in[role] >= self._token_rounds(role) for role in skills_actions.ROLES
        }
        grasp = skills_actions.skill_index(holder, "GRASP")
        holder_release = skills_actions.skill_index(holder, "RELEASE")
        grasp_layer = skills_actions.skill_index(turner, "GRASP_LAYER")
        turner_release = skills_actions.skill_index(turner, "RELEASE")
        holder_event = completed[holder] & ~already_done
        turner_event = completed[turner] & ~already_done
        self._holder_latched |= (
            holder_event
            & (self._last_skill[holder] == grasp)
            & (measurements["holder_pads_any"] >= 2)
        )
        self._holder_latched &= ~(holder_event & (self._last_skill[holder] == holder_release))
        newly_locked = (
            turner_event
            & (self._last_skill[turner] == grasp_layer)
            & (measurements["turner_pads_any"] >= 1)
        )
        self._turner_latched |= newly_locked
        self._turner_latched &= ~(turner_event & (self._last_skill[turner] == turner_release))
        if newly_locked.any():
            rows = self._torch.as_tensor(np.nonzero(newly_locked)[0], device=self._torch_device)
            self.t_eq_active[rows] = self._t_eq_active_unlocked
            self._layer_unlocked |= newly_locked
        lifted = measurements["cube_center"][:, 2] > (
            float(cfg.work_height) - float(cfg.success_z_tol)
        )
        self._holder_lifted |= self._holder_latched & lifted
        # --- latch loss counters (the single-world grip-lost hard fail, per round)
        self._latch_lost[holder] = np.where(
            self._holder_latched & (measurements["holder_pads_any"] < 2),
            self._latch_lost[holder] + 1,
            0,
        )
        self._latch_lost[turner] = np.where(
            self._turner_latched & (measurements["turner_pads_any"] < 1),
            self._latch_lost[turner] + 1,
            0,
        )
        # --- hard failures and success
        failure = np.full(num, "", dtype=object)
        reference_z = np.where(
            self._holder_lifted, float(cfg.work_height), float(cfg.table_cube_center_z)
        )
        failure[~measurements["finite"]] = "nonfinite"
        dropped = measurements["cube_center"][:, 2] < (reference_z - float(cfg.drop_z_margin))
        off_table = np.linalg.norm(measurements["cube_center"][:, :2], axis=1) > float(
            cfg.wander_xy
        )
        failure[(failure == "") & dropped] = "dropped"
        failure[(failure == "") & off_table] = "off_table"
        failure[(failure == "") & measurements["forbidden"]] = "forbidden_contact"
        grip_lost = (self._latch_lost[holder] >= GRIP_LOST_GRACE_ROUNDS) | (
            self._latch_lost[turner] >= GRIP_LOST_GRACE_ROUNDS
        )
        failure[(failure == "") & grip_lost] = "grip_lost"
        failure[(failure == "") & (self._ticks >= int(self.config.max_ticks))] = "timeout"
        success = self._success_gate(measurements)
        failed_now = (failure != "") & ~already_done
        success_now = success & ~failed_now & ~already_done
        self._success |= success_now
        self._reason[success_now] = "success"
        fail_rows = failed_now & (self._reason == "")
        self._reason[fail_rows] = failure[fail_rows]
        newly_done = (failed_now | success_now) & ~already_done
        self._done |= newly_done
        self._store_final(measurements, newly_done)
        # --- reward
        potential = skills_obs.reward_potential(
            measurements["layer_match"], measurements["layer_angle_deg"], cfg
        )
        reward = skills_obs.step_reward(potential, self._potential, success_now, failed_now)
        reward = np.where(already_done, np.float32(0.0), reward)
        self._potential = potential
        return reward.astype(np.float32), self._done.copy(), success_now, failed_now

    def _store_final(self, measurements: dict[str, np.ndarray], newly_done: np.ndarray) -> None:
        """Record the final metrics of the worlds that ended in this round."""
        rows = np.nonzero(newly_done)[0]
        if rows.size == 0:
            return
        self._final["ticks"][rows] = self._ticks[rows].astype(np.float64)
        self._final["layer_angle_deg"][rows] = measurements["layer_angle_deg"][rows]
        self._final["cube_dev_mm"][rows] = measurements["cube_dev_mm"][rows]
        self._final["cube_z"][rows] = measurements["cube_center"][rows, 2]
        self._final["layer_match"][rows] = measurements["layer_match"][rows]
        self._final["rounds"][rows] = float(self._round)
        self._final["holder_pads"][rows] = measurements["holder_pads"][rows]
        self._final["turner_pads"][rows] = measurements["turner_pads"][rows]
        self._final["success"][rows] = self._success[rows]
        self._final["reason"][rows] = self._reason[rows]

    def _success_gate(self, measurements: dict[str, np.ndarray]) -> np.ndarray:
        """The E1 success gate (`oracle_e1.final_success`) evaluated on the batch."""
        cfg = self.cfg
        center = measurements["cube_center"]
        return (
            (
                np.abs(measurements["layer_angle_deg"] - float(cfg.roll_deg))
                <= float(cfg.layer_turn_tol_deg)
            )
            & (measurements["cube_dev_mm"] <= float(cfg.cubelet_dev_tol_mm))
            & (measurements["holder_pads_any"] >= 2)
            & (
                (measurements["turner_pads_any"] == 0)
                | (measurements["turner_pad_force"] <= float(self.config.release_force_tol))
            )
            & (np.abs(center[:, 0]) <= float(cfg.success_xy_tol))
            & (np.abs(center[:, 1]) <= float(cfg.success_xy_tol))
            & (np.abs(center[:, 2] - float(cfg.work_height)) <= float(cfg.success_z_tol))
            & (measurements["cubelet_speed"] <= float(cfg.success_speed_tol))
            & (measurements["cubelet_wspeed"] <= float(cfg.success_wspeed_tol))
            & measurements["finite"]
            & ~measurements["torque_saturated"]
            & ~measurements["forbidden"]
            & self._layer_unlocked
            & self._welds_intact()
        )

    def _welds_intact(self) -> np.ndarray:
        """Per-world weld integrity: static cubelets on the root, layer on the hinge."""
        eq = self.t_eq_active
        static_ids = self._torch.as_tensor(
            self._root_weld_ids[~self._layer_mask],
            dtype=self._torch.long,
            device=self._torch_device,
        )
        static_ok = eq[:, static_ids].all(dim=1)
        layer_ok = eq[:, self._t_layer_weld_ids].all(dim=1) & ~eq[:, self._t_layer_root_ids].any(
            dim=1
        )
        return (static_ok & layer_ok).cpu().numpy()

    # -- observation / masks -------------------------------------------------------------------

    def _build_obs(self, measurements: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Assemble the per-agent observation dict from the measurements."""
        cfg = self.cfg
        num = self.num_worlds
        state = skills_obs.ObsState(
            ee_pos={
                role: measurements["ee_pos"][:, index]
                for index, role in enumerate(skills_actions.ROLES)
            },
            ee_forward={
                role: measurements["ee_forward"][:, index]
                for index, role in enumerate(skills_actions.ROLES)
            },
            joint_angles={
                role: measurements["arm_qpos"][:, index]
                for index, role in enumerate(skills_actions.ROLES)
            },
            gripper_q={
                role: measurements["gripper_q"][:, index]
                for index, role in enumerate(skills_actions.ROLES)
            },
            last_skill={role: self._last_skill[role] for role in skills_actions.ROLES},
            skill_elapsed={
                role: self._skill_elapsed_fraction(role) for role in skills_actions.ROLES
            },
            cube_center=measurements["cube_center"],
            cube_center_nominal=np.tile(
                np.array([0.0, 0.0, float(cfg.table_cube_center_z)]), (num, 1)
            ),
            layer_angle_deg=measurements["layer_angle_deg"],
            quarter_index=measurements["quarter_index"],
            layer_match=measurements["layer_match"],
            cube_dev_mm=measurements["cube_dev_mm"],
            holder_latched=self._holder_latched,
            turner_latched=self._turner_latched,
            layer_unlocked=self._layer_unlocked,
            episode_progress=self._ticks.astype(np.float64) / float(self.config.max_ticks),
            remaining_fraction=1.0 - self._ticks.astype(np.float64) / float(self.config.max_ticks),
            partner_visible=self._partner_visible(measurements),
        )
        return skills_obs.assemble_obs(state, self.partner_obs, cfg)

    def _partner_visible(self, measurements: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Per-agent visibility of the partner EE under the configured partner mode."""
        mode = self.partner_obs
        num = self.num_worlds
        visible: dict[str, np.ndarray] = {}
        for index, role in enumerate(skills_actions.ROLES):
            partner_index = 1 - index
            if not skills_obs.partner_block_enabled(mode):
                visible[role] = np.zeros(num, dtype=bool)
                continue
            if not skills_obs.partner_mode_uses_camera(mode):
                base = skills_obs.partner_mode_visibility(mode, index, partner_index)
                visible[role] = np.full(num, bool(base), dtype=bool)
                continue
            visible[role] = self._visibility.visible(
                measurements["ee_pos"][:, index],
                measurements["camera_axis"][:, index],
                measurements["ee_pos"][:, partner_index],
                measurements["cube_center"],
            )
        return visible

    def _skill_elapsed_fraction(self, role: str) -> np.ndarray:
        """Fraction of the current token already executed, per world."""
        rounds = np.maximum(self._token_rounds(role).astype(np.float64), 1.0)
        return np.clip(self._rounds_in[role].astype(np.float64) / rounds, 0.0, 1.0)

    def _compute_masks(self, measurements: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Action masks of both roles for the next decision, from the measurements."""
        cfg = self.cfg
        num = self.num_worlds
        holder_index = skills_actions.ROLES.index(skills_actions.HOLDER)
        turner_index = skills_actions.ROLES.index(skills_actions.TURNER)
        table_pose = skills_actions.POSE_KEYS.index(skills_actions.POSE_HOLDER_TABLE)
        layer_pose = skills_actions.POSE_KEYS.index(skills_actions.POSE_TURNER_LAYER)
        holder_target = self._target_positions[self._variant_ids, table_pose, holder_index]
        turner_target = self._target_positions[self._variant_ids, layer_pose, turner_index]
        ee_pos = measurements["ee_pos"]
        holder_at_table = np.linalg.norm(ee_pos[:, holder_index] - holder_target, axis=1) <= (
            EE_POSE_TOL_M
        )
        turner_at_layer = np.linalg.norm(ee_pos[:, turner_index] - turner_target, axis=1) <= (
            EE_POSE_TOL_M
        )
        cube_presented = self._holder_latched & (
            measurements["cube_center"][:, 2] > (float(cfg.work_height) - float(cfg.success_z_tol))
        )
        masks: dict[str, np.ndarray] = {}
        for role in skills_actions.ROLES:
            allowed = np.zeros((num, skills_actions.num_skills(role)), dtype=bool)
            for row in range(num):
                context = skills_actions.SkillContext(
                    holder_latched=bool(self._holder_latched[row]),
                    turner_latched=bool(self._turner_latched[row]),
                    holder_at_table=bool(holder_at_table[row]),
                    turner_at_layer=bool(turner_at_layer[row]),
                    cube_presented=bool(cube_presented[row]),
                    layer_unlocked=bool(self._layer_unlocked[row]),
                )
                allowed[row] = skills_actions.action_mask(role, context)
            masks[role] = allowed
        return masks

    # -- public helpers -------------------------------------------------------------------------

    def observe(self) -> dict[str, np.ndarray]:
        """Fresh observation dict of the current state (no stepping)."""
        return self._build_obs(self._measure())

    def action_masks(self) -> dict[str, np.ndarray]:
        """Legal-token mask of both roles for the next decision, ``(n, n_actions)`` bool."""
        return {role: mask.copy() for role, mask in self._masks.items()}

    def final_info(self) -> dict[str, np.ndarray]:
        """Per-world terminal metrics (success/reason/ticks and the E1 gate measurements)."""
        final = {key: value.copy() for key, value in self._final.items()}
        final["done"] = self._done.copy()
        return final

    def diagnostics(self) -> dict[str, Any]:
        """Static facts for a run report (the smoke script times the stepping itself)."""
        host = self._host_model
        return {
            "nworld": int(self.num_worlds),
            "decision_ticks": int(self.config.decision_ticks),
            "max_ticks": int(self.config.max_ticks),
            "substeps": int(self._substeps),
            "partner_obs": self.partner_obs,
            "num_variants": len(self._variant_poses),
            "obs_dim": {
                role: skills_obs.obs_dim(role, self.partner_obs) for role in skills_actions.ROLES
            },
            "num_actions": {role: skills_actions.num_skills(role) for role in skills_actions.ROLES},
            "oracle_schedule_rounds": skills_actions.oracle_schedule_rounds(),
            "scene": {
                "nq": int(host.nq),
                "nv": int(host.nv),
                "nu": int(host.nu),
                "nbody": int(host.nbody),
                "ngeom": int(host.ngeom),
                "neq": int(host.neq),
                "timestep": float(host.opt.timestep),
                "control_dt": float(self.cfg.control_dt),
            },
            "roles": list(skills_actions.ROLES),
            "cuda_graph": {"active": self._graph is not None, "error": self._graph_error},
            "eq_data_batched": bool(self.config.batch_eq_data),
            "timings_s": {key: round(value, 3) for key, value in self._timings.items()},
            "warnings": list(self._warnings),
            "versions": {
                "mujoco": self._mujoco.__version__,
                "mujoco_warp": getattr(self._mw, "__version__", "unknown"),
                "warp": self._wp.__version__,
                "torch": self._torch.__version__,
            },
        }

    def close(self) -> None:
        """Drop the captured graph (the device state is released with the model/data pair)."""
        self._graph = None
