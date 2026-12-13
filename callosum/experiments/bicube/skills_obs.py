"""Observation block and logical cube state of the batched skill-level env (step A1).

This module is the pure half of `skills_env`: everything here works on numpy
arrays (one row per world) and imports neither mujoco nor torch, so it runs in
CI and in the pure unit tests.  The batched simulator itself only provides the
measurements (EE poses, joint angles, cube pose, contacts); this module turns
them into the per-agent observation vectors, the analytical cube state and the
reward potential.

Three pieces live here:

1. **Logical cube state.**  The physical layer turn is driven by the passive
   hinge; the executor does not trust the noisy physical cubelet poses for the
   task state but reads the hinge angle and quantizes it to a quarter turn, then
   applies the corresponding move to the pure combinatorial model
   (`cube_logic.apply`).  `quarter_index_from_hinge` gives -1/0/+1 for the two
   possible quarter turns and the rest state; `layer_match_fraction` is the
   "solved-layer fraction" the reward uses.
2. **Wrist-camera partner visibility.**  The learning stage is state based, but
   the ablation needs *camera-like* partner information (PLAN.md step 4: "FOV
   запястной камеры + перекрытия", `callosum/common/visibility.py`).  A wrist
   camera is modelled at the EE site looking along the hand (EE - wrist joint),
   with a limited field of view and range; the partner EE is visible when it is
   inside that cone and the cube box does not occlude the line of sight.  The
   cube is exactly axis-aligned in the E1 scene (lay tilt is +-90 deg), so the
   occlusion test is an exact segment/AABB test.  Observation modes `none` and
   `oracle` reuse the repo rule (`common.visibility.tcp_pose_visible`); `linear`
   and `predicted` expose the camera-visible block, which is what the predictor
   experiments observe/produce.
3. **Observation vectors.**  Each agent gets a flat `float32` vector: its own
   proprioception, the shared task/logical-cube block and (when the partner mode
   has one) a partner block cut by the visibility rule.  The layout is defined
   once in `obs_layout` so the env, the smoke script and the future trainer all
   agree; changing the partner mode changes the width by design (that is the
   ablation), everything else is identical.

Pure module: numpy only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from callosum.common.visibility import tcp_pose_visible
from callosum.experiments.bicube import cube_logic, logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.skills_actions import (
    HOLDER,
    ROLES,
    TURNER,
    num_skills,
)

# --- partner-observation ablation modes ------------------------------------------------------

PARTNER_OBS_MODES: tuple[str, ...] = ("none", "oracle", "linear", "predicted")
"""Partner-observation ablation cells of PLAN.md step 4.

``none``    -- the partner block is absent (the no-partner control);
``oracle``  -- the partner block holds the true partner state (privileged oracle,
               the ``"full"`` end of `callosum.common.visibility`);
``linear``  -- the partner block holds the *camera-visible* partner state, which
               the trainer replaces/augments with a linear prediction;
``predicted`` -- the same camera-visible block for the Bi-JEPA predictor.
"""


def validate_partner_obs(mode: str) -> str:
    """Validate a partner-observation mode and return it."""
    if mode not in PARTNER_OBS_MODES:
        raise ValueError(f"partner_obs must be one of {PARTNER_OBS_MODES}, got {mode!r}")
    return mode


def partner_mode_uses_camera(mode: str) -> bool:
    """Whether the mode's partner block is cut by the wrist-camera visibility rule."""
    return validate_partner_obs(mode) in ("linear", "predicted")


def partner_block_enabled(mode: str) -> bool:
    """Whether the mode has a partner block at all (``none`` has none)."""
    return validate_partner_obs(mode) != "none"


def partner_mode_visibility(mode: str, agent_idx: int, owner_idx: int) -> bool:
    """Visibility of the partner block under ``mode`` *without* camera geometry.

    The oracle/none cells map onto the repo's `callosum.common.visibility` rule
    (``"full"``/``"none"``); the camera cells are decided by the wrist-camera rule
    in `WristVisibility` on top of this (the partner is additionally hidden when
    it is outside the field of view or occluded).
    """
    mode = validate_partner_obs(mode)
    if mode == "none":
        return tcp_pose_visible("none", agent_idx, owner_idx)
    if mode == "oracle":
        return tcp_pose_visible("full", agent_idx, owner_idx)
    return True


# --- logical cube state -----------------------------------------------------------------------

QUARTER_INDICES: tuple[int, int, int] = (-1, 0, 1)
GOAL_QUARTER: int = 1
"""Quarter turn the E1 skill episode must reach (+90 deg about the layer axis)."""

# cube_logic move letters of one quarter turn about the positive face axis; the
# -quarter turn is the inverse move.  E1 uses the +z layer (`layer_axis`/`layer_sign`).
_AXIS_MOVES: dict[str, dict[int, cube_logic.Move]] = {
    "z": {1: cube_logic.Move.U, -1: cube_logic.Move.D},
    "x": {1: cube_logic.Move.R, -1: cube_logic.Move.L},
    "y": {1: cube_logic.Move.F, -1: cube_logic.Move.B},
}


def layer_move(axis: str, sign: int, quarter: int) -> cube_logic.Move | None:
    """Combinatorial move of ``quarter`` turns of the layer ``axis``/``sign``.

    ``quarter=+1`` is the turn the E1 roll drives the hinge to (a +90 deg turn
    about the positive face axis), ``-1`` the opposite quarter turn from the
    rest state and ``0`` the rest state itself (``None``).
    """
    if axis not in _AXIS_MOVES:
        raise ValueError(f"axis must be one of {tuple(_AXIS_MOVES)}, got {axis!r}")
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or 1, got {sign!r}")
    if quarter not in QUARTER_INDICES:
        raise ValueError(f"quarter must be one of {QUARTER_INDICES}, got {quarter}")
    if quarter == 0:
        return None
    move = _AXIS_MOVES[axis][1]
    return move if quarter == sign else cube_logic.inverse_move(move)


def quarter_index_from_hinge(angle_deg: float, quarter_deg: float) -> int:
    """Quantize a hinge angle to the nearest quarter turn in ``{-1, 0, +1}``.

    The hinge has hard stops at +-``quarter_deg``, so anything past 1.5 quarters is
    clamped (a world that overshot the stop still counts as that quarter).  The
    continuous angle stays available for the reward shaping; this is only the
    discrete logical state.
    """
    if quarter_deg <= 0.0:
        raise ValueError(f"quarter_deg must be positive, got {quarter_deg}")
    quarter = round(float(angle_deg) / float(quarter_deg))
    return max(QUARTER_INDICES[0], min(QUARTER_INDICES[-1], quarter))


def logical_state(quarter: int, axis: str = "z", sign: int = 1) -> cube_logic.State:
    """Combinatorial cube state after ``quarter`` turns of the layer from solved."""
    move = layer_move(axis, sign, quarter)
    return cube_logic.SOLVED if move is None else cube_logic.apply_moves(cube_logic.SOLVED, [move])


def goal_state(axis: str = "z", sign: int = 1) -> cube_logic.State:
    """Logical cube state the E1 skill episode must reach (one +quarter turn)."""
    return logical_state(1, axis, sign)


def layer_slots(axis: str = "z", sign: int = 1) -> tuple[int, ...]:
    """Slot indices (== cubie-name indices) of the four cubies of the turned layer."""
    names = logic.layer_cubelets(logic.nominal_positions(BiCubeConfig().pitch), axis, sign)
    return tuple(cube_logic.CUBIE_INDEX[name] for name in names)


def state_match_fraction(state: cube_logic.State, goal: cube_logic.State) -> float:
    """Fraction of the eight cubies whose slot *and* orientation match ``goal``."""
    matched = sum(
        1
        for slot in range(cube_logic.NUM_CUBIES)
        if state.perm[slot] == goal.perm[slot] and state.ori[slot] == goal.ori[slot]
    )
    return matched / cube_logic.NUM_CUBIES


def layer_match_fraction(
    state: cube_logic.State, goal: cube_logic.State, slots: tuple[int, ...]
) -> float:
    """Fraction of the turned layer's cubies whose slot and orientation match ``goal``.

    This is the "solved-layer fraction" of the reward: 1.0 when the layer sits in
    its goal arrangement, 0.0 in the rest state or after a turn the wrong way.
    """
    if not slots:
        raise ValueError("slots must not be empty")
    matched = sum(
        1
        for slot in slots
        if state.perm[slot] == goal.perm[slot] and state.ori[slot] == goal.ori[slot]
    )
    return matched / len(slots)


def quarter_match_table(axis: str = "z", sign: int = 1) -> np.ndarray:
    """Layer match fraction for every quarter index, ordered as :data:`QUARTER_INDICES`.

    The batched env indexes this table with the per-world quarter index (+1) to get
    the logical progress without touching the combinatorial state per world.
    """
    slots = layer_slots(axis, sign)
    goal = goal_state(axis, sign)
    return np.array(
        [layer_match_fraction(logical_state(q, axis, sign), goal, slots) for q in QUARTER_INDICES],
        dtype=np.float64,
    )


def state_match_table(axis: str = "z", sign: int = 1) -> np.ndarray:
    """Full-cube match fraction for every quarter index (diagnostics/monitoring)."""
    goal = goal_state(axis, sign)
    return np.array(
        [state_match_fraction(logical_state(q, axis, sign), goal) for q in QUARTER_INDICES],
        dtype=np.float64,
    )


# --- wrist-camera partner visibility ----------------------------------------------------------


def _segment_hits_aabb(
    start: np.ndarray, end: np.ndarray, center: np.ndarray, half: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact segment/AABB intersection: ``(hit, t_enter)`` for ``(n, 3)`` arrays.

    Slab method, vectorized over rows.  ``t_enter`` is the normalized entry point
    along ``start -> end`` (0 at the camera), ``inf`` when the segment misses.
    """
    direction = end - start
    t_enter = np.zeros(len(start), dtype=np.float64)
    t_exit = np.ones(len(start), dtype=np.float64)
    missed = np.zeros(len(start), dtype=bool)
    for axis in range(3):
        origin = start[:, axis]
        delta = direction[:, axis]
        lo = center[:, axis] - half[axis]
        hi = center[:, axis] + half[axis]
        parallel = np.abs(delta) < 1e-12
        outside = parallel & ((origin < lo) | (origin > hi))
        missed |= outside
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(parallel, -np.inf, (lo - origin) / delta)
            t2 = np.where(parallel, np.inf, (hi - origin) / delta)
        t_near = np.minimum(t1, t2)
        t_far = np.maximum(t1, t2)
        t_enter = np.maximum(t_enter, t_near)
        t_exit = np.minimum(t_exit, t_far)
    hit = ~missed & (t_enter <= t_exit)
    return hit, np.where(hit, t_enter, np.inf)


@dataclass(frozen=True)
class WristVisibility:
    """Pluggable wrist-camera visibility rule for the partner block.

    The camera sits at the agent's EE site and looks along the hand (from the
    wrist joint origin towards the EE).  The partner EE is visible when it is

    * within ``max_range_m`` of the camera,
    * inside the field-of-view cone (``fov_half_angle_rad``), and
    * not occluded by the cube (whose world AABB is exact in the E1 layout).

    The rule is deliberately cheap and pure so it can be unit-tested and swapped
    (the ablation's "pluggable" part); the table is never treated as an occluder
    because both EEs stay above the tabletop in this task.
    """

    fov_half_angle_rad: float = math.radians(55.0)
    max_range_m: float = 0.6
    occluder_half_extent_m: float = BiCubeConfig().pitch

    def visible(
        self,
        camera_pos: np.ndarray,
        camera_axis: np.ndarray,
        target_pos: np.ndarray,
        occluder_center: np.ndarray,
    ) -> np.ndarray:
        """Boolean visibility of one target per row (all inputs are ``(n, 3)``)."""
        camera_pos = np.asarray(camera_pos, dtype=np.float64).reshape(-1, 3)
        camera_axis = np.asarray(camera_axis, dtype=np.float64).reshape(-1, 3)
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(-1, 3)
        occluder_center = np.asarray(occluder_center, dtype=np.float64).reshape(-1, 3)
        n = len(camera_pos)
        if not (len(camera_axis) == len(target_pos) == len(occluder_center) == n):
            raise ValueError("all visibility inputs must have the same number of rows")
        axis_norm = np.linalg.norm(camera_axis, axis=1)
        to_target = target_pos - camera_pos
        distance = np.linalg.norm(to_target, axis=1)
        safe_distance = np.maximum(distance, 1e-12)
        unit = to_target / safe_distance[:, None]
        cos_angle = np.sum(unit * camera_axis, axis=1) / np.maximum(axis_norm, 1e-12)
        in_fov = (axis_norm > 1e-9) & (cos_angle >= math.cos(self.fov_half_angle_rad))
        in_range = distance <= self.max_range_m
        half = np.full(3, float(self.occluder_half_extent_m))
        hit, t_enter = _segment_hits_aabb(camera_pos, target_pos, occluder_center, half)
        occluded = hit & (t_enter < 0.98)
        return in_fov & in_range & ~occluded


# --- observation vectors ----------------------------------------------------------------------

# Layout of one agent's flat observation.  Every block is documented so the
# trainer and the Bi-JEPA input cutter can slice it without re-deriving the order.
OWN_FIELDS: tuple[tuple[str, int], ...] = (
    ("ee_pos", 3),  # own EE site position (world)
    ("ee_forward", 3),  # own EE site z axis (world), the hand direction proxy
    ("joint_angles", 5),  # own five revolute arm joints
    ("gripper_q", 1),  # own commanded jaw opening
    ("last_skill", 0),  # one-hot of the current token (width = num_skills(role))
    ("skill_elapsed", 1),  # fraction of the current token already executed
)
SHARED_FIELDS: tuple[tuple[str, int], ...] = (
    ("cube_center", 3),  # cube centre minus its reset nominal centre (world axes)
    ("layer_angle", 1),  # hinge angle / roll_deg, clipped to [-1, 1]
    ("state_quarter", 3),  # one-hot of the quantized logical quarter (-1, 0, +1)
    ("goal_quarter", 3),  # one-hot of the goal quarter (constant for the task phase)
    ("layer_match", 1),  # solved-layer fraction of the logical state
    ("cube_dev", 1),  # cubelet deviation in units of the assembly tolerance
    ("holder_latched", 1),  # holder grip latched
    ("turner_latched", 1),  # turner grip latched
    ("layer_unlocked", 1),  # layer welds moved onto the hinge
    ("episode_progress", 1),  # control ticks elapsed / max_ticks
    ("remaining_fraction", 1),  # control ticks left / max_ticks
)
PARTNER_FIELDS: tuple[tuple[str, int], ...] = (
    ("partner_visible", 1),  # 1 when the partner block is valid this row
    ("partner_ee_pos", 3),  # partner EE site position (visible rows only)
    ("partner_gripper_q", 1),  # partner commanded jaw opening
    ("partner_skill", 0),  # one-hot of the partner's current token
    ("partner_skill_elapsed", 1),  # fraction of the partner's current token
)


@dataclass
class ObsState:
    """One row per world of everything the observation builder needs.

    The environment fills this from its measurements (`skills_env`); keeping it a
    plain dataclass is what lets the observation logic be unit-tested without the
    simulator.
    """

    ee_pos: dict[str, np.ndarray]
    ee_forward: dict[str, np.ndarray]
    joint_angles: dict[str, np.ndarray]
    gripper_q: dict[str, np.ndarray]
    last_skill: dict[str, np.ndarray]
    skill_elapsed: dict[str, np.ndarray]
    cube_center: np.ndarray
    cube_center_nominal: np.ndarray
    layer_angle_deg: np.ndarray
    quarter_index: np.ndarray
    layer_match: np.ndarray
    cube_dev_mm: np.ndarray
    holder_latched: np.ndarray
    turner_latched: np.ndarray
    layer_unlocked: np.ndarray
    episode_progress: np.ndarray
    remaining_fraction: np.ndarray
    partner_visible: dict[str, np.ndarray]

    def num_worlds(self) -> int:
        """Number of worlds in this batch."""
        return len(np.asarray(self.cube_center))


def _one_hot(indices: np.ndarray, width: int) -> np.ndarray:
    """Row-wise one-hot encoding of integer ``indices`` with ``width`` columns."""
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    out = np.zeros((len(indices), width), dtype=np.float32)
    valid = (indices >= 0) & (indices < width)
    out[np.nonzero(valid)[0], indices[valid]] = 1.0
    return out


def _quarter_one_hot(quarter: np.ndarray) -> np.ndarray:
    """One-hot of a quarter index in :data:`QUARTER_INDICES` order."""
    return _one_hot(np.asarray(quarter).astype(np.int64) + 1, len(QUARTER_INDICES))


def obs_layout(role: str, partner_obs: str) -> tuple[tuple[str, int], ...]:
    """Ordered ``(field, width)`` blocks of one agent's observation vector."""
    role = _check_role(role)
    mode = validate_partner_obs(partner_obs)
    actions = num_skills(role)
    fields: list[tuple[str, int]] = []
    for name, width in OWN_FIELDS:
        fields.append((f"own/{name}", actions if width == 0 else width))
    for name, width in SHARED_FIELDS:
        fields.append((f"shared/{name}", width))
    if partner_block_enabled(mode):
        for name, width in PARTNER_FIELDS:
            fields.append((f"partner/{name}", actions if width == 0 else width))
    return tuple(fields)


def obs_dim(role: str, partner_obs: str) -> int:
    """Width of one agent's flat observation vector."""
    return sum(width for _, width in obs_layout(role, partner_obs))


def assemble_obs(state: ObsState, partner_obs: str, cfg: E1Config) -> dict[str, np.ndarray]:
    """Build the flat observation vector of both agents from ``state``.

    Args:
        state: per-world measured state (see :class:`ObsState`).
        partner_obs: one of :data:`PARTNER_OBS_MODES`.
        cfg: E1 configuration (layer axis/sign, roll angle, tolerances).

    Returns:
        ``{role: (n, obs_dim(role, partner_obs)) float32}`` for both roles.
    """
    mode = validate_partner_obs(partner_obs)
    n = state.num_worlds()
    cube_delta = np.asarray(state.cube_center, dtype=np.float64) - np.asarray(
        state.cube_center_nominal, dtype=np.float64
    )
    layer_angle = np.clip(
        np.asarray(state.layer_angle_deg, dtype=np.float64) / float(cfg.roll_deg), -1.0, 1.0
    )
    quarter = np.asarray(state.quarter_index).astype(np.int64)
    goal = np.full(n, GOAL_QUARTER, dtype=np.int64)
    dev_unit = np.asarray(state.cube_dev_mm, dtype=np.float64) / max(
        float(cfg.cubelet_dev_tol_mm), 1e-9
    )
    shared = np.concatenate(
        [
            cube_delta.astype(np.float32),
            layer_angle.astype(np.float32)[:, None],
            _quarter_one_hot(quarter),
            _quarter_one_hot(goal),
            np.asarray(state.layer_match, dtype=np.float32)[:, None],
            dev_unit.astype(np.float32)[:, None],
            np.asarray(state.holder_latched, dtype=np.float32)[:, None],
            np.asarray(state.turner_latched, dtype=np.float32)[:, None],
            np.asarray(state.layer_unlocked, dtype=np.float32)[:, None],
            np.asarray(state.episode_progress, dtype=np.float32)[:, None],
            np.asarray(state.remaining_fraction, dtype=np.float32)[:, None],
        ],
        axis=1,
    )
    obs: dict[str, np.ndarray] = {}
    for role in ROLES:
        partner = TURNER if role == HOLDER else HOLDER
        blocks = [
            np.asarray(state.ee_pos[role], dtype=np.float32).reshape(n, 3),
            np.asarray(state.ee_forward[role], dtype=np.float32).reshape(n, 3),
            np.asarray(state.joint_angles[role], dtype=np.float32).reshape(n, 5),
            np.asarray(state.gripper_q[role], dtype=np.float32).reshape(n, 1),
            _one_hot(np.asarray(state.last_skill[role]), num_skills(role)),
            np.clip(np.asarray(state.skill_elapsed[role], dtype=np.float32), 0.0, 1.0)[:, None],
            shared,
        ]
        if partner_block_enabled(mode):
            visible = np.asarray(state.partner_visible[role], dtype=bool).reshape(n)
            if mode == "oracle":
                visible = np.ones(n, dtype=bool)  # privileged partner state
            blocks.append(_partner_block(state, role, partner, visible, mode))
        obs[role] = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
    for role in ROLES:
        expected = obs_dim(role, mode)
        if obs[role].shape != (n, expected):
            raise AssertionError(
                f"{role} obs has shape {obs[role].shape}, expected {(n, expected)}"
            )
    return obs


def _partner_block(
    state: ObsState,
    role: str,
    partner: str,
    visible: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Partner block of ``role`` for the modes that have one (visibility-masked).

    ``visible`` is the per-row decision of the caller: the FOV/occlusion rule for
    the camera modes, and the (always true) oracle rule for ``oracle``.  Hidden rows
    are zeroed and flagged, so a policy can tell "not visible" from a real pose.
    """
    n = state.num_worlds()
    if mode == "oracle":
        allowed = np.ones(n, dtype=bool)
    else:
        allowed = np.asarray(visible, dtype=bool).reshape(n)
    mask = allowed.astype(np.float32)[:, None]
    ee_pos = np.asarray(state.ee_pos[partner], dtype=np.float32).reshape(n, 3)
    gripper = np.asarray(state.gripper_q[partner], dtype=np.float32).reshape(n, 1)
    skill = _one_hot(np.asarray(state.last_skill[partner]), num_skills(partner))
    elapsed = np.clip(np.asarray(state.skill_elapsed[partner], dtype=np.float32), 0.0, 1.0)[:, None]
    return np.concatenate(
        [
            allowed.astype(np.float32)[:, None],
            ee_pos * mask,
            gripper * mask,
            skill * mask,
            elapsed * mask,
        ],
        axis=1,
    )


def reward_potential(
    layer_match: np.ndarray,
    layer_angle_deg: np.ndarray,
    cfg: E1Config,
) -> np.ndarray:
    """Potential the progress reward is the difference of (logical + hinge shaping).

    The term is dominated by the *logical* layer match (the state the executor
    maintains), with a small continuous shaping from the measured hinge angle so a
    partially executed turn is not invisible; the shaping is bounded to
    ``[0, hinge_weight]`` and cannot be farmed by oscillating (it is a potential,
    so the sum of differences telescopes to the final value).
    """
    logical = np.asarray(layer_match, dtype=np.float64)
    turn = np.clip(np.asarray(layer_angle_deg, dtype=np.float64) / float(cfg.roll_deg), -1.0, 1.0)
    return LOGICAL_WEIGHT * logical + HINGE_WEIGHT * np.maximum(turn, 0.0)


LOGICAL_WEIGHT = 2.0
"""Progress-reward weight of the solved-layer fraction."""
HINGE_WEIGHT = 0.25
"""Progress-reward weight of the continuous (non-negative) hinge shaping."""
TIME_PENALTY = 0.01
"""Reward per decision round (encourages the short oracle-like primitive chain)."""
SUCCESS_BONUS = 1.0
"""Terminal reward when the E1 success gate fires."""
FAILURE_PENALTY = 1.0
"""Terminal penalty when an episode hard-fails or times out."""


def step_reward(
    potential_now: np.ndarray,
    potential_prev: np.ndarray,
    success: np.ndarray,
    failed: np.ndarray,
) -> np.ndarray:
    """Per-round reward: potential progress minus a time penalty plus terminations."""
    reward = np.asarray(potential_now, dtype=np.float32) - np.asarray(
        potential_prev, dtype=np.float32
    )
    reward = reward - np.float32(TIME_PENALTY)
    reward = reward + np.where(success, np.float32(SUCCESS_BONUS), np.float32(0.0))
    reward = reward - np.where(failed, np.float32(FAILURE_PENALTY), np.float32(0.0))
    return reward.astype(np.float32, copy=False)


def _check_role(role: str) -> str:
    """Validate an agent role string and return it."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    return role


def obs_field_slices(role: str, partner_obs: str) -> Mapping[str, slice]:
    """``{field: slice}`` of one agent's observation vector (for trainer/diagnostics)."""
    slices: dict[str, slice] = {}
    start = 0
    for name, width in obs_layout(role, partner_obs):
        slices[name] = slice(start, start + width)
        start += width
    return slices
