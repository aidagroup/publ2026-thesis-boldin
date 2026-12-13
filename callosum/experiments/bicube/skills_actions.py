"""Discrete skill-token space of the batched skill-level bicube environment (step A1).

The learning stage of PLAN.md step 4 trains two policies over *primitives* instead
of joint torques: the verified scripted layer (`oracle_e1`) supplies the arm
trajectories, and a token picks one of them for one arm. This module is the pure
registry of that space: token names and indices per role, the fixed length of each
primitive, the named robot pose it drives to, its gripper target, the action-mask
rules and the scripted oracle schedule (the E1 plan expressed in tokens, used by
`smoke_skills.py` and the `skills_env` tests).

Roles
-----
``oracle_e1.HOLDER`` (``"left"``) takes the cube off the table and lifts it to the
presentation height; ``oracle_e1.ROTATOR`` (``"right"``) grips the presented layer
and rolls its wrist to turn that layer by 90 deg.  The environment's action and
observation APIs are keyed by these two role strings, and the token registry below
is ordered the same way.

Primitives are fixed-length
---------------------------
A token lasts ``rounds`` decision rounds, i.e. ``rounds * decision_ticks`` control
ticks of ``cfg.control_dt`` each (a 5 Hz decision level, the same target-refresh
rate as the E1 oracle).  The environment re-interpolates the arm from wherever it
currently is to the token's named pose over that fixed duration, so:

* a token can be issued from any state (no separate "start" pose bookkeeping);
* re-issuing the token keeps converging (the start is the current command);
* issuing ``WAIT`` (pose ``None``) holds the current pose, so it never moves an arm.

The named poses are keys, not joint vectors: `skills_env` solves them into joint
targets with the arm IK once at construction.  Only the holder's table grasp
depends on the reset variant of the cube pose; the presentation, layer-grasp and
wrist-roll poses are jitter-free by construction (`oracle_e1.presentation_pose`).

Pure module: it needs neither mujoco nor torch, so it imports in CI and in the
pure unit tests.  The simulator-facing executor lives in `skills_env`; the
observation builder in `skills_obs`.
"""

from __future__ import annotations

from dataclasses import dataclass

from callosum.experiments.bicube import oracle_e1
from callosum.experiments.bicube.e1_config import E1Config

# The two agents, in the environment's action/observation order.
HOLDER = oracle_e1.HOLDER
TURNER = oracle_e1.ROTATOR
ROLES: tuple[str, str] = (HOLDER, TURNER)

# Named robot poses the tokens drive to (see `oracle_e1` for the EE targets).
POSE_HOME = "home"  # parked above the first grasp pose, jaws open
POSE_HOLDER_TABLE = "holder_table"  # holder grasp of the cube lying on the table
POSE_HOLDER_PRESENTED = "holder_presented"  # holder grasp at the working height
POSE_TURNER_LAYER = "turner_layer"  # turner grasp of the presented layer
POSE_TURNER_ROLL_PLUS = "turner_roll_plus"  # turner wrist rolled +roll_deg
POSE_TURNER_ROLL_MINUS = "turner_roll_minus"  # turner wrist rolled -roll_deg
POSE_KEYS: tuple[str, ...] = (
    POSE_HOME,
    POSE_HOLDER_TABLE,
    POSE_HOLDER_PRESENTED,
    POSE_TURNER_LAYER,
    POSE_TURNER_ROLL_PLUS,
    POSE_TURNER_ROLL_MINUS,
)

# Gripper actions of a token: keep the commanded opening, open fully, or squeeze.
GRIPPER_HOLD = "hold"
GRIPPER_OPEN = "open"
GRIPPER_CLOSE = "close"
GRIPPER_KINDS: tuple[str, ...] = (GRIPPER_HOLD, GRIPPER_OPEN, GRIPPER_CLOSE)


@dataclass(frozen=True)
class SkillSpec:
    """One discrete primitive: pose target, gripper action and fixed duration.

    Attributes:
        name: Token name (unique within its role's registry).
        role: ``HOLDER`` or ``TURNER``.
        rounds: Fixed length in decision rounds (``rounds * decision_ticks`` ticks).
        pose: Named pose key from :data:`POSE_KEYS`, or ``None`` to hold the
            current commanded joints.
        gripper: One of :data:`GRIPPER_KINDS`.
    """

    name: str
    role: str
    rounds: int
    pose: str | None
    gripper: str

    def duration_ticks(self, decision_ticks: int) -> int:
        """Token length in control ticks at ``decision_ticks`` ticks per round."""
        return int(self.rounds) * int(decision_ticks)


def _make_skills(
    role: str, specs: tuple[tuple[str, int, str | None, str], ...]
) -> tuple[SkillSpec, ...]:
    """Build and validate one role's ordered token registry (index = action id)."""
    skills = tuple(
        SkillSpec(name, role, rounds, pose, gripper) for name, rounds, pose, gripper in specs
    )
    names = [skill.name for skill in skills]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate skill names for role {role!r}: {names}")
    for skill in skills:
        if skill.rounds < 1:
            raise ValueError(f"skill {skill.name!r}: rounds must be >= 1, got {skill.rounds}")
        if skill.pose is not None and skill.pose not in POSE_KEYS:
            raise ValueError(f"skill {skill.name!r}: unknown pose {skill.pose!r}")
        if skill.gripper not in GRIPPER_KINDS:
            raise ValueError(f"skill {skill.name!r}: unknown gripper kind {skill.gripper!r}")
    return skills


# Holder (left arm): take the cube off the table and keep it at the working height.
# The durations mirror the E1 plan phases: reach 0.7 s -> 4 rounds (0.8 s), squeeze
# 0.25 s -> 2 rounds, grip hold 0.2 s -> 1 round, lift 0.8 s -> 4 rounds.
_HOLDER_SKILLS = _make_skills(
    HOLDER,
    (
        ("WAIT", 1, None, GRIPPER_HOLD),
        ("APPROACH", 4, POSE_HOLDER_TABLE, GRIPPER_OPEN),
        ("GRASP", 2, POSE_HOLDER_TABLE, GRIPPER_CLOSE),
        ("LIFT", 4, POSE_HOLDER_PRESENTED, GRIPPER_CLOSE),
        ("HOLD", 1, POSE_HOLDER_PRESENTED, GRIPPER_CLOSE),
        ("RELEASE", 2, None, GRIPPER_OPEN),
        ("RETREAT", 4, POSE_HOME, GRIPPER_OPEN),
    ),
)

# Turner (right arm): grip the presented layer and roll the wrist onto its stop.
# Approach 0.6 s -> 3 rounds, squeeze 0.25 s -> 2 rounds, roll 1.5 s -> 8 rounds,
# release 0.25 s -> 2 rounds.  TURN_MINUS is the physically possible opposite
# quarter turn (the hinge has a -90 deg stop); it is a legal but non-goal token.
_TURNER_SKILLS = _make_skills(
    TURNER,
    (
        ("WAIT", 1, None, GRIPPER_HOLD),
        ("APPROACH_LAYER", 3, POSE_TURNER_LAYER, GRIPPER_OPEN),
        ("GRASP_LAYER", 2, POSE_TURNER_LAYER, GRIPPER_CLOSE),
        ("TURN_PLUS", 8, POSE_TURNER_ROLL_PLUS, GRIPPER_CLOSE),
        ("TURN_MINUS", 8, POSE_TURNER_ROLL_MINUS, GRIPPER_CLOSE),
        ("RELEASE", 2, None, GRIPPER_OPEN),
        ("RETREAT", 4, POSE_HOME, GRIPPER_OPEN),
    ),
)

SKILLS: dict[str, tuple[SkillSpec, ...]] = {HOLDER: _HOLDER_SKILLS, TURNER: _TURNER_SKILLS}


def num_skills(role: str) -> int:
    """Number of discrete tokens of ``role`` (the categorical action count)."""
    return len(SKILLS[_check_role(role)])


def skill_names(role: str) -> tuple[str, ...]:
    """Token names of ``role`` in action-index order."""
    return tuple(skill.name for skill in SKILLS[_check_role(role)])


def skill(role: str, index: int) -> SkillSpec:
    """Token spec of ``role`` at action index ``index``."""
    skills = SKILLS[_check_role(role)]
    if not 0 <= index < len(skills):
        raise IndexError(f"role {role!r} has {len(skills)} skills, got index {index}")
    return skills[index]


def skill_index(role: str, name: str) -> int:
    """Action index of the token ``name`` of ``role``."""
    names = skill_names(role)
    try:
        return names.index(name)
    except ValueError as error:
        raise ValueError(f"role {role!r} has no skill {name!r}; available: {names}") from error


def wait_index(role: str) -> int:
    """Action index of the always-legal ``WAIT`` token of ``role``."""
    return skill_index(role, "WAIT")


def gripper_target(role: str, spec: SkillSpec, cfg: E1Config) -> float | None:
    """Commanded jaw opening (``right_clamp`` target) a token drives to.

    Returns ``None`` for :data:`GRIPPER_HOLD` (keep the current command).  The
    closed targets are the verified E1 squeeze depths (`oracle_e1.holder_close_q`
    for the holder, `oracle_e1.rotator_close_q` for the layer grip).
    """
    role = _check_role(role)
    if spec.gripper == GRIPPER_HOLD:
        return None
    if spec.gripper == GRIPPER_OPEN:
        return float(cfg.gripper_open_q)
    if role == HOLDER:
        return float(oracle_e1.holder_close_q(cfg))
    return float(oracle_e1.rotator_close_q(cfg))


@dataclass(frozen=True)
class SkillContext:
    """Per-agent scalar facts the action mask of one world depends on.

    The environment fills one row per world from its measurements and the pure
    mask rules below are applied row-wise (see `skills_env.action_masks`).
    """

    holder_latched: bool = False
    turner_latched: bool = False
    holder_at_table: bool = False  # holder EE within tolerance of its table grasp
    turner_at_layer: bool = False  # turner EE within tolerance of the layer grasp
    cube_presented: bool = False  # holder holds the cube at the working height
    layer_unlocked: bool = False  # the layer welds moved to the hinge


def action_mask(role: str, context: SkillContext) -> tuple[bool, ...]:
    """Legal-token mask of ``role`` for one world (``WAIT`` is always legal).

    The mask encodes the coupling of the E1 plan: the holder can only grasp while
    at the table grasp, lift/hold/release only once it holds the cube, the turner
    can only approach an already presented cube, and the turn only after its grip
    latched and the layer was moved onto the hinge.  ``RETREAT`` stays legal for
    an empty hand so a policy can always back out; ``WAIT`` keeps the mask
    non-empty, which the batched random policy relies on.
    """
    role = _check_role(role)
    ctx = context
    if role == HOLDER:
        return (
            True,  # WAIT
            not ctx.holder_latched,  # APPROACH
            not ctx.holder_latched and ctx.holder_at_table,  # GRASP
            ctx.holder_latched,  # LIFT
            ctx.holder_latched,  # HOLD
            ctx.holder_latched,  # RELEASE
            True,  # RETREAT
        )
    held = ctx.turner_latched
    return (
        True,  # WAIT
        not held and ctx.cube_presented,  # APPROACH_LAYER
        not held and ctx.cube_presented and ctx.turner_at_layer,  # GRASP_LAYER
        held and ctx.layer_unlocked,  # TURN_PLUS
        held and ctx.layer_unlocked,  # TURN_MINUS
        held,  # RELEASE
        not held,  # RETREAT
    )


def all_skills_mask(role: str) -> tuple[bool, ...]:
    """Unmasked token mask of ``role`` (every token legal; used by tests/smokes)."""
    return tuple(True for _ in SKILLS[_check_role(role)])


@dataclass(frozen=True)
class OraclePhase:
    """One phase of the scripted E1 plan expressed in skill tokens."""

    rounds: int
    holder: str
    turner: str


# The E1 plan (`oracle_e1.build_e1_plan`) in tokens and decision rounds: the same
# ordered primitive sequence that the verified single-world env executes. The two
# agents are asynchronous in the plan (a parked arm holds its pose), which the
# per-round schedule below reproduces: every phase lasts an integer number of
# rounds and both agents get a token for its whole duration.
ORACLE_SCHEDULE: tuple[OraclePhase, ...] = (
    OraclePhase(4, "APPROACH", "WAIT"),  # A1: holder descends home -> table grasp
    OraclePhase(2, "GRASP", "WAIT"),  # A2: holder squeezes the cube
    OraclePhase(1, "WAIT", "WAIT"),  # A3: grip hold (squeeze settles)
    OraclePhase(4, "LIFT", "WAIT"),  # A4: holder lifts to the working height
    OraclePhase(3, "HOLD", "APPROACH_LAYER"),  # B1: turner descends to the layer
    OraclePhase(1, "HOLD", "WAIT"),  # B1 holds while the other arm finishes
    OraclePhase(2, "HOLD", "GRASP_LAYER"),  # B2: turner squeezes (layer unlock)
    OraclePhase(1, "HOLD", "WAIT"),  # B3: unlock settle
    OraclePhase(8, "HOLD", "TURN_PLUS"),  # C1: wrist roll onto the 90 deg stop
    OraclePhase(1, "HOLD", "WAIT"),  # C2: roll hold
    OraclePhase(2, "HOLD", "RELEASE"),  # D1: turner opens (stays put)
    OraclePhase(4, "HOLD", "WAIT"),  # D2: final settle with the holder holding
)


def oracle_schedule_rounds() -> int:
    """Total number of decision rounds of the scripted oracle schedule."""
    return sum(phase.rounds for phase in ORACLE_SCHEDULE)


def oracle_schedule_actions() -> dict[str, tuple[int, ...]]:
    """Per-role token indices for every round of the scripted oracle schedule."""
    schedule: dict[str, list[int]] = {role: [] for role in ROLES}
    for phase in ORACLE_SCHEDULE:
        for _ in range(phase.rounds):
            schedule[HOLDER].append(skill_index(HOLDER, phase.holder))
            schedule[TURNER].append(skill_index(TURNER, phase.turner))
    return {role: tuple(indices) for role, indices in schedule.items()}


def _check_role(role: str) -> str:
    """Validate a role string and return it."""
    if role not in SKILLS:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    return role
