"""Pure logic of `Docking-v0`: observation layout, episode randomisation, physics rules, reward.

`Docking-v0` is the analytical two-agent task of the second research line (`PLAN.md`
"B. Docking-v0"): two point ships fly in a 2D world plane around a round station and have to
park at their own berths at the same time. The station is a disk at the origin (radius
`STATION_RADIUS`, flying through it is a failure) with four berths on the circle of radius
`BERTH_RADIUS` at the angles `k * pi / 2`. Every episode hands each ship its OWN berth -- a
uniform ordered pair of distinct berths -- so a ship knows its own berth but "the other berth is
one of the remaining three" is not derivable from its observation. That hidden partner intent is
the point of the task for Bi-JEPA: a ship must infer where its partner is going from its motion
(and, with the observation delay, from stale motion).

Physics (fixed by the design, no MuJoCo/Warp): a ship has a position `p` and a velocity `v`,
both `(x, y)`; its normalized action `u` in `[-1, 1]^2` becomes the acceleration
`a = THRUST * u`; the control step is a semi-implicit Euler step of `DT` seconds
(`v += a * dt; p += v * dt`) with no drag. The envs are pure torch
(`callosum.experiments.docking.env`), so everything here is unit-tested on macOS/CI.

Observation of ONE agent, in field order (`DockingObservationSpec.fields`):

* own `p` (2) and own `v` (2);
* own berth one-hot (4) -- the ship knows its own target;
* partner `p` (2) and, when it is observed, partner `v` (2) -- the partner's CURRENT motion,
  never its berth;
* `time_fraction` (1) -- the fraction of the episode budget already used;

width 13 under `partner_mode="none"`. Under `partner_mode="oracle"` the partner block is
appended (width 6): the partner berth one-hot (4) and the partner APPLIED action (2), i.e. the
privileged upper bound of the `none`/`oracle` ablation. The trainer's `predicted` arm is
`partner_mode="none"` plus the Bi-JEPA latent, so the env is never built with a partner block
there.

`observe_partner_velocity=False` is the no-velocity variant of the docking iteration: the
2-wide partner velocity block is dropped, so the agent sees only the partner's POSITION (width
11 under `none`, 17 under `oracle`). The K=2 sweep of the original 13/19 layout came out
reactively sufficient exactly because one frame exposed the partner's heading; hiding `v`
leaves the intent to the privileged berth (`oracle`) or to the agent's own observation history
(the Bi-JEPA `predicted` arm, which needs `history_len > 1` to recover it from positions over
time). `DockingConfig.observe_partner_velocity` is the run-level switch.

Success (terminal): both ships are within `POSITION_TOLERANCE` of their OWN berth AND at most
`VELOCITY_TOLERANCE` fast on the SAME step. Failure (terminal): the ships collide (distance
below `COLLISION_DISTANCE`), a ship hits the station (`|p| < STATION_RADIUS`, i.e. it enters the
disk) or leaves the arena (`|p| > ARENA_RADIUS`). Failure has priority over success on the same
step, mirroring the coop suite (`team_reward` + the envs' rule). Reward (the same for both
agents, a team reward): `SUCCESS_BONUS` on the success step, `FAILURE_PENALTY` on a failure
step, `-STEP_PENALTY` otherwise, plus potential-based shaping `phi' - phi` on NON-terminal steps
only, with `phi = -POTENTIAL_POSITION_COEF * (|p_a - berth_a| + |p_b - berth_b|)
- POTENTIAL_VELOCITY_COEF * (|v_a| + |v_b|)`.

Episode randomisation is a pure stdlib sampler (`sample_docking_episode`), so one integer seed
fully determines an episode: the two start positions (radius and angle, `v = 0`, resampling the
pair until the ships are at least `MIN_START_SEPARATION` apart) and then the ordered berth pair.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

AGENT_KEYS = ("left", "right")
"""The two agent keys, in the env's action-/observation-space order (the suite's convention)."""

PARTNER_MODES = ("none", "oracle")
"""Partner-visibility modes of the env ("predicted" is a trainer policy-input mode, not an env
mode: it keeps the env at "none" and appends the Bi-JEPA latent in the trainer)."""

ACTION_DIM = 2
"""Width of one agent's action: the normalized `(ux, uy)` thrust direction."""

N_BERTHS = 4
"""Number of berths on the station ring (angles `k * pi / 2`, `k = 0..3`)."""

DEFAULT_DT = 0.05
"""Seconds per control step of the analytic physics."""

DEFAULT_MAX_CONTROL_STEPS = 120
"""Control steps of one episode (`DEFAULT_DT * 120 = 6 s` of world time)."""

DEFAULT_THRUST = 1.0
"""Acceleration magnitude (m/s^2) of a full-thrust command."""

STATION_RADIUS = 0.25
"""Radius (m) of the station disk at the origin: entering it is a failure."""

BERTH_RADIUS = 0.38
"""Radius (m) of the berth ring around the station."""

ARENA_RADIUS = 1.5
"""Radius (m) of the circular arena: a ship farther out has left it (failure)."""

POSITION_TOLERANCE = 0.05
"""Success tolerance (m) on the distance from a ship to its own berth."""

VELOCITY_TOLERANCE = 0.05
"""Success tolerance (m/s) on a ship's speed while parked at its berth."""

COLLISION_DISTANCE = 0.12
"""Centre-to-centre distance (m) below which the two ships have collided."""

START_RADIUS_RANGE = (0.75, 1.15)
"""Per-ship uniform range (m) of the episode start radius."""

MIN_START_SEPARATION = 0.35
"""Minimum start distance (m) between the two ships; a closer pair is resampled."""

SUCCESS_BONUS = 2.0
"""Team reward of the success step."""

FAILURE_PENALTY = -2.0
"""Team reward of a failure step."""

STEP_PENALTY = 0.001
"""Per-step time cost (positive); a non-terminal step pays `-STEP_PENALTY`."""

POTENTIAL_POSITION_COEF = 0.5
"""Weight of the berth-distance term of the potential `phi`."""

POTENTIAL_VELOCITY_COEF = 0.05
"""Weight of the speed term of the potential `phi`."""

MAX_START_ATTEMPTS = 10_000
"""Bound of the start-pair resampling loop (far above the geometric rejection rate)."""


@dataclass(frozen=True)
class DockingObservationSpec:
    """Static observation layout of `Docking-v0` (the `CoopTaskSpec` of the docking line).

    Attributes:
        name: Task name, matching the `--task` value (`"docking"`).
        own_fields: The agent's own block (own `p`, own `v`, own berth one-hot), in order.
        partner_position_fields: The partner's position block, visible in every mode.
        partner_velocity_fields: The partner's velocity block; present only when the partner
            velocity is observed (`observe_partner_velocity=True`).
        time_field: The shared time-budget field, appended after the partner block.
        partner_privileged_fields: The `oracle`-only partner block (partner berth one-hot and
            the partner's APPLIED action), appended last.
    """

    name: str
    own_fields: tuple[str, ...]
    partner_position_fields: tuple[str, ...]
    partner_velocity_fields: tuple[str, ...]
    time_field: str
    partner_privileged_fields: tuple[str, ...] = ()

    def fields(self, partner_mode: str, observe_partner_velocity: bool = True) -> tuple[str, ...]:
        """The full ordered field names of one agent's observation under `partner_mode`.

        Args:
            partner_mode: `"none"` or `"oracle"`.
            observe_partner_velocity: Include the partner velocity block; `False` omits it
                (the no-velocity variant of the docking observation).
        """
        validate_partner_mode(partner_mode)
        privileged = self.partner_privileged_fields if partner_mode == "oracle" else ()
        partner = self.partner_position_fields + (
            self.partner_velocity_fields if observe_partner_velocity else ()
        )
        return self.own_fields + partner + (self.time_field,) + privileged

    def size(self, partner_mode: str, observe_partner_velocity: bool = True) -> int:
        """Width of one agent's flat observation under `partner_mode`."""
        return len(self.fields(partner_mode, observe_partner_velocity=observe_partner_velocity))

    def index(
        self,
        partner_mode: str,
        field_name: str,
        observe_partner_velocity: bool = True,
    ) -> int:
        """Column index of `field_name` under `partner_mode` (ValueError when absent)."""
        fields = self.fields(partner_mode, observe_partner_velocity=observe_partner_velocity)
        try:
            return fields.index(field_name)
        except ValueError as exc:
            raise ValueError(
                f"{self.name}: field {field_name!r} is not in the {partner_mode!r} observation "
                f"layout {fields}"
            ) from exc


OWN_POSITION_FIELDS = ("own_px", "own_py")
"""Own position block (2)."""

OWN_VELOCITY_FIELDS = ("own_vx", "own_vy")
"""Own velocity block (2)."""

OWN_BERTH_FIELDS = tuple(f"own_berth_{index}" for index in range(N_BERTHS))
"""Own berth one-hot block (4)."""

PARTNER_POSITION_FIELDS = ("partner_px", "partner_py")
"""Partner position block (2)."""

PARTNER_VELOCITY_FIELDS = ("partner_vx", "partner_vy")
"""Partner velocity block (2)."""

TIME_FIELD = "time_fraction"
"""Fraction of the episode budget already used (1)."""

PARTNER_BERTH_FIELDS = tuple(f"partner_berth_{index}" for index in range(N_BERTHS))
"""Partner berth one-hot block (4, `oracle` only)."""

PARTNER_ACTION_FIELDS = tuple(f"partner_action_{index}" for index in range(ACTION_DIM))
"""Partner APPLIED action block (2, `oracle` only)."""

DOCKING_SPEC = DockingObservationSpec(
    name="docking",
    own_fields=OWN_POSITION_FIELDS + OWN_VELOCITY_FIELDS + OWN_BERTH_FIELDS,
    partner_position_fields=PARTNER_POSITION_FIELDS,
    partner_velocity_fields=PARTNER_VELOCITY_FIELDS,
    time_field=TIME_FIELD,
    partner_privileged_fields=PARTNER_BERTH_FIELDS + PARTNER_ACTION_FIELDS,
)
"""The observation layout of `Docking-v0`: 13 fields under `none`, 19 under `oracle`; 11/17
when `observe_partner_velocity=False` hides the partner velocity block."""

BERTH_POSITIONS: tuple[tuple[float, float], ...] = tuple(
    (
        # `+ 0.0` normalizes `-0.0` (cos(3*pi/2) is a tiny negative number) to `0.0`.
        round(BERTH_RADIUS * math.cos(index * math.pi / 2), 12) + 0.0,
        round(BERTH_RADIUS * math.sin(index * math.pi / 2), 12) + 0.0,
    )
    for index in range(N_BERTHS)
)
"""The four berth centres `(x, y)`: angles `k * pi / 2` on the ring of radius `BERTH_RADIUS`.

The values are rounded to 12 decimals, so the axis berths are exactly `(0.38, 0)`, `(0, 0.38)`,
... instead of carrying `cos(pi/2) = 6.1e-17` noise into the observations.
"""


def obs_fields(partner_mode: str, observe_partner_velocity: bool = True) -> tuple[str, ...]:
    """Full ordered field names of one agent's observation under `partner_mode`."""
    return DOCKING_SPEC.fields(partner_mode, observe_partner_velocity=observe_partner_velocity)


def obs_size(partner_mode: str, observe_partner_velocity: bool = True) -> int:
    """Width of one agent's flat observation under `partner_mode`.

    13/19 fields with the partner velocity observed (the original layout), 11/17 without it.
    """
    return DOCKING_SPEC.size(partner_mode, observe_partner_velocity=observe_partner_velocity)


def obs_index(partner_mode: str, field_name: str, observe_partner_velocity: bool = True) -> int:
    """Column index of `field_name` in the `partner_mode` observation layout."""
    return DOCKING_SPEC.index(
        partner_mode, field_name, observe_partner_velocity=observe_partner_velocity
    )


# --- validators ---------------------------------------------------------------------------


def validate_partner_mode(mode: str) -> None:
    """Raise ValueError if `mode` is not one of `PARTNER_MODES`."""
    if mode not in PARTNER_MODES:
        raise ValueError(f"partner_mode must be one of {PARTNER_MODES}, got {mode!r}")


def validate_agent(agent: str) -> None:
    """Raise ValueError if `agent` is not one of `AGENT_KEYS`."""
    if agent not in AGENT_KEYS:
        raise ValueError(f"agent must be one of {AGENT_KEYS}, got {agent!r}")


def partner_of(agent: str) -> str:
    """The other agent key (`"left"` <-> `"right"`)."""
    validate_agent(agent)
    return AGENT_KEYS[1 - AGENT_KEYS.index(agent)]


def validate_geometry(
    *,
    station_radius: float,
    berth_radius: float,
    arena_radius: float,
    position_tolerance: float,
    collision_distance: float,
) -> None:
    """Validate that the world geometry can be won (independent of `DockingConfig`).

    The rules the task design implies, checked once at config construction so a mistyped radius
    fails before any episode is sampled:

    * every radius/tolerance is finite and positive;
    * a ship parked at its berth sits OUTSIDE the station disk
      (`berth_radius - position_tolerance > station_radius`) -- otherwise the success position
      would itself be a station hit;
    * a ship parked at its berth stays INSIDE the arena
      (`berth_radius + position_tolerance < arena_radius`; together with the first rule this also
      implies the station disk is inside the arena);
    * two ships parked at DISTINCT berths are not in collision: the closest berth pair of the
      four is `berth_radius * sqrt(2)` apart, which must exceed `collision_distance`.

    Args:
        station_radius: Radius of the station disk (m).
        berth_radius: Radius of the berth ring (m).
        arena_radius: Radius of the arena (m).
        position_tolerance: Success position tolerance (m).
        collision_distance: Ship/ship collision distance (m).

    Raises:
        ValueError: if any rule is violated.
    """
    values = {
        "station_radius": station_radius,
        "berth_radius": berth_radius,
        "arena_radius": arena_radius,
        "position_tolerance": position_tolerance,
        "collision_distance": collision_distance,
    }
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"docking geometry: {name} must be > 0, got {value}")
    if not berth_radius - position_tolerance > station_radius:
        raise ValueError(
            "docking geometry: a ship parked at its berth must sit outside the station disk "
            f"(berth_radius - position_tolerance > station_radius), got "
            f"{berth_radius} - {position_tolerance} <= {station_radius}"
        )
    if not berth_radius + position_tolerance < arena_radius:
        raise ValueError(
            "docking geometry: a ship parked at its berth must stay inside the arena "
            f"(berth_radius + position_tolerance < arena_radius), got "
            f"{berth_radius} + {position_tolerance} >= {arena_radius}"
        )
    closest_berths = berth_radius * math.sqrt(2.0)
    if not closest_berths > collision_distance:
        raise ValueError(
            "docking geometry: two ships parked at distinct berths must not be in collision "
            f"(berth_radius * sqrt(2) > collision_distance), got {closest_berths} <= "
            f"{collision_distance}"
        )


# --- observation --------------------------------------------------------------------------


def berth_one_hot(index: int) -> tuple[float, ...]:
    """One-hot tuple of `N_BERTHS` values for berth `index` (the observation encoding)."""
    if not 0 <= index < N_BERTHS:
        raise ValueError(f"berth index must be in [0, {N_BERTHS}), got {index}")
    return tuple(1.0 if position == index else 0.0 for position in range(N_BERTHS))


def build_observation(
    values: dict[str, Sequence[float] | float],
    agent: str,
    partner_mode: str,
    observe_partner_velocity: bool = True,
) -> np.ndarray:
    """Build one agent's flat observation from role-tagged `values` (pure numpy).

    The envs assemble their tensor observations from the same blocks; this function is the
    reference the layout tests (and the env parity test) compare against, so the order of the
    vector is decided in exactly one place.

    Args:
        values: Role-tagged facts: `{agent}_p` (2), `{agent}_v` (2), `{agent}_berth` (the
            `N_BERTHS` one-hot), `{agent}_action` (2, the APPLIED action) and `time_fraction`.
            The partner's `v` key is read only when `observe_partner_velocity=True`.
        agent: `"left"` or `"right"` -- whose observation this is.
        partner_mode: `"none"` or `"oracle"`.
        observe_partner_velocity: Include the partner velocity block (`True`, the 13/19-wide
            original layout) or omit it (`False`, the 11/17-wide no-velocity variant).

    Returns:
        `np.float32` vector of width `obs_size(partner_mode, observe_partner_velocity=...)`, in
        `obs_fields` order.

    Raises:
        KeyError: for a missing values key (including the partner velocity while it is
            observed).
        ValueError: for an unknown agent/partner mode, or an assembled vector that does not
            match the layout width.
    """
    validate_agent(agent)
    validate_partner_mode(partner_mode)
    partner = partner_of(agent)
    vector: list[float] = [
        *values[f"{agent}_p"],
        *values[f"{agent}_v"],
        *values[f"{agent}_berth"],
        *values[f"{partner}_p"],
    ]
    if observe_partner_velocity:
        vector += [*values[f"{partner}_v"]]
    vector.append(values[TIME_FIELD])
    if partner_mode == "oracle":
        vector += [*values[f"{partner}_berth"], *values[f"{partner}_action"]]
    observation = np.asarray(vector, dtype=np.float32)
    expected = obs_size(partner_mode, observe_partner_velocity=observe_partner_velocity)
    if observation.size != expected:
        raise ValueError(
            f"assembled a {observation.size}-wide observation, but the {partner_mode!r} layout "
            f"is {expected} wide"
        )
    return observation


# --- episode randomisation ------------------------------------------------------------------


@dataclass(frozen=True)
class DockingEpisode:
    """One sampled episode: the two start positions (in `AGENT_KEYS` order) and berth indices.

    Attributes:
        seed: Episode seed the record was sampled from.
        positions: `(left_position, right_position)`, each `(x, y)`; the ships start at rest.
        berths: `(left_berth, right_berth)`, distinct indices into `BERTH_POSITIONS`.
    """

    seed: int
    positions: tuple[tuple[float, float], tuple[float, float]]
    berths: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate the record (a bad berth pair would silently change the task)."""
        if len(self.positions) != len(AGENT_KEYS):
            raise ValueError(f"positions must have {len(AGENT_KEYS)} entries, got {self.positions}")
        for position in self.positions:
            if len(position) != 2:
                raise ValueError(f"positions must be (x, y) pairs, got {position}")
        if len(self.berths) != len(AGENT_KEYS):
            raise ValueError(f"berths must have {len(AGENT_KEYS)} entries, got {self.berths}")
        if len(set(self.berths)) != len(AGENT_KEYS):
            raise ValueError(f"the two berths must be distinct, got {self.berths}")
        for berth in self.berths:
            if not 0 <= berth < N_BERTHS:
                raise ValueError(f"berth indices must be in [0, {N_BERTHS}), got {self.berths}")


def sample_start_positions(
    rng: random.Random,
    *,
    radius_range: tuple[float, float] = START_RADIUS_RANGE,
    min_separation: float = MIN_START_SEPARATION,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Sample the two ships' start positions (at rest) with the pair-rejection rule.

    Each ship draws `radius ~ uniform(*radius_range)` and `angle ~ uniform(0, 2*pi)` (radius
    first, then angle, in `AGENT_KEYS` order); the pair is resampled until the ships are at
    least `min_separation` apart, so an episode never starts in (or next to) a collision. The
    number of draws therefore depends on the seed, but the stream is fully deterministic in it.

    Args:
        rng: The episode's `random.Random` instance.
        radius_range: Uniform range of the start radius (m).
        min_separation: Minimum start distance between the ships (m).

    Returns:
        `(left_position, right_position)`, each `(x, y)`.

    Raises:
        ValueError: for a bad radius range or a negative separation.
        RuntimeError: if no acceptable pair is found within `MAX_START_ATTEMPTS` draws.
    """
    low, high = radius_range
    if not 0 < low <= high:
        raise ValueError(f"radius_range must be 0 < low <= high, got {radius_range}")
    if min_separation < 0:
        raise ValueError(f"min_separation must be >= 0, got {min_separation}")
    for _ in range(MAX_START_ATTEMPTS):
        positions: list[tuple[float, float]] = []
        for _agent in AGENT_KEYS:
            radius = rng.uniform(low, high)
            angle = rng.uniform(0.0, 2.0 * math.pi)
            positions.append((radius * math.cos(angle), radius * math.sin(angle)))
        if _distance(positions[0], positions[1]) >= min_separation:
            return positions[0], positions[1]
    raise RuntimeError(
        f"could not sample two start positions at least {min_separation} apart in "
        f"{MAX_START_ATTEMPTS} attempts"
    )


def sample_berths(rng: random.Random) -> tuple[int, int]:
    """Sample an ORDERED pair of distinct berths, uniformly over the `4 * 3` pairs.

    `random.sample` draws the first berth uniformly (1 of 4) and the second uniformly among the
    remaining three, so every ordered pair is equally likely -- the partner's berth is a random
    one of the three berths the agent does not own, and it is independent every episode.

    Args:
        rng: The episode's `random.Random` instance.

    Returns:
        `(left_berth, right_berth)`.
    """
    left, right = rng.sample(range(N_BERTHS), 2)
    return int(left), int(right)


def sample_docking_episode(
    seed: int,
    *,
    radius_range: tuple[float, float] = START_RADIUS_RANGE,
    min_separation: float = MIN_START_SEPARATION,
) -> DockingEpisode:
    """Deterministically sample one episode from `seed`.

    The draw order is fixed: the two start positions (via `sample_start_positions`) and then the
    ordered berth pair (via `sample_berths`), so one integer seed fully determines the episode.

    Args:
        seed: Episode seed.
        radius_range: Uniform range of the start radius (m).
        min_separation: Minimum start distance between the ships (m).

    Returns:
        The immutable episode record.
    """
    rng = random.Random(int(seed))
    positions = sample_start_positions(
        rng, radius_range=radius_range, min_separation=min_separation
    )
    berths = sample_berths(rng)
    return DockingEpisode(seed=int(seed), positions=positions, berths=berths)


# --- success / failure / reward --------------------------------------------------------------


def _distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Euclidean distance between two 2D points (sequence inputs, float64 maths)."""
    return math.hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))


def _speed(velocity: Sequence[float]) -> float:
    """Euclidean norm of a 2D velocity."""
    return math.hypot(float(velocity[0]), float(velocity[1]))


def berth_distance(position: Sequence[float], berth: Sequence[float]) -> float:
    """Distance (m) between a ship and a berth centre."""
    return _distance(position, berth)


def berth_reached(
    position: Sequence[float],
    velocity: Sequence[float],
    berth: Sequence[float],
    *,
    position_tolerance: float = POSITION_TOLERANCE,
    velocity_tolerance: float = VELOCITY_TOLERANCE,
) -> bool:
    """Whether ONE ship is parked at `berth`: within both tolerances (inclusive).

    Args:
        position: Ship position `(x, y)`.
        velocity: Ship velocity `(vx, vy)`.
        berth: Berth centre `(x, y)`.
        position_tolerance: Maximum distance to the berth (m).
        velocity_tolerance: Maximum speed while parked (m/s).

    Returns:
        True when `|p - berth| <= position_tolerance` and `|v| <= velocity_tolerance`.
    """
    if position_tolerance < 0 or velocity_tolerance < 0:
        raise ValueError(
            f"tolerances must be >= 0, got ({position_tolerance}, {velocity_tolerance})"
        )
    return (
        _distance(position, berth) <= position_tolerance and _speed(velocity) <= velocity_tolerance
    )


def docking_success(
    *,
    left_position: Sequence[float],
    left_velocity: Sequence[float],
    right_position: Sequence[float],
    right_velocity: Sequence[float],
    left_berth: Sequence[float],
    right_berth: Sequence[float],
    position_tolerance: float = POSITION_TOLERANCE,
    velocity_tolerance: float = VELOCITY_TOLERANCE,
) -> bool:
    """Whether the team succeeded on this control step: BOTH ships parked on the SAME step."""
    return berth_reached(
        left_position,
        left_velocity,
        left_berth,
        position_tolerance=position_tolerance,
        velocity_tolerance=velocity_tolerance,
    ) and berth_reached(
        right_position,
        right_velocity,
        right_berth,
        position_tolerance=position_tolerance,
        velocity_tolerance=velocity_tolerance,
    )


def failure_reason(
    *,
    left_position: Sequence[float],
    right_position: Sequence[float],
    collision_distance: float = COLLISION_DISTANCE,
    station_radius: float = STATION_RADIUS,
    arena_radius: float = ARENA_RADIUS,
) -> str | None:
    """The failure cause of the current positions, or `None` (priority: collision, station, arena).

    The checks are the design's strict inequalities: a ship collides when the centre distance is
    BELOW `collision_distance`, hits the station when it enters the disk (`|p| < station_radius`)
    and leaves the arena when it is strictly beyond the radius (`|p| > arena_radius`). Only the
    positions matter: the design defines no velocity- or rotation-based failure.

    Args:
        left_position: Left ship position `(x, y)`.
        right_position: Right ship position `(x, y)`.
        collision_distance: Ship/ship collision distance (m).
        station_radius: Station disk radius (m).
        arena_radius: Arena radius (m).

    Returns:
        `"collision"`, `"station"`, `"arena"` or `None`.
    """
    if collision_distance < 0 or station_radius < 0 or arena_radius <= 0:
        raise ValueError(
            "failure bounds must be non-negative (arena radius positive), got "
            f"({collision_distance}, {station_radius}, {arena_radius})"
        )
    if _distance(left_position, right_position) < collision_distance:
        return "collision"
    for position in (left_position, right_position):
        if _speed(position) < station_radius:
            return "station"
    for position in (left_position, right_position):
        if _speed(position) > arena_radius:
            return "arena"
    return None


def docking_failure(
    *,
    left_position: Sequence[float],
    right_position: Sequence[float],
    collision_distance: float = COLLISION_DISTANCE,
    station_radius: float = STATION_RADIUS,
    arena_radius: float = ARENA_RADIUS,
) -> bool:
    """Whether the episode must stop with a failure (`failure_reason(...) is not None`)."""
    return (
        failure_reason(
            left_position=left_position,
            right_position=right_position,
            collision_distance=collision_distance,
            station_radius=station_radius,
            arena_radius=arena_radius,
        )
        is not None
    )


def docking_potential(
    *,
    left_position: Sequence[float],
    left_velocity: Sequence[float],
    right_position: Sequence[float],
    right_velocity: Sequence[float],
    left_berth: Sequence[float],
    right_berth: Sequence[float],
    position_coef: float = POTENTIAL_POSITION_COEF,
    velocity_coef: float = POTENTIAL_VELOCITY_COEF,
) -> float:
    """The team potential `phi` of the current state (used by the potential-based shaping).

    `phi = -position_coef * (|p_a - berth_a| + |p_b - berth_b|) - velocity_coef * (|v_a| +
    |v_b|)`; it is higher (less negative) the closer both ships are to their berths and the
    slower they move, and it is bounded below, so the shaping telescopes over the episode and
    cannot dominate the terminal bonus/penalty.

    Args:
        left_position: Left ship position `(x, y)`.
        left_velocity: Left ship velocity `(vx, vy)`.
        right_position: Right ship position `(x, y)`.
        right_velocity: Right ship velocity `(vx, vy)`.
        left_berth: Left ship's berth centre `(x, y)`.
        right_berth: Right ship's berth centre `(x, y)`.
        position_coef: Weight of the distance terms (>= 0).
        velocity_coef: Weight of the speed terms (>= 0).

    Returns:
        The (non-positive) potential value.
    """
    if position_coef < 0 or velocity_coef < 0:
        raise ValueError(
            f"potential coefficients must be >= 0, got ({position_coef}, {velocity_coef})"
        )
    distance = _distance(left_position, left_berth) + _distance(right_position, right_berth)
    speed = _speed(left_velocity) + _speed(right_velocity)
    return -position_coef * distance - velocity_coef * speed


def docking_reward(
    *,
    succeeded: bool,
    failed: bool = False,
    potential_now: float = 0.0,
    potential_prev: float = 0.0,
    success_bonus: float = SUCCESS_BONUS,
    failure_penalty: float = FAILURE_PENALTY,
    step_penalty: float = STEP_PENALTY,
) -> float:
    """The shared (non-additive) team reward of one control step.

    Three cases, in priority order: a FAILURE step pays `failure_penalty` (failure wins over
    success on the same step, as in the coop suite), a success step pays `success_bonus`, and
    every other step pays `-step_penalty` plus the potential-based shaping
    `potential_now - potential_prev`. The shaping is applied to non-terminal steps only, so it
    never adds to the terminal bonus/penalty.

    Args:
        succeeded: Whether the step satisfied the team success rule.
        failed: Whether the step crossed a failure bound (wins over `succeeded`).
        potential_now: `docking_potential` of the post-step state.
        potential_prev: `docking_potential` of the pre-step (or reset) state.
        success_bonus: Reward of the success step.
        failure_penalty: Reward of a failure step (strictly negative).
        step_penalty: Per-step time cost (>= 0).

    Returns:
        `failure_penalty` on a failure step, `success_bonus` on a success step, and
        `-step_penalty + (potential_now - potential_prev)` otherwise.
    """
    if step_penalty < 0:
        raise ValueError(f"step_penalty must be >= 0, got {step_penalty}")
    if failed:
        return failure_penalty
    if succeeded:
        return success_bonus
    return -step_penalty + (potential_now - potential_prev)
