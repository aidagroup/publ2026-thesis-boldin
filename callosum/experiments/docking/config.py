"""Config of the analytic `Docking-v0` task (`PLAN.md` "B. Docking-v0").

The env is pure torch and has no MJCF, so unlike the coop suite this config carries the WHOLE
physics and reward of the task; the XML-owned masses of `callosum.experiments.coop_tasks` have
no counterpart here. The defaults are the design's fixed values (re-exported from
`callosum.experiments.docking.logic`, so the pure rules and the config cannot drift apart):

* two point ships with a bounded thrust acceleration `thrust` and a semi-implicit Euler control
  step of `dt` seconds, `max_control_steps` steps per episode;
* the round station (radius `station_radius`) with four berths on the ring of radius
  `berth_radius`, inside an arena of radius `arena_radius`;
* the success tolerances (`position_tolerance`, `velocity_tolerance`) and the ship/ship
  `collision_distance`;
* the team reward (`success_bonus`, `failure_penalty`, `step_penalty`) and the potential-based
  shaping coefficients (`position_shaping_coef`, `velocity_shaping_coef`);
* the episode start randomisation (`start_radius_range`, `min_start_separation`);
* the deterministic observation delay (`obs_delay_steps`, the same regime as the coop suite,
  `0..MAX_OBS_DELAY_STEPS`, both agents) and the fallback `seed`;
* the observation layout switch (`observe_partner_velocity`: `True` keeps the original 13/19
  fields, `False` hides the partner velocity block and leaves 11/17).

Like `callosum.experiments.cube_wrench.config` and `callosum.experiments.coop_tasks.config` this
module is pure stdlib + numpy on purpose: it must import and validate on macOS/CI (the docking
env is pure torch, so even the env imports without a simulator, but the config is the part the
trainer's `--task docking` path validates before building anything).
"""

from __future__ import annotations

from dataclasses import dataclass

from callosum.common.obs_delay import validate_obs_delay_steps
from callosum.experiments.docking.logic import (
    ARENA_RADIUS,
    BERTH_RADIUS,
    COLLISION_DISTANCE,
    DEFAULT_DT,
    DEFAULT_MAX_CONTROL_STEPS,
    DEFAULT_THRUST,
    FAILURE_PENALTY,
    MIN_START_SEPARATION,
    POSITION_TOLERANCE,
    POTENTIAL_POSITION_COEF,
    POTENTIAL_VELOCITY_COEF,
    START_RADIUS_RANGE,
    STATION_RADIUS,
    STEP_PENALTY,
    SUCCESS_BONUS,
    VELOCITY_TOLERANCE,
    DockingEpisode,
    sample_docking_episode,
    validate_geometry,
)


@dataclass(frozen=True)
class DockingConfig:
    """The validated parameters of one `Docking-v0` run (frozen: no post-construction drift).

    Attributes:
        task: Task name; must be `"docking"` (the env refuses a config of another task).
        dt: Seconds per control step of the analytic semi-implicit Euler physics.
        max_control_steps: Control steps of one episode (the time limit truncates here).
        thrust: Acceleration magnitude (m/s^2) of a full-thrust action component.
        station_radius: Radius (m) of the station disk at the origin (entering it fails).
        berth_radius: Radius (m) of the berth ring (the four berths sit on it).
        arena_radius: Radius (m) of the circular arena (leaving it fails).
        position_tolerance: Success tolerance (m) on the distance to the own berth.
        velocity_tolerance: Success tolerance (m/s) on the own speed while parked.
        collision_distance: Centre distance (m) below which the ships have collided.
        start_radius_range: Uniform `(low, high)` range (m) of each ship's start radius.
        min_start_separation: Minimum start distance (m) between the ships (pair resampling).
        success_bonus: Team reward of the success step.
        failure_penalty: Team reward of a failure step (strictly negative).
        step_penalty: Per-step time cost (>= 0, paid as `-step_penalty`).
        position_shaping_coef: Weight of the berth-distance term of the potential.
        velocity_shaping_coef: Weight of the speed term of the potential.
        obs_delay_steps: Deterministic observation delay `K` in control steps for BOTH agents
            (`0..MAX_OBS_DELAY_STEPS`, one value per run; the semantics are the coop suite's).
        observe_partner_velocity: Keep the partner's velocity block in the observation. `True`
            (default) is the original 13/19-wide layout; `False` is the no-velocity variant
            (11/17), where the partner's heading is not directly readable from one frame and
            the intent must come from the partner berth (`oracle`) or the own history
            (Bi-JEPA `predicted` with `history_len > 1`).
        seed: Fallback base episode seed of the env when `reset(seed=None)` is called.
    """

    task: str = "docking"
    dt: float = DEFAULT_DT
    max_control_steps: int = DEFAULT_MAX_CONTROL_STEPS
    thrust: float = DEFAULT_THRUST
    station_radius: float = STATION_RADIUS
    berth_radius: float = BERTH_RADIUS
    arena_radius: float = ARENA_RADIUS
    position_tolerance: float = POSITION_TOLERANCE
    velocity_tolerance: float = VELOCITY_TOLERANCE
    collision_distance: float = COLLISION_DISTANCE
    start_radius_range: tuple[float, float] = START_RADIUS_RANGE
    min_start_separation: float = MIN_START_SEPARATION
    success_bonus: float = SUCCESS_BONUS
    failure_penalty: float = FAILURE_PENALTY
    step_penalty: float = STEP_PENALTY
    position_shaping_coef: float = POTENTIAL_POSITION_COEF
    velocity_shaping_coef: float = POTENTIAL_VELOCITY_COEF
    obs_delay_steps: int = 0
    observe_partner_velocity: bool = True
    seed: int = 0

    @property
    def control_dt(self) -> float:
        """Seconds per control step.

        The docking env has no physics substeps (the coop suite's `control_dt = dt *
        control_every`), so this is exactly `dt`; the property keeps the config interface of
        the suite's task configs, which the scripted oracles/controllers read.
        """
        return self.dt

    def __post_init__(self) -> None:
        """Validate the timing, geometry, reward, randomisation and delay domains.

        Raises:
            ValueError: on a task mismatch, an out-of-domain timing/geometry/reward value, a
                start distribution that can begin outside the arena/inside the station or in
                collision, or an observation delay outside `[0, MAX_OBS_DELAY_STEPS]`.
        """
        if self.task != "docking":
            raise ValueError(f"task must be 'docking', got {self.task!r}")
        if not self.dt > 0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.max_control_steps < 1:
            raise ValueError(f"max_control_steps must be >= 1, got {self.max_control_steps}")
        if not self.thrust > 0:
            raise ValueError(f"thrust must be > 0, got {self.thrust}")
        validate_geometry(
            station_radius=self.station_radius,
            berth_radius=self.berth_radius,
            arena_radius=self.arena_radius,
            position_tolerance=self.position_tolerance,
            collision_distance=self.collision_distance,
        )
        if not self.velocity_tolerance > 0:
            raise ValueError(f"velocity_tolerance must be > 0, got {self.velocity_tolerance}")
        low, high = self.start_radius_range
        if not 0 < low <= high:
            raise ValueError(
                f"start_radius_range must be 0 < low <= high, got {self.start_radius_range}"
            )
        if low <= self.station_radius:
            raise ValueError(
                "start_radius_range must start outside the station disk "
                f"(low > station_radius), got {low} <= {self.station_radius}"
            )
        if high >= self.arena_radius:
            raise ValueError(
                "start_radius_range must stay inside the arena (high < arena_radius), got "
                f"{high} >= {self.arena_radius}"
            )
        if self.min_start_separation < self.collision_distance:
            raise ValueError(
                "min_start_separation must be >= collision_distance (an episode must not start "
                f"in collision), got {self.min_start_separation} < {self.collision_distance}"
            )
        if not self.success_bonus > 0:
            raise ValueError(f"success_bonus must be > 0, got {self.success_bonus}")
        if self.step_penalty < 0:
            raise ValueError(f"step_penalty must be >= 0, got {self.step_penalty}")
        if not self.failure_penalty < 0:
            raise ValueError(f"failure_penalty must be < 0, got {self.failure_penalty}")
        # Failing fast must not be optimal: a whole-episode timeout has to be strictly better
        # than the failure penalty (the cube trainer's lesson, as in the coop suite).
        timeout_return = -self.step_penalty * self.max_control_steps
        if self.failure_penalty >= timeout_return:
            raise ValueError(
                "failure_penalty must be strictly worse than the whole-episode timeout return "
                f"(failure_penalty < -step_penalty * max_control_steps = {timeout_return}), got "
                f"{self.failure_penalty}"
            )
        if self.position_shaping_coef < 0 or self.velocity_shaping_coef < 0:
            raise ValueError(
                "potential coefficients must be >= 0, got "
                f"({self.position_shaping_coef}, {self.velocity_shaping_coef})"
            )
        validate_obs_delay_steps(self.obs_delay_steps)
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")

    def sample_episode(self, seed: int) -> DockingEpisode:
        """Sample one episode with THIS config's start randomisation (`sample_docking_episode`)."""
        return sample_docking_episode(
            seed,
            radius_range=self.start_radius_range,
            min_separation=self.min_start_separation,
        )


def docking_config(*, obs_delay_steps: int = 0, **overrides: object) -> DockingConfig:
    """Build a `DockingConfig`, the way the trainer/evaluator ask for one.

    Args:
        obs_delay_steps: The per-run deterministic observation delay `K` in control steps
            (`0..MAX_OBS_DELAY_STEPS`, both agents).
        **overrides: Fields of the config dataclass to override (validated by the dataclass),
            e.g. `observe_partner_velocity=False` for the no-velocity observation variant.

    Returns:
        The frozen, validated config.
    """
    return DockingConfig(obs_delay_steps=obs_delay_steps, **overrides)
