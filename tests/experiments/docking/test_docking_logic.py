"""Pure logic and config of `Docking-v0`: layout, sampling, rules, reward, delay, validation.

No simulator and no torch: everything here imports the pure `callosum.experiments.docking.logic`
/ `config` modules, the same CI/macOS constraint as the coop suite's `test_coop_logic.py`.
"""

import dataclasses
import math
import random

import numpy as np
import pytest

from callosum.common.obs_delay import MAX_OBS_DELAY_STEPS, ObservationDelayBuffer
from callosum.experiments.coop_tasks import logic as coop_logic
from callosum.experiments.docking import logic
from callosum.experiments.docking.config import DockingConfig, docking_config
from callosum.experiments.docking.logic import (
    AGENT_KEYS,
    BERTH_POSITIONS,
    DOCKING_SPEC,
    N_BERTHS,
    berth_one_hot,
    berth_reached,
    build_observation,
    docking_failure,
    docking_potential,
    docking_reward,
    docking_success,
    failure_reason,
    obs_fields,
    obs_index,
    obs_size,
    partner_of,
    sample_berths,
    sample_docking_episode,
    sample_start_positions,
    validate_agent,
    validate_geometry,
    validate_partner_mode,
)

# --- observation layout -------------------------------------------------------------------


def test_observation_widths_are_13_and_19() -> None:
    """`none` has 13 fields, `oracle` appends the partner block of width 6."""
    assert obs_size("none") == 13
    assert obs_size("oracle") == 19
    assert DOCKING_SPEC.size("none") == 13
    assert DOCKING_SPEC.size("oracle") == 19
    assert len(obs_fields("oracle")) == len(obs_fields("none")) + 6


def test_hiding_the_partner_velocity_gives_11_and_17() -> None:
    """`observe_partner_velocity=False` drops exactly the 2-wide partner velocity block."""
    assert obs_size("none", observe_partner_velocity=False) == 11
    assert obs_size("oracle", observe_partner_velocity=False) == 17
    assert DOCKING_SPEC.size("none", observe_partner_velocity=False) == 11
    assert DOCKING_SPEC.size("oracle", observe_partner_velocity=False) == 17
    # The default and the explicit `True` are the original 13/19 layout.
    assert obs_size("none", observe_partner_velocity=True) == 13
    assert obs_size("oracle", observe_partner_velocity=True) == 19
    fields = obs_fields("none", observe_partner_velocity=False)
    assert fields == (
        "own_px",
        "own_py",
        "own_vx",
        "own_vy",
        "own_berth_0",
        "own_berth_1",
        "own_berth_2",
        "own_berth_3",
        "partner_px",
        "partner_py",
        "time_fraction",
    )
    assert "partner_vx" not in fields and "partner_vy" not in fields
    # The hidden block is the only difference: every other field keeps its name and order.
    assert obs_fields("none", observe_partner_velocity=False) == tuple(
        field for field in obs_fields("none") if field not in ("partner_vx", "partner_vy")
    )
    # The oracle block is appended at the shifted offset (11 + 6 = 17, not 13 + 6 = 19).
    assert obs_fields("oracle", observe_partner_velocity=False)[11:] == (
        "partner_berth_0",
        "partner_berth_1",
        "partner_berth_2",
        "partner_berth_3",
        "partner_action_0",
        "partner_action_1",
    )
    assert obs_index("none", "partner_py", observe_partner_velocity=False) == 9
    assert obs_index("none", "time_fraction", observe_partner_velocity=False) == 10
    assert obs_index("oracle", "partner_action_1", observe_partner_velocity=False) == 16
    with pytest.raises(ValueError, match="not in the"):
        obs_index("none", "partner_vx", observe_partner_velocity=False)
    with pytest.raises(ValueError, match="not in the"):
        obs_index("oracle", "partner_vy", observe_partner_velocity=False)


def test_observation_field_order_is_the_designed_one() -> None:
    """Own p, own v, own berth one-hot, partner p/v, time; oracle adds partner berth/action."""
    assert obs_fields("none") == (
        "own_px",
        "own_py",
        "own_vx",
        "own_vy",
        "own_berth_0",
        "own_berth_1",
        "own_berth_2",
        "own_berth_3",
        "partner_px",
        "partner_py",
        "partner_vx",
        "partner_vy",
        "time_fraction",
    )
    assert obs_fields("oracle")[13:] == (
        "partner_berth_0",
        "partner_berth_1",
        "partner_berth_2",
        "partner_berth_3",
        "partner_action_0",
        "partner_action_1",
    )
    # The index helper is the column map the env/analysis may rely on.
    assert obs_index("none", "own_vx") == 2
    assert obs_index("none", "partner_py") == 9
    assert obs_index("none", "time_fraction") == 12
    assert obs_index("oracle", "partner_action_1") == 18
    with pytest.raises(ValueError, match="not in the"):
        obs_index("none", "partner_berth_0")
    with pytest.raises(ValueError, match="not in the"):
        obs_index("none", "own_action_0")


def test_build_observation_places_every_block() -> None:
    """The pure reference vector carries the designed values at the designed columns."""
    values = {
        "left_p": (1.0, 2.0),
        "left_v": (0.1, -0.2),
        "left_berth": berth_one_hot(2),
        "left_action": (0.3, -0.4),
        "right_p": (-1.0, -2.0),
        "right_v": (0.5, 0.6),
        "right_berth": berth_one_hot(0),
        "right_action": (-0.7, 0.8),
        "time_fraction": 0.25,
    }
    left = build_observation(values, "left", "none")
    assert left.dtype == np.float32
    np.testing.assert_allclose(left[:4], [1.0, 2.0, 0.1, -0.2], atol=1e-6)
    np.testing.assert_allclose(left[4:8], [0.0, 0.0, 1.0, 0.0], atol=0)
    np.testing.assert_allclose(left[8:12], [-1.0, -2.0, 0.5, 0.6], atol=1e-6)
    assert left[12] == 0.25
    # The oracle vector appends only the PARTNER's berth and applied action.
    left_oracle = build_observation(values, "left", "oracle")
    np.testing.assert_allclose(left_oracle[13:17], [1.0, 0.0, 0.0, 0.0], atol=0)
    np.testing.assert_allclose(left_oracle[17:19], [-0.7, 0.8], atol=1e-6)
    # The other agent sees the mirrored roles.
    right = build_observation(values, "right", "oracle")
    np.testing.assert_allclose(right[:4], [-1.0, -2.0, 0.5, 0.6], atol=1e-6)
    np.testing.assert_allclose(right[13:17], [0.0, 0.0, 1.0, 0.0], atol=0)
    np.testing.assert_allclose(right[17:19], [0.3, -0.4], atol=1e-6)


def test_build_observation_without_the_partner_velocity() -> None:
    """The no-velocity reference has 11/17 fields and never reads the partner's `v`."""
    values = {
        "left_p": (1.0, 2.0),
        "left_v": (0.1, -0.2),
        "left_berth": berth_one_hot(2),
        "left_action": (0.3, -0.4),
        "right_p": (-1.0, -2.0),
        "right_v": (0.5, 0.6),
        "right_berth": berth_one_hot(0),
        "right_action": (-0.7, 0.8),
        "time_fraction": 0.25,
    }
    left = build_observation(values, "left", "none", observe_partner_velocity=False)
    assert left.shape == (11,)
    assert left.dtype == np.float32
    np.testing.assert_allclose(left[:4], [1.0, 2.0, 0.1, -0.2], atol=1e-6)
    np.testing.assert_allclose(left[4:8], [0.0, 0.0, 1.0, 0.0], atol=0)
    np.testing.assert_allclose(left[8:10], [-1.0, -2.0], atol=1e-6)
    assert left[10] == 0.25
    # The oracle block moves from columns 13..18 to 11..16.
    left_oracle = build_observation(values, "left", "oracle", observe_partner_velocity=False)
    assert left_oracle.shape == (17,)
    np.testing.assert_allclose(left_oracle[11:15], [1.0, 0.0, 0.0, 0.0], atol=0)
    np.testing.assert_allclose(left_oracle[15:17], [-0.7, 0.8], atol=1e-6)
    right = build_observation(values, "right", "oracle", observe_partner_velocity=False)
    np.testing.assert_allclose(right[:4], [-1.0, -2.0, 0.5, 0.6], atol=1e-6)
    np.testing.assert_allclose(right[8:10], [1.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(right[11:15], [0.0, 0.0, 1.0, 0.0], atol=0)
    np.testing.assert_allclose(right[15:17], [0.3, -0.4], atol=1e-6)
    # The partner velocity key is not looked up when the block is hidden...
    without_partner_velocity = {key: value for key, value in values.items() if key != "right_v"}
    np.testing.assert_array_equal(
        build_observation(without_partner_velocity, "left", "none", observe_partner_velocity=False),
        left,
    )
    # ...but the original layout still requires it.
    with pytest.raises(KeyError):
        build_observation(without_partner_velocity, "left", "none")


def test_berth_one_hot_and_partner_helpers_validate() -> None:
    assert berth_one_hot(0) == (1.0, 0.0, 0.0, 0.0)
    assert berth_one_hot(3) == (0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="berth index"):
        berth_one_hot(N_BERTHS)
    with pytest.raises(ValueError, match="berth index"):
        berth_one_hot(-1)
    assert partner_of("left") == "right"
    assert partner_of("right") == "left"
    with pytest.raises(ValueError, match="agent"):
        partner_of("up")
    with pytest.raises(ValueError, match="partner_mode"):
        validate_partner_mode("predicted")
    with pytest.raises(ValueError, match="agent"):
        validate_agent("holder")


# --- berth table ---------------------------------------------------------------------------


def test_berth_table_is_four_points_on_the_designed_ring() -> None:
    """The berths sit at angles `k * pi / 2` on the radius `BERTH_RADIUS` (exact axis values)."""
    assert BERTH_POSITIONS == ((0.38, 0.0), (0.0, 0.38), (-0.38, 0.0), (0.0, -0.38))
    assert len(BERTH_POSITIONS) == N_BERTHS
    for index, (x, y) in enumerate(BERTH_POSITIONS):
        assert math.hypot(x, y) == pytest.approx(logic.BERTH_RADIUS, abs=1e-12)
        # `atan2` returns (-pi, pi], so compare the angles modulo 2*pi.
        wrapped = (math.atan2(y, x) - index * math.pi / 2 + math.pi) % (2.0 * math.pi) - math.pi
        assert wrapped == pytest.approx(0.0, abs=1e-12)
    # Minimum pairwise distance: the diagonal of the square, i.e. 0.38 * sqrt(2).
    closest = math.hypot(
        BERTH_POSITIONS[0][0] - BERTH_POSITIONS[1][0],
        BERTH_POSITIONS[0][1] - BERTH_POSITIONS[1][1],
    )
    assert closest == pytest.approx(logic.BERTH_RADIUS * math.sqrt(2.0), abs=1e-12)


def test_berth_sampling_is_an_ordered_pair_of_distinct_berths() -> None:
    """Every ordered pair is reachable, the two berths differ, and the draw is seed-stable."""
    rng = random.Random(0)
    pairs = {sample_berths(rng) for _ in range(400)}
    expected = {
        (left, right) for left in range(N_BERTHS) for right in range(N_BERTHS) if left != right
    }
    assert pairs == expected
    for left, right in pairs:
        assert left != right
    episode = sample_docking_episode(7)
    assert sample_docking_episode(7) == episode
    assert episode.seed == 7
    assert episode.berths[0] != episode.berths[1]


# --- start positions -----------------------------------------------------------------------


def test_start_positions_are_on_the_ring_and_separated() -> None:
    """Each radius is in `[0.75, 1.15]` and the pair is at least 0.35 apart."""
    for seed in range(200):
        episode = sample_docking_episode(seed)
        (ax, ay), (bx, by) = episode.positions
        for x, y in episode.positions:
            assert 0.75 <= math.hypot(x, y) <= 1.15
        assert math.hypot(ax - bx, ay - by) >= 0.35
        assert episode.berths[0] != episode.berths[1]


def test_start_sampling_is_deterministic_and_seed_dependent() -> None:
    """One seed replays one episode; different seeds give different starts."""
    assert sample_docking_episode(11) == sample_docking_episode(11)
    positions = {sample_docking_episode(seed).positions for seed in range(20)}
    assert len(positions) == 20
    # The sampler draws from the caller's RNG, so the same RNG state gives the same pair.
    assert sample_start_positions(random.Random(3)) == sample_start_positions(random.Random(3))
    with pytest.raises(ValueError, match="radius_range"):
        sample_start_positions(random.Random(0), radius_range=(1.0, 0.5))
    with pytest.raises(ValueError, match="min_separation"):
        sample_start_positions(random.Random(0), min_separation=-1.0)


def test_start_sampling_respects_a_tight_separation_bounds() -> None:
    """A separation the ring can satisfy is enforced; an impossible one raises."""
    with pytest.raises(RuntimeError, match="could not sample"):
        sample_start_positions(random.Random(0), min_separation=5.0)
    (ax, ay), (bx, by) = sample_start_positions(random.Random(0), min_separation=1.5)
    assert math.hypot(ax - bx, ay - by) >= 1.5


# --- success / failure ---------------------------------------------------------------------


def test_success_needs_both_ships_parked_at_their_own_berth() -> None:
    """The team success conjunction: position AND velocity tolerance, both ships, inclusive."""
    left_berth = BERTH_POSITIONS[0]
    right_berth = BERTH_POSITIONS[1]
    kwargs = {
        "left_position": left_berth,
        "left_velocity": (0.0, 0.0),
        "right_position": right_berth,
        "right_velocity": (0.0, 0.0),
        "left_berth": left_berth,
        "right_berth": right_berth,
    }
    assert docking_success(**kwargs)
    # Exactly at the tolerance is still a success (the design's `<=`).
    assert docking_success(**(kwargs | {"left_position": (left_berth[0] + 0.05, left_berth[1])}))
    assert berth_reached(
        (0.0, 0.0), (0.05, 0.0), (0.05, 0.0), position_tolerance=0.05, velocity_tolerance=0.05
    )
    # Just past either tolerance is not.
    assert not docking_success(
        **(kwargs | {"left_position": (left_berth[0] + 0.0501, left_berth[1])})
    )
    assert not docking_success(**(kwargs | {"right_velocity": (0.0501, 0.0)}))
    # One ship alone never succeeds (the task is a conjunction, not an OR).
    assert not docking_success(
        **(kwargs | {"right_position": (0.0, -1.0), "right_velocity": (0.5, 0.0)})
    )
    # The wrong berth is not a success even at zero distance.
    assert not docking_success(**(kwargs | {"right_berth": left_berth}))
    with pytest.raises(ValueError, match="tolerances"):
        berth_reached((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), position_tolerance=-1.0)


def test_failure_rules_use_the_designs_strict_bounds() -> None:
    """Collision `< 0.12`, station `< 0.25`, arena `> 1.5`; the exact bounds are safe."""
    safe = {"left_position": (0.9, 0.0), "right_position": (0.0, 0.9)}
    assert failure_reason(**safe) is None
    assert not docking_failure(**safe)
    # Collision: strictly below the distance (0.119 fails, 0.12 does not).
    assert failure_reason(left_position=(0.9, 0.0), right_position=(1.019, 0.0)) == "collision"
    # Exactly at the collision distance is safe (and far from the station and the arena wall).
    assert failure_reason(left_position=(0.9, 0.0), right_position=(1.02, 0.0)) is None
    # Station: the disk is entered strictly below the radius.
    assert failure_reason(left_position=(0.2499, 0.0), right_position=(0.0, 0.9)) == "station"
    assert failure_reason(left_position=(0.25, 0.0), right_position=(0.0, 0.9)) is None
    # Arena: leaving is strictly beyond the radius.
    assert failure_reason(left_position=(0.0, 1.5001), right_position=(0.9, 0.0)) == "arena"
    assert failure_reason(left_position=(0.0, 1.5), right_position=(0.9, 0.0)) is None
    # Priority for the diagnostics: collision, then station, then arena.
    assert failure_reason(left_position=(0.05, 0.0), right_position=(0.1, 0.0)) == ("collision")
    with pytest.raises(ValueError, match="failure bounds"):
        failure_reason(left_position=(1.0, 0.0), right_position=(0.0, 1.0), arena_radius=0.0)


# --- reward / potential -------------------------------------------------------------------


def test_potential_is_the_designed_negative_distance_and_speed_form() -> None:
    """`phi = -0.5 * (d_a + d_b) - 0.05 * (|v_a| + |v_b|)`, checked against hand values."""
    parked = docking_potential(
        left_position=(0.38, 0.0),
        left_velocity=(0.0, 0.0),
        right_position=(0.0, 0.38),
        right_velocity=(0.0, 0.0),
        left_berth=(0.38, 0.0),
        right_berth=(0.0, 0.38),
    )
    assert parked == pytest.approx(0.0)
    phi = docking_potential(
        left_position=(0.0, 0.0),
        left_velocity=(0.1, 0.0),
        right_position=(0.5, 0.0),
        right_velocity=(0.0, -0.2),
        left_berth=(0.38, 0.0),
        right_berth=(0.0, 0.38),
    )
    expected = -0.5 * (0.38 + math.hypot(0.5, -0.38)) - 0.05 * 0.3
    assert phi == pytest.approx(expected)
    # Closer/faster states have higher potentials.
    far = docking_potential(
        left_position=(1.0, 0.0),
        left_velocity=(0.5, 0.0),
        right_position=(0.0, 1.0),
        right_velocity=(0.0, 0.0),
        left_berth=(0.38, 0.0),
        right_berth=(0.0, 0.38),
    )
    assert parked > far
    with pytest.raises(ValueError, match="potential coefficients"):
        docking_potential(
            left_position=(0.0, 0.0),
            left_velocity=(0.0, 0.0),
            right_position=(0.0, 0.0),
            right_velocity=(0.0, 0.0),
            left_berth=(0.0, 0.0),
            right_berth=(0.0, 0.0),
            position_coef=-1.0,
        )


def test_reward_rules_and_failure_priority() -> None:
    """`+2` success, `-2` failure, `-0.001 + dphi` otherwise; failure wins on a tie."""
    assert docking_reward(succeeded=True) == 2.0
    assert docking_reward(succeeded=False, failed=True) == -2.0
    # Failure wins even when the state also satisfies the success rule.
    assert docking_reward(succeeded=True, failed=True) == -2.0
    assert docking_reward(succeeded=False) == pytest.approx(-0.001)
    assert docking_reward(
        succeeded=False, potential_now=-0.5, potential_prev=-0.6
    ) == pytest.approx(-0.001 + 0.1)
    # No shaping on the terminal steps: the potential delta is ignored there.
    assert docking_reward(succeeded=True, potential_now=0.0, potential_prev=-5.0) == 2.0
    assert (
        docking_reward(succeeded=False, failed=True, potential_now=0.0, potential_prev=-5.0) == -2.0
    )
    with pytest.raises(ValueError, match="step_penalty"):
        docking_reward(succeeded=False, step_penalty=-1.0)


# --- geometry validation (config-independent) ----------------------------------------------


def test_geometry_validation_rejects_unwinnable_worlds() -> None:
    """The station/berth/arena consistency rules are checked in one pure function."""
    good = {
        "station_radius": 0.25,
        "berth_radius": 0.38,
        "arena_radius": 1.5,
        "position_tolerance": 0.05,
        "collision_distance": 0.12,
    }
    validate_geometry(**good)
    with pytest.raises(ValueError, match="outside the station"):
        validate_geometry(**(good | {"berth_radius": 0.28}))
    with pytest.raises(ValueError, match="inside the arena"):
        validate_geometry(**(good | {"arena_radius": 0.42}))
    with pytest.raises(ValueError, match="not be in collision"):
        validate_geometry(**(good | {"collision_distance": 0.6}))
    with pytest.raises(ValueError, match="must be > 0"):
        validate_geometry(**(good | {"station_radius": 0.0}))


# --- config --------------------------------------------------------------------------------


def test_config_defaults_match_the_task_design() -> None:
    """The dataclass defaults are the design's fixed numbers; `control_dt` is `dt`."""
    cfg = DockingConfig()
    assert cfg.task == "docking"
    assert cfg.dt == 0.05
    assert cfg.control_dt == cfg.dt
    assert cfg.max_control_steps == 120
    assert cfg.thrust == 1.0
    assert (cfg.station_radius, cfg.berth_radius, cfg.arena_radius) == (0.25, 0.38, 1.5)
    assert (cfg.position_tolerance, cfg.velocity_tolerance) == (0.05, 0.05)
    assert cfg.collision_distance == 0.12
    assert (cfg.success_bonus, cfg.failure_penalty, cfg.step_penalty) == (2.0, -2.0, 0.001)
    assert cfg.start_radius_range == (0.75, 1.15)
    assert cfg.min_start_separation == 0.35
    assert (cfg.position_shaping_coef, cfg.velocity_shaping_coef) == (0.5, 0.05)
    assert cfg.obs_delay_steps == 0
    assert cfg.observe_partner_velocity is True
    assert cfg.seed == 0
    # The frozen dataclass cannot be mutated after validation.
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.dt = 0.1  # type: ignore[misc]


def test_config_helper_forwards_the_delay_and_overrides() -> None:
    """`docking_config` is the one constructor the trainer/evaluator use."""
    cfg = docking_config()
    assert isinstance(cfg, DockingConfig)
    assert cfg.obs_delay_steps == 0
    assert docking_config(obs_delay_steps=3).obs_delay_steps == 3
    short = docking_config(max_control_steps=10)
    assert short.max_control_steps == 10 and short.obs_delay_steps == 0
    assert docking_config(observe_partner_velocity=False).observe_partner_velocity is False
    with pytest.raises(ValueError, match="obs_delay_steps"):
        docking_config(obs_delay_steps=MAX_OBS_DELAY_STEPS + 1)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"task": "toss"}, "task must be 'docking'"),
        ({"dt": 0.0}, "dt must be"),
        ({"dt": -0.05}, "dt must be"),
        ({"max_control_steps": 0}, "max_control_steps"),
        ({"thrust": 0.0}, "thrust must be"),
        ({"station_radius": 0.0}, "must be > 0"),
        ({"berth_radius": 0.28}, "outside the station"),
        ({"arena_radius": 0.42}, "inside the arena"),
        ({"collision_distance": 0.6}, "not be in collision"),
        ({"velocity_tolerance": 0.0}, "velocity_tolerance"),
        ({"start_radius_range": (0.2, 1.0)}, "start_radius_range"),
        ({"start_radius_range": (1.0, 0.8)}, "start_radius_range"),
        ({"start_radius_range": (0.75, 1.6)}, "start_radius_range"),
        ({"min_start_separation": 0.05}, "min_start_separation"),
        ({"success_bonus": 0.0}, "success_bonus"),
        ({"step_penalty": -0.001}, "step_penalty"),
        ({"failure_penalty": 0.0}, "failure_penalty"),
        ({"failure_penalty": -0.05}, "strictly worse"),
        ({"position_shaping_coef": -1.0}, "potential coefficients"),
        ({"velocity_shaping_coef": -1.0}, "potential coefficients"),
        ({"obs_delay_steps": MAX_OBS_DELAY_STEPS + 1}, "obs_delay_steps"),
        ({"obs_delay_steps": -1}, "obs_delay_steps"),
        ({"seed": -1}, "seed must be"),
    ],
)
def test_config_rejects_invalid_values(overrides: dict, match: str) -> None:
    """Every out-of-domain field fails at construction, before any episode is sampled."""
    values = {
        field.name: getattr(DockingConfig(), field.name)
        for field in DockingConfig.__dataclass_fields__.values()
    }
    values.update(overrides)
    with pytest.raises(ValueError, match=match):
        DockingConfig(**values)


def test_config_samples_its_own_episodes() -> None:
    """`DockingConfig.sample_episode` uses the config's start randomisation."""
    cfg = docking_config(start_radius_range=(0.8, 0.9))
    episode = cfg.sample_episode(5)
    for x, y in episode.positions:
        assert 0.8 <= math.hypot(x, y) <= 0.9
    assert cfg.sample_episode(5) == episode


# --- observation delay (shared with the coop suite) ---------------------------------------


def test_the_delay_buffer_is_the_shared_suite_implementation() -> None:
    """`coop_tasks.logic` re-exports the very objects moved to `callosum.common.obs_delay`."""
    assert coop_logic.ObservationDelayBuffer is ObservationDelayBuffer
    assert coop_logic.MAX_OBS_DELAY_STEPS == MAX_OBS_DELAY_STEPS
    assert coop_logic.validate_obs_delay_steps(3) == 3
    with pytest.raises(ValueError, match="obs_delay_steps"):
        coop_logic.validate_obs_delay_steps(MAX_OBS_DELAY_STEPS + 1)


def _delay_obs(value: float, width: int = 13) -> dict[str, np.ndarray]:
    """A two-agent observation dict whose vectors are filled with one value."""
    return {key: np.full(width, value, dtype=np.float32) for key in AGENT_KEYS}


def _delay_batch(values: list[float], width: int = 13) -> dict[str, np.ndarray]:
    """A batched two-agent observation: row `i` is filled with `values[i]`."""
    return {
        key: np.repeat(np.asarray(values, dtype=np.float32)[:, None], width, axis=1)
        for key in AGENT_KEYS
    }


def test_delay_buffer_returns_the_k_back_observation_for_docking_widths() -> None:
    """The pure ring keeps the docking 13-wide layout and the K-step semantic."""
    buffer = ObservationDelayBuffer(2)
    initial = _delay_obs(0.0)
    buffer.reset(initial)
    stream = [_delay_obs(float(step)) for step in range(1, 7)]
    for index, observation in enumerate(stream):
        delayed = buffer.push(observation)
        expected = initial if index < 2 else stream[index - 2]
        for key in AGENT_KEYS:
            np.testing.assert_array_equal(delayed[key], expected[key])
    assert buffer.delay_steps == 2
    assert ObservationDelayBuffer(0).delay_steps == 0


def test_delay_buffer_refill_replaces_only_the_batch_rows() -> None:
    """The auto-reset hook of a batched env resets the finished worlds' whole history."""
    buffer = ObservationDelayBuffer(1)
    buffer.reset(_delay_batch([0.0, 1.0, 2.0]))
    # K=1 warm-up: the first push returns the initial observation of every row.
    warm = buffer.push(_delay_batch([10.0, 11.0, 12.0]))
    for row, expected in enumerate((0.0, 1.0, 2.0)):
        np.testing.assert_array_equal(warm["left"][row], np.full(13, expected, np.float32))
    # World 1 auto-resets at the end of this step: its history becomes the fresh observation.
    buffer.refill(np.array([False, True, False]), _delay_batch([99.0, 99.0, 99.0]))
    delayed = buffer.push(_delay_batch([20.0, 21.0, 22.0]))
    for key in AGENT_KEYS:
        # K=1: rows 0/2 return their previous observation, row 1 its fresh initial one.
        np.testing.assert_array_equal(delayed[key][0], np.full(13, 10.0, np.float32))
        np.testing.assert_array_equal(delayed[key][1], np.full(13, 99.0, np.float32))
        np.testing.assert_array_equal(delayed[key][2], np.full(13, 12.0, np.float32))
    # `refill` needs the batched (num_envs, width) layout the env's rings use.
    single = ObservationDelayBuffer(1)
    single.reset(_delay_obs(0.0))
    with pytest.raises(ValueError, match="batched observation"):
        single.refill(np.array([0]), _delay_obs(1.0))
    batched = ObservationDelayBuffer(1)
    batched.reset(_delay_batch([0.0, 1.0]))
    with pytest.raises(ValueError, match="shape"):
        batched.refill(np.array([0]), _delay_batch([1.0]))
    with pytest.raises(RuntimeError, match="reset"):
        ObservationDelayBuffer(1).refill(np.array([0]), _delay_batch([1.0]))
