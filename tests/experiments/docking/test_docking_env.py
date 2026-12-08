"""Batched `Docking-v0` env (pure torch): shapes, determinism, rules, delay, winnability.

The env is pure torch, so these tests run on the CPU (the pod runs the same code on CUDA). They
do not train: they step the analytic env directly, place the ships through the documented
`set_world_state` test hook to reach the terminal rules, and drive a scripted "fly to the berth
and brake" controller to show the task is winnable.
"""

import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from callosum.common.obs_delay import ObservationDelayBuffer
from callosum.experiments.docking.config import docking_config
from callosum.experiments.docking.env import DockingBatchGPU, DockingStep
from callosum.experiments.docking.logic import (
    AGENT_KEYS,
    BERTH_POSITIONS,
    berth_one_hot,
    build_observation,
    obs_size,
)

_BERTH_TENSOR = torch.tensor(BERTH_POSITIONS, dtype=torch.float32)


def _env(
    num_envs: int = 2, partner_mode: str = "none", seed: int = 0, **overrides
) -> DockingBatchGPU:
    """A CPU docking env of `num_envs` worlds with the overridden config fields."""
    return DockingBatchGPU(
        num_envs,
        partner_mode=partner_mode,
        config=docking_config(**overrides),
        seed=seed,
        device="cpu",
    )


def _zeros(env: DockingBatchGPU) -> dict[str, torch.Tensor]:
    """A zero-thrust command batch for both agents (keeps the ships still)."""
    return {
        key: torch.zeros((env.num_envs, env.action_dim), dtype=torch.float32) for key in AGENT_KEYS
    }


def _scripted_actions(
    obs: dict[str, torch.Tensor], config, berths: torch.Tensor = _BERTH_TENSOR
) -> dict[str, torch.Tensor]:
    """A hand-written "orbit around the station, then brake into the berth" controller.

    It is what a policy could do with the `none` observation only: own `p`/`v`, own berth
    one-hot (decoded through `berths`), and the partner's `p`/`v` (used for a small collision
    repulsion). The ships first travel along the ring of the current radius (which stays
    outside the station disk), then fly straight at the berth with a braking speed profile
    `sqrt(2 * a_brake * d)`, so the whole approach is a physical, reachable trajectory.

    Args:
        obs: The env's per-agent observation batch.
        config: The `DockingConfig` (tolerances/limits are not needed, only defaults are read).
        berths: `(4, 2)` table the one-hot decodes into.

    Returns:
        The per-agent `(num_envs, 2)` thrust commands in `[-1, 1]`.
    """
    del config  # the controller's gains are fixed; it only needs the observation layout
    eps = 1e-8
    actions: dict[str, torch.Tensor] = {}
    for role in AGENT_KEYS:
        partner = AGENT_KEYS[1 - AGENT_KEYS.index(role)]
        o = obs[role]
        position = o[:, 0:2]
        velocity = o[:, 2:4]
        partner_position = obs[partner][:, 0:2]
        berth = o[:, 4:8] @ berths
        radius = position.norm(dim=1, keepdim=True).clamp_min(eps)
        radial = position / radius
        berth_angle = torch.atan2(berth[:, 1], berth[:, 0]).unsqueeze(1)
        ship_angle = torch.atan2(position[:, 1], position[:, 0]).unsqueeze(1)
        angle_error = torch.atan2(
            torch.sin(berth_angle - ship_angle), torch.cos(berth_angle - ship_angle)
        )
        error_abs = angle_error.abs()
        # Travel along the ring while the berth is far in angle, then head straight for it.
        orbit_radius = torch.clamp(radius, 0.6, 1.0)
        blocked = error_abs > 0.25
        to_goal = berth - position
        goal_distance = to_goal.norm(dim=1, keepdim=True).clamp_min(eps)
        path_left = torch.where(blocked, orbit_radius * error_abs, goal_distance)
        speed = torch.clamp(torch.sqrt(2.0 * 0.6 * (path_left - 0.01).clamp_min(0.0)), max=1.3)
        tangent = torch.stack((-radial[:, 1], radial[:, 0]), dim=1) * torch.sign(angle_error)
        radial_hold = 2.0 * (orbit_radius - radius) * radial
        orbit_dir = torch.nn.functional.normalize(tangent + radial_hold, dim=1)
        orbit_velocity = orbit_dir * speed
        approach_velocity = to_goal / goal_distance * speed
        target_velocity = torch.where(blocked, orbit_velocity, approach_velocity)
        # A light collision repulsion keeps the two paths from crossing at speed.
        separation_vector = position - partner_position
        separation = separation_vector.norm(dim=1, keepdim=True).clamp_min(eps)
        repulsion = 3.0 * (0.45 - separation).clamp_min(0.0) * separation_vector / separation
        actions[role] = torch.clamp(8.0 * (target_velocity + repulsion - velocity), -1.0, 1.0)
    return actions


# --- contract ------------------------------------------------------------------------------


def test_reset_shapes_and_attributes() -> None:
    """Both observation modes have the designed width, dtype and per-agent dict shape."""
    env = _env(3)
    assert env.torch_io is True
    assert (env.num_envs, env.obs_dim, env.action_dim) == (3, obs_size("none"), 2)
    assert env.partner_mode == "none"
    assert env.device == "cpu"
    assert env.config.task == "docking"
    obs = env.reset(seed=5)
    assert set(obs) == set(AGENT_KEYS)
    for key in AGENT_KEYS:
        assert obs[key].shape == (3, 13)
        assert obs[key].dtype == torch.float32
    oracle = _env(2, partner_mode="oracle")
    oracle_obs = oracle.reset()
    assert oracle.obs_dim == obs_size("oracle") == 19
    assert oracle_obs["left"].shape == (2, 19)
    with pytest.raises(ValueError, match="partner_mode"):
        _env(1, partner_mode="predicted")
    with pytest.raises(ValueError, match="num_envs"):
        DockingBatchGPU(0)
    with pytest.raises(ValueError, match="only accepts a DockingConfig"):
        DockingBatchGPU(1, config=types.SimpleNamespace(task="toss"))


def test_observation_matches_the_pure_reference_layout() -> None:
    """The env's tensor observation equals `logic.build_observation` block for block."""

    def reference(role: str, row: int) -> np.ndarray:
        state = env.state()
        values = {f"{agent}_p": state["positions"][agent][row].tolist() for agent in AGENT_KEYS}
        for agent in AGENT_KEYS:
            values[f"{agent}_v"] = state["velocities"][agent][row].tolist()
            values[f"{agent}_berth"] = berth_one_hot(int(state["berths"][agent][row]))
            values[f"{agent}_action"] = applied[agent][row].tolist()
        values["time_fraction"] = float(state["steps"][row]) / env.config.max_control_steps
        return build_observation(values, role, env.partner_mode)

    env = _env(2, partner_mode="oracle", seed=4)
    reset_obs = env.reset(seed=4)
    applied = {key: torch.zeros((2, 2)) for key in AGENT_KEYS}  # no action before the first step
    for row in range(2):
        for role in AGENT_KEYS:
            np.testing.assert_allclose(
                reset_obs[role][row].numpy(), reference(role, row), atol=1e-6
            )
    # One step with known commands: the applied-action block and the time fraction move.
    commands = {
        "left": torch.tensor([[0.5, -0.25], [0.1, 0.2]]),
        "right": torch.tensor([[-0.3, 0.4], [0.0, -0.5]]),
    }
    result = env.step(commands)
    applied = commands
    for row in range(2):
        for role in AGENT_KEYS:
            np.testing.assert_allclose(
                result.obs[role][row].numpy(), reference(role, row), atol=1e-6
            )
    # The oracle vector really contains the partner's berth and applied action.
    left_row = result.obs["left"][0]
    np.testing.assert_allclose(
        left_row[13:17].numpy(),
        np.asarray(berth_one_hot(int(env.state()["berths"]["right"][0])), dtype=np.float32),
        atol=0,
    )
    np.testing.assert_allclose(left_row[17:19].numpy(), commands["right"][0].numpy(), atol=0)


@pytest.mark.parametrize("observe_partner_velocity", [True, False])
@pytest.mark.parametrize("partner_mode", ["none", "oracle"])
def test_observation_matches_the_pure_reference_for_both_velocity_variants(
    partner_mode: str, observe_partner_velocity: bool
) -> None:
    """The env tensor equals `logic.build_observation` under the same velocity switch."""
    env = _env(
        2,
        partner_mode=partner_mode,
        seed=7,
        observe_partner_velocity=observe_partner_velocity,
    )

    def reference(role: str, row: int, applied: dict[str, torch.Tensor]) -> np.ndarray:
        state = env.state()
        values = {f"{agent}_p": state["positions"][agent][row].tolist() for agent in AGENT_KEYS}
        for agent in AGENT_KEYS:
            values[f"{agent}_v"] = state["velocities"][agent][row].tolist()
            values[f"{agent}_berth"] = berth_one_hot(int(state["berths"][agent][row]))
            values[f"{agent}_action"] = applied[agent][row].tolist()
        values["time_fraction"] = float(state["steps"][row]) / env.config.max_control_steps
        return build_observation(
            values,
            role,
            env.partner_mode,
            observe_partner_velocity=env.config.observe_partner_velocity,
        )

    reset_obs = env.reset(seed=7)
    assert reset_obs["left"].shape == (2, env.obs_dim)
    applied = {key: torch.zeros((2, 2)) for key in AGENT_KEYS}  # no action before the first step
    for row in range(2):
        for role in AGENT_KEYS:
            np.testing.assert_allclose(
                reset_obs[role][row].numpy(), reference(role, row, applied), atol=1e-6
            )
    commands = {
        "left": torch.tensor([[0.5, -0.25], [0.1, 0.2]]),
        "right": torch.tensor([[-0.3, 0.4], [0.0, -0.5]]),
    }
    result = env.step(commands)
    for row in range(2):
        for role in AGENT_KEYS:
            np.testing.assert_allclose(
                result.obs[role][row].numpy(), reference(role, row, commands), atol=1e-6
            )
    env.close()


def test_no_velocity_observation_ignores_the_partner_velocity() -> None:
    """Changing ONLY the partner velocity moves no column when its block is hidden."""
    positions = {"left": torch.tensor([[0.9, 0.0]]), "right": torch.tensor([[0.0, 0.9]])}
    moved_velocity = torch.tensor([[0.7, -0.2]])

    def observations(
        observe_partner_velocity: bool, partner_velocity: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        # The private assembly is the only way to read the observation of a placed state
        # without stepping (a step would move the positions by `dt * v`).
        env = _env(1, seed=3, observe_partner_velocity=observe_partner_velocity)
        env.reset(seed=3)
        env.set_world_state(positions, {"left": torch.zeros(1, 2), "right": partner_velocity})
        result = env._build_observations()
        env.close()
        return result

    hidden_still = observations(False, torch.zeros(1, 2))
    hidden_moved = observations(False, moved_velocity)
    # Only the LEFT agent observes the moved ship as its partner: the right agent's own
    # velocity block always contains its own motion, so it is not a leak.
    assert torch.equal(hidden_still["left"], hidden_moved["left"])
    # The original layout does see the difference (the leak the variant removes).
    visible_still = observations(True, torch.zeros(1, 2))
    visible_moved = observations(True, moved_velocity)
    assert not torch.equal(visible_still["left"], visible_moved["left"])


@pytest.mark.parametrize("partner_mode", ["none", "oracle"])
def test_no_velocity_layout_widths(partner_mode: str) -> None:
    """The config flag shrinks both layouts by exactly the 2-wide partner velocity block."""
    env = _env(2, partner_mode=partner_mode, observe_partner_velocity=False)
    assert env.obs_dim == obs_size(partner_mode, observe_partner_velocity=False)
    assert (
        env.obs_dim
        == {  # 13/19 -> 11/17
            "none": 11,
            "oracle": 17,
        }[partner_mode]
    )
    observed = env.reset(seed=1)
    for key in AGENT_KEYS:
        assert observed[key].shape == (2, env.obs_dim)
        assert observed[key].dtype == torch.float32
    env.close()


def test_same_seed_replays_the_same_episodes() -> None:
    """Two instances of the same seed/config produce identical observations and states."""
    first = _env(3, seed=11)
    second = _env(3, seed=11)
    obs_a = first.reset(seed=11)
    obs_b = second.reset(seed=11)
    for key in AGENT_KEYS:
        assert torch.equal(obs_a[key], obs_b[key])
    actions = {key: torch.full((3, 2), 0.25) for key in AGENT_KEYS}
    for _step in range(5):
        result_a = first.step(actions)
        result_b = second.step(actions)
        for key in AGENT_KEYS:
            assert torch.equal(result_a.obs[key], result_b.obs[key])
        assert torch.equal(result_a.reward, result_b.reward)
        assert torch.equal(result_a.terminated, result_b.terminated)
    for name in ("positions", "velocities"):
        for role in AGENT_KEYS:
            assert torch.equal(first.state()[name][role], second.state()[name][role])
    # A different base seed starts a different episode.
    other = _env(3, seed=12).reset(seed=12)
    assert not torch.equal(obs_a["left"], other["left"])
    # `reset(seed)` is a replay: the same explicit seed gives the same first observation.
    assert torch.equal(first.reset(seed=11)["left"], obs_a["left"])


def test_auto_reset_refills_the_episode_with_a_fresh_randomisation() -> None:
    """The time limit truncates, the episode statistics are reported, and a new episode starts."""
    env = _env(2, max_control_steps=4, seed=0)
    env.reset(seed=0)
    initial_positions = {role: env.state()["positions"][role].clone() for role in AGENT_KEYS}
    result: DockingStep | None = None
    for _step in range(4):
        result = env.step(_zeros(env))
    assert result is not None
    assert bool(result.truncated.all())
    assert not bool(result.terminated.any())
    assert result.finished_lengths == [4, 4]
    assert result.finished_successes == [False, False]
    assert result.finished_angles == [0.0, 0.0]
    # The zero-thrust ships only pay the step cost (`phi` is unchanged, so no shaping).
    assert result.finished_returns == pytest.approx([-0.004, -0.004])
    assert [info["failure_reason"] for info in result.finished_infos] == ["", ""]
    # `final_obs` is the truncated episode's last observation; the returned obs is the new one.
    assert float(result.final_obs["left"][0, 12]) == pytest.approx(1.0)
    assert float(result.obs["left"][0, 12]) == pytest.approx(0.0)
    assert float(env.state()["steps"][0]) == 0.0
    assert not torch.equal(env.state()["positions"]["left"], initial_positions["left"])
    # An auto-reset continues the wrapper's seed stream: the next episodes are new ones.
    assert result.finished_infos[0]["time"] == pytest.approx(
        env.config.max_control_steps * env.config.dt
    )


@pytest.mark.parametrize(
    "left, right, reason",
    [
        ((0.8, 0.0), (0.8, 0.05), "collision"),
        ((0.2, 0.0), (0.8, 0.0), "station"),
        ((1.6, 0.0), (0.8, 0.0), "arena"),
    ],
)
def test_failure_rules_terminate_with_the_failure_penalty(
    left: tuple[float, float], right: tuple[float, float], reason: str
) -> None:
    """A placed collision/station hit/arena exit is a terminal failure paying `-2`."""
    env = _env(1, max_control_steps=10, seed=0)
    env.reset(seed=0)
    env.set_world_state(
        {
            "left": torch.tensor([left], dtype=torch.float32),
            "right": torch.tensor([right], dtype=torch.float32),
        }
    )
    result = env.step(_zeros(env))
    assert bool(result.terminated[0])
    assert not bool(result.truncated[0])
    assert result.reward[0].item() == pytest.approx(-2.0, abs=1e-6)
    assert result.finished_successes == [False]
    info = result.finished_infos[0]
    assert info["success"] is False
    assert info["failure_reason"] == reason
    # The world auto-reset: the returned observation is the new episode's initial one.
    assert float(result.obs["left"][0, 12]) == pytest.approx(0.0)
    assert float(result.final_obs["left"][0, 12]) == pytest.approx(1 / env.config.max_control_steps)


def test_success_rule_terminates_with_the_success_bonus() -> None:
    """Both ships parked exactly at their own berth on one step is a terminal success."""
    env = _env(1, max_control_steps=10, seed=0)
    env.reset(seed=0)
    berths = env.state()["berths"]
    left_berth = BERTH_POSITIONS[int(berths["left"][0])]
    right_berth = BERTH_POSITIONS[int(berths["right"][0])]
    env.set_world_state(
        {
            "left": torch.tensor([left_berth], dtype=torch.float32),
            "right": torch.tensor([right_berth], dtype=torch.float32),
        }
    )
    result = env.step(_zeros(env))
    assert bool(result.terminated[0])
    assert not bool(result.truncated[0])
    assert result.reward[0].item() == pytest.approx(2.0, abs=1e-6)
    assert result.finished_successes == [True]
    info = result.finished_infos[0]
    assert info["success"] is True
    assert info["left_distance"] == pytest.approx(0.0, abs=1e-6)
    assert info["right_distance"] == pytest.approx(0.0, abs=1e-6)
    assert info["left_speed"] == pytest.approx(0.0, abs=1e-6)
    assert info["failure_reason"] == ""


def test_oracle_block_is_the_partner_berth_and_applied_action() -> None:
    """The privileged block changes with the PARTNER berth, and `none` never sees it."""
    none_a = _env(2, seed=3)
    none_b = _env(2, seed=3)
    none_a.reset(seed=3)
    none_b.reset(seed=3)
    # Move the partner's berth by one in the second env (the `state()` views are writable).
    partner_berths = none_b.state()["berths"]["right"]
    partner_berths[:] = (partner_berths + 1) % 4
    result_a = none_a.step(_zeros(none_a))
    result_b = none_b.step(_zeros(none_b))
    # Under `none` the observing agent's vector cannot change (no leakage).
    assert torch.equal(result_a.obs["left"], result_b.obs["left"])

    oracle_a = _env(2, partner_mode="oracle", seed=3)
    oracle_b = _env(2, partner_mode="oracle", seed=3)
    oracle_a.reset(seed=3)
    oracle_b.reset(seed=3)
    oracle_b.state()["berths"]["right"][:] = (oracle_b.state()["berths"]["right"] + 1) % 4
    out_a = oracle_a.step(_zeros(oracle_a))
    out_b = oracle_b.step(_zeros(oracle_b))
    assert not torch.equal(out_a.obs["left"], out_b.obs["left"])
    assert torch.equal(out_a.obs["left"][:, :13], out_b.obs["left"][:, :13])
    for row in range(2):
        expected_new = berth_one_hot(int(oracle_b.state()["berths"]["right"][row]))
        np.testing.assert_allclose(
            out_b.obs["left"][row, 13:17].numpy(), np.asarray(expected_new, np.float32), atol=0
        )


def test_scripted_controller_wins_the_task() -> None:
    """A hand-written orbit-and-brake controller reaches success on most episodes."""
    episodes = 32
    env = _env(episodes, seed=0)
    config = env.config
    obs = env.reset(seed=0)
    finished = torch.zeros(episodes, dtype=torch.bool)
    success = torch.zeros(episodes, dtype=torch.bool)
    for _step in range(config.max_control_steps):
        result = env.step(_scripted_actions(obs, config))
        obs = result.obs
        done_rows = (result.terminated | result.truncated).nonzero(as_tuple=False).flatten()
        for position, row in enumerate(done_rows.tolist()):
            if not finished[row]:
                finished[row] = True
                success[row] = bool(result.finished_successes[position])
        if bool(finished.all()):
            break
    env.close()
    assert bool(finished.all()), "the scripted controller did not finish every episode"
    rate = float(success.float().mean())
    assert rate >= 0.5, f"the scripted controller only won {rate:.2f} of the episodes"
    print(f"scripted controller: {int(success.sum())}/{episodes} = {rate:.3f} success")


def test_observation_delay_matches_the_shared_pure_buffer() -> None:
    """`K=2` lags the policy stream exactly like `callosum.common.obs_delay` (incl. resets)."""
    num_envs = 3
    delay = 2
    max_control_steps = 8
    env_fast = _env(num_envs, max_control_steps=max_control_steps, seed=0)
    env_slow = _env(num_envs, max_control_steps=max_control_steps, obs_delay_steps=delay, seed=0)
    reset_obs = env_fast.reset(seed=0)
    delayed_obs = env_slow.reset(seed=0)
    for key in AGENT_KEYS:
        assert torch.equal(reset_obs[key], delayed_obs[key])  # the initial obs is undelayed
    reference = ObservationDelayBuffer(delay)
    reference.reset({key: reset_obs[key].numpy() for key in AGENT_KEYS})
    # The UNDELAYED policy-input stream: the reset observation, then each step's observation.
    stream: list[dict[str, torch.Tensor]] = [{key: reset_obs[key].clone() for key in AGENT_KEYS}]
    for step in range(max_control_steps + 2):
        result_fast = env_fast.step(_zeros(env_fast))
        result_slow = env_slow.step(_zeros(env_slow))
        # The pure reference gets the env's post-step observation: `final_obs` holds it for
        # EVERY row (for a world that finished on this step it is the terminal observation).
        pushed = {key: result_fast.final_obs[key].numpy() for key in AGENT_KEYS}
        expected = reference.push(pushed)
        done = (result_fast.terminated | result_fast.truncated).nonzero(as_tuple=False).flatten()
        fresh = {key: result_fast.obs[key].numpy() for key in AGENT_KEYS}
        if int(done.numel()) > 0:
            mask = np.zeros(num_envs, dtype=bool)
            mask[done.numpy()] = True
            for key in AGENT_KEYS:
                expected[key] = expected[key].copy()
                expected[key][mask] = fresh[key][mask]
            reference.refill(mask, fresh)
        for key in AGENT_KEYS:
            np.testing.assert_allclose(
                result_slow.obs[key].numpy(), expected[key], atol=0, err_msg=f"step {step}"
            )
        # Inside the FIRST episode the K=2 stream is the undelayed stream shifted by two steps
        # (the warm-up returns the initial observation); after the auto-reset only the pure
        # buffer comparison above applies, because the ring was refilled for the new episode.
        if int(done.numel()) == 0 and step < max_control_steps - 1:
            # `stream[0]` is the reset observation and `stream[j]` the observation assembled on
            # step index `j - 1`, so the `K`-back input at step `k` is `stream[k - K + 1]`.
            shifted = stream[max(step - delay + 1, 0)]
            for key in AGENT_KEYS:
                assert torch.equal(result_slow.obs[key], shifted[key]), f"step {step}"
        stream.append({key: result_fast.obs[key].clone() for key in AGENT_KEYS})


def test_action_and_state_validation() -> None:
    """The env validates the action dict, the state hook and the reset/step order."""
    env = _env(2)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(_zeros(env))
    env.reset()
    with pytest.raises(ValueError, match="action keys"):
        env.step({"left": torch.zeros(2, 2)})
    with pytest.raises(ValueError, match="shape"):
        env.step({"left": torch.zeros(2, 3), "right": torch.zeros(2, 2)})
    with pytest.raises(TypeError, match="dict"):
        env.step([torch.zeros(2, 2)] * 2)
    # numpy commands are accepted and clipped into the action box.
    result = env.step({"left": np.full((2, 2), 5.0), "right": np.zeros((2, 2))})
    assert result.obs["left"].shape == (2, 13)
    with pytest.raises(ValueError, match="positions keys"):
        env.set_world_state({"left": torch.zeros(2, 2)})
    with pytest.raises(ValueError, match="shape"):
        env.set_world_state({"left": torch.zeros(2, 3), "right": torch.zeros(2, 2)})
    assert isinstance(env.software_versions(), str)
    assert "torch" in env.software_versions()
    env.close()


def test_cuda_is_refused_with_a_clear_error_when_unavailable() -> None:
    """A CUDA request on a CPU-only host fails at construction, not mid-run."""
    if torch.cuda.is_available():  # pragma: no cover - the pod's GPU tests have CUDA
        pytest.skip("CUDA is available here")
    with pytest.raises(RuntimeError, match="CUDA"):
        DockingBatchGPU(1, device="cuda")
