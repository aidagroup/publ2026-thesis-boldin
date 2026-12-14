"""Tests of the A3 behaviour-cloning module (`callosum.experiments.bicube.skills_bc`).

The dataset/collection/window tests run everywhere: they drive `collect_oracle_dataset`
with a tiny fake env that implements the batched-env API (reset/step/action_masks/
final_info), so no simulator, no GPU and no torch are needed.  The trainer, dataset
round-trip and checkpoint tests need torch and skip when it is absent (CI installs only
the dev extra, like `tests/common/test_bijepa.py`).

Pod command (gpu-venv has torch, the project venv does not):

    scripts/ops/pod_pytest.sh --python /workspace/gpu-venv/bin/python \\
        -q tests/experiments/bicube/test_skills_bc.py
"""

from __future__ import annotations

import numpy as np
import pytest

from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.skills_bc import (
    BCDataset,
    BCTrainConfig,
    collect_oracle_dataset,
    load_bc_actor_weights,
    load_dataset,
    oracle_round_actions,
    partner_history_windows,
    partner_slice,
    partner_width,
    save_bc_checkpoint,
    train_bc,
)
from callosum.experiments.bicube.skills_env import SkillsEnvConfig

ROLES = skills_actions.ROLES


# --- fake batched env -------------------------------------------------------------------------


class _FakeSkillEnv:
    """Minimal env-like object for the pure collection tests (see `skills_env`'s API)."""

    def __init__(self, num_worlds: int = 3, done_rounds: tuple[int, ...] = (0, 1, 2)) -> None:
        if len(done_rounds) != num_worlds:
            raise ValueError("done_rounds must have one entry per world")
        self.num_worlds = num_worlds
        self.done_rounds = np.asarray(done_rounds, dtype=np.int64)
        self.partner_obs = "oracle"
        self.config = SkillsEnvConfig(
            num_envs=num_worlds, decision_ticks=20, max_ticks=20 * (max(done_rounds) + 2)
        )
        self._round = 0
        self._done = np.zeros(num_worlds, dtype=bool)
        self._width = skills_obs.obs_dim(ROLES[0], self.partner_obs)

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        self._round = 0
        self._done = np.zeros(self.num_worlds, dtype=bool)
        return self._obs()

    def _obs(self) -> dict[str, np.ndarray]:
        num = self.num_worlds
        obs = np.zeros((num, self._width), dtype=np.float32)
        # own/shared part: deterministic per round and world
        for row in range(num):
            obs[row, : self._own] = np.arange(self._own, dtype=np.float32) + row + self._round
        block = partner_slice(ROLES[0], self.partner_obs)
        if block is not None:  # oracle mode: a visible, deterministic partner block
            for row in range(num):
                obs[row, block] = np.linspace(
                    float(self._round + 1) + row,
                    float(self._round + 1) + row + 0.5,
                    block.stop - block.start,
                )
        return {role: obs.copy() for role in ROLES}

    @property
    def _own(self) -> int:
        return self._width - partner_width(ROLES[0], self.partner_obs)

    def action_masks(self) -> dict[str, np.ndarray]:
        return {
            role: np.ones((self.num_worlds, skills_actions.num_skills(role)), dtype=bool)
            for role in ROLES
        }

    def step(self, actions):
        self._round += 1
        self._done = self._round > self.done_rounds
        reward = np.full(self.num_worlds, 0.5, dtype=np.float32)
        return self._obs(), reward, self._done.copy(), {"invalid_actions": 0}

    def final_info(self) -> dict[str, np.ndarray]:
        success = ~self._done
        return {
            "success": success,
            "ticks": np.full(self.num_worlds, 20 * (self.done_rounds + 1), dtype=np.float64),
            "layer_angle_deg": np.full(self.num_worlds, 90.0),
            "cube_dev_mm": np.full(self.num_worlds, 0.2),
            "reason": np.where(success, "success", "fake").astype(object),
        }


# --- collection / dataset ---------------------------------------------------------------------


def test_oracle_round_actions_follow_the_schedule() -> None:
    schedule = skills_actions.oracle_schedule_actions()
    for round_index in (0, 3, len(schedule[ROLES[0]]) - 1):
        actions = oracle_round_actions(round_index)
        for role in ROLES:
            assert actions[role] == schedule[role][round_index]
    past_end = len(schedule[ROLES[0]]) + 5
    assert oracle_round_actions(past_end) == {
        role: skills_actions.wait_index(role) for role in ROLES
    }


def test_partner_slice_widths_by_mode() -> None:
    assert partner_slice(ROLES[0], "none") is None
    assert partner_width(ROLES[0], "none") == 0
    for mode in ("oracle", "linear", "predicted"):
        block = partner_slice(ROLES[0], mode)
        assert block is not None
        assert block.stop == skills_obs.obs_dim(ROLES[0], mode)
        assert partner_width(ROLES[0], mode) == 13
    # the block is the tail of the flat vector for both roles
    for role in ROLES:
        block = partner_slice(role, "oracle")
        assert block is not None and block.stop == skills_obs.obs_dim(role, "oracle")


def test_collect_oracle_dataset_shapes_and_validity() -> None:
    env = _FakeSkillEnv(num_worlds=3, done_rounds=(0, 1, 2))
    dataset = collect_oracle_dataset(env, episodes=2, seed=5)
    dataset.validate()
    # world w lives for done_rounds[w] + 1 rounds -> 1 + 2 + 3 rows per episode
    assert dataset.num_samples() == 2 * (1 + 2 + 3)
    assert dataset.num_episodes() == 2
    assert dataset.partner_obs == "oracle"
    assert dataset.partner_blocks is not None
    for role in ROLES:
        assert dataset.obs[role].shape == (
            dataset.num_samples(),
            skills_obs.obs_dim(role, "oracle"),
        )
        assert dataset.actions[role].shape == (dataset.num_samples(),)
        assert dataset.masks[role].shape == (
            dataset.num_samples(),
            skills_actions.num_skills(role),
        )
        assert dataset.partner_blocks[role].shape == (dataset.num_samples(), 13)
        legal = dataset.masks[role][np.arange(dataset.num_samples()), dataset.actions[role]]
        assert legal.all()
    # per-episode row counts: each world contributes its rounds before it finished
    counts = np.bincount(dataset.episode, minlength=2)
    assert list(counts) == [6, 6]
    assert {int(step) for step in dataset.step} == {0, 1, 2}
    assert dataset.meta["num_world_episodes"] == 6
    assert dataset.meta["rounds_per_episode"] == [3, 3]
    # only the rows of still-running worlds are kept: a finished world appears in no
    # later round, so the largest step of the low-done world is smaller
    for episode in (0, 1):
        rows = dataset.step[dataset.episode == episode]
        assert rows.max() == 2
        assert (rows == 0).sum() == 3  # all three worlds alive in round 0


def test_collect_oracle_dataset_none_mode_has_no_partner_block() -> None:
    env = _FakeSkillEnv(num_worlds=2, done_rounds=(0, 1))
    env.partner_obs = "none"
    env._width = skills_obs.obs_dim(ROLES[0], "none")
    dataset = collect_oracle_dataset(env, episodes=1, seed=0)
    dataset.validate()
    assert dataset.partner_obs == "none"
    assert dataset.partner_blocks is None
    for role in ROLES:
        assert dataset.obs[role].shape[1] == skills_obs.obs_dim(role, "none")


def test_collect_oracle_dataset_rejects_illegal_oracle_actions() -> None:
    class _IllegalEnv(_FakeSkillEnv):
        def step(self, actions):
            obs, reward, done, _ = super().step(actions)
            return obs, reward, done, {"invalid_actions": 2}

    with pytest.raises(ValueError, match="illegal token"):
        collect_oracle_dataset(_IllegalEnv(num_worlds=2, done_rounds=(0, 1)), episodes=1)


def test_dataset_validate_rejects_corrupt_fields() -> None:
    env = _FakeSkillEnv(num_worlds=2, done_rounds=(0, 1))
    dataset = collect_oracle_dataset(env, episodes=1, seed=0)
    dataset.validate()

    bad = BCDataset(
        obs=dataset.obs,
        actions={**dataset.actions, ROLES[0]: dataset.actions[ROLES[0]] + 7},
        masks=dataset.masks,
        partner_blocks=dataset.partner_blocks,
        episode=dataset.episode,
        step=dataset.step,
        partner_obs=dataset.partner_obs,
    )
    with pytest.raises(ValueError, match="actions must be in"):
        bad.validate()

    bad_obs = BCDataset(
        obs={**dataset.obs, ROLES[0]: dataset.obs[ROLES[0]][:, :-1]},
        actions=dataset.actions,
        masks=dataset.masks,
        partner_blocks=dataset.partner_blocks,
        episode=dataset.episode,
        step=dataset.step,
        partner_obs=dataset.partner_obs,
    )
    with pytest.raises(ValueError, match="obs shape"):
        bad_obs.validate()

    bad_step = BCDataset(
        obs=dataset.obs,
        actions=dataset.actions,
        masks=dataset.masks,
        partner_blocks=dataset.partner_blocks,
        episode=dataset.episode,
        step=dataset.step[:-1],
        partner_obs=dataset.partner_obs,
    )
    with pytest.raises(ValueError, match="episode/step lengths"):
        bad_step.validate()


def test_partner_history_windows_align_one_step_ahead() -> None:
    """The windows use own history at ``t-K+1..t`` to predict the partner block at ``t+1``."""
    num_rounds = 4
    width = skills_obs.obs_dim(ROLES[0], "oracle")
    obs = np.zeros((1, num_rounds, width), dtype=np.float32)
    blocks = np.zeros((1, num_rounds, 13), dtype=np.float32)
    for step in range(num_rounds):
        obs[0, step, :37] = float(step) + 1.0
        obs[0, step, 37:] = float(100 + step)
        blocks[0, step] = float(step) + 0.5
    dataset = BCDataset(
        obs={role: obs[0] for role in ROLES},
        actions={role: np.zeros(num_rounds, dtype=np.int64) for role in ROLES},
        masks={
            role: np.ones((num_rounds, skills_actions.num_skills(role)), dtype=bool)
            for role in ROLES
        },
        partner_blocks={role: blocks[0] for role in ROLES},
        episode=np.zeros(num_rounds, dtype=np.int64),
        step=np.arange(num_rounds, dtype=np.int64),
        partner_obs="oracle",
    )
    windows = partner_history_windows(dataset, history_len=2)
    for role in ROLES:
        window = windows[role]
        assert window.own_width == 37
        assert window.partner_width == 13
        # 4 rounds -> 3 one-step-ahead samples (target rounds 1, 2, 3)
        assert window.features.shape == (3, 2 * 37)
        assert window.targets.shape == (3, 13)
        assert list(window.step) == [1, 2, 3]
        # target round 1: history padded with round 0 (two copies of own row 0)
        assert np.allclose(window.features[0, :37], 1.0)
        assert np.allclose(window.features[0, 37:], 1.0)
        # target round 2: history rows 0 and 1 -> values 1.0 and 2.0
        assert np.allclose(window.features[1, :37], 1.0)
        assert np.allclose(window.features[1, 37:], 2.0)
        # target round 3: history rows 1 and 2
        assert np.allclose(window.features[2, :37], 2.0)
        assert np.allclose(window.features[2, 37:], 3.0)
        assert np.allclose(window.targets[:, 0], [1.5, 2.5, 3.5])


def test_partner_history_windows_require_partner_block() -> None:
    env = _FakeSkillEnv(num_worlds=2, done_rounds=(0, 1))
    env.partner_obs = "none"
    env._width = skills_obs.obs_dim(ROLES[0], "none")
    dataset = collect_oracle_dataset(env, episodes=1, seed=0)
    with pytest.raises(ValueError, match="no partner block"):
        partner_history_windows(dataset)
    with pytest.raises(ValueError, match="history_len"):
        partner_history_windows(dataset, history_len=0)


# --- torch-gated: dataset round trip, trainer determinism, checkpoint -------------------------


def _synthetic_dataset(
    num_episodes: int = 3, rounds: int = 6, partner_obs: str = "none"
) -> BCDataset:
    """Separable synthetic data: the action is the argmax of a known observation column."""
    rng = np.random.default_rng(1234)
    width = skills_obs.obs_dim(ROLES[0], partner_obs)
    rows_per_episode = rounds
    num = num_episodes * rows_per_episode
    obs = rng.normal(size=(num, width)).astype(np.float32)
    actions = rng.integers(0, skills_actions.num_skills(ROLES[0]), size=num).astype(np.int64)
    for index in range(num):
        obs[index, int(actions[index])] = 10.0  # the action is readable from its own column
    return BCDataset(
        obs={role: obs.copy() for role in ROLES},
        actions={role: actions.copy() for role in ROLES},
        masks={role: np.ones((num, skills_actions.num_skills(role)), dtype=bool) for role in ROLES},
        partner_blocks=None,
        episode=np.repeat(np.arange(num_episodes), rows_per_episode),
        step=np.tile(np.arange(rows_per_episode), num_episodes),
        partner_obs=partner_obs,
    )


def test_dataset_save_load_roundtrip(tmp_path) -> None:
    pytest.importorskip("torch")
    dataset = _synthetic_dataset(num_episodes=2, rounds=4)
    path = dataset.save(tmp_path / "dataset.pt")
    loaded = load_dataset(path)
    loaded.validate()
    assert loaded.partner_obs == dataset.partner_obs
    for role in ROLES:
        assert np.array_equal(loaded.obs[role], dataset.obs[role])
        assert np.array_equal(loaded.actions[role], dataset.actions[role])
        assert np.array_equal(loaded.masks[role], dataset.masks[role])
    assert np.array_equal(loaded.episode, dataset.episode)
    assert np.array_equal(loaded.step, dataset.step)
    assert loaded.meta == dataset.meta


def test_train_bc_is_deterministic_and_learns() -> None:
    pytest.importorskip("torch")
    dataset = _synthetic_dataset(num_episodes=12, rounds=10)
    config = BCTrainConfig(
        epochs=100,
        batch_size=16,
        learning_rate=1e-2,
        val_fraction=0.25,
        seed=7,
        log_every=0,
    )
    first = train_bc(dataset, config)
    second = train_bc(dataset, config)
    for role_index, role in enumerate(ROLES):
        assert first.metrics["roles"][role]["val_accuracy"] == pytest.approx(
            second.metrics["roles"][role]["val_accuracy"]
        )
        first_state = first.policies[role_index].actor_logits.state_dict()
        second_state = second.policies[role_index].actor_logits.state_dict()
        for key in first_state:
            assert np.array_equal(
                first_state[key].detach().cpu().numpy(),
                second_state[key].detach().cpu().numpy(),
            )
    # the synthetic task is separable, so BC must reach a high masked accuracy
    for role in ROLES:
        assert first.metrics["roles"][role]["val_accuracy"] > 0.9
        assert first.metrics["roles"][role]["train_accuracy"] > 0.9
    assert first.metrics["num_train_samples"] > 0
    assert first.metrics["num_val_samples"] > 0
    assert first.metrics["val_is_train"] is False


def test_bc_checkpoint_actor_weights_load(tmp_path) -> None:
    pytest.importorskip("torch")
    from callosum.experiments.bicube.skills_bc import build_bc_policies

    dataset = _synthetic_dataset(num_episodes=2, rounds=4)
    config = BCTrainConfig(epochs=3, batch_size=16, seed=3, log_every=0)
    result = train_bc(dataset, config)
    path = save_bc_checkpoint(tmp_path / "bc.pt", result, dataset, config)
    from callosum.experiments.bicube.skills_bc import load_bc_checkpoint

    loaded_payload = load_bc_checkpoint(path)
    assert loaded_payload["config"]["partner_obs"] == dataset.partner_obs
    assert loaded_payload["obs_dims"] == [
        skills_obs.obs_dim(role, dataset.partner_obs) for role in ROLES
    ]
    fresh = build_bc_policies(result.obs_dims, device="cpu", seed=99)
    loaded_keys = load_bc_actor_weights(loaded_payload, fresh)
    assert loaded_keys  # non-empty
    for trained, rebuilt in zip(result.policies, fresh):
        trained_state = trained.actor_logits.state_dict()
        rebuilt_state = rebuilt.actor_logits.state_dict()
        for key in trained_state:
            assert np.array_equal(
                trained_state[key].detach().numpy(), rebuilt_state[key].detach().numpy()
            )
