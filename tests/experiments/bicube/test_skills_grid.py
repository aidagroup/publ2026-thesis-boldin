"""Tests of the A3 A-grid harness (`callosum.experiments.bicube.skills_grid`) and the
evaluation metric layer (`callosum.experiments.bicube.eval_skills`).

The cell parsing, the linear predictor's numpy model, the predicted-partner wrapper and
the evaluation summary are pure numpy, so they run everywhere (CI installs no torch).
The least-squares predictor fit is a torch test and skips without torch.

Pod command:

    scripts/ops/pod_pytest.sh --python /workspace/gpu-venv/bin/python \\
        -q tests/experiments/bicube/test_skills_grid.py
"""

from __future__ import annotations

import numpy as np
import pytest

from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.eval_skills import (
    format_eval_table,
    obs_dims_for_mode,
    parse_int_list,
    parse_partner_modes,
    partner_modes_for_checkpoint,
    summarise_eval,
)
from callosum.experiments.bicube.skills_bc import BCDataset
from callosum.experiments.bicube.skills_grid import (
    CELL_ORDER,
    GridConfig,
    LinearPartnerPredictor,
    PredictedPartnerEnv,
    default_seeds_by_mode,
    fit_linear_partner_predictors,
    parse_cells,
    resolve_predictor,
    run_grid,
)
from callosum.experiments.bicube.skills_ppo_config import grid_cells

ROLES = skills_actions.ROLES


# --- grid cell parsing ------------------------------------------------------------------------


def test_resolve_predictor_by_mode() -> None:
    assert resolve_predictor("none") == (None, False)
    assert resolve_predictor("oracle") == (None, False)
    assert resolve_predictor("linear") == ("linear", False)
    assert resolve_predictor("predicted") == ("linear", True)  # A4 fallback
    with pytest.raises(ValueError):
        resolve_predictor("magic")


def test_default_seeds_match_the_planned_grid() -> None:
    planned = {cell["partner_obs"]: cell["seeds"] for cell in grid_cells()}
    assert default_seeds_by_mode() == planned
    assert set(CELL_ORDER) == set(planned)


def test_parse_cells_explicit_modes_and_seeds() -> None:
    cells = parse_cells("none,oracle", "0, 1")
    assert [(cell.partner_obs, cell.seed) for cell in cells] == [
        ("none", 0),
        ("none", 1),
        ("oracle", 0),
        ("oracle", 1),
    ]
    assert all(cell.predictor is None for cell in cells)
    assert all(not cell.predicted_fallback for cell in cells)


def test_parse_cells_prediction_cells() -> None:
    linear = parse_cells("linear", "5")[0]
    assert (linear.predictor, linear.predicted_fallback) == ("linear", False)
    predicted = parse_cells("predicted", "5")[0]
    assert (predicted.predictor, predicted.predicted_fallback) == ("linear", True)


def test_parse_cells_auto_uses_planned_seeds() -> None:
    cells = parse_cells("", "")
    assert len(cells) == sum(len(seeds) for seeds in default_seeds_by_mode().values())
    modes = [cell.partner_obs for cell in cells]
    assert modes == [mode for mode in CELL_ORDER for _ in default_seeds_by_mode()[mode]]
    # deduplicated, ordered modes
    deduped = list(dict.fromkeys(modes))
    assert deduped == list(CELL_ORDER)


def test_parse_cells_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        parse_cells("none,magic", "0")
    with pytest.raises(ValueError):
        parse_cells("none", "abc")


def test_parse_int_list() -> None:
    assert parse_int_list("0, 1,2") == (0, 1, 2)
    with pytest.raises(ValueError):
        parse_int_list(" , ")


# --- linear partner predictor -----------------------------------------------------------------


def _predictor(
    own_width: int = 4, partner_width: int = 2, history_len: int = 2
) -> LinearPartnerPredictor:
    return LinearPartnerPredictor(
        weight=np.zeros((partner_width, history_len * own_width), dtype=np.float64),
        bias=np.full((partner_width,), 5.0, dtype=np.float64),
        own_width=own_width,
        partner_width=partner_width,
        history_len=history_len,
    )


def test_predictor_validate_and_shapes() -> None:
    predictor = _predictor()
    predictor.validate()
    assert predictor.input_dim() == 8
    bad = LinearPartnerPredictor(
        weight=np.zeros((2, 7)), bias=np.zeros(2), own_width=4, partner_width=2, history_len=2
    )
    with pytest.raises(ValueError, match="weight shape"):
        bad.validate()
    with pytest.raises(ValueError, match="bias shape"):
        LinearPartnerPredictor(
            weight=np.zeros((2, 8)),
            bias=np.zeros(3),
            own_width=4,
            partner_width=2,
            history_len=2,
        ).validate()


def test_predictor_history_padding_truncation_and_bias() -> None:
    predictor = _predictor()
    one = np.zeros((3, 4), dtype=np.float32)
    padded = predictor.predict_history([one])
    assert padded.shape == (3, 2)
    assert np.allclose(padded, 5.0)  # zero weights -> pure bias
    older = np.full((3, 4), 1.0, dtype=np.float32)
    newer = np.full((3, 4), 2.0, dtype=np.float32)
    # truncation to the last history_len rows: the third row is dropped
    truncated = predictor.predict_history([np.full((3, 4), -1.0), older, newer])
    assert np.allclose(truncated, 5.0)
    with pytest.raises(ValueError, match="at least one"):
        predictor.predict_history([])
    with pytest.raises(ValueError, match="own_width"):
        predictor.predict_history([np.zeros((3, 5), dtype=np.float32)])


def test_predictor_history_uses_the_weights() -> None:
    weight = np.zeros((1, 4), dtype=np.float64)
    weight[0, -2:] = 0.5  # only the newest own row contributes
    predictor = LinearPartnerPredictor(
        weight=weight, bias=np.zeros(1), own_width=2, partner_width=1, history_len=2
    )
    history = [np.array([[1.0, 1.0]]), np.array([[2.0, 4.0]])]
    # newest row = 2,4 -> 0.5 * 2 + 0.5 * 4 = 3
    assert np.allclose(predictor.predict_history(history), [[3.0]])


def test_predictor_save_load_roundtrip(tmp_path) -> None:
    predictor = _predictor(own_width=3, partner_width=2, history_len=2)
    path = predictor.save(tmp_path / "predictor.json")
    loaded = LinearPartnerPredictor.load(path)
    assert np.array_equal(loaded.weight, predictor.weight)
    assert np.array_equal(loaded.bias, predictor.bias)
    assert loaded.own_width == predictor.own_width
    assert loaded.history_len == predictor.history_len


# --- predicted-partner wrapper ----------------------------------------------------------------


class _FakePartnerEnv:
    """Env-like batch whose partner block is all zeros and whose own rows are deterministic."""

    def __init__(self, num_worlds: int = 2, partner_obs: str = "linear") -> None:
        self.num_worlds = num_worlds
        self.partner_obs = partner_obs
        self.width = skills_obs.obs_dim(ROLES[0], partner_obs)
        self._own = self.width - 13
        self._step = 0
        self.config = type(
            "Config",
            (),
            {"max_ticks": 80, "decision_ticks": 20},
        )()

    def reset(self, seed=None):
        self._step = 0
        return self._obs()

    def _obs(self):
        obs = np.zeros((self.num_worlds, self.width), dtype=np.float32)
        for row in range(self.num_worlds):
            obs[row, : self._own] = float(row + self._step)
        return {role: obs.copy() for role in ROLES}

    def step(self, actions):
        self._step += 1
        done = np.full(self.num_worlds, self._step >= 2, dtype=bool)
        reward = np.zeros(self.num_worlds, dtype=np.float32)
        return self._obs(), reward, done, {"invalid_actions": 0}

    def action_masks(self):
        return {
            role: np.ones((self.num_worlds, skills_actions.num_skills(role)), dtype=bool)
            for role in ROLES
        }

    def final_info(self):
        return {
            "success": np.zeros(self.num_worlds, dtype=bool),
            "ticks": np.zeros(self.num_worlds),
            "layer_angle_deg": np.zeros(self.num_worlds),
            "cube_dev_mm": np.zeros(self.num_worlds),
            "reason": np.array(["timeout"] * self.num_worlds, dtype=object),
        }

    def diagnostics(self):
        return {"fake": True}

    def close(self):
        self.closed = True


def test_predicted_partner_env_replaces_only_the_partner_block() -> None:
    inner = _FakePartnerEnv(num_worlds=2, partner_obs="linear")
    predictors = {role: _predictor(own_width=inner._own, partner_width=13) for role in ROLES}
    env = PredictedPartnerEnv(inner, predictors)
    assert env.num_worlds == 2
    assert env.partner_obs == "linear"
    assert env.config.max_ticks == 80
    obs = env.reset(seed=0)
    for role in ROLES:
        assert obs[role].shape == (2, inner.width)
        assert np.allclose(obs[role][:, inner._own :], 5.0)  # predicted block
        assert np.allclose(obs[role][:, : inner._own], inner._obs()[role][:, : inner._own])
    obs, reward, done, info = env.step({role: np.zeros(2, dtype=np.int64) for role in ROLES})
    assert info["invalid_actions"] == 0
    assert reward.shape == (2,)
    assert done.dtype == bool
    for role in ROLES:
        assert np.allclose(obs[role][:, inner._own :], 5.0)
        # own rows are world index + decision step: after one step -> [1, 2]
        assert np.allclose(obs[role][:, 0], np.array([1.0, 2.0], dtype=np.float32))
    masks = env.action_masks()
    assert set(masks) == set(ROLES)
    assert env.final_info()["reason"].tolist() == ["timeout", "timeout"]
    assert env.diagnostics()["predicted_partner"] is True
    env.close()
    assert inner.closed is True


def test_predicted_partner_env_rejects_width_mismatch() -> None:
    inner = _FakePartnerEnv(num_worlds=1, partner_obs="linear")
    predictors = {role: _predictor(own_width=10, partner_width=13) for role in ROLES}
    with pytest.raises(ValueError, match="obs width"):
        PredictedPartnerEnv(inner, predictors)


# --- evaluation metric layer ------------------------------------------------------------------


def _batch(success, ticks, returns, reason, angle=90.0, dev=0.2, rounds=3):
    return {
        "final": {
            "success": np.asarray(success, dtype=bool),
            "ticks": np.asarray(ticks, dtype=np.float64),
            "layer_angle_deg": np.full(len(ticks), angle, dtype=np.float64),
            "cube_dev_mm": np.full(len(ticks), dev, dtype=np.float64),
            "reason": np.asarray(reason, dtype=object),
        },
        "returns": np.asarray(returns, dtype=np.float64),
        "num_rounds": rounds,
    }


def test_summarise_eval_aggregates_batches() -> None:
    batches = [
        _batch([True, False], [100.0, 200.0], [1.5, -0.5], ["success", "timeout"]),
        _batch([True, True], [80.0, 80.0], [2.0, 2.0], ["success", "success"]),
    ]
    result = summarise_eval(batches, wall_s=2.0, num_envs=2)
    assert result["episodes"] == 4
    assert result["successes"] == 3
    assert result["success_rate"] == pytest.approx(0.75)
    assert result["mean_ticks"] == pytest.approx(115.0)
    assert result["mean_ticks_success"] == pytest.approx((100.0 + 80.0 + 80.0) / 3)
    assert result["mean_return"] == pytest.approx(1.25)
    assert result["failure_reasons"] == {"timeout": 1}
    assert result["mean_layer_angle_deg"] == pytest.approx(90.0)
    assert result["throughput"]["world_episodes_per_s"] == pytest.approx(2.0)
    assert result["throughput"]["control_ticks_per_s"] == pytest.approx(230.0)
    with pytest.raises(ValueError):
        summarise_eval([], wall_s=1.0, num_envs=2)


def test_format_eval_table_lists_modes() -> None:
    result = summarise_eval([_batch([True], [100.0], [1.0], ["success"])], wall_s=1.0, num_envs=1)
    table = format_eval_table({"none": result, "oracle": result})
    assert "mode" in table
    assert "none" in table and "oracle" in table
    assert table.count("\n") == 2


def test_parse_partner_modes_and_checkpoint_modes() -> None:
    assert parse_partner_modes("", fallback="oracle") == ("oracle",)
    assert parse_partner_modes("none, linear,none") == ("none", "linear")
    with pytest.raises(ValueError):
        parse_partner_modes("")
    with pytest.raises(ValueError):
        parse_partner_modes("magic")
    assert partner_modes_for_checkpoint({"config": {"partner_obs": "linear"}}) == ("linear",)
    assert partner_modes_for_checkpoint({"config": {}}) == ()
    assert partner_modes_for_checkpoint({}) == ()


def test_obs_dims_for_mode_checks_the_width() -> None:
    payload = {"obs_dims": [skills_obs.obs_dim(role, "none") for role in ROLES]}
    assert obs_dims_for_mode(payload, "none") == [37, 37]
    with pytest.raises(ValueError, match="width"):
        obs_dims_for_mode(payload, "oracle")


# --- grid configuration -----------------------------------------------------------------------


def test_grid_config_validation() -> None:
    GridConfig().validate()
    with pytest.raises(ValueError, match="updates"):
        GridConfig(updates=0).validate()
    with pytest.raises(ValueError, match="bc_epochs"):
        GridConfig(bc_epochs=0).validate()
    with pytest.raises(ValueError):
        GridConfig(cells="none,magic").validate()


# --- torch-gated: least-squares predictor fit -------------------------------------------------


def _linear_dataset(num_episodes: int = 6, rounds: int = 30) -> BCDataset:
    """Oracle-mode data where partner[t] is an exact linear function of own[t-1]."""
    rng = np.random.default_rng(7)
    width = skills_obs.obs_dim(ROLES[0], "oracle")
    partner_dim = 13
    own = rng.normal(size=(num_episodes * rounds, width - partner_dim)).astype(np.float32)
    blocks = np.zeros((num_episodes * rounds, partner_dim), dtype=np.float32)
    episode = np.repeat(np.arange(num_episodes), rounds)
    step = np.tile(np.arange(rounds), num_episodes)
    for index in range(1, len(own)):
        if episode[index] == episode[index - 1]:
            blocks[index] = own[index - 1, :partner_dim]
    obs = {role: np.concatenate([own, blocks], axis=1) for role in ROLES}
    return BCDataset(
        obs=obs,
        actions={role: np.zeros(len(own), dtype=np.int64) for role in ROLES},
        masks={
            role: np.ones((len(own), skills_actions.num_skills(role)), dtype=bool) for role in ROLES
        },
        partner_blocks={role: blocks.copy() for role in ROLES},
        episode=episode,
        step=step,
        partner_obs="oracle",
    )


def test_fit_linear_partner_predictors_fits_a_linear_relation() -> None:
    pytest.importorskip("torch")
    dataset = _linear_dataset(num_episodes=6, rounds=30)
    predictors, metrics = fit_linear_partner_predictors(dataset, history_len=2, ridge=1e-6)
    for role in ROLES:
        assert role in predictors
        assert metrics[role]["r2"] > 0.99
        assert metrics[role]["num_samples"] == 6 * 29
        assert predictors[role].own_width == 37
        assert predictors[role].partner_width == 13
        # the fitted map is a real torch linear layer with the same output
        import torch

        module = predictors[role].to_torch_module()
        assert isinstance(module, torch.nn.Linear)
        oldest = np.zeros((1, 37), dtype=np.float32)
        newest = np.zeros((1, 37), dtype=np.float32)
        newest[0, :13] = 0.5  # blocks[t+1] = own[t, :13] in the synthetic data
        expected = predictors[role].predict_history([oldest, newest])
        features = np.concatenate([oldest, newest], axis=1)
        with torch.no_grad():
            actual = module(torch.as_tensor(features)).numpy()
        assert np.allclose(actual, expected, atol=1e-5)


def test_fit_linear_partner_predictors_rejects_short_data() -> None:
    pytest.importorskip("torch")
    dataset = _linear_dataset(num_episodes=1, rounds=5)
    with pytest.raises(ValueError, match="samples"):
        fit_linear_partner_predictors(dataset, history_len=2)


def test_run_grid_is_importable_without_a_gpu() -> None:
    # the grid entry point is a plain function; this asserts the module wiring, not a run
    assert callable(run_grid)
