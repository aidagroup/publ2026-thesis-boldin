"""Held-out evaluator smoke of `callosum.experiments.docking.eval` (CPU, real checkpoints).

The evaluator is the docking twin of `callosum.experiments.coop_tasks.eval`: greedy policies,
one first episode per held-out seed (`seed + EVAL_SEED_OFFSET + k`), the JSON report mirroring
the coop schema. These tests train a 2-update checkpoint on the real (pure-torch) env and run
the evaluator CLI on the CPU, so the whole harness is covered without a simulator or a GPU.
"""

import json

import pytest

torch = pytest.importorskip("torch")

from callosum.experiments.cube_wrench.ppo_config import WrenchPPOConfig
from callosum.experiments.cube_wrench.train import (
    EVAL_SEED_OFFSET,
    load_checkpoint,
    make_policies,
    run,
    save_checkpoint,
)
from callosum.experiments.docking import eval as docking_eval


def _train_checkpoint(tmp_path, **overrides) -> tuple[str, dict]:
    """Train a tiny docking checkpoint with `run` and return `(path, payload)`."""
    values = {
        "task": "docking",
        "backend": "cpu",
        "num_envs": 2,
        "rollout_steps": 8,
        "num_minibatches": 2,
        "update_epochs": 1,
        "total_updates": 2,
        "eval_every": 2,
        "eval_episodes": 2,
        "eval_envs": 2,
        "checkpoint_every": 2,
        "exp_name": "eval_smoke",
        "runs_dir": str(tmp_path),
        "seed": 0,
        "target_kl": None,
    }
    values.update(overrides)
    run_dir = run(WrenchPPOConfig(**values))
    path = run_dir / "latest.pt"
    return str(path), load_checkpoint(path)


@pytest.fixture(scope="module")
def none_checkpoint(tmp_path_factory) -> tuple[str, dict]:
    """A `none`/`obs_delay_steps=2` docking checkpoint (2 updates, CPU)."""
    return _train_checkpoint(tmp_path_factory.mktemp("docking_eval"), obs_delay_steps=2)


@pytest.fixture(scope="module")
def predicted_checkpoint(tmp_path_factory) -> tuple[str, dict]:
    """A `predicted` (Bi-JEPA) docking checkpoint (2 updates, CPU)."""
    return _train_checkpoint(tmp_path_factory.mktemp("docking_eval_bj"), use_bijepa=True)


@pytest.fixture(scope="module")
def novel_checkpoint(tmp_path_factory) -> tuple[str, dict]:
    """A no-partner-velocity docking checkpoint (11-wide env observation, 2 updates, CPU)."""
    return _train_checkpoint(
        tmp_path_factory.mktemp("docking_eval_novel"),
        docking_observe_partner_velocity=False,
    )


def test_eval_writes_the_coop_mirroring_json(none_checkpoint, tmp_path) -> None:
    """The JSON carries the ablation/task fields and the held-out seed convention."""
    checkpoint, payload = none_checkpoint
    out = tmp_path / "report.json"
    status = docking_eval.main(
        [
            "--checkpoint",
            checkpoint,
            "--input-mode",
            "none",
            "--episodes",
            "4",
            "--seed",
            "0",
            "--num-envs",
            "2",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )
    assert status == 0
    report = json.loads(out.read_text())
    assert report["task"] == "docking"
    assert report["input_mode"] == "none"
    assert report["partner_mode"] == "none"
    assert report["obs_delay_steps"] == 2
    assert report["observe_partner_velocity"] is True
    assert report["episodes"] == 4
    assert report["successes"] + report["failures"] == 4
    assert 0.0 <= report["success_rate"] <= 1.0
    assert report["checkpoint_update"] == payload["update"]
    assert report["eval_seed_offset"] == EVAL_SEED_OFFSET
    assert report["episode_seed_range"] == [EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + 3]
    assert report["policy_input_size"] == 13
    assert report["device"] == "cpu"
    # The coop schema's episode-length key plus the docking-named alias.
    assert report["mean_episode_len"] == report["steps_mean"]
    assert 1.0 <= report["mean_episode_len"] <= 120.0
    assert set(report["failure_breakdown"]) == {
        "collision",
        "station",
        "arena",
        "timeout",
        "success",
    }
    assert sum(report["failure_breakdown"].values()) == 4
    # The diagnostics of the terminal states are present and finite.
    for key in ("mean_left_distance", "mean_right_distance", "mean_separation", "min_separation"):
        assert isinstance(report[key], float)
        assert report[key] >= 0.0


def test_eval_infers_the_predicted_input_mode(predicted_checkpoint, tmp_path) -> None:
    """Without `--input-mode` the evaluator reads the checkpoint's `predicted` mode."""
    checkpoint, payload = predicted_checkpoint
    out = tmp_path / "predicted.json"
    assert (
        docking_eval.main(
            [
                "--checkpoint",
                checkpoint,
                "--episodes",
                "3",
                "--num-envs",
                "2",
                "--device",
                "cpu",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads(out.read_text())
    assert report["input_mode"] == "predicted"
    assert report["partner_mode"] == "none"
    assert report["latent_dim"] == payload["latent_dim"]
    assert report["policy_input_size"] == 13 + payload["latent_dim"]


def test_eval_reads_the_no_velocity_layout_from_the_checkpoint(novel_checkpoint, tmp_path) -> None:
    """The 11-wide no-velocity checkpoint is evaluated with the layout it was trained on."""
    checkpoint, payload = novel_checkpoint
    out = tmp_path / "novel.json"
    assert (
        docking_eval.main(
            [
                "--checkpoint",
                checkpoint,
                "--input-mode",
                "none",
                "--episodes",
                "3",
                "--num-envs",
                "2",
                "--device",
                "cpu",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads(out.read_text())
    assert payload["config"]["docking_observe_partner_velocity"] is False
    assert report["task"] == "docking"
    assert report["observe_partner_velocity"] is False
    assert report["obs_delay_steps"] == 0
    assert report["policy_input_size"] == 11
    assert report["successes"] + report["failures"] == 3


def test_eval_rejects_a_wrong_input_mode_and_a_non_docking_checkpoint(
    none_checkpoint, tmp_path
) -> None:
    """A mismatched `--input-mode` and a non-docking checkpoint fail before any rollout."""
    checkpoint, _payload = none_checkpoint
    with pytest.raises(ValueError, match="input_mode"):
        docking_eval.main(
            [
                "--checkpoint",
                checkpoint,
                "--input-mode",
                "oracle",
                "--episodes",
                "1",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "bad.json"),
            ]
        )
    # A cube checkpoint is not a docking run: the evaluator says so explicitly.
    cube_cfg = WrenchPPOConfig()
    policies = make_policies(cube_cfg.partner_mode)
    optimizers = [torch.optim.Adam(policy.parameters()) for policy in policies]
    cube_path = tmp_path / "cube.pt"
    save_checkpoint(
        cube_path,
        policies,
        optimizers,
        cube_cfg,
        1,
        1,
        {},
        agent_keys=cube_cfg.agent_keys,
    )
    with pytest.raises(ValueError, match="docking/eval.py evaluates --task docking"):
        docking_eval.main(
            [
                "--checkpoint",
                str(cube_path),
                "--episodes",
                "1",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "cube.json"),
            ]
        )
