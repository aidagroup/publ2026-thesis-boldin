"""Trainer/CLI/checkpoint wiring of `--task docking` (Docking-v0).

The task is wired into the shared IPPO trainer: `--task docking` must parse, size the policies
from the docking observation (13/19 fields) and action (2 values) widths, hand the trainer a
`DockingConfig` (with the run's observation delay), build the pure-torch `DockingBatchGPU` for
both backend spellings, and round-trip through the checkpoint payload/compatibility gate.

The config/CLI tests import `callosum.experiments.cube_wrench.ppo_config` only; the checkpoint
and end-to-end tests import the trainer (torch) and skip without the `train` extra.
"""

import dataclasses

import pytest

from callosum.experiments.cube_wrench.ppo_config import (
    TASKS,
    WrenchPPOConfig,
    build_parser,
    checkpoint_task,
    default_backend,
    parse_args,
    parse_args_with_explicit,
    task_action_size,
    task_obs_size,
)
from callosum.experiments.docking.config import DockingConfig

_DOCKING_OBS_NONE = 13
"""`Docking-v0` observation width under `partner_mode="none"`."""
_DOCKING_OBS_ORACLE = 19
"""`Docking-v0` observation width under `partner_mode="oracle"`."""
_DOCKING_OBS_NONE_NOVEL = 11
"""`Docking-v0` `none` width when the partner velocity is hidden."""
_DOCKING_OBS_ORACLE_NOVEL = 17
"""`Docking-v0` `oracle` width when the partner velocity is hidden."""


# --- pure config / CLI --------------------------------------------------------------------


def test_docking_is_a_first_class_trainer_task() -> None:
    """`TASKS`/`task_obs_size`/`task_action_size` know the new task and its widths."""
    assert TASKS == ("cube", "cartpole", "pendulum", "toss", "docking")
    assert task_obs_size("docking", "none") == _DOCKING_OBS_NONE
    assert task_obs_size("docking", "oracle") == _DOCKING_OBS_ORACLE
    assert (
        task_obs_size("docking", "none", observe_partner_velocity=False) == _DOCKING_OBS_NONE_NOVEL
    )
    assert (
        task_obs_size("docking", "oracle", observe_partner_velocity=False)
        == _DOCKING_OBS_ORACLE_NOVEL
    )
    assert task_action_size("docking") == 2
    assert checkpoint_task({"config": {"task": "docking"}}) == "docking"
    # Occlusion has no meaning on the docking observation; it must be rejected there.
    with pytest.raises(ValueError, match="docking task has no occlusion"):
        task_obs_size("docking", "none", "partner")
    # The partner-velocity switch is docking-only: another task must refuse the non-default.
    with pytest.raises(ValueError, match="only defined for --task docking"):
        task_obs_size("cube", "none", observe_partner_velocity=False)
    with pytest.raises(ValueError, match="only defined for --task docking"):
        WrenchPPOConfig(task="cube", docking_observe_partner_velocity=False)
    with pytest.raises(ValueError, match="only defined for --task toss"):
        WrenchPPOConfig(task="docking", occlusion="partner")


def test_docking_config_is_sized_and_carries_the_delay() -> None:
    """`env_obs_size`/`action_size`/`agent_keys`/`coop_env_config` follow the docking task."""
    cfg = WrenchPPOConfig(task="docking")
    assert cfg.env_obs_size == cfg.obs_size == _DOCKING_OBS_NONE
    assert cfg.action_size == 2
    assert cfg.agent_keys == ("left", "right")
    assert cfg.input_mode == "none"
    env_config = cfg.coop_env_config()
    assert isinstance(env_config, DockingConfig)
    assert env_config.obs_delay_steps == 0
    assert env_config.task == "docking"
    # The oracle block (partner berth + partner applied action) widens the observation by 6.
    oracle = WrenchPPOConfig(task="docking", partner_mode="oracle")
    assert oracle.env_obs_size == _DOCKING_OBS_ORACLE
    assert oracle.action_size == 2
    # `predicted` is `partner_mode="none"` + Bi-JEPA: the own observation plus the latent.
    predicted = WrenchPPOConfig(task="docking", use_bijepa=True)
    assert predicted.input_mode == "predicted"
    assert predicted.env_obs_size == _DOCKING_OBS_NONE
    assert predicted.policy_input_size == _DOCKING_OBS_NONE + predicted.latent_dim
    # The observation delay is forwarded into the env config and does not change any width.
    delayed = WrenchPPOConfig(task="docking", obs_delay_steps=2)
    assert delayed.coop_env_config().obs_delay_steps == 2
    assert delayed.policy_input_size == predicted.policy_input_size - predicted.latent_dim
    # The partner-velocity switch is forwarded to the env config and shrinks the layout.
    assert cfg.docking_observe_partner_velocity is True
    explained = WrenchPPOConfig(task="docking", docking_observe_partner_velocity=False)
    assert explained.env_obs_size == _DOCKING_OBS_NONE_NOVEL
    assert explained.coop_env_config().observe_partner_velocity is False
    explained_oracle = WrenchPPOConfig(
        task="docking",
        partner_mode="oracle",
        docking_observe_partner_velocity=False,
    )
    assert explained_oracle.env_obs_size == _DOCKING_OBS_ORACLE_NOVEL
    explained_predicted = WrenchPPOConfig(
        task="docking", use_bijepa=True, docking_observe_partner_velocity=False
    )
    assert explained_predicted.policy_input_size == (
        _DOCKING_OBS_NONE_NOVEL + explained_predicted.latent_dim
    )
    with pytest.raises(ValueError, match="obs_delay_steps"):
        WrenchPPOConfig(task="docking", obs_delay_steps=99)
    # The cube path stays closed to both docking-only switches.
    with pytest.raises(ValueError, match="coop tasks"):
        WrenchPPOConfig(task="cube", obs_delay_steps=2)
    with pytest.raises(ValueError, match="only defined for --task docking"):
        WrenchPPOConfig(task="cartpole", docking_observe_partner_velocity=False)


def test_docking_parses_from_the_cli() -> None:
    """`--task docking` and its flags reach the config and the env config."""
    cfg = parse_args(["--task", "docking", "--backend", "cpu", "--obs-delay-steps", "3"])
    assert (cfg.task, cfg.backend, cfg.obs_delay_steps) == ("docking", "cpu", 3)
    assert cfg.coop_env_config().obs_delay_steps == 3
    # The bool field generates the BooleanOptionalAction pair; the `--no-` spelling hides the
    # partner velocity and reaches the env config.
    help_text = build_parser().format_help()
    assert "--docking-observe-partner-velocity" in help_text
    assert "--no-docking-observe-partner-velocity" in help_text
    assert cfg.docking_observe_partner_velocity is True
    hidden = parse_args(
        ["--task", "docking", "--backend", "cpu", "--no-docking-observe-partner-velocity"]
    )
    assert hidden.docking_observe_partner_velocity is False
    assert hidden.env_obs_size == _DOCKING_OBS_NONE_NOVEL
    assert hidden.coop_env_config().observe_partner_velocity is False
    hidden_cfg, hidden_explicit = parse_args_with_explicit(
        ["--task", "docking", "--backend", "cpu", "--no-docking-observe-partner-velocity"]
    )
    assert "docking_observe_partner_velocity" in hidden_explicit
    assert hidden_cfg.docking_observe_partner_velocity is False
    explicit_cfg, explicit = parse_args_with_explicit(
        ["--task", "docking", "--backend", "cpu", "--partner-mode", "oracle"]
    )
    assert explicit_cfg.partner_mode == "oracle" and "partner_mode" in explicit
    assert explicit_cfg.env_obs_size == _DOCKING_OBS_ORACLE
    with pytest.raises(SystemExit):
        parse_args(["--task", "docking-v0", "--backend", "cpu"])
    # The pending device default of a docking run follows the GPU-first rule.
    expected = "warp" if default_backend("docking") == "warp" else "cpu"
    assert parse_args(["--task", "docking"]).backend == expected
    # `--backend warp` still requires a CUDA device string.
    with pytest.raises(ValueError, match="CUDA"):
        WrenchPPOConfig(task="docking", backend="warp", device="cpu")


def test_checkpoint_payload_round_trip_for_docking() -> None:
    """A docking payload keeps its config/task and passes the compatibility gate."""
    pytest.importorskip("torch")
    from callosum.experiments.cube_wrench.train import (
        check_checkpoint_compat,
        config_from_payload,
    )

    cfg = WrenchPPOConfig(task="docking", obs_delay_steps=2)
    payload = {
        "config": dataclasses.asdict(cfg),
        "obs_size": cfg.obs_size,
        "partner_mode": cfg.partner_mode,
        "input_mode": cfg.input_mode,
        "policy_input_size": cfg.policy_input_size,
        "action_size": cfg.action_size,
    }
    saved = config_from_payload(payload)
    assert saved.task == "docking"
    assert saved.obs_delay_steps == 2
    assert isinstance(saved.coop_env_config(), DockingConfig)
    assert check_checkpoint_compat(payload, "none") == ("none", 0)
    # An `oracle` checkpoint is judged against its own 19-wide layout.
    oracle_cfg = WrenchPPOConfig(task="docking", partner_mode="oracle")
    oracle_payload = {
        "config": dataclasses.asdict(oracle_cfg),
        "obs_size": oracle_cfg.obs_size,
        "partner_mode": oracle_cfg.partner_mode,
        "input_mode": oracle_cfg.input_mode,
        "policy_input_size": oracle_cfg.policy_input_size,
        "action_size": oracle_cfg.action_size,
    }
    assert check_checkpoint_compat(oracle_payload, "oracle") == ("oracle", 0)
    # The no-velocity variant round-trips its 11-wide layout through the payload.
    hidden_cfg = WrenchPPOConfig(task="docking", docking_observe_partner_velocity=False)
    hidden_payload = {
        "config": dataclasses.asdict(hidden_cfg),
        "obs_size": hidden_cfg.obs_size,
        "partner_mode": hidden_cfg.partner_mode,
        "input_mode": hidden_cfg.input_mode,
        "policy_input_size": hidden_cfg.policy_input_size,
        "action_size": hidden_cfg.action_size,
    }
    saved_hidden = config_from_payload(hidden_payload)
    assert saved_hidden.docking_observe_partner_velocity is False
    assert saved_hidden.env_obs_size == _DOCKING_OBS_NONE_NOVEL
    assert saved_hidden.coop_env_config().observe_partner_velocity is False
    assert check_checkpoint_compat(hidden_payload, "none") == ("none", 0)
    # Old checkpoints predate the field: the default keeps the original 13-wide layout.
    legacy_payload = {
        **payload,
        "config": {
            key: value
            for key, value in payload["config"].items()
            if key != "docking_observe_partner_velocity"
        },
    }
    assert config_from_payload(legacy_payload).docking_observe_partner_velocity is True
    assert check_checkpoint_compat(legacy_payload, "none") == ("none", 0)
    # Re-judging a `none` checkpoint as `oracle` is refused (the policy input differs).
    with pytest.raises(ValueError, match="input_mode"):
        check_checkpoint_compat(payload, "oracle")
    # A checkpoint whose policy widths/action width do not match the task is rejected.
    wrong_obs = {**payload, "obs_size": _DOCKING_OBS_NONE + 1}
    with pytest.raises(ValueError, match="observations of width"):
        check_checkpoint_compat(wrong_obs, "none")
    wrong_action = {**payload, "action_size": 1}
    with pytest.raises(ValueError, match="action dimensions"):
        check_checkpoint_compat(wrong_action, "none")
    # A legacy payload without the task falls back to the cube (unchanged behaviour).
    assert config_from_payload({"config": {}}).task == "cube"


def test_docking_bijepa_has_the_right_width() -> None:
    """`--task docking --use-bijepa` builds a Bi-JEPA over the 13-wide docking observation."""
    torch = pytest.importorskip("torch")
    from callosum.experiments.cube_wrench.train import (
        LatentInputBuilder,
        make_bijepa,
        make_policies,
    )

    cfg = WrenchPPOConfig(task="docking", use_bijepa=True, latent_dim=8)
    bijepa = make_bijepa(cfg)
    assert bijepa is not None
    assert bijepa.obs_dims == (_DOCKING_OBS_NONE, _DOCKING_OBS_NONE)
    latent = bijepa.encode(torch.zeros(2, _DOCKING_OBS_NONE))
    assert latent.shape == (2, 8)
    builder = LatentInputBuilder(bijepa, device="cpu", agent_keys=cfg.agent_keys)
    obs = {role: torch.zeros(2, cfg.env_obs_size) for role in cfg.agent_keys}
    inputs = builder.reset(obs)
    assert inputs["left"].shape == (2, _DOCKING_OBS_NONE + 8)
    policies = make_policies(
        cfg.partner_mode,
        "cpu",
        latent_dim=cfg.latent_dim,
        input_size=cfg.env_obs_size,
        action_dim=cfg.action_size,
    )
    for policy in policies:
        assert policy.get_action(inputs["left"]).shape == (2, 2)


# --- end-to-end trainer (real docking env, CPU) -------------------------------------------


def _smoke_config(tmp_path, **overrides) -> WrenchPPOConfig:
    """A tiny-but-valid docking run: 2 envs, 8-step rollouts, 2 updates, 1-eval."""
    values = {
        "task": "docking",
        "backend": "cpu",
        "num_envs": 2,
        "rollout_steps": 8,
        "num_minibatches": 2,
        "update_epochs": 1,
        "total_updates": 2,
        "eval_every": 1,
        "eval_episodes": 2,
        "eval_envs": 2,
        "checkpoint_every": 1,
        "exp_name": "docking_smoke",
        "runs_dir": str(tmp_path),
        "seed": 0,
        "target_kl": None,
    }
    values.update(overrides)
    return WrenchPPOConfig(**values)


def test_run_trains_docking_and_writes_a_checkpoint(tmp_path) -> None:
    """The CLI path (`run`) builds `DockingBatchGPU` and finishes 2 updates with `latest.pt`."""
    pytest.importorskip("torch")
    from callosum.experiments.cube_wrench.train import load_checkpoint, run

    cfg = _smoke_config(tmp_path)
    run_dir = run(cfg)
    assert run_dir == tmp_path / "docking_smoke"
    assert (run_dir / "config.json").is_file()
    payload = load_checkpoint(run_dir / "latest.pt")
    assert payload["update"] == cfg.total_updates
    assert payload["global_step"] == cfg.total_steps
    assert payload["config"]["task"] == "docking"
    assert payload["obs_size"] == _DOCKING_OBS_NONE
    assert payload["action_size"] == 2
    assert payload["input_mode"] == "none"
    assert "bijepa" not in payload
    assert "eval" in payload


def test_run_trains_docking_with_bijepa_and_round_trips_predicted(tmp_path) -> None:
    """`--use-bijepa` runs and its checkpoint passes the `predicted` compatibility gate."""
    pytest.importorskip("torch")
    from callosum.experiments.cube_wrench.train import (
        check_checkpoint_compat,
        load_checkpoint,
        run,
    )

    cfg = _smoke_config(
        tmp_path,
        use_bijepa=True,
        obs_delay_steps=2,
        exp_name="docking_smoke_bijepa",
    )
    run_dir = run(cfg)
    payload = load_checkpoint(run_dir / "latest.pt")
    assert payload["input_mode"] == "predicted"
    assert payload["policy_input_size"] == _DOCKING_OBS_NONE + cfg.latent_dim
    assert payload["config"]["obs_delay_steps"] == 2
    assert payload.get("bijepa") is not None
    assert check_checkpoint_compat(payload, "predicted") == ("none", cfg.latent_dim)
    assert payload["eval"]["success_rate"] >= 0.0


def test_run_trains_docking_without_partner_velocity(tmp_path) -> None:
    """The no-velocity layout trains end to end and its checkpoint rebuilds the 11-wide env."""
    pytest.importorskip("torch")
    from callosum.experiments.cube_wrench.train import (
        check_checkpoint_compat,
        config_from_payload,
        load_checkpoint,
        run,
    )
    from callosum.experiments.docking.env import DockingBatchGPU

    cfg = _smoke_config(
        tmp_path,
        docking_observe_partner_velocity=False,
        exp_name="docking_smoke_novel",
    )
    run_dir = run(cfg)
    payload = load_checkpoint(run_dir / "latest.pt")
    assert payload["config"]["docking_observe_partner_velocity"] is False
    assert payload["obs_size"] == _DOCKING_OBS_NONE_NOVEL
    assert payload["policy_input_size"] == _DOCKING_OBS_NONE_NOVEL
    assert check_checkpoint_compat(payload, "none") == ("none", 0)
    # This is the evaluator's path: the env is built from the checkpoint's config.
    saved = config_from_payload(payload)
    env = DockingBatchGPU(1, config=saved.coop_env_config(), device="cpu")
    try:
        assert env.obs_dim == _DOCKING_OBS_NONE_NOVEL
        assert env.config.observe_partner_velocity is False
    finally:
        env.close()
    assert payload["eval"]["success_rate"] >= 0.0
