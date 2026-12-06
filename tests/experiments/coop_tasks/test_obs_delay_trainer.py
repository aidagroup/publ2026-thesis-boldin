"""Trainer/CLI/checkpoint wiring tests of the deterministic observation delay (regime A).

The delay is one integer per run (`obs_delay_steps`, `0..MAX_OBS_DELAY_STEPS`, both agents) and
lives in the task config, so the trainer side has to (a) parse `--obs-delay-steps`, (b) forward
it into `coop_env_config()` (the env config the trainer and the coop evaluator build), (c)
reject it for the unchanged cube path and (d) round-trip it through a checkpoint payload (old
payloads without the key load as the zero-delay config). The delay never changes the
observation width, so checkpoints stay compatible.

The config/CLI tests import the pure `callosum.experiments.cube_wrench.ppo_config` only, so
they run in CI; the checkpoint tests import the trainer module (torch) and skip without it.
"""

import dataclasses

import pytest

from callosum.experiments.coop_tasks.config import TASKS
from callosum.experiments.coop_tasks.logic import MAX_OBS_DELAY_STEPS
from callosum.experiments.cube_wrench.ppo_config import (
    WrenchPPOConfig,
    parse_args,
    parse_args_with_explicit,
)


def test_obs_delay_flag_parses_and_lands_in_the_env_config() -> None:
    """`--obs-delay-steps 2` reaches `coop_env_config()` for every coop task."""
    for task in TASKS:
        cfg = parse_args(["--task", task, "--obs-delay-steps", "2", "--backend", "cpu"])
        assert cfg.obs_delay_steps == 2
        assert cfg.coop_env_config().obs_delay_steps == 2
        # The delay only lags the stream: the env/policy widths (and thus old checkpoints)
        # are unchanged.
        baseline = WrenchPPOConfig(task=task)
        assert cfg.env_obs_size == baseline.env_obs_size
        assert cfg.policy_input_size == baseline.policy_input_size
        assert cfg.action_size == baseline.action_size
    cfg, explicit = parse_args_with_explicit(
        ["--task", "toss", "--obs-delay-steps", "3", "--backend", "cpu"]
    )
    assert cfg.obs_delay_steps == 3 and "obs_delay_steps" in explicit
    # The default is the unchanged zero-latency behaviour.
    assert parse_args(["--task", "cartpole", "--backend", "cpu"]).obs_delay_steps == 0
    assert WrenchPPOConfig(task="toss").coop_env_config().obs_delay_steps == 0


def test_obs_delay_is_rejected_for_the_cube_and_out_of_range() -> None:
    """The cube path is unchanged; a delay outside `[0, MAX_OBS_DELAY_STEPS]` is invalid."""
    with pytest.raises(ValueError, match="coop tasks"):
        parse_args(["--task", "cube", "--obs-delay-steps", "2"])
    with pytest.raises(ValueError, match="coop tasks"):
        WrenchPPOConfig(task="cube", obs_delay_steps=2)
    # A zero delay is the cube's normal path (the flag's default) and stays valid.
    assert WrenchPPOConfig(task="cube", obs_delay_steps=0).obs_delay_steps == 0
    for bad in (-1, MAX_OBS_DELAY_STEPS + 1):
        with pytest.raises(ValueError, match="obs_delay_steps"):
            WrenchPPOConfig(task="cartpole", obs_delay_steps=bad)
        with pytest.raises(ValueError, match="obs_delay_steps"):
            parse_args(["--task", "toss", "--obs-delay-steps", str(bad), "--backend", "cpu"])


def test_obs_delay_survives_the_checkpoint_payload_round_trip() -> None:
    """The saved config keeps the delay; a payload predating the key loads as the default 0."""
    pytest.importorskip("torch")
    from callosum.experiments.cube_wrench.train import (
        check_checkpoint_compat,
        config_from_payload,
    )

    cfg = WrenchPPOConfig(task="cartpole", obs_delay_steps=2)
    payload = {
        "config": dataclasses.asdict(cfg),
        "obs_size": cfg.obs_size,
        "partner_mode": cfg.partner_mode,
        "input_mode": cfg.input_mode,
        "policy_input_size": cfg.policy_input_size,
        "action_size": cfg.action_size,
    }
    saved = config_from_payload(payload)
    assert saved.obs_delay_steps == 2
    assert saved.coop_env_config().obs_delay_steps == 2
    # The width is unchanged by the delay, so the checkpoint still passes the compat gate.
    assert check_checkpoint_compat(payload, "none") == ("none", 0)
    # A pre-delay checkpoint has no key: it loads as the unchanged zero-delay run.
    legacy = {**payload, "config": {"task": "cartpole"}}
    assert config_from_payload(legacy).obs_delay_steps == 0
    assert config_from_payload(legacy).coop_env_config().obs_delay_steps == 0
    # The delay and the toss-catch occlusion are independent fields of the same saved config.
    occluded = config_from_payload(
        {"config": {"task": "toss", "occlusion": "partner", "obs_delay_steps": 3}}
    )
    assert occluded.coop_env_config().occlusion == "partner"
    assert occluded.coop_env_config().obs_delay_steps == 3
