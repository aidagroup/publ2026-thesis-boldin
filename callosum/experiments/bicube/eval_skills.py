"""Evaluation of an A3 skill-level checkpoint in the batched GPU env (step A3).

`train_skills.py` writes IPPO checkpoints (format 1 BC warm starts and format 2 training
state); this module plays a checkpoint back over a configurable number of batched
episodes and partner-observation modes and prints the success / length / reward table:

* the two per-role policies are rebuilt from the checkpoint's recorded observation widths
  (`obs_dims`) and loaded with `common.checkpoint.load_agent_weights` (both formats);
* `check_warm_start_compat` rejects a checkpoint whose observation widths/field names/
  ``partner_obs`` do not match the evaluation mode, so a ``none``-mode checkpoint cannot
  silently be evaluated on a 50-wide ``oracle`` observation;
* the actions are the masked argmax of the policy logits (deterministic evaluation);
* episodes are batched: one ``env.reset`` plays ``num_envs`` world episodes at once, and
  the evaluation seeds are offset from the training seeds so the numbers are held-out.

The metric layer (`summarise_eval`, `format_eval_table`, `parse_partner_modes`,
`partner_modes_for_checkpoint`) is pure numpy and shared with the trainer's periodic
evaluation; the simulator and torch imports are local, so the module also imports in CI
(which installs neither torch nor the GPU stack).

Pod command (after a training run wrote its checkpoint):

    scripts/ops/pod_run.sh --no-push --dir /workspace/callosum-a3 \\
        --python /workspace/gpu-venv/bin/python \\
        --file callosum/experiments/bicube/eval_skills.py:../callosum/experiments/bicube/eval_skills.py \\
        -- -m callosum.experiments.bicube.eval_skills \\
        --checkpoint /workspace/skills-a3/ippo_none/latest.pt --episodes 4
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from callosum.common.cli import build_dataclass_parser
from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.skills_bc import to_jsonable
from callosum.experiments.bicube.skills_env import SkillsEnvConfig

ROLES: tuple[str, str] = skills_actions.ROLES
"""Agent order of the batched skill env (holder, turner)."""

EVAL_SEED_OFFSET = 100_000
"""Evaluation reset seeds are training seeds plus this offset (held-out episodes)."""


# --- pure metric layer ------------------------------------------------------------------------


def parse_int_list(spec: str) -> tuple[int, ...]:
    """Parse a comma/space separated list of integers (``"0, 1,2"`` -> ``(0, 1, 2)``)."""
    items = [item for item in spec.replace(",", " ").split() if item]
    if not items:
        raise ValueError(f"empty integer list: {spec!r}")
    return tuple(int(item) for item in items)


def parse_partner_modes(spec: str, fallback: str | None = None) -> tuple[str, ...]:
    """Parse a comma-separated partner-mode list, or fall back to one recorded mode.

    Args:
        spec: ``""`` to use ``fallback``, otherwise e.g. ``"none"`` or ``"oracle,linear"``.
        fallback: the mode recorded in the checkpoint (used for an empty ``spec``).

    Raises:
        ValueError: on an invalid mode or when both ``spec`` and ``fallback`` are empty.
    """
    if not spec.strip():
        if fallback is None:
            raise ValueError("no partner mode given and the checkpoint does not record one")
        return (skills_obs.validate_partner_obs(fallback),)
    modes: list[str] = []
    for item in spec.replace(",", " ").split():
        mode = skills_obs.validate_partner_obs(item)
        if mode not in modes:
            modes.append(mode)
    return tuple(modes)


def partner_modes_for_checkpoint(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """The partner mode a checkpoint records, or an empty tuple if it records none."""
    config = payload.get("config", {})
    if not isinstance(config, Mapping):
        return ()
    mode = config.get("partner_obs")
    if isinstance(mode, str) and mode in skills_obs.PARTNER_OBS_MODES:
        return (mode,)
    return ()


def summarise_eval(
    batches: Sequence[Mapping[str, Any]],
    wall_s: float,
    num_envs: int,
) -> dict[str, Any]:
    """Aggregate finished evaluation batches into the report metrics.

    Args:
        batches: one dict per batched episode with ``final`` (the env's `final_info`
            mapping), ``returns`` ``(num_envs,)`` and ``num_rounds``.
        wall_s: wall time of the stepping loop.
        num_envs: worlds per batch (for the throughput divisors).

    Returns:
        Success rate, mean episode length (control ticks), mean return, the failure
        reason histogram, the final gate measurements and throughput metrics.
    """
    if not batches:
        raise ValueError("no evaluation batches")
    successes = np.concatenate([np.asarray(b["final"]["success"], dtype=bool) for b in batches])
    ticks = np.concatenate([np.asarray(b["final"]["ticks"], dtype=np.float64) for b in batches])
    angle = np.concatenate(
        [np.asarray(b["final"]["layer_angle_deg"], dtype=np.float64) for b in batches]
    )
    dev = np.concatenate([np.asarray(b["final"]["cube_dev_mm"], dtype=np.float64) for b in batches])
    returns = np.concatenate([np.asarray(b["returns"], dtype=np.float64) for b in batches])
    reasons = np.concatenate([np.asarray(b["final"]["reason"], dtype=str) for b in batches])
    rounds = [int(b["num_rounds"]) for b in batches]
    episodes = int(successes.size)
    if not (len(successes) == len(ticks) == len(returns) == len(angle) == len(dev)):
        raise ValueError("evaluation batch arrays have inconsistent lengths")
    failure_hist: dict[str, int] = {}
    for reason in reasons[~successes]:
        failure_hist[str(reason)] = failure_hist.get(str(reason), 0) + 1
    world_control_ticks = float(ticks.sum())
    return {
        "batches": len(batches),
        "episodes": episodes,
        "successes": int(successes.sum()),
        "success_rate": float(successes.mean()),
        "mean_ticks": float(ticks.mean()),
        "mean_ticks_success": float(ticks[successes].mean()) if successes.any() else None,
        "mean_return": float(returns.mean()),
        "mean_rounds": float(np.mean(rounds)),
        "mean_layer_angle_deg": float(angle.mean()),
        "mean_cube_dev_mm": float(dev.mean()),
        "failure_reasons": dict(sorted(failure_hist.items())),
        "throughput": {
            "wall_s": round(float(wall_s), 4),
            "world_episodes_per_s": episodes / wall_s if wall_s > 0 else 0.0,
            "episodes_per_s": (episodes / max(int(num_envs), 1)) / wall_s if wall_s > 0 else 0.0,
            "control_ticks_per_s": world_control_ticks / wall_s if wall_s > 0 else 0.0,
            "rounds_per_s": sum(rounds) / wall_s if wall_s > 0 else 0.0,
        },
    }


def format_eval_table(results: Mapping[str, Mapping[str, Any]]) -> str:
    """One stdout line per partner mode with the headline evaluation numbers."""
    header = (
        f"{'mode':<10} {'success':>8} {'n':>5} {'ticks':>8} {'return':>8} "
        f"{'angle_deg':>10} {'world_ep/s':>11} reasons"
    )
    lines = [header]
    for mode, result in results.items():
        lines.append(
            f"{mode:<10} {result['success_rate']:>8.3f} {result['episodes']:>5d} "
            f"{result['mean_ticks']:>8.1f} {result['mean_return']:>8.3f} "
            f"{result['mean_layer_angle_deg']:>10.2f} "
            f"{result['throughput']['world_episodes_per_s']:>11.2f} "
            f"{result['failure_reasons']}"
        )
    return "\n".join(lines)


# --- configuration ----------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    """Configuration of one evaluation run (flat so `common.cli` can generate its flags)."""

    checkpoint: str = ""
    partner_modes: str = ""  # comma list; empty = the partner mode recorded in the checkpoint
    num_envs: int = 64
    episodes: int = 4
    decision_ticks: int = 20
    max_ticks: int = 800
    num_variants: int = 8
    seed: int = 0
    device: str = "cuda"
    use_cuda_graph: bool = True
    settle: bool = True
    output_dir: str = "runs/skills_eval"
    min_success: float | None = None  # optional exit-code gate

    def validate(self) -> None:
        """Raise ``ValueError`` on a configuration the evaluation cannot run."""
        if not self.checkpoint:
            raise ValueError("--checkpoint is required")
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs}")
        if self.episodes < 1:
            raise ValueError(f"episodes must be >= 1, got {self.episodes}")
        if self.decision_ticks < 1:
            raise ValueError(f"decision_ticks must be >= 1, got {self.decision_ticks}")
        if self.min_success is not None and not 0.0 <= self.min_success <= 1.0:
            raise ValueError(f"min_success must be in [0, 1], got {self.min_success}")

    def env_config(self, partner_obs: str) -> SkillsEnvConfig:
        """The batched-env config of one evaluation mode."""
        return SkillsEnvConfig(
            num_envs=self.num_envs,
            decision_ticks=self.decision_ticks,
            max_ticks=self.max_ticks,
            partner_obs=partner_obs,
            num_variants=self.num_variants,
            seed=self.seed,
            device=self.device,
            use_cuda_graph=self.use_cuda_graph,
            settle=self.settle,
        )


def obs_dims_for_mode(payload: Mapping[str, Any], partner_obs: str) -> list[int]:
    """The per-role observation widths of ``partner_obs``; checks the checkpoint matches.

    Raises:
        ValueError: if the checkpoint's recorded widths do not match this mode (it was
            trained on another observation layout: a ``none`` checkpoint on 37 wide
            observations cannot be evaluated with the 50 wide ``oracle`` observation).
    """
    saved = [int(width) for width in payload["obs_dims"]]
    expected = [int(skills_obs.obs_dim(role, partner_obs)) for role in ROLES]
    if saved != expected:
        raise ValueError(
            f"checkpoint policies take inputs of width {saved} but partner_obs={partner_obs!r} "
            f"gives {expected}; evaluate only the modes with the checkpoint's observation width"
        )
    return expected


# --- checkpoint / env plumbing ----------------------------------------------------------------


def load_policies_for_mode(
    checkpoint: str | pathlib.Path,
    partner_obs: str,
    device: str,
) -> tuple[list[Any], dict[str, Any]]:
    """Rebuild and load the two per-role policies of a checkpoint for ``partner_obs``."""
    from callosum.common.checkpoint import (
        check_warm_start_compat,
        load_agent_weights,
        load_checkpoint,
    )
    from callosum.experiments.bicube.train_skills import MaskedSkillPolicy

    payload = load_checkpoint(checkpoint)
    obs_dims = obs_dims_for_mode(payload, partner_obs)
    # the checkpoint stores the IPPO/BC actor-critic weights; the masked policy subclass
    # has the same state dict as the plain CategoricalPolicy the BC trainer uses
    policies = [
        MaskedSkillPolicy(obs_dims[index], skills_actions.num_skills(role)).to(device)
        for index, role in enumerate(ROLES)
    ]
    fields = {
        role: [name for name, _ in skills_obs.obs_layout(role, partner_obs)] for role in ROLES
    }
    check_warm_start_compat(
        payload,
        obs_dims,
        obs_fields=[fields[role] for role in ROLES],
        partner_obs=partner_obs,
    )
    load_agent_weights(payload, policies)
    for policy in policies:
        policy.eval()
    return policies, payload


def rollout_eval_batch(
    env: Any,
    policies: Sequence[Any],
    seed: int,
) -> tuple[dict[str, Any], float]:
    """Play one batched evaluation episode with the masked-argmax (deterministic) policies."""
    import torch

    device = next(policies[0].parameters()).device
    num = int(env.num_worlds)
    max_rounds = int(np.ceil(float(env.config.max_ticks) / max(int(env.config.decision_ticks), 1)))
    obs = env.reset(seed=int(seed))
    rewards_per_world = np.zeros(num, dtype=np.float64)
    done_before = np.zeros(num, dtype=bool)
    done = np.zeros(num, dtype=bool)
    num_rounds = 0
    started = time.perf_counter()
    with torch.no_grad():
        while True:
            masks = env.action_masks()
            actions: dict[str, Any] = {}
            for index, role in enumerate(ROLES):
                obs_tensor = torch.as_tensor(
                    np.ascontiguousarray(obs[role]), dtype=torch.float32, device=device
                )
                mask_tensor = torch.as_tensor(
                    np.ascontiguousarray(masks[role]), dtype=torch.bool, device=device
                )
                action, _, _, _ = policies[index].act_masked(
                    obs_tensor, mask_tensor, deterministic=True
                )
                actions[role] = action
            alive = ~done_before
            obs, reward, done, _ = env.step(actions)
            rewards_per_world += np.asarray(reward, dtype=np.float64) * alive
            done_before |= done
            num_rounds += 1
            if done.all() or num_rounds >= max_rounds:
                break
    wall_s = time.perf_counter() - started
    return (
        {"final": env.final_info(), "returns": rewards_per_world, "num_rounds": num_rounds},
        wall_s,
    )


def evaluate_checkpoint(
    config: EvalConfig,
    partner_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint over its partner modes; returns the JSON report payload."""
    from callosum.common.checkpoint import load_checkpoint
    from callosum.experiments.bicube.skills_env import BatchedSkillsEnv

    config.validate()
    checkpoint_path = pathlib.Path(config.checkpoint)
    if partner_modes is None:
        recorded = partner_modes_for_checkpoint(load_checkpoint(checkpoint_path))
        modes = parse_partner_modes(
            config.partner_modes, fallback=recorded[0] if recorded else None
        )
    else:
        modes = tuple(skills_obs.validate_partner_obs(mode) for mode in partner_modes)
    payload = load_checkpoint(checkpoint_path)
    results: dict[str, Any] = {}
    started = time.perf_counter()
    for mode in modes:
        env = BatchedSkillsEnv(config=config.env_config(mode))
        try:
            policies, _ = load_policies_for_mode(checkpoint_path, mode, device=str(config.device))
            batches = []
            wall_s = 0.0
            for episode in range(config.episodes):
                batch, batch_wall = rollout_eval_batch(
                    env, policies, int(config.seed) + EVAL_SEED_OFFSET + episode
                )
                batches.append(batch)
                wall_s += batch_wall
            result = summarise_eval(batches, wall_s, config.num_envs)
            result["partner_obs"] = mode
            results[mode] = result
            print(
                f"[eval] mode={mode} success={result['success_rate']:.3f} "
                f"({result['successes']}/{result['episodes']}) "
                f"ticks={result['mean_ticks']:.1f} "
                f"world_ep/s={result['throughput']['world_episodes_per_s']:.2f}",
                flush=True,
            )
        finally:
            env.close()
    return {
        "config": dataclasses.asdict(config),
        "checkpoint": str(checkpoint_path),
        "checkpoint_format": int(payload.get("format", 0)),
        "checkpoint_partner_obs": list(partner_modes_for_checkpoint(payload)),
        "results": {mode: to_jsonable(result) for mode, result in results.items()},
        "wall_s": round(time.perf_counter() - started, 4),
    }


# --- CLI --------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate a checkpoint, print the table, write the JSON report; 0 on success."""
    parser = build_dataclass_parser(
        EvalConfig,
        (__doc__ or "Evaluate an A3 skill-level checkpoint").splitlines()[0],
    )
    args = parser.parse_args(argv)
    config = dataclasses.replace(EvalConfig(), **vars(args))
    config.validate()
    out_dir = pathlib.Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"== A3 eval == checkpoint={config.checkpoint} episodes={config.episodes} "
        f"num_envs={config.num_envs}",
        flush=True,
    )
    report = evaluate_checkpoint(config)
    results = report["results"]
    print("== eval table ==")
    print(format_eval_table(results))
    out_path = out_dir / "eval.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"wrote {out_path}", flush=True)
    if config.min_success is None:
        print("EVAL PASS (no gate)", flush=True)
        return 0
    lowest = min(result["success_rate"] for result in results.values())
    if lowest >= config.min_success:
        print(f"EVAL PASS: min success {lowest:.3f} >= {config.min_success:.3f}", flush=True)
        return 0
    print(f"EVAL FAILED: min success {lowest:.3f} < {config.min_success:.3f}", flush=True)
    return 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
