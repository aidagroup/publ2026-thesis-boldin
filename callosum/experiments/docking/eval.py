"""Evaluate a trained `wrench_ppo` checkpoint on the analytic `Docking-v0` task.

Loads a `latest.pt` checkpoint of `callosum.experiments.cube_wrench.train` (weights + config) and
runs the two deterministic (greedy) policies for `--episodes` episodes of `Docking-v0`. The
checkpoint's config supplies the task parameters (`DockingConfig`: physics, tolerances, reward,
`obs_delay_steps`, `observe_partner_velocity`), so a run is judged with exactly the environment
it was trained on.

The ablation's three policy **input modes** are supported exactly as in the coop evaluator:

* `none` -- the env observation only (`partner_mode="none"`, 13 fields; 11 in the no-velocity
  variant);
* `oracle` -- the env's privileged partner block (`partner_mode="oracle"`, 19 fields; 17 in the
  no-velocity variant: the partner berth one-hot and its applied action);
* `predicted` -- Bi-JEPA: the agent's own observation history is encoded and the partner
  predictor produces `ẑ_j`, appended to the own observation. The env still runs with
  `partner_mode="none"`, so the agent never sees the partner block it is asked to predict.

`observe_partner_velocity=False` (the checkpoint's config field, never an eval flag) drops the
2-wide partner velocity block from the env observation, so the policy input is built from the
partner position only. The evaluator reads the field back from the payload and reports it in
the JSON (`"observe_partner_velocity"`), so the summariser can tell the two layouts apart.

The input mode is taken from `--input-mode`, or inferred from the checkpoint when the flag is
omitted; a mismatch fails before anything is built (`wrench_ppo.check_checkpoint_compat`).

Greedy: the actions are the policies' distribution means, clipped to the env's `[-1, 1]` box.
The evaluation is a FIXED held-out seed set: episode `k` uses the seed
`--seed + EVAL_SEED_OFFSET + k` (`EVAL_SEED_OFFSET = 10_000_019`, outside the training seed
stream). The episodes run as one batched `DockingBatchGPU`: world `i` of a batch is reset with
exactly one held-out seed and only that world's FIRST episode is recorded, so fast successes
cannot dominate the number (the same protocol as `evaluate_greedy`).

Run it on the pod (the plan forbids training/sim on the laptop outside small smokes):

    python -m callosum.experiments.docking.eval \\
        --checkpoint runs/docking_K2_oracle_s0/latest.pt --input-mode oracle \\
        --episodes 128 --seed 0 --num-envs 64 --device cuda \\
        --out results_docking/docking_K2_oracle_s0_base0.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from callosum.common.metrics import EpisodeRecord, success_rate, time_to_success_stats
from callosum.experiments.cube_wrench.ppo_config import INPUT_MODES, cuda_visible
from callosum.experiments.cube_wrench.train import (
    EVAL_SEED_OFFSET,
    LatentInputBuilder,
    check_checkpoint_compat,
    config_from_payload,
    load_bijepa_weights,
    load_checkpoint,
    load_weights,
    make_bijepa,
    make_policies,
)
from callosum.experiments.docking.config import DockingConfig
from callosum.experiments.docking.env import DockingBatchGPU


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the evaluation CLI."""
    parser = argparse.ArgumentParser(
        description="Evaluate a wrench_ppo checkpoint (greedy policies) on Docking-v0."
    )
    parser.add_argument("--checkpoint", required=True, help="path to latest.pt")
    parser.add_argument(
        "--input-mode",
        choices=INPUT_MODES,
        default=None,
        help="policy input mode: none, oracle or predicted (default: the checkpoint's mode)",
    )
    parser.add_argument("--episodes", type=int, default=128, help="episodes to run")
    parser.add_argument("--seed", type=int, default=0, help="base episode seed")
    parser.add_argument(
        "--num-envs",
        type=int,
        default=64,
        help="worlds of one batched evaluation batch (episodes are covered in consecutive batches)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="torch device: cuda (default on a CUDA host), cuda:N or cpu (parity/CI)",
    )
    parser.add_argument("--out", default="results_docking.json", help="JSON output file")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error(f"--episodes must be >= 1, got {args.episodes}")
    if args.seed < 0:
        parser.error(f"--seed must be >= 0, got {args.seed}")
    if args.num_envs < 1:
        parser.error(f"--num-envs must be >= 1, got {args.num_envs}")
    if args.device is None:
        args.device = "cuda" if cuda_visible() else "cpu"
    if not args.device:
        parser.error("--device must be a non-empty torch device string")
    return args


def resolve_input_mode(payload: dict, args: argparse.Namespace) -> str:
    """The evaluation's policy input mode: the explicit flag, else the checkpoint's mode."""
    if args.input_mode is not None:
        saved = payload.get("input_mode")
        if saved is not None and saved != args.input_mode:
            raise ValueError(
                f"checkpoint was made with input_mode={saved!r}, --input-mode is "
                f"{args.input_mode!r}"
            )
        return args.input_mode
    saved = payload.get("input_mode")
    if saved is not None:
        return str(saved)
    legacy = payload.get("partner_mode")
    if legacy is not None:
        return str(legacy)
    raise ValueError(
        f"cannot infer the policy input mode of {args.checkpoint}; pass --input-mode "
        f"(one of {INPUT_MODES})"
    )


@torch.no_grad()
def evaluate(
    env_config: DockingConfig,
    env_mode: str,
    policies: list[torch.nn.Module],
    builder: LatentInputBuilder | None,
    agent_keys: tuple[str, ...],
    args: argparse.Namespace,
) -> tuple[list[EpisodeRecord], list[dict]]:
    """Greedy evaluation of `--episodes` held-out episodes on the batched docking env.

    Mirrors `callosum.experiments.cube_wrench.train.evaluate_greedy`: world `i` of a batch is
    reset with exactly one held-out seed (`args.seed + EVAL_SEED_OFFSET + episode`) and only
    that world's FIRST episode is recorded. The batches run `args.num_envs` worlds at a time;
    the terminal info dicts of the recorded episodes are returned alongside the records.
    """
    vec = DockingBatchGPU(
        args.num_envs,
        partner_mode=env_mode,
        config=env_config,
        seed=args.seed + EVAL_SEED_OFFSET,
        device=args.device,
    )
    max_control_steps = int(vec.config.max_control_steps)
    records: list[EpisodeRecord] = []
    infos: list[dict] = []
    try:
        while len(records) < args.episodes:
            batch = min(vec.num_envs, args.episodes - len(records))
            obs = vec.reset(seed=args.seed + EVAL_SEED_OFFSET + len(records))
            policy_obs = builder.reset(obs) if builder is not None else obs
            recorded = [False] * vec.num_envs
            for _step in range(max_control_steps + 1):
                actions = {}
                for name, policy in zip(agent_keys, policies):
                    action = policy.get_action(policy_obs[name], deterministic=True)
                    actions[name] = torch.clamp(action, -1.0, 1.0)
                result = vec.step(actions)
                done = result.terminated | result.truncated
                policy_obs = (
                    builder.step(result.obs, done.float()) if builder is not None else result.obs
                )
                done_rows = done.nonzero(as_tuple=False).flatten().cpu().tolist()
                if len(done_rows) != len(result.finished_returns):
                    raise RuntimeError(
                        "docking env contract broken: "
                        f"{len(done_rows)} worlds finished but "
                        f"{len(result.finished_returns)} finished statistics reported"
                    )
                for position, world in enumerate(done_rows):
                    if world >= batch or recorded[world]:
                        continue
                    recorded[world] = True
                    success = bool(result.finished_successes[position])
                    length = int(result.finished_lengths[position])
                    records.append(
                        EpisodeRecord(
                            success=success,
                            time_to_success=length if success else None,
                            decisions=length,
                        )
                    )
                    infos.append(result.finished_infos[position])
                if all(recorded[:batch]):
                    break
            else:
                raise RuntimeError(
                    "the docking evaluation did not finish the first episode of every world "
                    f"within {max_control_steps + 1} steps; the env's episode budget is broken"
                )
    finally:
        vec.close()
    return records, infos


def summarize(records: list[EpisodeRecord], infos: list[dict]) -> dict:
    """The JSON-ready metric block of one docking evaluation."""
    steps = np.asarray([record.decisions for record in records], dtype=np.float64)
    successes = sum(1 for record in records if record.success)
    time = time_to_success_stats(records)
    reasons = [str(info.get("failure_reason", "")) for info in infos]
    failures = len(records) - successes
    return {
        "episodes": len(records),
        "successes": successes,
        "failures": failures,
        "success_rate": success_rate(records),
        # `mean_episode_len` is the name the docking reports/summaries use; `steps_mean` keeps
        # the coop evaluator's JSON key so the two reports stay comparable.
        "mean_episode_len": float(np.mean(steps)),
        "steps_mean": float(np.mean(steps)),
        "steps_to_success_mean": None if time is None else time[0],
        "steps_to_success_std": None if time is None else time[1],
        "mean_diagnostic": float(np.mean([info["total_distance"] for info in infos])),
        "mean_left_distance": float(np.mean([info["left_distance"] for info in infos])),
        "mean_right_distance": float(np.mean([info["right_distance"] for info in infos])),
        "mean_separation": float(np.mean([info["separation"] for info in infos])),
        "min_separation": float(np.min([info["separation"] for info in infos])),
        "failure_breakdown": {
            "collision": sum(1 for reason in reasons if reason == "collision"),
            "station": sum(1 for reason in reasons if reason == "station"),
            "arena": sum(1 for reason in reasons if reason == "arena"),
            "timeout": sum(
                1 for reason, record in zip(reasons, records) if reason == "" and not record.success
            ),
            "success": successes,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Evaluate the checkpoint, print the summary and write the JSON report."""
    args = parse_args(argv)
    payload = load_checkpoint(args.checkpoint)
    cfg = config_from_payload(payload)
    if cfg.task != "docking":
        raise ValueError(
            f"checkpoint task is {cfg.task!r}; "
            "callosum/experiments/docking/eval.py evaluates --task docking checkpoints "
            "(the coop suite has callosum/experiments/coop_tasks/eval.py, the cube "
            "callosum/experiments/cube_wrench/eval.py)"
        )
    input_mode = resolve_input_mode(payload, args)
    env_mode, latent_dim = check_checkpoint_compat(payload, input_mode)
    env_config = cfg.coop_env_config()
    if not isinstance(env_config, DockingConfig):  # pragma: no cover - defensive
        raise TypeError(f"expected a DockingConfig, got {type(env_config)}")
    obs_delay_steps = int(env_config.obs_delay_steps)
    device = torch.device(args.device)
    policies = make_policies(
        env_mode,
        device,
        latent_dim=latent_dim,
        input_size=cfg.env_obs_size,
        action_dim=cfg.action_size,
    )
    load_weights(payload, policies, agent_keys=cfg.agent_keys)
    builder: LatentInputBuilder | None = None
    bijepa = make_bijepa(cfg, device)
    if bijepa is not None:
        load_bijepa_weights(payload, bijepa)
        bijepa.eval()
        builder = LatentInputBuilder(bijepa, device=device, agent_keys=cfg.agent_keys)

    print(
        f"eval {args.checkpoint} | task {cfg.task} | input_mode {input_mode} (env "
        f"partner_mode {env_mode}, obs_delay {obs_delay_steps}, observe_partner_velocity "
        f"{bool(env_config.observe_partner_velocity)}) | device {args.device} | "
        f"policy input {cfg.env_obs_size + latent_dim} | "
        f"{args.episodes} episodes from held-out seed {args.seed + EVAL_SEED_OFFSET} | "
        "greedy policies",
        flush=True,
    )
    records, infos = evaluate(env_config, env_mode, policies, builder, cfg.agent_keys, args)

    summary = summarize(records, infos)
    report = {
        "checkpoint": str(Path(args.checkpoint)),
        "task": cfg.task,
        "input_mode": input_mode,
        "partner_mode": env_mode,
        "obs_delay_steps": obs_delay_steps,
        "observe_partner_velocity": bool(env_config.observe_partner_velocity),
        "device": args.device,
        "policy_input_size": cfg.env_obs_size + latent_dim,
        "latent_dim": latent_dim,
        "seed": args.seed,
        "eval_seed_offset": EVAL_SEED_OFFSET,
        "episode_seed_range": [
            args.seed + EVAL_SEED_OFFSET,
            args.seed + EVAL_SEED_OFFSET + args.episodes - 1,
        ],
        "format": payload.get("format"),
        "checkpoint_update": payload.get("update"),
        **summary,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    time = summary["steps_to_success_mean"]
    breakdown = summary["failure_breakdown"]
    print(
        f"success_rate={summary['success_rate']:.3f} "
        f"({summary['successes']}/{summary['episodes']}, {summary['failures']} failures) | "
        f"failure_breakdown={breakdown} | "
        f"mean_distance={summary['mean_diagnostic']:.3f} | "
        f"steps={summary['mean_episode_len']:.1f} | "
        f"steps_to_success={'-' if time is None else f'{time:.1f}'}"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
