"""A1 smoke/gate driver: batched skill-level GPU environment, random vs oracle policy.

Runs ``num_envs`` copies of the E1 scene on the GPU pod through the discrete skill
tokens of `skills_actions`, once with the scripted oracle schedule (the E1 plan in
tokens) and once with a uniformly random masked policy, and reports the success
rate, the ticks-to-success, the failure reasons and the measured throughput
(control ticks/s, environment steps/s, episodes/s at the chosen world count).

Everything runs on the GPU pod only (user rule, no local runs).  The pod command
(branch worktree with the uncommitted A1 files copied in):

    scripts/ops/pod_run.sh --no-push --dir /workspace/impl-skillsenv \\
        --file callosum/experiments/bicube/skills_actions.py:../callosum/... \\
        ... \\
        -- /workspace/gpu-venv/bin/python scripts/experiments/bicube/smoke_skills.py \\
        --num-envs 64 --episodes 2 --out /workspace/skills-smoke/smoke_skills.json

Exit code 0 only when the oracle batch reaches the success threshold, so the
script doubles as the A1 gate; the JSON is the machine-readable report.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.skills_env import BatchedSkillsEnv, SkillsEnvConfig

POLICIES: tuple[str, ...] = ("random", "oracle")
ORACLE_SUCCESS_THRESHOLD = 0.95


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI of the smoke driver."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=2, help="batched episodes per policy")
    parser.add_argument("--decision-ticks", type=int, default=20)
    parser.add_argument("--max-ticks", type=int, default=800)
    parser.add_argument("--num-variants", type=int, default=8)
    parser.add_argument("--partner-obs", default="oracle", choices=skills_obs.PARTNER_OBS_MODES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    parser.add_argument("--no-settle", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/skills_smoke.json"))
    return parser.parse_args(argv)


def random_actions(
    rng: np.random.Generator, masks: dict[str, np.ndarray], num_envs: int
) -> dict[str, np.ndarray]:
    """Uniformly sample one legal token per world and role from the action masks."""
    actions: dict[str, np.ndarray] = {}
    for role, mask in masks.items():
        chosen = np.empty(num_envs, dtype=np.int64)
        legal_rows = [np.nonzero(mask[row])[0] for row in range(num_envs)]
        for row, legal in enumerate(legal_rows):
            if legal.size == 0:  # pragma: no cover - WAIT is always legal
                raise RuntimeError(f"empty action mask at row {row} for {role!r}")
            chosen[row] = int(legal[rng.integers(legal.size)])
        actions[role] = chosen
    return actions


def oracle_actions(
    schedule: dict[str, tuple[int, ...]], decision_round: int, num_envs: int
) -> dict[str, np.ndarray]:
    """Token indices of the scripted E1 schedule for ``decision_round`` (past end = WAIT)."""
    actions: dict[str, np.ndarray] = {}
    for role, indices in schedule.items():
        wait = skills_actions.wait_index(role)
        index = int(indices[decision_round]) if decision_round < len(indices) else wait
        actions[role] = np.full(num_envs, index, dtype=np.int64)
    return actions


def summarise_policy(
    name: str,
    finals: list[dict[str, np.ndarray]],
    step_wall: float,
    num_envs: int,
    substeps: int,
) -> dict[str, object]:
    """Aggregate the per-episode final metrics and the measured throughput."""
    successes = np.concatenate([final["success"] for final in finals])
    ticks = np.concatenate([final["ticks"] for final in finals])
    reasons = np.concatenate([final["reason"].astype(str) for final in finals])
    angle = np.concatenate([final["layer_angle_deg"] for final in finals])
    dev = np.concatenate([final["cube_dev_mm"] for final in finals])
    holder_pads = np.concatenate([final["holder_pads"] for final in finals])
    turner_pads = np.concatenate([final["turner_pads"] for final in finals])
    episodes = int(successes.size)
    world_control_ticks = float(np.sum(ticks))  # control ticks executed by all worlds
    world_physics_steps = world_control_ticks * float(substeps)
    sim_step_calls = world_physics_steps / float(num_envs)  # batched mw.step calls
    failure_hist: dict[str, int] = {}
    for reason in reasons[~successes]:
        failure_hist[str(reason)] = failure_hist.get(str(reason), 0) + 1
    return {
        "policy": name,
        "episodes": episodes,
        "successes": int(successes.sum()),
        "success_rate": float(successes.mean()) if episodes else 0.0,
        "ticks_mean": float(ticks.mean()) if episodes else 0.0,
        "ticks_success_mean": float(ticks[successes].mean()) if successes.any() else None,
        "ticks_max": int(ticks.max()) if episodes else 0,
        "failure_reasons": failure_hist,
        "layer_angle_deg_success": (
            [round(float(value), 3) for value in angle[successes][:8]] if successes.any() else []
        ),
        "cube_dev_mm_success": (
            [round(float(value), 3) for value in dev[successes][:8]] if successes.any() else []
        ),
        "holder_pads_success": (
            [int(value) for value in holder_pads[successes][:8]] if successes.any() else []
        ),
        "turner_pads_success": (
            [int(value) for value in turner_pads[successes][:8]] if successes.any() else []
        ),
        "throughput": {
            "wall_s": round(step_wall, 4),
            # ``env_steps`` counts one physics step of one world (the A0 convention)
            "env_steps_per_s": world_physics_steps / step_wall if step_wall > 0 else 0.0,
            "control_ticks_per_s": world_control_ticks / step_wall if step_wall > 0 else 0.0,
            "sim_steps_per_s": sim_step_calls / step_wall if step_wall > 0 else 0.0,
            "episodes_per_s": episodes / step_wall if step_wall > 0 else 0.0,
            "episodes_per_hour": 3600.0 * episodes / step_wall if step_wall > 0 else 0.0,
        },
    }


def run_policy(
    env: BatchedSkillsEnv,
    policy: str,
    args: argparse.Namespace,
) -> tuple[list[dict[str, np.ndarray]], float]:
    """Run ``args.episodes`` batched episodes of one policy; returns finals and step wall time."""
    schedule = skills_actions.oracle_schedule_actions()
    max_rounds = int(np.ceil(args.max_ticks / max(args.decision_ticks, 1))) + 1
    rng = np.random.default_rng(int(args.seed) + (0 if policy == "oracle" else 7919))
    finals: list[dict[str, np.ndarray]] = []
    step_wall = 0.0
    for episode in range(args.episodes):
        env.reset(seed=int(args.seed) + episode)
        done = np.zeros(env.num_worlds, dtype=bool)
        decision_round = 0
        info: dict[str, object] = {"invalid_actions": 0}
        while not done.all() and decision_round < max_rounds:
            masks = env.action_masks()
            if policy == "oracle":
                actions = oracle_actions(schedule, decision_round, env.num_worlds)
            else:
                actions = random_actions(rng, masks, env.num_worlds)
            started = time.perf_counter()
            _, _, done, info = env.step(actions)
            step_wall += time.perf_counter() - started
            decision_round += 1
        final = env.final_info()
        finals.append(final)
        print(
            f"[{policy}] episode {episode}: rounds={decision_round} "
            f"success={int(final['success'].sum())}/{env.num_worlds} "
            f"ticks_mean={final['ticks'].mean():.0f} "
            f"layer_deg={final['layer_angle_deg'].mean():.1f} "
            f"dev_mm={final['cube_dev_mm'].mean():.2f} "
            f"invalid={info['invalid_actions']}",
            flush=True,
        )
    return finals, step_wall


def main(argv: list[str] | None = None) -> int:
    """Run the smoke; returns 0 when the oracle gate passes."""
    args = parse_args(argv)
    config = SkillsEnvConfig(
        num_envs=args.num_envs,
        decision_ticks=args.decision_ticks,
        max_ticks=args.max_ticks,
        partner_obs=args.partner_obs,
        num_variants=args.num_variants,
        seed=args.seed,
        device=args.device,
        use_cuda_graph=not args.no_graph,
        settle=not args.no_settle,
    )
    started = time.perf_counter()
    env = BatchedSkillsEnv(config=config)
    build_wall = time.perf_counter() - started
    diagnostics = env.diagnostics()
    diagnostics["build_wall_s"] = round(build_wall, 3)
    print("== batched skill env ==")
    print(json.dumps({key: diagnostics[key] for key in ("versions", "scene", "cuda_graph")}))
    print(
        f"nworld={env.num_worlds} decision_ticks={config.decision_ticks} "
        f"max_ticks={config.max_ticks} partner_obs={config.partner_obs} "
        f"variants={diagnostics['num_variants']} obs_dim={diagnostics['obs_dim']} "
        f"build={build_wall:.1f}s"
    )
    results: list[dict[str, object]] = []
    for policy in args.policies:
        finals, step_wall = run_policy(env, policy, args)
        results.append(
            summarise_policy(
                policy,
                finals,
                step_wall,
                env.num_worlds,
                diagnostics["substeps"],
            )
        )
    serialised_args = {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
    }
    report = {"args": serialised_args, "environment": diagnostics, "results": results}
    print("== results ==")
    for result in results:
        throughput = result["throughput"]
        print(
            f"[{result['policy']}] success={result['success_rate']:.3f} "
            f"({result['successes']}/{result['episodes']}) "
            f"ticks(success)={result['ticks_success_mean']} "
            f"env_steps/s={throughput['env_steps_per_s']:.0f} "
            f"sim_calls/s={throughput['sim_steps_per_s']:.0f} "
            f"control/s={throughput['control_ticks_per_s']:.0f} "
            f"ep/s={throughput['episodes_per_s']:.2f} "
            f"reasons={result['failure_reasons']}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")
    oracle = next((row for row in results if row["policy"] == "oracle"), None)
    if oracle is None:
        print("SMOKE SKIPPED (no oracle policy requested)")
        return 0
    if float(oracle["success_rate"]) >= ORACLE_SUCCESS_THRESHOLD:
        print("SKILLS SMOKE PASS")
        return 0
    print("SKILLS SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
