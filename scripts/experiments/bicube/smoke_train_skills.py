"""A3 end-to-end smoke driver: BC collection -> BC training -> IPPO -> held-out eval.

One pod job that exercises the whole A3 pipeline in the batched GPU skill env of A1 and
writes the numbers into ``<out-dir>/smoke_report.json``:

1. collect oracle transitions (`skills_bc.collect_oracle_dataset`),
2. BC-pretrain the two categorical policies (`skills_bc.train_bc`),
3. evaluate the BC checkpoint (held-out seeds, deterministic masked-argmax),
4. run the IPPO trainer from that BC checkpoint (`train_skills.run_training`),
5. evaluate the final IPPO checkpoint (`eval_skills.evaluate_checkpoint`).

Everything runs on the GPU pod only (user rule: no local runs); the driver is a smoke
test rather than an experiment: the A4 gate runs the grid with the full budget instead.
Exit code 0 only when the BC accuracy gate and the IPPO success gate pass.

    scripts/ops/pod_run.sh --no-push --dir /workspace/callosum-a3 \\
        --python /workspace/gpu-venv/bin/python \\
        --script scripts/experiments/bicube/smoke_train_skills.py -- \\
        --num-envs 64 --updates 200 --bc-epochs 200 \\
        --out-dir /workspace/skills-a3/smoke_none
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from callosum.experiments.bicube import skills_obs
from callosum.experiments.bicube.eval_skills import EvalConfig, evaluate_checkpoint
from callosum.experiments.bicube.skills_bc import (
    BCTrainConfig,
    collect_oracle_dataset,
    save_bc_checkpoint,
    to_jsonable,
    train_bc,
)

DEFAULT_BC_EPOCHS = 200
DEFAULT_UPDATES = 200
DEFAULT_BC_ACCURACY_GATE = 0.5
DEFAULT_SUCCESS_GATE = 0.3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI of the smoke driver."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument("--bc-epochs", type=int, default=DEFAULT_BC_EPOCHS)
    parser.add_argument("--bc-episodes", type=int, default=1, help="batched BC episodes")
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--decision-ticks", type=int, default=20)
    parser.add_argument("--max-ticks", type=int, default=800)
    parser.add_argument("--partner-mode", default="none", choices=skills_obs.PARTNER_OBS_MODES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-bc-accuracy", type=float, default=DEFAULT_BC_ACCURACY_GATE)
    parser.add_argument("--min-success", type=float, default=DEFAULT_SUCCESS_GATE)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument(
        "--out-dir", type=pathlib.Path, default=pathlib.Path("runs/skills_a3_smoke")
    )
    return parser.parse_args(argv)


def _finite_metrics(summary: dict) -> bool:
    """True when every numeric metric of the training rows is finite."""
    for row in summary["rows"]:
        for value in row.values():
            if isinstance(value, float) and not np.isfinite(value):
                return False
    return True


def main(argv: list[str] | None = None) -> int:
    """Run BC -> IPPO -> eval and write the smoke report; returns the exit code."""
    args = parse_args(argv)
    started = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"== A3 smoke == partner_obs={args.partner_mode} num_envs={args.num_envs} "
        f"updates={args.updates} bc_epochs={args.bc_epochs}",
        flush=True,
    )
    report: dict[str, object] = {
        "args": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
        },
        "passed": {},
    }

    # --- 1+2: BC collection and training ----------------------------------------------------
    from callosum.experiments.bicube.skills_env import BatchedSkillsEnv

    bc_config = BCTrainConfig(
        num_envs=args.num_envs,
        decision_ticks=args.decision_ticks,
        max_ticks=args.max_ticks,
        partner_obs=args.partner_mode,
        device=args.device,
        use_cuda_graph=not args.no_graph,
        episodes=args.bc_episodes,
        epochs=args.bc_epochs,
        seed=args.seed,
        output_dir=str(out_dir / "bc"),
        log_every=max(1, args.bc_epochs // 4),
    )
    bc_config.validate()
    build_started = time.perf_counter()
    env = BatchedSkillsEnv(config=bc_config.env_config())
    build_wall_s = time.perf_counter() - build_started
    collect_started = time.perf_counter()
    try:
        dataset = collect_oracle_dataset(env, episodes=args.bc_episodes, seed=args.seed)
    finally:
        env.close()
    collect_wall_s = time.perf_counter() - collect_started
    bc_result = train_bc(dataset, bc_config)
    bc_checkpoint = save_bc_checkpoint(out_dir / "bc" / "bc.pt", bc_result, dataset, bc_config)
    bc_accuracy = {
        role: float(bc_result.metrics["roles"][role]["val_accuracy"]) for role in ("left", "right")
    }
    bc_report = {
        "dataset": to_jsonable(dataset.meta),
        "build_wall_s": round(build_wall_s, 4),
        "collect_wall_s": round(collect_wall_s, 4),
        "training": to_jsonable(bc_result.metrics),
        "accuracy": bc_accuracy,
        "checkpoint": str(bc_checkpoint),
        "wall_s": round(bc_result.wall_s, 4),
    }
    report["bc"] = bc_report
    print(
        f"[smoke] BC: rows={dataset.num_samples()} "
        f"val_acc left={bc_accuracy['left']:.3f} right={bc_accuracy['right']:.3f} "
        f"collect={collect_wall_s:.1f}s train={bc_result.wall_s:.1f}s",
        flush=True,
    )

    # --- 3: BC-only evaluation --------------------------------------------------------------
    eval_started = time.perf_counter()
    bc_eval = evaluate_checkpoint(
        EvalConfig(
            checkpoint=str(bc_checkpoint),
            num_envs=args.num_envs,
            episodes=args.eval_episodes,
            decision_ticks=args.decision_ticks,
            max_ticks=args.max_ticks,
            seed=args.seed,
            device=args.device,
            use_cuda_graph=not args.no_graph,
            output_dir=str(out_dir / "eval_bc"),
        )
    )
    report["bc_eval"] = bc_eval["results"]
    print(
        f"[smoke] BC-only eval: success={bc_eval['results'][args.partner_mode]['success_rate']:.3f} "
        f"wall={time.perf_counter() - eval_started:.1f}s",
        flush=True,
    )

    # --- 4: IPPO from the BC checkpoint -----------------------------------------------------
    from callosum.experiments.bicube.train_skills import TrainSkillsConfig, run_training

    train_config = TrainSkillsConfig(
        num_envs=args.num_envs,
        decision_ticks=args.decision_ticks,
        max_ticks=args.max_ticks,
        partner_obs=args.partner_mode,
        device=args.device,
        use_cuda_graph=not args.no_graph,
        total_updates=args.updates,
        bc_checkpoint=str(bc_checkpoint),
        seed=args.seed,
        eval_every=max(1, min(args.updates, 25)),
        eval_episodes=args.eval_episodes,
        log_every=max(1, args.updates // 10),
        output_dir=str(out_dir / "ippo"),
    )
    train_config.validate()
    print("[smoke] IPPO training ...", flush=True)
    train_summary = run_training(train_config)
    report["ippo"] = {
        "final_eval": train_summary["final_eval"],
        "throughput": train_summary["throughput"],
        "wall_s": train_summary["wall_s"],
        "checkpoint": train_summary["checkpoint"],
        "bc_init": train_summary["bc_init"],
        "success_curve": [
            {
                "update": row["update"],
                "success_rate": row["success_rate"],
                "mean_return": row["mean_return"],
                "entropy_left": row["entropy_left"],
                "approx_kl_left": row["approx_kl_left"],
            }
            for row in train_summary["rows"]
        ],
    }

    # --- 5: final IPPO checkpoint evaluation ------------------------------------------------
    eval_started = time.perf_counter()
    ippo_eval = evaluate_checkpoint(
        EvalConfig(
            checkpoint=train_summary["checkpoint"],
            num_envs=args.num_envs,
            episodes=args.eval_episodes,
            decision_ticks=args.decision_ticks,
            max_ticks=args.max_ticks,
            seed=args.seed,
            device=args.device,
            use_cuda_graph=not args.no_graph,
            output_dir=str(out_dir / "eval_ippo"),
        )
    )
    report["ippo_eval"] = ippo_eval["results"]
    report["eval_wall_s"] = round(time.perf_counter() - eval_started, 4)

    # --- gates and report -------------------------------------------------------------------
    min_bc_accuracy = min(bc_accuracy.values())
    ippo_success = float(ippo_eval["results"][args.partner_mode]["success_rate"])
    bc_success = float(bc_eval["results"][args.partner_mode]["success_rate"])
    passed = {
        "bc_accuracy": bool(min_bc_accuracy >= args.min_bc_accuracy),
        "ippo_success": bool(ippo_success >= args.min_success),
        "finite_metrics": bool(_finite_metrics(train_summary)),
        "checkpoint_written": bool(pathlib.Path(train_summary["checkpoint"]).is_file()),
    }
    report["passed"] = passed
    report["summary"] = {
        "bc_min_val_accuracy": min_bc_accuracy,
        "bc_eval_success": bc_success,
        "ippo_eval_success": ippo_success,
        "updates_per_s": train_summary["throughput"]["updates_per_s"],
        "world_episodes_per_s": train_summary["throughput"]["world_episodes_per_s"],
        "control_ticks_per_s": (
            train_summary["rows"][-1]["control_ticks_per_s"] if train_summary["rows"] else 0.0
        ),
        "wall_s": round(time.perf_counter() - started, 4),
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(to_jsonable(report), indent=2))
    print("== A3 smoke summary ==", flush=True)
    print(
        f"BC min val accuracy {min_bc_accuracy:.3f} (gate {args.min_bc_accuracy:.2f}), "
        f"BC-only eval success {bc_success:.3f}, "
        f"IPPO eval success {ippo_success:.3f} (gate {args.min_success:.2f}), "
        f"updates/s {train_summary['throughput']['updates_per_s']:.2f}, "
        f"world episodes/s {train_summary['throughput']['world_episodes_per_s']:.1f}, "
        f"wall {report['summary']['wall_s']:.1f}s",
        flush=True,
    )
    print(f"wrote {out_dir / 'smoke_report.json'}", flush=True)
    if all(passed.values()):
        print("A3 SMOKE PASS", flush=True)
        return 0
    print(f"A3 SMOKE FAILED: {passed}", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
