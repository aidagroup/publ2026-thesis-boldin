"""Staleness probe of the Bi-JEPA partner latents (PLAN.md "Bi-JEPA lead-цель", Этап 1).

Question the probe answers: at which future offset ``δ`` does the predicted partner latent
``ẑ(t)`` best explain the partner observation stream the agents actually see? The trainer's
synchronous aux target (``bijepa_target_lead = 0``) teaches ``ẑ(t)`` to reconstruct the
partner observation of the SAME control step; in the observation-delay regime
(``--obs-delay-steps K``) the whole stream -- the delayed observations AND the latents built
from them -- is shifted by ``K`` control steps, so by construction ``ẑ(t)`` can only track
the partner from ``K`` steps back. This probe measures that staleness instead of assuming
it, and its numbers are the pre-registered base the ``lead`` fix (Этап 5) is compared
against.

**Reading the offsets (the skill note).** The probed stream is the DELAYED observation
stream (what the policy input is built from), so its step ``t`` holds the observation the
env assembled at ``t - K``:

* column ``δ = 0``: ``ẑ(t) -> o_partner^delayed(t)`` -- the delayed present. This is
  EXACTLY the sync aux target (the window's last slot), so a sync-target checkpoint is
  pre-registered (PLAN.md Этап 1) to peak HERE;
* column ``δ = K``: ``ẑ(t) -> o_partner^delayed(t + K) = o_partner(t)`` -- the TRUE present
  of the partner. In a delayed stream THIS COLUMN CORRESPONDS TO THE TRUE PRESENT. For a
  sync-target checkpoint it scores NOTICEABLY BELOW the ``δ = 0`` peak -- that gap is the
  numerical measure of the ``K``-step staleness. A successful ``bijepa_target_lead = K``
  shifts the peak to this column (``lead = K + 1`` -- to ``δ = K + 1``);
* column ``δ > K``: anticipation -- explaining the partner's future (beyond what a positive
  ``bijepa_target_lead`` trains for).

Pairs are only formed within one episode: a pair ``(t, t + δ)`` is dropped when the
collected ``done`` flags show a reset of that env anywhere in ``(t, t + δ]`` (the trainer's
``dones`` convention: ``done[s]`` is the flag BEFORE step ``s``, see
``compute_advantages``). The probe itself is
`callosum.common.bijepa_probe.ridge_probe` (closed-form ridge, held-out split inside)
swept over ``δ``; a synthetic-shift unit test pins that the R² peak lands in the correct
``δ`` column.

Modes:

* offline probe (default, anywhere): ``--stream <file.pt>`` sweeps the ridge probes for both
  directions and prints/writes the per-δ R²/MSE table;
* collection (``--collect``, POD ONLY): roll a trained ``predicted`` checkpoint
  (``runs/obsdelay_<task>_K<K>_predicted_s<seed>/latest.pt``) the standard greedy
  evaluation way (the `LatentInputBuilder`/latent path of
  `callosum.experiments.coop_tasks.eval`) and save the stream -- the delayed observations
  of both agents, ``ẑ`` of both directions and the ``done`` flags -- to a ``.pt`` file.
  ALL experiment imports (the trainer helpers included: importing any `cube_wrench`
  submodule registers the gym id through the package's MuJoCo env) live inside the CLI
  functions, so ``--help`` and the offline probe import and run on a machine without
  mujoco. Do not run the collection on the Mac (PLAN.md: no simulations locally).

Typical pod session:

    python scripts/analysis/probe_latent_staleness.py --collect \
        --checkpoint runs/obsdelay_cartpole_K2_predicted_s0/latest.pt \
        --num-envs 32 --steps 500 --backend warp --device cuda \
        --out staleness_stream_cartpole_K2.pt
    python scripts/analysis/probe_latent_staleness.py \
        --stream staleness_stream_cartpole_K2.pt --out staleness_cartpole_K2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from callosum.common.bijepa_probe import ridge_probe

STREAM_FORMAT = 1
"""Format of the collected stream files (tensors + plain containers only)."""

_BACKENDS = ("cpu", "warp")
"""Env backends of the collection mode -- mirrors `ppo_config.BACKENDS` (kept local so the
CLI parses without importing any `callosum.experiments` submodule, whose package `__init__`
registers the gym id through the MuJoCo env)."""


def _cuda_visible() -> bool:
    """Whether a CUDA device looks available -- mirrors `ppo_config.cuda_visible` (local
    for the same mujoco-free-CLI reason as `_BACKENDS`)."""
    import shutil

    if not sys.platform.startswith("linux"):
        return False
    return Path("/dev/nvidia0").exists() or shutil.which("nvidia-smi") is not None


# --- pure core (numpy/torch only, unit-tested on the Mac) ----------------------------------


def pair_stream(
    z_hat: torch.Tensor,
    partner_obs: torch.Tensor,
    delta: int,
    done: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align a predicted-latent stream with a delayed target stream at offset `delta`.

    The inputs are streams of one rollout: `z_hat` is `(steps, num_envs, d)` (or
    `(steps, d)` for a single stream) of predicted partner latents at time `t`,
    `partner_obs` the same leading shape of partner observations, and `delta >= 0` the
    future offset of the target (`delta = 0` is the same step). With `done` (the trainer's
    convention: `done[t, e]` is the flag BEFORE step `t`, i.e. env `e` was reset at the end
    of step `t - 1`), a pair `(t, t + delta)` is kept only when no reset of that env falls
    into `(t, t + delta]`, i.e. `done[t + 1 .. t + delta, e] == 0`.

    Returns:
        `(features, targets)`, both 2-D `(n_pairs, ...)`: the rows of `z_hat` at `t` and of
        `partner_obs` at `t + delta`, time-major flattened (step outer, env inner).

    Raises:
        ValueError: for mismatched stream shapes, a negative `delta`, or a `delta` so large
            that no `(t, t + delta)` pair fits into the stream.
    """
    if z_hat.ndim == 2:
        z_hat = z_hat.unsqueeze(1)
    if partner_obs.ndim == 2:
        partner_obs = partner_obs.unsqueeze(1)
    if z_hat.ndim != 3 or partner_obs.ndim != 3:
        raise ValueError(
            "pair_stream expects (steps, num_envs, width) or (steps, width) streams, got "
            f"{tuple(z_hat.shape)} and {tuple(partner_obs.shape)}"
        )
    steps, num_envs, _ = z_hat.shape
    if partner_obs.shape[0] != steps or partner_obs.shape[1] != num_envs:
        raise ValueError(
            f"stream lengths differ: z_hat {tuple(z_hat.shape)}, partner_obs "
            f"{tuple(partner_obs.shape)}"
        )
    if delta < 0:
        raise ValueError(f"delta must be >= 0, got {delta}")
    future_steps = steps - delta
    if future_steps <= 0:
        raise ValueError(f"delta {delta} leaves no pairs in a {steps}-step stream")
    if done is not None:
        if done.ndim == 1:
            done = done.unsqueeze(1)
        if done.shape != (steps, num_envs):
            raise ValueError(
                f"done must be (steps, num_envs) = ({steps}, {num_envs}), got {tuple(done.shape)}"
            )
        mask = torch.ones(future_steps, num_envs, dtype=torch.bool)
        for offset in range(1, delta + 1):
            # done[t + offset] == 1 ends the episode between the pair's two steps.
            mask &= done[offset : offset + future_steps] == 0
    else:
        mask = torch.ones(future_steps, num_envs, dtype=torch.bool)
    features = z_hat[:future_steps][mask]
    targets = partner_obs[delta:][mask]
    return features, targets


def staleness_probe(
    z_hat: torch.Tensor,
    partner_obs: torch.Tensor,
    deltas: list[int],
    done: torch.Tensor | None = None,
    *,
    ridge: float = 1e-2,
    test_fraction: float = 0.25,
    seed: int = 0,
) -> dict:
    """Ridge probes `ẑ(t) -> o_partner^delayed(t + δ)` for every `delta`; rows + the peak.

    Every column reuses `callosum.common.bijepa_probe.ridge_probe` (its held-out split and
    R² definition), so the numbers are comparable across columns and runs. Columns with
    fewer than two surviving pairs are reported with `r2 = None`.

    Args:
        z_hat: `(steps, num_envs, d)` predicted partner latents (or `(steps, d)`).
        partner_obs: Same leading shape; the delayed partner observation stream.
        deltas: Non-negative offsets to sweep. In a stream delayed by `K`, `delta = K` is
            the TRUE present (see the module docstring).
        done: Optional `(steps, num_envs)` done flags masking cross-episode pairs.
        ridge, test_fraction, seed: Passed through to `ridge_probe`.

    Returns:
        `{"rows": [{delta, n_pairs, mse, r2, baseline_mse}, ...], "peak_delta": int | None}`
        with `peak_delta` the argmax-R² column over the scored rows.
    """
    rows: list[dict] = []
    for delta in deltas:
        try:
            features, targets = pair_stream(z_hat, partner_obs, delta, done)
        except ValueError:
            # A δ too large for the stream (short stream, wide sweep) kills only its own
            # column: report it unscored instead of crashing the whole sweep.
            rows.append(
                {"delta": int(delta), "n_pairs": 0, "mse": None, "r2": None, "baseline_mse": None}
            )
            continue
        row: dict = {"delta": int(delta), "n_pairs": int(features.shape[0])}
        if features.shape[0] >= 2:
            metrics = ridge_probe(
                features,
                targets,
                ridge=ridge,
                test_fraction=test_fraction,
                seed=seed,
            )
            row["mse"] = metrics["mse"]
            row["r2"] = metrics["r2"]
            row["baseline_mse"] = metrics["baseline_mse"]
        else:
            row["mse"] = row["r2"] = row["baseline_mse"] = None
        rows.append(row)
    scored = [row for row in rows if row["r2"] is not None]
    peak_delta = max(scored, key=lambda row: row["r2"])["delta"] if scored else None
    return {"rows": rows, "peak_delta": peak_delta}


def render_table(result: dict, delay: int) -> str:
    """The per-δ probe rows as a markdown table, annotating the true-present column."""
    lines = [
        "| delta | note | n_pairs | r2 | mse | baseline_mse |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        note = ""
        if delay > 0 and row["delta"] == delay:
            note = "**K, true present**"
        elif row["delta"] == 0:
            note = "delayed present"
        r2 = "-" if row["r2"] is None else f"{row['r2']:.4f}"
        mse = "-" if row["mse"] is None else f"{row['mse']:.6g}"
        baseline = "-" if row["baseline_mse"] is None else f"{row['baseline_mse']:.6g}"
        lines.append(f"| {row['delta']} | {note} | {row['n_pairs']} | {r2} | {mse} | {baseline} |")
    peak = result["peak_delta"]
    lines.append("")
    lines.append(
        f"R² peak at delta = {peak} (delay K = {delay}; sync-target expectation: peak at 0 "
        "-- its own training target; a successful lead=K moves the peak to K)"
    )
    return "\n".join(lines)


# --- stream collection (POD ONLY; heavy imports live inside this function) -----------------


def _to_torch(obs: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """The vec env's observation dict as float32 tensors on `device` (CPU envs are numpy)."""
    return {
        key: (
            value.to(device=device, dtype=torch.float32)
            if torch.is_tensor(value)
            else torch.as_tensor(value, device=device, dtype=torch.float32)
        )
        for key, value in obs.items()
    }


def collect_stream(args: argparse.Namespace) -> dict:
    """Roll a `predicted` checkpoint the eval way and return the stream payload to save.

    The checkpoint is loaded and rolled exactly like
    `callosum.experiments.coop_tasks.eval` does it (greedy policies, `LatentInputBuilder`
    from the own-observation history, held-out seeds behind `EVAL_SEED_OFFSET`), but the
    loop records instead of scoring: per control step it stores the DELAYED env observation
    of both agents, both directions' predicted latents `ẑ` (the second block of the built
    policy input) and the done flags in the trainer's before-step convention. The heavy
    mujoco/coop-env imports are here on purpose: they must not run at module level, so
    `--help` and the offline probe stay usable without the simulator.

    Returns:
        The saved-payload dict (`torch.save`d by the caller): metadata plus `done`
        `(steps, num_envs)`, `obs` / `z_hat` dicts of `(steps, num_envs, width)` tensors,
        all moved to the CPU so the file is portable.
    """
    # Even the trainer import is lazy: importing any `callosum.experiments.cube_wrench`
    # submodule runs the package's `__init__`, which registers the gym id by importing the
    # MuJoCo env. The coop GPU/CPU env imports below are lazy for the same reason.
    from callosum.experiments.cube_wrench.ppo_config import TASKS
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

    coop_tasks = tuple(task for task in TASKS if task not in ("cube", "docking"))
    if args.checkpoint is None:
        raise SystemExit(
            "--collect needs --checkpoint runs/obsdelay_<task>_K<K>_predicted_s<seed>/latest.pt"
        )
    payload = load_checkpoint(args.checkpoint)
    cfg = config_from_payload(payload)
    if cfg.task not in coop_tasks:
        raise SystemExit(
            f"checkpoint task is {cfg.task!r}; the staleness collection supports the coop "
            f"tasks {coop_tasks} (the delay regime runs there)"
        )
    saved_input = payload.get("input_mode") or payload.get("partner_mode")
    input_mode = str(saved_input) if saved_input is not None else "none"
    if input_mode != "predicted":
        raise SystemExit(
            f"checkpoint input_mode is {input_mode!r}; the staleness probe needs a "
            "predicted (Bi-JEPA) checkpoint with a saved ẑ stream"
        )
    env_mode, latent_dim = check_checkpoint_compat(payload, input_mode)
    device = torch.device(args.device)
    keys = cfg.agent_keys
    obs_dim = cfg.env_obs_size
    policies = make_policies(
        env_mode, device, latent_dim=latent_dim, input_size=obs_dim, action_dim=cfg.action_size
    )
    load_weights(payload, policies, agent_keys=keys)
    bijepa = make_bijepa(cfg, device)
    if bijepa is None:
        raise SystemExit("checkpoint config has use_bijepa=False; no ẑ stream to collect")
    load_bijepa_weights(payload, bijepa)
    bijepa.eval()
    builder = LatentInputBuilder(bijepa, device=device, agent_keys=keys)

    env_config = cfg.coop_env_config()
    seed = args.seed + EVAL_SEED_OFFSET
    num_envs = args.num_envs
    steps = args.steps
    torch_io: bool
    if args.backend == "warp":
        from callosum.experiments.coop_tasks.env_gpu import CoopBatchGPU

        vec = CoopBatchGPU(
            cfg.task,
            num_envs,
            partner_mode=env_mode,
            config=env_config,
            seed=seed,
            device=args.device,
        )
        torch_io = True
    else:
        print(
            "warning: the coop CPU loop is for parity checks only; collect on the pod with "
            "--backend warp --device cuda",
            flush=True,
        )
        from callosum.experiments.coop_tasks.vec_env import VecCoopEnv

        vec = VecCoopEnv(cfg.task, num_envs, env_mode, config=env_config, seed=seed)
        torch_io = False

    obs_streams = {name: torch.zeros(steps, num_envs, obs_dim, device=device) for name in keys}
    z_streams = {name: torch.zeros(steps, num_envs, latent_dim, device=device) for name in keys}
    done_stream = torch.zeros(steps, num_envs, device=device)
    print(
        f"collecting {steps} steps x {num_envs} envs of {cfg.task} "
        f"(obs_delay {getattr(env_config, 'obs_delay_steps', 0)}, input_mode {input_mode}, "
        f"greedy policies, held-out seed {seed}) from {args.checkpoint}",
        flush=True,
    )
    try:
        obs = _to_torch(vec.reset(seed=seed), device)
        inputs = builder.reset(obs)
        next_done = torch.zeros(num_envs, device=device)
        for step in range(steps):
            done_stream[step] = next_done
            for name in keys:
                obs_streams[name][step] = obs[name]
                # The built policy input is [own observation, ẑ_partner]: the second block
                # IS the direction's predicted latent (`LatentInputBuilder._augment`).
                z_streams[name][step] = inputs[name][:, obs_dim:]
            actions = {}
            for name, policy in zip(keys, policies):
                action = policy.get_action(inputs[name], deterministic=True)
                clipped = torch.clamp(action, -1.0, 1.0)
                actions[name] = clipped if torch_io else clipped.cpu().numpy()
            result = vec.step(actions)
            obs = _to_torch(result.obs, device)
            terminated = torch.as_tensor(result.terminated, device=device)
            truncated = torch.as_tensor(result.truncated, device=device)
            next_done = (terminated | truncated).float()
            inputs = builder.step(obs, next_done)
    finally:
        vec.close()
    return {
        "format": STREAM_FORMAT,
        "task": cfg.task,
        "checkpoint": str(args.checkpoint),
        "obs_delay_steps": int(getattr(env_config, "obs_delay_steps", 0)),
        "agent_keys": tuple(keys),
        "obs_dim": obs_dim,
        "latent_dim": latent_dim,
        "num_envs": num_envs,
        "steps": steps,
        "seed": args.seed,
        "eval_seed_offset": EVAL_SEED_OFFSET,
        "greedy": True,
        "done": done_stream.cpu(),
        "obs": {name: obs_streams[name].cpu() for name in keys},
        "z_hat": {name: z_streams[name].cpu() for name in keys},
    }


# --- CLI -----------------------------------------------------------------------------------


def default_deltas(delay: int) -> list[int]:
    """The δ sweep of a stream delayed by `K`: `0 .. 2K + 2` (PLAN.md Этап 1)."""
    return list(range(2 * delay + 3))


def parse_deltas(text: str | None, delay: int) -> list[int]:
    """The `--deltas` list or `default_deltas(delay)`; validates non-negative ints.

    Raises:
        SystemExit: with a clean message for any unparsable token (empty tokens, words,
            negative values), instead of a raw `ValueError` traceback.
    """
    if text is None:
        return default_deltas(delay)
    try:
        deltas = [int(item) for item in text.split(",")]
    except ValueError:
        raise SystemExit(
            f"--deltas must be comma-separated non-negative ints, got {text!r}"
        ) from None
    if not deltas or any(delta < 0 for delta in deltas):
        raise SystemExit(f"--deltas must be comma-separated non-negative ints, got {text!r}")
    return deltas


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the probe CLI (see the module docstring for the two modes).

    Deliberately imports no `callosum.experiments` submodule (their package `__init__`
    registers the gym id through the MuJoCo env): `--help` must work without mujoco; the
    collection imports arrive in `collect_stream`.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stream",
        default=None,
        help="collected stream .pt for the offline probe (the default mode)",
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="POD ONLY: roll --checkpoint and save the (obs, ẑ, done) stream",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="runs/obsdelay_<task>_K<K>_predicted_s<seed>/latest.pt (--collect)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=32, help="worlds of the collection rollout (--collect)"
    )
    parser.add_argument(
        "--steps", type=int, default=500, help="control steps to collect (--collect)"
    )
    parser.add_argument(
        "--backend",
        choices=("auto",) + _BACKENDS,
        default="auto",
        help="collection backend: auto (warp when a CUDA device is visible), warp or cpu",
    )
    parser.add_argument("--device", default=None, help="torch device of the collection")
    parser.add_argument("--seed", type=int, default=0, help="held-out eval seed base (--collect)")
    parser.add_argument(
        "--deltas",
        default=None,
        help="comma-separated δ list (default: 0..2K+2 from the stream's obs_delay_steps)",
    )
    parser.add_argument("--ridge", type=float, default=1e-2, help="ridge coefficient of the probes")
    parser.add_argument(
        "--out",
        default=None,
        help="output file: the collected stream (.pt, --collect) or the report JSON (probe)",
    )
    args = parser.parse_args(argv)
    if args.collect:
        # Standing rule (PLAN.md): simulations run on the pod only. The collection rolls a
        # real env, so refuse it outright on any non-Linux host (the Mac) instead of
        # warning -- parse_args is mujoco-free, so this fails before anything is built.
        if sys.platform != "linux":
            raise SystemExit(
                "--collect runs simulator rollouts and is POD ONLY: refusing to collect on "
                f"a {sys.platform} host (run it on the pod, e.g. --backend warp --device cuda)"
            )
        if args.checkpoint is None:
            parser.error("--collect needs --checkpoint")
        if args.num_envs < 1 or args.steps < 2:
            parser.error(
                f"--num-envs >= 1 and --steps >= 2 required, got {args.num_envs}/{args.steps}"
            )
        if args.backend == "auto":
            args.backend = "warp" if _cuda_visible() else "cpu"
        if args.backend == "warp" and args.device is None:
            args.device = "cuda"
        if args.device is None:
            args.device = "cpu"
        if args.out is None:
            args.out = "staleness_stream.pt"
    else:
        if args.stream is None:
            parser.error("give --stream <file.pt> for the offline probe, or --collect")
        if args.device is None:
            args.device = "cpu"
        if args.out is None:
            args.out = "staleness_report.json"
    return args


def run_probe(args: argparse.Namespace) -> int:
    """The offline probe: sweep δ for both directions of a collected stream."""
    stream = torch.load(args.stream, map_location="cpu", weights_only=True)
    if stream.get("format") != STREAM_FORMAT:
        raise SystemExit(
            f"{args.stream}: unsupported stream format {stream.get('format')!r} "
            f"(expected {STREAM_FORMAT})"
        )
    delay = int(stream.get("obs_delay_steps", 0))
    deltas = parse_deltas(args.deltas, delay)
    keys = tuple(stream["agent_keys"])
    done = stream["done"]
    report = {
        "stream": str(args.stream),
        "checkpoint": stream.get("checkpoint"),
        "task": stream.get("task"),
        "obs_delay_steps": delay,
        "deltas": deltas,
        "directions": {},
    }
    print(
        f"staleness probe of {args.stream} | task {stream.get('task')} | delay K = {delay} "
        f"| steps {stream.get('steps')} x envs {stream.get('num_envs')} | δ sweep {deltas}"
    )
    for index, name in enumerate(keys):
        partner = keys[1 - index]
        z_hat = stream["z_hat"][name]
        target_obs = stream["obs"][partner]
        result = staleness_probe(
            z_hat,
            target_obs,
            deltas,
            done=done,
            ridge=args.ridge,
        )
        direction = f"{name} -> {partner}"
        report["directions"][direction] = result
        print(f"\n### {direction} (ẑ predicted by {name} vs the delayed obs of {partner})")
        print(render_table(result, delay))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: collection (pod) or the offline δ sweep."""
    args = parse_args(argv)
    if args.collect:
        stream = collect_stream(args)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(stream, out)
        print(
            f"wrote {out} | probe it with: "
            f"python scripts/analysis/probe_latent_staleness.py --stream {out}"
        )
        return 0
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
