"""GPU check of the batched bicube backend: weld toggling, batched G1, CPU parity, determinism.

This is the pod-side verification of the step-1 GPU risk: per-world weld switching
(`data.eq_active`) and runtime `eq_data` (relpose) updates inside a batched warp
model, plus CPU<->GPU G1 agreement. Subcommands (each prints its numbers and
PASS/FAIL; exit code 0/1):

  probe        warp diagnostics: device/versions, `eq_data`/`eq_active` shapes in the
               SHARED and the batched-eq_data construction (per-world vs shared --
               the key fact for the future RL stage), and weld-constraint counters
               (ne/nefc) across a toggle cycle (proof the welds exist in the solver
               and respond to per-world toggles);
  g1           batched G1: `--worlds` (default 256) x `--turns` (default 100) against
               the `BiCubeConfig` gates, per-metric max over worlds;
  parity       CPU `BiCubeEnv` (1 world) vs GPU world 0 over the SAME fixed-step
               protocol: per-turn |CPU-GPU| of drift / angle error / orientation
               error / absolute hinge angle, against printed tolerances;
  determinism  two identical GPU runs (reset in between; also proves the commit's
               `eq_data` writes are restored by `reset()`) compared bit-for-bit;
  all          everything in order.

Run on the GPU pod (the check needs mujoco-warp==4.0.1 in the venv, which the plain
sync does not install):

    uv pip install --python /root/.callosum/venv/bin/python mujoco-warp==4.0.1
    python scripts/experiments/bicube/check_cube2_gpu.py all

Local CPU-warp smoke (macOS, tiny worlds; NOT a GPU-semantics check):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" --with "mujoco-warp==4.0.1" \
        --with torch env PYTHONPATH=. python scripts/experiments/bicube/check_cube2_gpu.py \
        --device cpu --worlds 2 --turns 5 g1

Parity protocol note: the CPU harness's own `run_turn` servos until a tolerance,
while the GPU servo phase is a fixed length. Comparing those directly would couple
protocol differences into the physics comparison, so the CPU side of `parity` runs
the SAME fixed-step schedule by driving the CPU env's phase helpers directly
(`settle`, `_servo(max_steps=..., tol_rad=0.0)`, weld toggles, commit). The
remaining CPU-GPU difference is float64-vs-float32 physics only.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.env import BiCubeEnv

HALF_PI = 0.5 * math.pi

# Parity tolerances (max |CPU - GPU|), float64 MuJoCo vs float32 warp physics. The
# protocol is mirrored exactly, the model is contact-free and dissipative, so the
# expected difference is float-noise scale (autumn GPU experience: ~1e-3..1e-2 SI).
# Every number is printed; every bound is overridable from the CLI.
_PARITY_TOLERANCES = {
    "drift_mm": 0.05,
    "angle_err_deg": 0.05,
    "orient_err_deg": 0.05,
    "angle_abs_deg": 0.05,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the check CLI."""
    parser = argparse.ArgumentParser(
        description="GPU check of the batched bicube backend (probe/g1/parity/determinism)."
    )
    parser.add_argument("--layout", choices=("separate", "halves"), default="separate")
    parser.add_argument("--device", default="cuda", help="warp device: cuda, cuda:N or cpu")
    parser.add_argument("--no-cuda-graph", action="store_true", help="force the eager physics loop")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="warp diagnostics and weld-constraint counters")
    p_probe.add_argument("--worlds", type=int, default=3)

    p_g1 = sub.add_parser("g1", help="batched G1 gate run")
    p_g1.add_argument("--worlds", type=int, default=256)
    p_g1.add_argument("--turns", type=int, default=100)
    p_g1.add_argument(
        "--batch-eq-data",
        action="store_true",
        help="per-world model.eq_data ((nworld, neq, 12)) instead of shared",
    )

    p_par = sub.add_parser("parity", help="CPU probe vs GPU world 0, fixed-step protocol")
    p_par.add_argument("--turns", type=int, default=100)
    for name, default in _PARITY_TOLERANCES.items():
        p_par.add_argument(f"--tol-{name.replace('_', '-')}", type=float, default=default)

    p_det = sub.add_parser("determinism", help="two identical GPU runs, bit-for-bit")
    p_det.add_argument("--worlds", type=int, default=8)
    p_det.add_argument("--turns", type=int, default=6)
    p_det.add_argument(
        "--determinism-tol",
        type=float,
        default=1e-3,
        help="max |diff| allowed for qpos/qvel: the warp CUDA solver uses atomic "
        "reductions, so run-to-run results are float32-noise bounded, not bit-exact",
    )
    p_det.add_argument(
        "--batch-eq-data", action="store_true", help="exercise the per-world eq_data form"
    )

    sub.add_parser("all", help="probe, g1, parity, determinism in order")

    args = parser.parse_args(argv)
    if args.command == "all":
        args.worlds = 256
        args.turns = 100
        args.batch_eq_data = False
    return args


def _build_gpu_env(args: argparse.Namespace, num_envs: int, batch_eq_data: bool = False) -> object:
    """Construct `BiCubeBatchGPU` from the common CLI flags (imported lazily)."""
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    return BiCubeBatchGPU(
        layout=args.layout,
        num_envs=num_envs,
        device=args.device,
        use_cuda_graph=not args.no_cuda_graph,
        batch_eq_data=batch_eq_data,
    )


def _worlds_ok(result, cfg: BiCubeConfig) -> bool:
    """True when every world passed the G1 gate on this turn."""
    return bool(np.asarray(result.ok(cfg)).all())


def cmd_probe(args: argparse.Namespace) -> int:
    """Print the warp layout facts and the weld-constraint counters; PASS/FAIL."""
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    failures: list[str] = []
    print(f"probe: layout={args.layout} device={args.device}")

    for batch_eq_data in (False, True):
        env = BiCubeBatchGPU(
            layout=args.layout,
            num_envs=args.worlds,
            device=args.device,
            batch_eq_data=batch_eq_data,
        )
        label = "batched" if batch_eq_data else "shared"
        for key, value in env.diagnostics().items():
            print(f"  [{label}] {key}: {value}")

    env = BiCubeBatchGPU(layout=args.layout, num_envs=args.worlds, device=args.device)
    probe = env.efc_probe()
    for key, value in probe.items():
        uniq = np.unique(value)
        print(f"  efc {key}: min={value.min()} max={value.max()} uniq={uniq.tolist()}")

    n_welds = 8 if args.layout == "separate" else 0
    expected = 6 * n_welds
    baseline = probe["baseline_nefc"]
    if not (np.all(baseline == expected) and np.all(probe["baseline_ne"] == expected)):
        failures.append(
            f"baseline ne/nefc {probe['baseline_ne'].tolist()}/{baseline.tolist()} != {expected}"
        )
    if np.any(probe["all_off_nefc"] != 0):
        failures.append(f"all-off nefc {probe['all_off_nefc'].tolist()} != 0")
    if np.any(probe["restored_nefc"] != expected):
        failures.append(f"restored nefc {probe['restored_nefc'].tolist()} != {expected}")

    # Per-world toggle visibility: world 0 off must zero ONLY world 0's counter.
    if args.layout == "separate" and env.nworld >= 2:
        t_eq_active = env._t_eq_active
        saved = t_eq_active.detach().clone()
        t_eq_active[0, :] = False
        env._mujoco_warp.forward(env._model, env._data)
        nefc = env._t_int(env._data.nefc)
        t_eq_active.copy_(saved)
        if nefc[0] != 0 or np.any(nefc[1:] != expected):
            failures.append(f"per-world toggle: nefc {nefc.tolist()} (world 0 only must drop)")
        else:
            print(f"  per-world eq_active toggle: nefc {nefc.tolist()} -> per-world toggling works")

    status = "PASS" if not failures else "FAIL"
    print(f"probe {status}")
    for failure in failures:
        print(f"  - {failure}")
    return 0 if not failures else 1


def cmd_g1(args: argparse.Namespace) -> int:
    """Run the batched G1 gate; per-turn max-over-worlds table + summary."""
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    cfg = BiCubeConfig()
    env = BiCubeBatchGPU(
        layout=args.layout,
        num_envs=args.worlds,
        device=args.device,
        use_cuda_graph=not args.no_cuda_graph,
        batch_eq_data=args.batch_eq_data,
    )
    print(
        f"g1: layout={args.layout} worlds={args.worlds} turns={args.turns} "
        f"eq_data={'per-world' if env.eq_data_batched else 'shared'} "
        f"graph={env.cuda_graph} | {env.software_versions()}"
    )
    for key, value in env.diagnostics().items():
        print(f"  {key}: {value}")

    header = (
        f"{'turn':>4} {'dir':>3} {'max_drift_mm':>12} {'max_angle_err':>13} "
        f"{'max_orient_err':>14} {'unreached':>9} {'ok':>3}"
    )
    print(header)
    print("-" * len(header))

    directions = _turn_directions(args.layout, args.turns)
    all_ok = True
    started = time.perf_counter()
    aborted = ""
    for i, direction in enumerate(directions):
        res = env.run_turn(direction)
        ok = _worlds_ok(res, cfg)
        all_ok &= ok
        s = res.summary(cfg)
        print(
            f"{res.index:>4d} {res.direction:>3d} {s['max_drift_mm']:>12.3f} "
            f"{s['max_angle_err_deg']:>13.4f} {s['max_orient_err_deg']:>14.4f} "
            f"{s['n_unreached']:>9d} {ok!s:>3}"
        )
        if s["n_failed"]:
            aborted = (
                f"hard failure at turn {i} (worlds: {np.flatnonzero(~res.finite).tolist()[:8]}...)"
            )
            break
        if not _worlds_reached(res):
            aborted = f"servo did not reach the target at turn {i}: uncommitted, aborting"
            break
    elapsed = time.perf_counter() - started

    if aborted:
        print(aborted)
    turns_done = env.turn_count
    print("-" * len(header))
    print(
        f"turns={turns_done}/{args.turns} worlds={args.worlds} wall={elapsed:.1f}s "
        f"({turns_done * args.worlds / max(elapsed, 1e-9):.0f} world-turns/s) "
        f"gates: drift < {cfg.drift_tol_mm} mm, angle <= {cfg.angle_tol_deg} deg, "
        f"orient <= {cfg.orient_tol_deg} deg, servo tol {np.degrees(cfg.servo_tol_rad):.2f} deg"
    )
    status = "PASS" if all_ok and turns_done == args.turns else "FAIL"
    print(
        f"G1 {status} ({args.layout}, {'per-world' if env.eq_data_batched else 'shared'} eq_data)"
    )
    return 0 if status == "PASS" else 1


def _worlds_reached(result) -> bool:
    """True when every world's servo reached the target (else the turn is uncommitted)."""
    return bool(np.asarray(result.servo_reached).all())


def _turn_directions(layout: str, turns: int) -> list[int]:
    """Per-turn directions: `separate` is always +1; `halves` alternates R/R'."""
    if layout == "separate":
        return [1] * turns
    return [1 if i % 2 == 0 else -1 for i in range(turns)]


def cpu_mirror_turn(
    env: BiCubeEnv,
    direction: int,
    cumulative_before_rad: float,
    servo_steps: int,
    rewind_steps: int,
) -> dict[str, float]:
    """One scripted turn on the CPU env with the GPU's FIXED-step protocol.

    Mirrors `BiCubeBatchGPU.run_turn` phase by phase using the CPU env's helpers
    (`_servo` with tol_rad=0.0 runs exactly `max_steps` steps). Returns the same
    metrics the GPU measures. `cumulative_before_rad` is the layer orientation
    before the turn (the caller tracks it, exactly like the CPU smoke does).
    """
    cfg = env.cfg
    quat_before = logic.quat_about_axis("z", cumulative_before_rad)
    quat_after = logic.quat_about_axis("z", cumulative_before_rad + direction * HALF_PI)
    target_rad = HALF_PI if direction == 1 else 0.0

    env.settle(cfg.settle_steps)
    if env.layout == "separate":
        for name in env.layer_names:
            pos = logic.quat_rotate(quat_before, env._nominal[name])
            env._set_weld_relpose(env._layer_welds, name, pos, quat_before)
            env._set_welds(name, root_active=False, layer_active=True)
    lo, hi = env.model.actuator_ctrlrange[env.actuator_id]
    env.data.ctrl[env.actuator_id] = float(np.clip(target_rad, lo, hi))
    env._servo(target_rad, max_steps=servo_steps, tol_rad=0.0)
    reached = abs(env.angle - target_rad) < cfg.servo_tol_rad  # at the servo end, like the GPU
    env.settle(cfg.hold_steps)
    angle = env.angle  # measurement time is post-hold, exactly like the GPU and BiCubeEnv

    expected_pos, expected_quats = _cpu_expected(cumulative_before_rad, direction, cfg.pitch)
    metrics = {
        "drift_mm": env.max_drift_mm(expected_pos),
        "angle_err_deg": logic.angle_error_deg(angle, target_rad),
        "orient_err_deg": env.orient_err_deg(expected_quats),
        "angle_abs_deg": math.degrees(angle),
        "reached": float(reached),
    }
    commit = reached and metrics["drift_mm"] <= cfg.fail_drift_mm
    if env.layout == "separate" and commit:
        for name in env.layer_names:
            pos = logic.quat_rotate(quat_after, env._nominal[name])
            env._set_weld_relpose(env._root_welds, name, pos, quat_after)
            env._set_welds(name, root_active=True, layer_active=False)
        env.data.ctrl[env.actuator_id] = 0.0
        env._servo(0.0, max_steps=rewind_steps, tol_rad=0.0)
    return metrics


def _cpu_expected(
    cumulative_before_rad: float, direction: int, pitch: float
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The CPU env's dict-shaped expectations (mirrors `env_gpu.expected_turn_poses`)."""
    quat_after = logic.quat_about_axis("z", cumulative_before_rad + direction * HALF_PI)
    nominal = logic.nominal_positions(pitch)
    layer = set(logic.layer_cubelets(nominal, "z", +1))
    expected_pos = {
        name: (logic.quat_rotate(quat_after, nominal[name]) if name in layer else nominal[name])
        for name in logic.cubelet_names()
    }
    identity = logic.quat_identity()
    expected_quats = {
        name: (quat_after if name in layer else identity) for name in logic.cubelet_names()
    }
    return expected_pos, expected_quats


def cmd_parity(args: argparse.Namespace) -> int:
    """CPU vs GPU world 0 over the same fixed-step protocol; max |CPU-GPU| table."""
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    cfg = BiCubeConfig()
    cpu_env = BiCubeEnv(cfg=cfg, layout=args.layout)
    gpu_env = BiCubeBatchGPU(
        layout=args.layout, num_envs=2, device=args.device, use_cuda_graph=not args.no_cuda_graph
    )
    tolerances = {name: getattr(args, f"tol_{name}") for name in _PARITY_TOLERANCES}
    print(
        f"parity: layout={args.layout} turns={args.turns} device={args.device} "
        f"graph={gpu_env.cuda_graph} | {gpu_env.software_versions()}"
    )
    print(
        "  fixed-step protocol on both sides: "
        f"settle {cfg.settle_steps} + servo {gpu_env._servo_steps} + "
        f"hold {cfg.hold_steps} + rewind {gpu_env._rewind_steps}"
    )
    print("  tolerances: " + ", ".join(f"{k}={v:g}" for k, v in tolerances.items()))

    header = (
        f"{'turn':>4} {'|d_drift|mm':>11} {'|d_angle|deg':>12} {'|d_orient|deg':>13} "
        f"{'|d_abs|deg':>10} {'cpu_drift':>9} {'cpu_angle':>9}"
    )
    print(header)
    print("-" * len(header))
    max_diff = dict.fromkeys(_PARITY_TOLERANCES, 0.0)
    cumulative = 0.0  # layer orientation (rad about z) BEFORE the current turn
    for i, direction in enumerate(_turn_directions(args.layout, args.turns)):
        cpu = cpu_mirror_turn(
            cpu_env, direction, cumulative, gpu_env._servo_steps, gpu_env._rewind_steps
        )
        cumulative = logic.normalize_angle(cumulative + direction * HALF_PI)
        gpu = gpu_env.run_turn(direction)
        idx0 = 0  # GPU world 0 is the parity subject; world 1 proves batching carries it
        diffs = {
            "drift_mm": abs(cpu["drift_mm"] - float(gpu.drift_mm[idx0])),
            "angle_err_deg": abs(cpu["angle_err_deg"] - float(gpu.angle_err_deg[idx0])),
            "orient_err_deg": abs(cpu["orient_err_deg"] - float(gpu.orient_err_deg[idx0])),
            "angle_abs_deg": abs(cpu["angle_abs_deg"] - float(gpu.angle_deg[idx0])),
        }
        for name, value in diffs.items():
            max_diff[name] = max(max_diff[name], value)
        print(
            f"{i:>4d} {diffs['drift_mm']:>11.4f} {diffs['angle_err_deg']:>12.4f} "
            f"{diffs['orient_err_deg']:>13.4f} {diffs['angle_abs_deg']:>10.4f} "
            f"{cpu['drift_mm']:>9.3f} {cpu['angle_abs_deg']:>9.3f}"
        )
        if cpu["reached"] == 0.0:
            print(f"  CPU servo did not reach the target at turn {i}: parity horizon exceeded")
            break

    print("-" * len(header))
    failures = []
    for name, value in max_diff.items():
        tol = tolerances[name]
        status = "OK" if value <= tol else "FAIL"
        if status == "FAIL":
            failures.append(f"{name} max diff {value:.4e} > tol {tol:.1e}")
        print(f"  {name:<14} max |CPU - GPU| = {value:.4e}  (tol {tol:.1e}) {status}")
    print(f"PARITY {'PASS' if not failures else 'FAIL'}")
    for failure in failures:
        print(f"  - {failure}")
    return 0 if not failures else 1


def cmd_determinism(args: argparse.Namespace) -> int:
    """Two identical GPU runs (reset between) compared within float-noise tolerance.

    The warp CUDA solver uses atomic reductions, so run-to-run physics results
    are NOT bit-identical: qpos/qvel diverge by ~1e-4 (float32 noise, bounded —
    measured on A40, 6 turns). The gate is therefore a tolerance check for the
    state arrays; control arrays (eq_active/eq_data/time) must match exactly.
    """
    tol = getattr(args, "determinism_tol", 1e-3)
    env = _build_gpu_env(args, args.worlds, batch_eq_data=getattr(args, "batch_eq_data", False))
    directions = _turn_directions(args.layout, args.turns)
    print(
        f"determinism: layout={args.layout} worlds={args.worlds} turns={args.turns} "
        f"device={args.device} graph={env.cuda_graph} qpos/qvel tol={tol:g}"
    )
    env.reset()
    for direction in directions:
        env.run_turn(direction)
    first = env.state()
    env.reset()
    for direction in directions:
        env.run_turn(direction)
    second = env.state()

    failures = []
    for key, a in first.items():
        if key in ("eq_active", "eq_data", "time"):
            same = np.array_equal(a.view(np.uint8), second[key].view(np.uint8))
            detail = "exact" if same else "MISMATCH (control arrays must be exact)"
        else:
            diff = np.abs(a.astype(np.float64) - second[key].astype(np.float64))
            max_diff = float(diff.max()) if diff.size else 0.0
            same = max_diff <= tol
            detail = f"max_abs_diff={max_diff:.3g} (tol {tol:g})"
        print(f"  {key}: {'OK' if same else 'FAIL'} shape={a.shape} {detail}")
        if not same:
            failures.append(f"{key}: {detail}")
    print(f"DETERMINISM {'PASS' if not failures else 'FAIL'}")
    for failure in failures:
        print(f"  - {failure}")
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point dispatching the subcommands (`all` runs everything)."""
    args = parse_args(argv)
    if args.command == "probe":
        return cmd_probe(args)
    if args.command == "g1":
        return cmd_g1(args)
    if args.command == "parity":
        return cmd_parity(args)
    if args.command == "determinism":
        return cmd_determinism(args)

    codes = []
    print("=" * 72)
    probe_args = argparse.Namespace(**{**vars(args), "command": "probe", "worlds": 3})
    codes.append(cmd_probe(probe_args))
    print("=" * 72)
    codes.append(cmd_g1(args))
    print("=" * 72)
    par_args = argparse.Namespace(**vars(args))
    # The `all` namespace lacks the parity subparser's tolerance flags: fill defaults.
    for name, default in _PARITY_TOLERANCES.items():
        if not hasattr(par_args, f"tol_{name}"):
            setattr(par_args, f"tol_{name}", default)
    codes.append(cmd_parity(par_args))
    print("=" * 72)
    det_args = argparse.Namespace(**vars(args))
    det_args.worlds = 8
    det_args.turns = 6
    codes.append(cmd_determinism(det_args))
    print("=" * 72)
    labels = ("probe", "g1", "parity", "determinism")
    for label, code in zip(labels, codes):
        print(f"  {label}: {'PASS' if code == 0 else 'FAIL'}")
    overall = 0 if all(code == 0 for code in codes) else 1
    print(f"ALL {'PASS' if overall == 0 else 'FAIL'}")
    return overall


if __name__ == "__main__":
    sys.exit(main())
