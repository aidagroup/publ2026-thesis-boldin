"""[cloud] Diagnose the seat (pre-release `lower`) leg of the flip macro.

The R-gate stalls at ~0.6: some episodes end with the cube hanging ~7 cm above the table and
the release drops it, so the plan finishes outside the body tolerance. `trace_flip_drift.py`
shows the drift per event but not WHY the seat does not press. This probe records, per env and
per holder stage, the cube height and its drift from the episode home, the holder's wrist-pitch
joint (index `NUM_ARM_JOINTS - 1`, the pitch that stalls under the loaded descent) and its
distance to the joint limit when the env exposes the limits. It prints one row per env with the
`flip done` and `lower`/`release` snapshots, so the failing subset and its wrist state are
visible in one run.

Pure diagnosis; needs the simulator, so it never runs on the Mac. It is written against the
same env/runtime hooks as `trace_flip_drift.py` but has not been executed on the pod yet
(the session ended with the pod scheduled for shutdown):

    uv run python scripts/experiments/arm/probe_seat_descent.py \
        --plan-notation "R" --num-envs 10 --decisions 320 --sim-backend gpu
"""

import sys

import numpy as np
import torch

import callosum.experiments.arm.skills_env  # noqa: F401  (registers FaceTurnSkills-v0)
from callosum.experiments.arm.scene import NUM_ARM_JOINTS
from callosum.experiments.arm.sim_utils import make_env, parse_args
from callosum.experiments.arm.skills_agent_obs import SkillsObsBuilder
from callosum.experiments.arm.skills_conductor import SkillsConductor
from callosum.experiments.arm.skills_config import FaceTurnSkillsConfig
from callosum.experiments.arm.skills_obs import INFO_PLAN_INDEX, INFO_SUCCESS
from callosum.experiments.arm.skills_runtime import _HOLDER_NAME, SkillsRuntime
from callosum.robots.so101_parallel_gripper import GRIPPER_MAX_OPENING

_WRIST_JOINT = NUM_ARM_JOINTS - 1

_HOLD_MIN = 0.1
_HOLD_MAX = 0.9
"""Normalized jaw-opening band that reads as clamping (as in `probe_holder_reach`)."""
"""Index of the holder's wrist-pitch joint: the loaded seat descent stalls against it."""

_SEAT_STAGES = ("flip90:done", "flip180:done", "lower", "release", "retreat")
"""Holder stages whose first substep is snapshotted (the seat and the release around it)."""


class _SeatTrace:
    """Records one snapshot per env and stage, patched into `_after_simulation_step`.

    With `watch_env` set, the wrist command and the measured wrist of that env are printed on
    every substep of the `lower`/`release` stages, so a replanned (jumping) command can be told
    apart from a single command that the servo cannot follow.
    """

    def __init__(self, base_env, watch_env: int | None = None) -> None:
        """Patch the env hook and keep the base env for the joint/cube reads."""
        self.base = base_env
        self.watch_env = watch_env
        self.step = 0
        self.rows: dict[tuple[int, str], dict[str, float | bool]] = {}
        self._orig = type(base_env)._after_simulation_step
        trace = self

        def patched(env_self):
            trace._record(env_self)
            return trace._orig(env_self)

        self._patched = patched
        type(base_env)._after_simulation_step = patched

    def close(self) -> None:
        """Restore the patched hook."""
        type(self.base)._after_simulation_step = self._orig

    def _record(self, env) -> None:
        """Snapshot the cube and the holder wrist for every env entering a seat stage.

        The first substep of the stage records the entry state (actual and COMMANDED wrist
        pitch); later substeps update the per-stage `*_last` fields, so a stalled command can be
        told apart from a command that is never issued.
        """
        runtime: SkillsRuntime = env._runtime
        selections = runtime.selection[0]
        cube = env.cube.pose.p.cpu().numpy()
        home = env.body_init_pos.cpu().numpy()
        qpos = env._arm_qpos(0).cpu().numpy()
        cmd = np.asarray(runtime.cmd.q[0])
        self.step += 1
        for index, selection in enumerate(selections):
            name = _HOLDER_NAME.get(int(selection), "?")
            if (
                self.watch_env is not None
                and index == self.watch_env
                and name in ("lower", "release")
            ):
                print(
                    f"watch t={self.step:>4} {name:>8} wrist={qpos[index, _WRIST_JOINT]:>7.3f} "
                    f"cmd={cmd[index, _WRIST_JOINT]:>7.3f} z={cube[index, 2] * 100:>6.2f} "
                    f"held={bool(_HOLD_MIN < qpos[index, NUM_ARM_JOINTS] / GRIPPER_MAX_OPENING <= _HOLD_MAX)}"
                )
            if name not in _SEAT_STAGES:
                continue
            key = (index, name)
            if key in self.rows:
                row = self.rows[key]
                row["wrist_last"] = float(qpos[index, _WRIST_JOINT])
                row["wrist_cmd_last"] = float(cmd[index, _WRIST_JOINT])
                row["cube_z_last"] = float(cube[index, 2])
                continue
            self.rows[key] = {
                "home_x": float(home[index, 0]),
                "home_y": float(home[index, 1]),
                "cube_x": float(cube[index, 0]),
                "cube_y": float(cube[index, 1]),
                "cube_z": float(cube[index, 2]),
                "drift_cm": 100.0 * float(np.linalg.norm(cube[index, :2] - home[index, :2])),
                "wrist": float(qpos[index, _WRIST_JOINT]),
                "wrist_cmd": float(cmd[index, _WRIST_JOINT]),
                "wrist_last": float(qpos[index, _WRIST_JOINT]),
                "wrist_cmd_last": float(cmd[index, _WRIST_JOINT]),
                "cube_z_last": float(cube[index, 2]),
                "roll_delta": float(runtime._roll_delta[index]),
                "held": bool(
                    _HOLD_MIN < qpos[index, NUM_ARM_JOINTS] / GRIPPER_MAX_OPENING <= _HOLD_MAX
                ),
            }


def _wrist_limits(base) -> tuple[float, float] | None:
    """The holder's wrist-pitch joint limits `(lo, hi)`, when the agent exposes them."""
    try:
        robot = base.agent.agents[0].robot  # holder; `scene.py` exposes `agent.agents`
        limits = robot.get_qlimits()
        wrist = limits[_WRIST_JOINT]
        return float(wrist[0]), float(wrist[1])
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not crash on an env variant
        print(f"wrist limits unavailable: {exc!r}")
        return None


def _extra_flags(parser) -> None:
    parser.add_argument("--plan-notation", default="R", help="Fixed plan (default: R).")
    parser.add_argument("--decisions", type=int, default=320, help="Decision budget.")
    parser.add_argument("--max-episode-decisions", type=int, default=200)
    parser.add_argument("--no-inject", action="store_true", help="Disable grasp/slip injection.")
    parser.add_argument(
        "--watch-env", type=int, default=None, help="Print the wrist trace of this env."
    )


def main() -> None:
    """Run the scripted conductor and print the seat diagnosis table."""
    if sys.platform == "darwin":
        print("this probe needs the simulator; run it on the cloud GPU box")
        return
    args = parse_args(__doc__, _extra_flags)
    cfg = FaceTurnSkillsConfig(
        plan_notation=args.plan_notation,
        max_episode_decisions=args.max_episode_decisions,
    )
    env_kwargs: dict = {"partner_mode": "oracle", "skills_config": cfg}
    if args.no_inject:
        env_kwargs["grasp_failure_prob_range"] = (0.0, 0.0)
        env_kwargs["slip_prob_range"] = (0.0, 0.0)
    env = make_env("FaceTurnSkills-v0", args, **env_kwargs)
    try:
        base = env.unwrapped
        uids = tuple(env.action_space.spaces)
        obs, infos = env.reset(seed=0)
        builder = SkillsObsBuilder.from_env_obs(base.get_obs(unflattened=True), obs, "oracle", uids)
        n = base.num_envs
        conductors = [SkillsConductor() for _ in range(n)]
        trace = _SeatTrace(base, watch_env=args.watch_env)
        try:
            for _ in range(args.decisions):
                inputs = builder(obs, infos)

                def _info_at(env_idx, _infos=infos):
                    return {
                        key: (
                            value.cpu().numpy().reshape(-1)[env_idx]
                            if hasattr(value, "cpu")
                            else value
                        )
                        for key, value in _infos.items()
                    }

                action = {
                    uids[0]: torch.as_tensor(
                        [
                            conductors[e].act("holder", inputs[0][e].cpu().numpy(), _info_at(e))
                            for e in range(n)
                        ],
                        dtype=torch.long,
                        device=base.device,
                    ),
                    uids[1]: torch.as_tensor(
                        [
                            conductors[e].act("rotator", inputs[1][e].cpu().numpy(), _info_at(e))
                            for e in range(n)
                        ],
                        dtype=torch.long,
                        device=base.device,
                    ),
                }
                obs, _reward, _terminated, _truncated, infos = env.step(action)
        finally:
            trace.close()
        limits = _wrist_limits(base)
        success = infos[INFO_SUCCESS].cpu().numpy().astype(bool)
        plan = infos[INFO_PLAN_INDEX].cpu().numpy()
        print(
            f"{'env':>4} {'home_x':>7} {'home_y':>7} {'stage':>12} {'cube_z cm':>10} "
            f"{'drift cm':>9} {'wrist':>8} {'cmd':>8} {'w_last':>8} {'cmd_last':>9} "
            f"{'z_last':>7} {'roll_d':>7} {'held':>5} {'plan':>4} {'succ':>5}"
        )
        for env_index in range(n):
            for stage in _SEAT_STAGES:
                row = trace.rows.get((env_index, stage))
                if row is None:
                    continue
                print(
                    f"{env_index:>4} {row['home_x']:>7.3f} {row['home_y']:>7.3f} {stage:>12} "
                    f"{row['cube_z'] * 100:>10.2f} {row['drift_cm']:>9.2f} {row['wrist']:>8.3f} "
                    f"{row['wrist_cmd']:>8.3f} {row['wrist_last']:>8.3f} "
                    f"{row['wrist_cmd_last']:>9.3f} {row['cube_z_last'] * 100:>7.2f} "
                    f"{row['roll_delta']:>7.3f} {row['held']!s:>5} "
                    f"{plan[env_index]:>4} {success[env_index]!s:>5}"
                )
        failed = int((~success).sum())
        print(
            f"summary: success {success.mean():.2f} over {n} envs (failed {failed}); "
            f"wrist limits {limits}"
        )
        if limits is not None:
            for env_index in range(n):
                row = trace.rows.get((env_index, "lower"))
                if row is None or success[env_index]:
                    continue
                margin = limits[1] - row["wrist"]
                print(
                    f"  failed env {env_index}: lower wrist {row['wrist']:.3f} "
                    f"(margin to hi {margin:.3f}), cube {row['cube_z'] * 100:.2f} cm, "
                    f"drift {row['drift_cm']:.2f} cm"
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
