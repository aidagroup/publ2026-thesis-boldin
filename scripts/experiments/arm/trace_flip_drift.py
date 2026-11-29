"""[cloud] Per-substep drift trace of the flip macro (issue: post-flip cube drift).

Runs the scripted conductor on FaceTurnSkills-v0 with a fixed plan and records, after
EVERY simulation substep, the cube position, the holder's selected primitive, and --
while a flip macro runs -- the macro's current leg (`lift`/`roll`/`lower`/`home`). At
episode end it prints one row per event boundary (leg transitions, the final release,
episode end) with the drift from the episode's cube home and the delta since the
previous event, so the ~4 cm post-flip drift can be attributed to a specific leg.

Never run on the Mac (needs the simulator):

    uv run python scripts/experiments/arm/trace_flip_drift.py \
        --plan-notation "R" --num-envs 4 --decisions 200
"""

import sys

import numpy as np
import torch

import callosum.experiments.arm.skills_env  # noqa: F401  (registers FaceTurnSkills-v0)
from callosum.experiments.arm.scene import NUM_ARM_JOINTS
from callosum.experiments.arm.sim_utils import make_env, parse_args
from callosum.experiments.arm.skills_agent_obs import SkillsObsBuilder
from callosum.experiments.arm.skills_conductor import HOLDER_ID, ROTATOR_ID, SkillsConductor
from callosum.experiments.arm.skills_config import FaceTurnSkillsConfig
from callosum.experiments.arm.skills_obs import (
    INFO_PLAN_INDEX,
    INFO_SUCCESS,
)
from callosum.experiments.arm.skills_runtime import _HOLDER_NAME, _ROTATOR_NAME, SkillsRuntime

_FLIP_IDS = (HOLDER_ID["flip90"], HOLDER_ID["flip180"])
_FLIP_LEGS = ("flip lift", "flip roll", "flip lower", "flip home")


def _extra_flags(parser):
    parser.add_argument("--plan-notation", default="R", help="Fixed plan (default %(default)s).")
    parser.add_argument(
        "--decisions",
        type=int,
        default=200,
        help="Decision budget of the run. (default: %(default)s)",
    )
    parser.add_argument(
        "--max-episode-decisions",
        type=int,
        default=200,
        help="Env-internal episode budget in decisions. (default: %(default)s)",
    )
    parser.add_argument(
        "--no-inject",
        action="store_true",
        help="Disable grasp-failure and slip injection (clean diagnosis). (default: off)",
    )


class _Trace:
    """Per-substep recorder patched into the env's `_after_simulation_step`."""

    def __init__(self, base_env) -> None:
        self.base = base_env
        self.rows: list[dict] = []
        self._orig = type(base_env)._after_simulation_step
        trace = self

        def patched(env_self):
            trace._record(env_self)
            return trace._orig(env_self)

        self._patched = patched
        type(base_env)._after_simulation_step = patched

    def close(self) -> None:
        type(self.base)._after_simulation_step = self._orig

    def _holder_stage(self, env: int) -> str:
        runtime: SkillsRuntime = self.base._runtime
        selection = runtime.selection[0][env]
        name = _HOLDER_NAME.get(int(selection), "?")
        if selection in _FLIP_IDS:
            primitive = runtime._primitives.get((0, int(selection)))
            if primitive is not None:
                stage = int(primitive.stage[env])
                if stage >= len(_FLIP_LEGS):
                    name = f"{name}:done"
                else:
                    name = f"{name}:{_FLIP_LEGS[stage]}"
        return name

    def _record(self, base):
        base = self.base
        n = base.num_envs
        pos = base.cube.pose.p.cpu().numpy()
        home = base.body_init_pos.cpu().numpy()
        rotator = base._runtime.selection[1]
        q_h = base._arm_qpos(0).cpu().numpy()
        q_r = base._arm_qpos(1).cpu().numpy()
        tcp_h = base.agent_a.tcp_pos.cpu().numpy()
        tcp_r = base.agent_b.tcp_pos.cpu().numpy()
        near = np.zeros(n)
        if base.skills_config.plan_length:
            face = base._face_tensor().cpu().numpy()
            links = {
                int(idx): base._active_layer_link(int(idx)).pose.p.cpu().numpy()
                for idx in np.unique(face)
            }
            for e in range(n):
                link = links[int(face[e])][e]
                near[e] = float(np.linalg.norm(tcp_r[e] - link))
        for e in range(n):
            self.rows.append(
                {
                    "t": int(base._substeps),
                    "env": e,
                    "pos": pos[e].copy(),
                    "drift": float(np.linalg.norm(pos[e] - home[e])),
                    "holder": self._holder_stage(e),
                    "rotator": _ROTATOR_NAME.get(int(rotator[e]), "?"),
                    "rot_turn": bool(rotator[e] in (ROTATOR_ID["turn90"], ROTATOR_ID["turn180"])),
                    "plan_index": int(base._plan_index[e]),
                    "jaw_h": float(q_h[e, NUM_ARM_JOINTS]),
                    "jaw_r": float(q_r[e, NUM_ARM_JOINTS]),
                    "tcp_h": float(tcp_h[e, 2]),
                    "tcp_r": float(tcp_r[e, 2]),
                    "near": float(near[e]),
                }
            )
        return self._orig(base)


def _episode_report(rows: list[dict], label: str) -> None:
    """One row per event boundary: leg transitions, release, plan advance, end."""
    print(f"--- episode {label} (env {rows[0]['env']}, {len(rows)} substeps) ---")
    prev_key = None
    prev_pos = rows[0]["pos"]
    home0 = rows[0]["pos"]
    events: list[tuple[int, str, np.ndarray]] = [(rows[0]["t"], "start", rows[0]["pos"])]
    last_plan = rows[0]["plan_index"]
    for row in rows:
        key = (row["holder"], row["rotator"])
        if key != prev_key:
            events.append((row["t"], f"{row['holder']} | r={row['rotator']}", row["pos"]))
            prev_key = key
        if row["plan_index"] != last_plan:
            events.append((row["t"], f"plan->{row['plan_index']}", row["pos"]))
            last_plan = row["plan_index"]
    events.append((rows[-1]["t"], "end", rows[-1]["pos"]))
    print(f"{'t':>6} {'event':<40} {'xyz (cm)':<26} {'drift cm':>8} {'d(event) cm':>11}")
    for t, name, pos in events:
        drift = np.linalg.norm(pos - home0) * 100
        delta = np.linalg.norm(pos - prev_pos) * 100
        print(
            f"{t:>6} {name:<40} "
            f"{np.array2string(pos * 100, precision=2, floatmode='fixed'):<26} "
            f"{drift:8.2f} {delta:11.2f}"
        )
        prev_pos = pos
    # Raw per-substep window around the FINAL release: where the drop stops, what
    # holds the cube, where the landing scatters.
    final_plan = max(row["plan_index"] for row in rows)
    rel = [
        i
        for i, row in enumerate(rows)
        if row["holder"] == "release" and row["plan_index"] >= final_plan
    ]
    if rel:
        lo = max(rel[0] - 20, 0)
        hi = min(rel[0] + 120, len(rows))
        print("raw substeps around the final release (pos cm, jaws/tcp m):")
        print(
            f"{'t':>6} {'holder':<18} {'rotator':<14} "
            f"{'xyz (cm)':<26} {'z':>6} {'jawH':>6} {'jawR':>6} {'tcpH':>6} {'tcpR':>6}"
        )
        for row in rows[lo:hi]:
            print(
                f"{row['t']:>6} {row['holder']:<18} {row['rotator']:<14} "
                f"{np.array2string(row['pos'] * 100, precision=2, floatmode='fixed'):<26} "
                f"{row['pos'][2] * 100:6.2f} {row['jaw_h']:6.3f} {row['jaw_r']:6.3f} "
                f"{row['tcp_h'] * 100:6.2f} {row['tcp_r'] * 100:6.2f}"
            )
    # Rotator grasp-phase diagnostics: the proximity distance (cm) at each grasp.
    grasps = [row for row in rows if row["rotator"] == "grasp"]
    if grasps:
        print("rotator grasp-phase proximity |tcp - layer_link| (cm, <5 counts):")
        step = 5
        for row in grasps[::step] + ([grasps[-1]] if len(grasps) % step else []):
            print(
                f"  t={row['t']:>5} holder={row['holder']:<18} "
                f"near={row['near'] * 100:6.2f} cubeZ={row['pos'][2] * 100:6.2f} "
                f"tcpR={row['tcp_r'] * 100:6.2f} jawR={row['jaw_r']:6.3f}"
            )
    # Per-leg drift attribution: the biggest cumulative movers.
    leg_deltas: dict[str, float] = {}
    prev = rows[0]
    for row in rows[1:]:
        holder = row["holder"]
        if holder != prev["holder"]:
            leg = prev["holder"]
            leg_deltas[leg] = leg_deltas.get(leg, 0.0) + float(
                np.linalg.norm(row["pos"] - prev["pos"])
            )
            holder = row["holder"]
        prev = row
    tops = sorted(leg_deltas.items(), key=lambda kv: -kv[1])[:8]
    print("drift accumulated while holder was in each state (cm):")
    for name, value in tops:
        print(f"  {name:<24} {value * 100:8.2f}")


def main() -> None:
    if sys.platform == "darwin":
        print("this trace needs the simulator; run it on the cloud GPU box")
        return
    args = parse_args(__doc__, _extra_flags)
    cfg = FaceTurnSkillsConfig(
        plan_notation=args.plan_notation, max_episode_decisions=args.max_episode_decisions
    )
    env_kwargs: dict = {"partner_mode": "oracle", "skills_config": cfg}
    if args.no_inject:
        env_kwargs["grasp_failure_prob_range"] = (0.0, 0.0)
        env_kwargs["slip_prob_range"] = (0.0, 0.0)
    env = make_env("FaceTurnSkills-v0", args, **env_kwargs)
    try:
        base_env = env.unwrapped
        uids = tuple(env.action_space.spaces)
        obs, infos = env.reset(seed=0)
        builder = SkillsObsBuilder.from_env_obs(
            base_env.get_obs(unflattened=True), obs, "oracle", uids
        )
        n = base_env.num_envs
        conductors = [SkillsConductor() for _ in range(n)]
        trace = _Trace(base_env)
        successes = np.zeros(n, dtype=bool)
        episodes: dict[int, list[dict]] = {e: [] for e in range(n)}
        closed = {e: False for e in range(n)}
        try:
            for step in range(args.decisions):
                mark = len(trace.rows)
                inputs = builder(obs, infos)
                step_infos = infos

                def _info_at(env_idx, _infos=step_infos):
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
                        device=base_env.device,
                    ),
                    uids[1]: torch.as_tensor(
                        [
                            conductors[e].act("rotator", inputs[1][e].cpu().numpy(), _info_at(e))
                            for e in range(n)
                        ],
                        dtype=torch.long,
                        device=base_env.device,
                    ),
                }
                obs, _reward, terminated, truncated, infos = env.step(action)
                fresh_rows = trace.rows[mark:]
                for e in range(n):
                    if closed[e]:
                        continue
                    episodes[e].extend(row for row in fresh_rows if row["env"] == e)
                    successes[e] |= bool(infos[INFO_SUCCESS].cpu().numpy()[e])
                done = terminated.cpu().numpy().astype(bool) | truncated.cpu().numpy().astype(bool)
                for e in np.nonzero(done)[0]:
                    if closed[e]:
                        continue
                    closed[e] = True
                    _episode_report(
                        episodes[e], f"env{e} succ={successes[e]} plan={infos[INFO_PLAN_INDEX]}"
                    )
                    conductors[int(e)] = SkillsConductor()
                    episodes[int(e)] = []
        finally:
            trace.close()
        print(
            f"summary: success {successes.mean():.2f} over {n} envs "
            f"({args.decisions} decisions, plan {args.plan_notation!r})"
        )
        for e in range(n):
            if not closed[e] and episodes[e]:
                _episode_report(episodes[e], f"env{e} (budget cut) succ={successes[e]}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
