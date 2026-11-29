"""[cloud] Map which cube homes the holder's approach/grasp can actually reach.

Resets FaceTurnSkills-v0 with a fixed plan (default ``R``), runs the conductor for a
few decisions and records per env: the cube home XY, whether the holder's jaws ever
read as clamping (opening in the hold band), whether the flip ever lifted the cube,
and the final plan index. Printed as a scatter table so the unreachable corner of
the spawn box is visible. Pure diagnosis; never run on the Mac.

    uv run python scripts/experiments/arm/probe_holder_reach.py \
        --plan-notation R --num-envs 100 --decisions 40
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
from callosum.experiments.arm.skills_obs import INFO_PLAN_INDEX
from callosum.robots.so101_parallel_gripper import GRIPPER_MAX_OPENING

_HOLD_MIN = 0.1  # normalized opening band that reads as a clamp (see conductor)
_HOLD_MAX = 0.9


def _extra_flags(parser):
    parser.add_argument("--plan-notation", default="R")
    parser.add_argument("--decisions", type=int, default=40)
    parser.add_argument("--no-inject", action="store_true")


def main() -> None:
    if sys.platform == "darwin":
        print("this probe needs the simulator; run it on the cloud GPU box")
        return
    args = parse_args(__doc__, _extra_flags)
    cfg = FaceTurnSkillsConfig(plan_notation=args.plan_notation, max_episode_decisions=60)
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
        homes = base.body_init_pos.cpu().numpy()[:, :2]
        conductors = [SkillsConductor() for _ in range(n)]
        held = np.zeros(n, dtype=bool)
        lifted = np.zeros(n, dtype=bool)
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
                jaw = base._arm_qpos(0).cpu().numpy()[:, NUM_ARM_JOINTS]
                opening = jaw / GRIPPER_MAX_OPENING
                held |= (opening > _HOLD_MIN) & (opening <= _HOLD_MAX)
                lifted |= base.cube.pose.p[:, 2].cpu().numpy() > 0.05
        finally:
            pass
        plan = infos[INFO_PLAN_INDEX].cpu().numpy()
        print(
            f"{'env':>4} {'home_x cm':>10} {'home_y cm':>10} {'held':>6} {'lifted':>7} {'plan':>5}"
        )
        for e in range(n):
            print(
                f"{e:>4} {homes[e][0] * 100:>10.2f} {homes[e][1] * 100:>10.2f} "
                f"{held[e]!s:>6} {lifted[e]!s:>7} {plan[e]:>5}"
            )
        ok = held & lifted
        print(
            f"summary: held {held.mean():.2f}, lifted {lifted.mean():.2f}, "
            f"both {ok.mean():.2f} over {n} envs"
        )
        if ok.any() and (~ok).any():
            good = homes[ok]
            bad = homes[~ok]
            print(
                f"good home x range [{good[:, 0].min():.3f}, {good[:, 0].max():.3f}], "
                f"y [{good[:, 1].min():.3f}, {good[:, 1].max():.3f}]"
            )
            print(
                f"bad  home x range [{bad[:, 0].min():.3f}, {bad[:, 0].max():.3f}], "
                f"y [{bad[:, 1].min():.3f}, {bad[:, 1].max():.3f}]"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
