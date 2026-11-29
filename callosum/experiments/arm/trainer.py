"""IPPO for the two-arm envs: two independent PPO learners on one shared GPU simulation.

Run as `python -m callosum.experiments.arm.trainer --env-id FaceTurn-v0 ...` (flags: `--help`, defaults:
`callosum.experiments.arm.ppo_config.IPPOConfig`).

Based on ManiSkill's single-file GPU PPO (`examples/baselines/ppo/ppo.py` @ v3.0.1): same
rollout/GAE/update structure, `ManiSkillVectorEnv` with partial resets and `record_metrics`,
`final_observation` bootstrapping, and the same network and hyperparameter style. What differs:

* Two actor-critics, one per arm (`so101_pg-0` = agent_a = holder, `so101_pg-1` = agent_b =
  rotator), each with its own optimizer. They only share the environment step.
* The env's actions are a dict `{uid: (num_envs, 6)}` (5 arm joint deltas + 1 absolute gripper
  target), so every agent samples its own 6-D action.
* `obs_mode="state"` yields one flat tensor for both agents; `_agent_obs.AgentObsBuilder` cuts
  out each agent's own policy input (own proprioception, task state, TCP poses as allowed by
  `partner_obs`). Each critic sees the same input as its own actor (decentralised, no CTDE).
* Rewards: both agents are trained on the env's one shared reward, the *normalised dense* reward
  (`reward_mode="normalized_dense"`, as in the ManiSkill baseline). Per-agent credit assignment
  is a later concern; the roles are encoded in the env's reward terms, not split per learner.
* Success is a true terminal: only time-limit truncations bootstrap from the final observation
  (the baseline bootstraps terminations too), see FaceTurnRewardConfig.success_bonus.
* The learning rate decays linearly to 0 over the run by default (`anneal_lr`).
* Logging to TensorBoard (`runs/<run_name>/`) and one compact line per iteration on stdout;
  checkpoints `latest.pt` and `best.pt` (by evaluation success) in the same directory. Both carry
  the full training state (weights, Adam moments, RNG states, counters, best-eval score), see
  `_checkpoint`.
* Per-env diagnostics: every `diag_*` key of the env's `info` is averaged over the rollout
  (`diag/<name>`) and each evaluation (`eval_diag/<name>`), see `_diag`; envs whose GPU state goes
  non-finite are reset individually and made terminal with zero reward, see `_nonfinite`.
* `--resume <run dir>` continues a killed run exactly where its `latest.pt` stopped (same
  directory, LR schedule position, optimizer state, counters, best-eval tracking); the simulator
  state cannot be saved, so the envs are reset with seeds derived from the resumed iteration.
  `--checkpoint <file>` is the weights-only warm start of a new run.
* Fine-tuning from demonstrations (IPPO from scratch never finds a grasp on FaceTurn-v0, see
  `callosum.experiments.arm.bc`): `--checkpoint <bc.pt>` warm-starts from a BC checkpoint (input widths,
  field names and `partner_obs` are checked), `--critic-warmup-iters K` updates only the critics
  for the first K iterations (actors frozen), and `--demos <file> --bc-coef C --bc-decay-iters N`
  add a DAPG-style auxiliary loss `C * mse(actor_mean(demo_obs), demo_action)` to every PPO
  minibatch step, decaying linearly to 0 over N iterations (`bc_loss` / `charts/bc_coef` are
  logged). Both schedules depend only on the iteration, so `--resume` continues them.
  `--eval-only --checkpoint <file> [--eval-repeats N]` evaluates a checkpoint's deterministic
  policies without training and writes `eval.json` (how a BC policy is judged).

Envs are always created with `obs_mode="state", render_backend="none"`: the lab server only has a
software Vulkan device, and the default render device cannot be created there.

Skill-level envs (task 3.1, `add-skill-level-cube-assembly`): when the env's dict action space
holds `Discrete` leaves (e.g. `FaceTurnSkills-v0`), the trainer swaps the Gaussian actor-critics
for `_categorical.CategoricalPolicy` heads (one per role's primitive registry) and builds the
per-agent inputs with `_skills_agent_obs.SkillsObsBuilder`: own block plus the `--partner-mode`
partner block (`none` / `oracle` / `predicted` / `predicted-direct`), exactly as the
`_skills_obs` contract fixes the widths. One trainer step is one synchronous decision (the
`decision_period` stepping lives inside the env), so the discount already applies per decision.
The BC/DAPG fine-tuning flags are rejected in this mode: the primitives provide the motor
skills, so the skill lines need no BC (design decision 6). The joint-level (Gaussian) branch is
unchanged.

`--use-bijepa` (discrete envs, `partner_mode=none`) is the real `predicted` mode: a
`callosum.common.bijepa.BiJEPA` module (encoders/predictors over each role's own block,
`callosum.experiments.arm.skills_bijepa`) is trained by an auxiliary latent-prediction loss
whose target is the partner's NEXT-decision observation through the partner's EMA target
encoder, and every categorical policy input becomes `[own block, z_hat_partner]` (latent_dim,
default 32). The latent is a no-grad feature of the observation for the PPO update; the
module has its own Adam, `latent_stats` and a held-out ridge probe are logged (`aux/*`,
`latent/*`), and the checkpoints carry the module next to the policy files
(`bijepa_latest.pt` / `bijepa_best.pt`), restored by `--resume` and `--eval-only`.
"""

import dataclasses
import json
import signal
import sys
import time
from pathlib import Path
from typing import NamedTuple

import gymnasium as gym
import mani_skill.envs  # noqa: F401  (registers the stock ManiSkill envs)
import numpy as np
import torch
from mani_skill.utils import gym_utils
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from torch.utils.tensorboard import SummaryWriter

import callosum.experiments.arm.face_turn_env  # noqa: F401  (registers TwoSO101-v0 and FaceTurn-v0)
from callosum.common.categorical import CategoricalPolicy
from callosum.common.checkpoint import (
    TrainingState,
    check_warm_start_compat,
    load_agent_weights,
    load_checkpoint,
    load_training_state,
    save_checkpoint,
)
from callosum.common.diag import DiagStats
from callosum.common.logging import (
    EpisodeStats,
    MetricLogger,
    eval_diag_summary,
    progress_line,
)
from callosum.common.nonfinite import NonFiniteTracker, guard_step
from callosum.common.ppo_core import ActorCritic, compute_gae, ppo_update
from callosum.experiments.arm import skills_obs as _skills_obs
from callosum.experiments.arm.agent_obs import AgentObsBuilder
from callosum.experiments.arm.demos import (
    agent_demo_tensors,
    check_layout_matches,
    episode_length_mismatch,
    load_demos,
)
from callosum.experiments.arm.ppo_config import (
    IPPOConfig,
    bc_coef_at,
    critic_warmup_active,
    env_reset_seeds,
    learning_rate_at,
    parse_args,
    resolve_episode_length,
)
from callosum.experiments.arm.sim_compat import prepare_sim_backend
from callosum.experiments.arm.skills_agent_obs import SkillsObsBuilder
from callosum.experiments.arm.skills_bijepa import (
    SkillsLatentBuilder,
    aux_update,
    build_bijepa,
    load_bijepa_checkpoint,
    save_bijepa_checkpoint,
)
from callosum.experiments.arm.skills_config import FaceTurnSkillsConfig

AGENT_NAMES = ("agent_a", "agent_b")

SKILLS_ENV_PREFIX = "FaceTurnSkills"
"""env-id prefix of the skill-level envs. Only used to skip the joint-level gym.make kwargs
(`control_mode`, `partner_obs`): the skills env's primitives are scripted and its partner
visibility is applied by the trainer's input builder, not by the env. Whether a run is discrete
is decided by the action space (`_action_info`), not by this prefix."""


def make_envs(cfg: IPPOConfig, num_envs: int, ignore_terminations: bool) -> ManiSkillVectorEnv:
    """The state-observation vector env: `gym.make` plus `ManiSkillVectorEnv(record_metrics)`.

    `ignore_terminations=False` lets envs reset on success (training); `True` makes every episode
    last the full `max_episode_steps` (evaluation, which then also reports `success_at_end`).
    """
    # TODO(review): verified on the Mac CPU sim (1 env) only; the GPU backend (many envs, two
    # vector envs in one process as in the ManiSkill baseline) is unverified until the server run.
    prepare_sim_backend(cfg.sim_backend)
    kwargs = {}
    skills_env = cfg.env_id.startswith(SKILLS_ENV_PREFIX)
    if skills_env:
        # Registers FaceTurnSkills-v0 (the trainer module otherwise only pulls the
        # joint-level env registrations).
        import callosum.experiments.arm.skills_env  # noqa: F401  (env registration)
    if cfg.control_mode is not None and not skills_env:
        kwargs["control_mode"] = cfg.control_mode
    if cfg.max_episode_steps is not None:
        kwargs["max_episode_steps"] = cfg.max_episode_steps
    # TODO(cloud verify): the FaceTurnSkills gym.make kwargs (no control_mode/partner_obs; is
    # reward_mode accepted as-is?).
    joint_only = {} if skills_env else {"partner_obs": cfg.partner_obs}
    skills_only: dict = {}
    if skills_env:
        # A fixed plan (plan_notation) is authoritative and derives plan_length from the
        # prime expansion; the random-plan path keeps passing plan_length.
        skills_kwargs: dict = {}
        if cfg.plan_notation:
            skills_kwargs["plan_notation"] = cfg.plan_notation
        else:
            skills_kwargs["plan_length"] = cfg.plan_length
        if cfg.max_episode_decisions is not None:
            skills_kwargs["max_episode_decisions"] = int(cfg.max_episode_decisions)
        skills_config = FaceTurnSkillsConfig(**skills_kwargs)
        # ManiSkill's TimeLimitWrapper OVERWRITES the env's truncation with its
        # `elapsed_steps` budget, which the registration pins to the DEFAULT config's
        # decision count -- a custom max_episode_decisions would be silently ignored.
        # Keep the wrapper aligned with the actual config (decisions x substeps), unless
        # the caller pinned an explicit step budget.
        if cfg.max_episode_steps is None:
            kwargs["max_episode_steps"] = (
                skills_config.max_episode_decisions * skills_config.decision_period
            )
        skills_only = {"skills_config": skills_config}
    env = gym.make(
        cfg.env_id,
        num_envs=num_envs,
        obs_mode="state",
        reward_mode=cfg.reward_mode,
        sim_backend=cfg.sim_backend,
        render_backend="none",
        render_mode=None,
        # No per-episode geometry randomisation here, so never rebuild the scene on reset.
        reconfiguration_freq=0,
        **joint_only,
        **skills_only,
        **kwargs,
    )
    return ManiSkillVectorEnv(
        env, num_envs, ignore_terminations=ignore_terminations, record_metrics=True
    )


def make_obs_builder(
    envs: ManiSkillVectorEnv, flat_obs: torch.Tensor, cfg: IPPOConfig, discrete: bool = False
):
    """The per-agent observation builder, verified against the env's structured observation.

    Discrete (skills) envs use `SkillsObsBuilder` with `cfg.partner_mode`; the joint-level envs
    keep `AgentObsBuilder` with `cfg.partner_obs`.
    """
    structured = envs.unwrapped.get_obs(unflattened=True)
    uids = agent_uids_of(envs)
    if discrete:
        return SkillsObsBuilder.from_env_obs(structured, flat_obs, cfg.partner_mode, uids)
    return AgentObsBuilder.from_env_obs(structured, flat_obs, cfg.partner_obs, uids)


def _build_agent_obs(
    builder: AgentObsBuilder | SkillsObsBuilder, flat_obs: torch.Tensor, infos: dict | None
) -> list[torch.Tensor]:
    """Per-agent policy inputs; the skills builder also reads the step's info (oracle block)."""
    if isinstance(builder, SkillsObsBuilder):
        return builder(flat_obs, infos)
    return builder(flat_obs)


def agent_uids_of(envs: ManiSkillVectorEnv) -> tuple[str, str]:
    """The two agent uids (agent_a first) from the env's dict action space.

    Uses the env's (batched) `action_space`, not the vector wrapper's
    `single_action_space`: the skills envs report the per-arm JOINT box there (their
    discrete primitive choice is the action), so the single space's leaves would hide
    the `Discrete` spaces that put the trainer into its categorical mode.
    """
    uids = tuple(envs.action_space.spaces)
    if len(uids) != 2:
        raise ValueError(f"IPPO expects a two-agent env, got action space keys {uids}")
    return uids


class EvalResult(NamedTuple):
    """Outcome of `evaluate`.

    Attributes:
        metrics: mean of each episode metric over the finished episodes.
        episodes: how many episodes finished (envs that went non-finite are not counted).
        diag_means / diag_maxes: `DiagStats.take()` of the env's `diag_*` info keys over the
            whole evaluation (empty for envs without diagnostics).
        nonfinite: envs that had a non-finite state and were dropped from the evaluation.
    """

    metrics: dict[str, float]
    episodes: int
    diag_means: dict[str, float]
    diag_maxes: dict[str, float]
    nonfinite: int


@torch.no_grad()
def evaluate(
    agents: list[ActorCritic | CategoricalPolicy],
    builder: AgentObsBuilder | SkillsObsBuilder,
    eval_envs: ManiSkillVectorEnv,
    action_bounds: list[tuple[torch.Tensor, torch.Tensor]],
    num_steps: int,
    tracker: NonFiniteTracker | None = None,
    seed: int | None = None,
    discrete: bool = False,
    bijepa=None,
) -> EvalResult:
    """Run `num_steps` deterministic steps in the eval envs; metric means over finished episodes.

    An env whose observation or reward goes non-finite is reset (so the policy never sees NaN)
    and excluded from the statistics for the rest of the evaluation. `seed` seeds the reset of
    the eval envs (`None`: continue the envs' own random stream). `discrete` selects the
    categorical policies' argmax actions (no Box bounds to clamp to). `bijepa` (a
    `callosum.common.bijepa.BiJEPA` module) switches the inputs to the `predicted`
    construction `[own, z_hat_partner]`: a fresh `SkillsLatentBuilder` per evaluation, exactly
    as the training rollout builds them (no ground-truth partner data).
    """
    uids = builder.agent_uids
    tracker = tracker or NonFiniteTracker()
    obs, infos = eval_envs.reset(seed=seed)
    latent = SkillsLatentBuilder(bijepa) if bijepa is not None else None
    policy_inputs = _build_agent_obs(builder, obs, infos)
    if latent is not None:
        policy_inputs = latent.reset(policy_inputs)
    stats = EpisodeStats()
    diag = DiagStats(eval_envs.num_envs, eval_envs.device)
    dead: torch.Tensor | None = None  # envs dropped from the statistics
    for step in range(num_steps):
        inputs = policy_inputs
        if discrete:
            # TODO(cloud verify): Discrete action ids for the vector env step (dtype/device).
            actions = {
                uid: agent.get_action(x, deterministic=True)
                for uid, agent, x in zip(uids, agents, inputs, strict=True)
            }
        else:
            actions = {
                uid: torch.clamp(agent.get_action(x, deterministic=True), low, high)
                for uid, agent, x, (low, high) in zip(
                    uids, agents, inputs, action_bounds, strict=True
                )
            }
        obs, reward, terminations, truncations, infos = eval_envs.step(actions)
        if latent is not None:
            done = torch.as_tensor(terminations, device=obs.device).bool()
            done = done | torch.as_tensor(truncations, device=obs.device).bool()
            own = _build_agent_obs(builder, obs, infos)
            policy_inputs = latent.step(own, done)
        guard = guard_step(
            eval_envs,
            obs,
            reward,
            infos,
            layout=builder.layout,
            actions=actions,
            describe=not tracker.reported,
        )
        if guard is not None:
            obs = guard.obs
            dead = guard.poisoned if dead is None else dead | guard.poisoned
            tracker.record("eval", guard, f"evaluation step {step}")
        stats.add(infos, exclude=dead)
        diag.add(infos, None if dead is None else ~dead)
    diag_means, diag_maxes = diag.take()
    nonfinite = 0 if dead is None else int(dead.sum())
    return EvalResult(stats.means(), stats.num_episodes, diag_means, diag_maxes, nonfinite)


def _without_reward_terms(maxes: dict[str, float]) -> dict[str, float]:
    """`maxes` without the per-reward-term entries (`r_*`): their maxima are TensorBoard clutter."""
    return {k: v for k, v in maxes.items() if not k.startswith("r_")}


def run(cfg: IPPOConfig) -> Path:
    """Train (or, with `cfg.resume`, continue a run); returns the run directory."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.eval_only:
        return run_eval_only(cfg)

    resume_payload = None
    if cfg.resume:
        run_dir = Path(cfg.resume)
        latest = run_dir / "latest.pt"
        if not latest.is_file():
            raise FileNotFoundError(f"cannot resume {run_dir}: {latest} not found")
        resume_payload = load_checkpoint(latest)
        if resume_payload.get("format") != 2:
            # Same error as load_training_state, but before the (slow) env creation.
            load_training_state(resume_payload, [], [])
        if resume_payload["iteration"] >= cfg.num_iterations:
            print(
                f"run {run_dir} is already complete (iter {resume_payload['iteration']}/"
                f"{cfg.num_iterations}, step {resume_payload['global_step']}); nothing to do"
            )
            return run_dir
    else:
        run_name = cfg.exp_name or f"{cfg.env_id}__ippo__{cfg.seed}__{int(time.time())}"
        run_dir = Path(cfg.runs_dir) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

    envs = make_envs(cfg, cfg.num_envs, ignore_terminations=not cfg.partial_reset)
    eval_envs = make_envs(cfg, cfg.num_eval_envs, ignore_terminations=True)
    try:
        return _train(cfg, run_dir, envs, eval_envs, resume_payload)
    finally:
        envs.close()
        eval_envs.close()


def _action_info(
    envs: ManiSkillVectorEnv,
) -> tuple[tuple[str, str], list[tuple[torch.Tensor, torch.Tensor]], list[int], bool]:
    """`(agent uids, per-agent action bounds, per-agent action widths, discrete?)`.

    Discrete auto-detection: a dict action space whose leaves are ALL `Discrete` (the
    skill-level envs, e.g. FaceTurnSkills-v0) puts the trainer into its categorical mode. The
    per-agent "width" is then the size of the role's primitive registry (the number of choices;
    the stored action itself is one index). Discrete action spaces carry no bounds. Mixed
    discrete/continuous spaces are rejected, as are non-Box non-Discrete leaves.
    """
    device = envs.device
    uids = agent_uids_of(envs)
    # The (batched) action space's leaves carry the discrete primitive registries of the
    # skills envs; the joint-level envs report batched Boxes there, whose leading dim is
    # the env count -- their per-env shape/bounds come from `single_action_space`.
    spaces = [envs.action_space[uid] for uid in uids]
    if all(isinstance(space, gym.spaces.Discrete) for space in spaces):
        return uids, [], [int(space.n) for space in spaces], True
    single_spaces = [envs.single_action_space[uid] for uid in uids]
    for space in single_spaces:
        assert isinstance(space, gym.spaces.Box), (
            "only continuous or discrete actions are supported"
        )
    action_bounds = [
        (torch.as_tensor(space.low, device=device), torch.as_tensor(space.high, device=device))
        for space in single_spaces
    ]
    action_dims = [int(space.shape[0]) for space in single_spaces]
    return uids, action_bounds, action_dims, False


def _load_bijepa_weights(cfg: IPPOConfig, bijepa) -> None:
    """Load the Bi-JEPA state of a `--eval-only --checkpoint` run.

    Two locations, in order: a BC weights checkpoint's `extra["bijepa"]` block (written by
    `scripts/experiments/arm/train_skills_bc.py --use-bijepa`) or a sibling
    `bijepa_latest.pt` next to an IPPO run's policy checkpoint. A `--use-bijepa`
    evaluation without any stored module fails loudly instead of feeding an untrained
    latent.
    """
    payload = load_checkpoint(cfg.checkpoint, map_location="cpu")
    extra = payload.get("extra") or {}
    if isinstance(extra, dict) and extra.get("bijepa") is not None:
        saved = extra.get("bijepa_config") or {}
        if (
            int(saved.get("latent_dim", bijepa.cfg.latent_dim)) != bijepa.cfg.latent_dim
            or int(saved.get("history_len", bijepa.cfg.history_len)) != bijepa.cfg.history_len
        ):
            raise ValueError(
                f"checkpoint's Bi-JEPA (latent {saved.get('latent_dim')}, history "
                f"{saved.get('history_len')}) differs from this run's "
                f"({bijepa.cfg.latent_dim}, {bijepa.cfg.history_len})"
            )
        bijepa.load_state_dict(extra["bijepa"])
        print(f"Bi-JEPA weights from {cfg.checkpoint} (BC extra block)")
        return
    sibling = Path(cfg.checkpoint).parent / "bijepa_latest.pt"
    if sibling.is_file():
        load_bijepa_checkpoint(sibling, bijepa)
        print(f"Bi-JEPA weights from {sibling}")
        return
    raise ValueError(
        f"checkpoint {cfg.checkpoint} has no Bi-JEPA state (extra block or sibling "
        "bijepa_latest.pt) for a --use-bijepa evaluation"
    )


def run_eval_only(cfg: IPPOConfig) -> Path:
    """Evaluate the deterministic policies of `cfg.checkpoint` (no training); returns the run dir.

    Runs `cfg.eval_repeats` evaluations of the eval envs (reset seeds `seed + 1 + k`), prints the
    metrics averaged over all finished episodes together with the grasp diagnostics, and writes
    them to `<run dir>/eval.json`. This is how a BC checkpoint is judged before any PPO.
    """
    run_name = cfg.exp_name or f"{cfg.env_id}__eval__{cfg.seed}__{int(time.time())}"
    run_dir = Path(cfg.runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_envs = make_envs(cfg, cfg.num_eval_envs, ignore_terminations=True)
    try:
        device = eval_envs.device
        _, action_bounds, action_dims, discrete = _action_info(eval_envs)
        env_episode_steps = int(gym_utils.find_max_episode_steps_value(eval_envs._env))
        num_eval_steps = resolve_episode_length(cfg, env_episode_steps)
        obs, _ = eval_envs.reset(seed=cfg.seed + 1)
        builder = make_obs_builder(eval_envs, obs, cfg, discrete)
        if cfg.use_bijepa and not discrete:
            raise ValueError(
                "--use-bijepa is only supported for the discrete (FaceTurnSkills) envs"
            )
        bijepa = None
        obs_dims = builder.obs_dims
        if discrete and cfg.use_bijepa:
            bijepa = build_bijepa(builder.obs_dims, cfg.latent_dim, cfg.bijepa_history_len).to(
                device
            )
            _load_bijepa_weights(cfg, bijepa)
            obs_dims = SkillsLatentBuilder(bijepa).input_dims
        agent_cls = CategoricalPolicy if discrete else ActorCritic
        agents = [agent_cls(d, a).to(device) for d, a in zip(obs_dims, action_dims)]
        payload = load_checkpoint(cfg.checkpoint, map_location=device)
        check_warm_start_compat(
            payload, obs_dims, builder.fields, None if discrete else cfg.partner_obs
        )
        if discrete:
            saved_mode = payload.get("config", {}).get("partner_mode")
            if saved_mode is not None and saved_mode != cfg.partner_mode:
                raise ValueError(
                    f"checkpoint was made with partner_mode={saved_mode!r}, this run uses "
                    f"{cfg.partner_mode!r}"
                )
        load_agent_weights(payload, agents)
        partner = (
            f"partner_mode {cfg.partner_mode}" if discrete else f"partner_obs {cfg.partner_obs}"
        )
        print(
            f"eval only: {cfg.checkpoint} | env {cfg.env_id} | sim {cfg.sim_backend} on {device} "
            f"| {partner} | {cfg.eval_repeats} x {cfg.num_eval_envs} episodes "
            f"of {num_eval_steps} steps"
        )
        tracker = NonFiniteTracker()
        sums: dict[str, float] = {}
        episodes = 0
        diag_sums: dict[str, float] = {}
        diag_maxes: dict[str, float] = {}
        nonfinite = 0
        for k in range(cfg.eval_repeats):
            result = evaluate(
                agents,
                builder,
                eval_envs,
                action_bounds,
                num_eval_steps,
                tracker,
                cfg.seed + 1 + k,
                discrete=discrete,
                bijepa=bijepa,
            )
            for key, value in result.metrics.items():
                sums[key] = sums.get(key, 0.0) + value * result.episodes
            episodes += result.episodes
            for key, value in result.diag_means.items():
                diag_sums[key] = diag_sums.get(key, 0.0) + value / cfg.eval_repeats
            for key, value in result.diag_maxes.items():
                diag_maxes[key] = max(diag_maxes.get(key, value), value)
            nonfinite += result.nonfinite
            print(
                f"  round {k + 1}/{cfg.eval_repeats}: {result.episodes} episodes | "
                + " ".join(f"{m}={v:.3f}" for m, v in sorted(result.metrics.items())),
                flush=True,
            )
        metrics = {key: total / episodes for key, total in sums.items()} if episodes else {}
        shown = " ".join(f"{k}={v:.3f}" for k, v in sorted(metrics.items()))
        print(f"eval only total: {episodes} episodes | {shown}")
        print(eval_diag_summary(diag_sums, diag_maxes))
        if nonfinite:
            print(f"NONFINITE {nonfinite} env(s) dropped")
        (run_dir / "eval.json").write_text(
            json.dumps(
                {
                    "checkpoint": cfg.checkpoint,
                    "episodes": episodes,
                    "metrics": metrics,
                    "diag_means": diag_sums,
                    "diag_maxes": diag_maxes,
                    "nonfinite_envs": nonfinite,
                    "seeds": [cfg.seed + 1 + k for k in range(cfg.eval_repeats)],
                },
                indent=2,
            )
        )
    finally:
        eval_envs.close()
    return run_dir


def _best_score_of(run_dir: Path) -> tuple[float, float] | None:
    """The best-eval score stored in `best.pt` (it can be newer than the one in `latest.pt`)."""
    path = run_dir / "best.pt"
    if not path.is_file():
        return None
    best = load_checkpoint(path).get("best_score")
    return None if best is None else (float(best[0]), float(best[1]))


def _train(
    cfg: IPPOConfig,
    run_dir: Path,
    envs: ManiSkillVectorEnv,
    eval_envs: ManiSkillVectorEnv,
    resume_payload: dict | None = None,
) -> Path:
    device = envs.device
    uids, action_bounds, action_dims, discrete = _action_info(envs)
    if discrete and cfg.checkpoint is not None:
        raise ValueError(
            "--checkpoint (BC warm start) is not supported for skill-level (discrete) envs: the "
            "primitives provide the motor skills, so the skill lines need no BC (design decision "
            "6 of add-skill-level-cube-assembly)"
        )
    if discrete and (cfg.demos is not None or cfg.bc_coef > 0):
        raise ValueError(
            "--demos/--bc-coef (DAPG fine-tuning) are not supported for skill-level (discrete) "
            "envs: the primitives provide the motor skills, so the skill lines need no BC "
            "(design decision 6 of add-skill-level-cube-assembly)"
        )

    env_episode_steps = int(gym_utils.find_max_episode_steps_value(envs._env))
    num_eval_steps = resolve_episode_length(cfg, env_episode_steps)

    # Start the envs and build/verify the per-agent observation slicing on both of them. The env
    # state cannot be restored on resume, so the resets are seeded from the resumed iteration
    # (a fresh run: `seed` / `seed + 1`) and are not a replay of the start of the run.
    resumed_iteration = 0 if resume_payload is None else int(resume_payload["iteration"])
    train_seed, eval_seed = env_reset_seeds(cfg, resumed_iteration)
    obs, infos = envs.reset(seed=train_seed)
    builder = make_obs_builder(envs, obs, cfg, discrete)
    eval_obs, _ = eval_envs.reset(seed=eval_seed)
    eval_builder = make_obs_builder(eval_envs, eval_obs, cfg, discrete)
    assert eval_builder.fields == builder.fields, "train and eval observations differ"

    # TODO(review): observations are fed raw, without normalisation (as in the ManiSkill baseline).
    # qvel and the unbounded poses are on different scales; add a running normaliser if learning
    # stalls on the server.
    if cfg.use_bijepa and not discrete:
        raise ValueError(
            "--use-bijepa is only supported for the discrete (FaceTurnSkills) envs; the "
            "joint-level branch has no partner latent input"
        )
    bijepa = None
    bijepa_optimizer = None
    latent = None
    policy_obs_dims = builder.obs_dims
    if discrete and cfg.use_bijepa:
        bijepa = build_bijepa(builder.obs_dims, cfg.latent_dim, cfg.bijepa_history_len).to(device)
        bijepa_optimizer = torch.optim.Adam(
            bijepa.trainable_parameters(), lr=cfg.learning_rate, eps=1e-5
        )
        latent = SkillsLatentBuilder(bijepa)
        policy_obs_dims = latent.input_dims
        if resume_payload is not None:
            bijepa_file = run_dir / "bijepa_latest.pt"
            if not bijepa_file.is_file():
                raise FileNotFoundError(
                    f"cannot resume {run_dir}: {bijepa_file} not found (this is a --use-bijepa run)"
                )
            load_bijepa_checkpoint(bijepa_file, bijepa, bijepa_optimizer)
    agent_cls = CategoricalPolicy if discrete else ActorCritic
    agents = [agent_cls(d, a).to(device) for d, a in zip(policy_obs_dims, action_dims)]
    optimizers = [torch.optim.Adam(a.parameters(), lr=cfg.learning_rate, eps=1e-5) for a in agents]
    resumed: TrainingState | None = None
    if resume_payload is not None:
        # After the env resets and the network construction (the last consumers of torch random
        # numbers during setup), so the restored RNG state is the one at the checkpoint.
        resumed = load_training_state(resume_payload, agents, optimizers)
        best_on_disk = _best_score_of(run_dir)
        if best_on_disk is not None and (
            resumed.best_score is None or best_on_disk > resumed.best_score
        ):
            resumed.best_score = best_on_disk
    elif cfg.checkpoint:
        payload = load_checkpoint(cfg.checkpoint, map_location=device)
        check_warm_start_compat(payload, builder.obs_dims, builder.fields, cfg.partner_obs)
        load_agent_weights(payload, agents)
        print(f"warm start from {cfg.checkpoint}")
        # A BC checkpoint records the episode length of its demos; only a warning here, because
        # evaluating such a checkpoint in a longer or shorter episode is a legitimate probe.
        mismatch = episode_length_mismatch(
            payload.get("extra", {}).get("demo_max_episode_steps"),
            env_episode_steps,
            f"the demos behind {cfg.checkpoint}",
        )
        if mismatch:
            print(f"WARNING: {mismatch}")

    # Demonstrations for the auxiliary BC loss (cut with the same per-agent input rule as the
    # rollouts; the file's layout must be the env's). On resume the file is read again: it is
    # named in the run's config.json and does not change.
    demo_batches: list[dict[str, torch.Tensor] | None] = [None] * len(agents)
    if cfg.demos and cfg.bc_coef > 0:
        demo_file = load_demos(cfg.demos)
        check_layout_matches(demo_file["meta"], builder.layout)
        mismatch = episode_length_mismatch(
            demo_file["meta"].get("max_episode_steps"), env_episode_steps, f"{cfg.demos}"
        )
        if mismatch:
            raise ValueError(mismatch)
        demo_obs, demo_actions = agent_demo_tensors(demo_file, builder)
        demo_batches = [
            {"obs": o.to(device), "actions": a.to(device)}
            for o, a in zip(demo_obs, demo_actions, strict=True)
        ]
        print(
            f"auxiliary BC loss: {demo_batches[0]['obs'].shape[0]} demo transitions from "
            f"{cfg.demos}, coef {cfg.bc_coef} decaying to 0 over {cfg.bc_decay_iters} iterations"
        )
    if cfg.critic_warmup_iters > 0:
        print(f"critic warm-up: actors frozen for the first {cfg.critic_warmup_iters} iterations")

    config_dict = dataclasses.asdict(cfg)
    config_dict.update(
        env_max_episode_steps=env_episode_steps,
        num_eval_steps=num_eval_steps,
        batch_size=cfg.batch_size,
        minibatch_size=cfg.minibatch_size,
        num_iterations=cfg.num_iterations,
        obs_dims=policy_obs_dims,
    )
    if resumed is None:
        writer = SummaryWriter(str(run_dir))
        (run_dir / "config.json").write_text(json.dumps(config_dict, indent=2))
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in config_dict.items()),
        )
    else:
        # config.json and the hyperparameters text are already there. Events the killed process
        # logged after the checkpoint (steps >= purge_step) are discarded by TensorBoard, so the
        # curves continue cleanly from the checkpointed iteration.
        writer = SummaryWriter(str(run_dir), purge_step=resumed.global_step + 1)
    logger = MetricLogger(writer)

    print(
        f"run {run_dir} | env {cfg.env_id} | sim {cfg.sim_backend} on {device} | "
        + (f"partner_mode {cfg.partner_mode}" if discrete else f"partner_obs {cfg.partner_obs}")
    )
    print(
        f"envs {cfg.num_envs} x steps {cfg.num_steps} = batch {cfg.batch_size} "
        f"(minibatch {cfg.minibatch_size}, {cfg.update_epochs} epochs) | "
        f"{cfg.num_iterations} iterations = {cfg.num_iterations * cfg.batch_size} steps | "
        f"episode {env_episode_steps} steps, eval {num_eval_steps} steps x {cfg.num_eval_envs} envs"
    )
    for i, name in enumerate(AGENT_NAMES):
        extra = "" if bijepa is None else f" + z_hat {cfg.latent_dim}"
        print(
            f"{name} ({uids[i]}): obs {policy_obs_dims[i]} -> act {action_dims[i]} | "
            + ", ".join(builder.fields[i])
            + extra
        )
    if bijepa is not None:
        print(
            f"Bi-JEPA: latent_dim {cfg.latent_dim} | history_len {cfg.bijepa_history_len} | "
            f"aux_coef {cfg.aux_coef} | ema_momentum {bijepa.cfg.ema_momentum} | target: "
            "partner's next-decision observation (EMA encoder)"
        )
    print(f"reward: {cfg.reward_mode} (shared by both agents), gamma {cfg.gamma}")

    stop_requested = False

    def request_stop(signum, frame) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"signal {signum}: stopping after this iteration", flush=True)

    signal.signal(signal.SIGTERM, request_stop)

    # Rollout storage, per agent where it differs.
    steps, n = cfg.num_steps, cfg.num_envs
    obs_buf = [torch.zeros((steps, n, d), device=device) for d in policy_obs_dims]
    act_buf = [
        torch.zeros(
            (steps, n, 1 if discrete else a),
            device=device,
            dtype=torch.long if discrete else torch.float32,
        )
        for a in action_dims
    ]
    logprob_buf = [torch.zeros((steps, n), device=device) for _ in agents]
    value_buf = [torch.zeros((steps, n), device=device) for _ in agents]
    rewards = torch.zeros((steps, n), device=device)  # shared by both agents
    dones = torch.zeros((steps, n), device=device)
    # Bi-JEPA (`predicted`): own-observation windows and next-step own observations per
    # rollout step, the aux loss's context/target pairs. `valid_next[t]` marks transitions
    # whose t+1 step is inside the same episode (auto-reset envs start a new one).
    hist_buf = (
        [
            torch.zeros((steps, n, cfg.bijepa_history_len, d), device=device)
            for d in builder.obs_dims
        ]
        if latent is not None
        else None
    )
    own_buf = (
        [torch.zeros((steps, n, d), device=device) for d in builder.obs_dims]
        if latent is not None
        else None
    )
    valid_next = torch.zeros((steps, n), device=device) if latent is not None else None

    state = {"best_score": None, "last_eval": {}}
    if resumed is not None:
        state["best_score"] = resumed.best_score
        state["last_eval"] = resumed.last_eval
        # So the stdout line shows the last evaluation until the next one runs.
        for key, value in resumed.last_eval.items():
            logger.latest["eval/" + key] = value

    tracker = NonFiniteTracker()
    _last_aux: dict = {"metrics": {}}  # the progress line's aux summary of this iteration

    def run_eval(iteration: int, global_step: int) -> None:
        eval_start = time.time()
        result = evaluate(
            agents,
            eval_builder,
            eval_envs,
            action_bounds,
            num_eval_steps,
            tracker,
            discrete=discrete,
            bijepa=bijepa,
        )
        metrics, episodes = result.metrics, result.episodes
        logger.log_many(metrics, global_step, prefix="eval/")
        logger.log("eval/episodes", episodes, global_step)
        logger.log_many(result.diag_means, global_step, prefix="eval_diag/")
        logger.log_many(
            _without_reward_terms(result.diag_maxes), global_step, prefix="eval_diag_max/"
        )
        logger.log("eval/nonfinite_envs", result.nonfinite, global_step)
        state["last_eval"] = metrics
        shown = " ".join(f"{k}={v:.3f}" for k, v in sorted(metrics.items()))
        summary = eval_diag_summary(result.diag_means, result.diag_maxes)
        extras = ([summary] if summary else []) + (
            [f"NONFINITE {result.nonfinite} env(s) dropped"] if result.nonfinite else []
        )
        print(
            f"eval @ iter {iteration}: {episodes} episodes | {shown} | "
            + "".join(f"{e} | " for e in extras)
            + f"{time.time() - eval_start:.1f}s",
            flush=True,
        )
        score = (metrics.get("success_once", 0.0), metrics.get("return", float("-inf")))
        if state["best_score"] is None or score > state["best_score"]:
            state["best_score"] = score
            checkpoint("best.pt", iteration, global_step)

    def checkpoint(name: str, iteration: int, global_step: int) -> None:
        save_checkpoint(
            run_dir / name,
            agents,
            cfg,
            policy_obs_dims,
            list(uids),
            iteration,
            global_step,
            state["last_eval"],
            optimizers=optimizers,
            best_score=state["best_score"],
            train_seconds=base_seconds + time.time() - start_time,
        )
        if bijepa is not None and bijepa_optimizer is not None:
            save_bijepa_checkpoint(
                run_dir / f"bijepa_{name}", bijepa, bijepa_optimizer, meta={"iteration": iteration}
            )

    global_step = 0
    base_seconds = 0.0  # wall time of the earlier processes of a resumed run
    first_iteration = 1
    start_time = time.time()
    agent_obs = _build_agent_obs(builder, obs, infos)
    policy_obs = latent.reset(agent_obs) if latent is not None else agent_obs
    next_done = torch.zeros(n, device=device)
    diag = DiagStats(n, device)  # its per-episode "ever" flags span the iterations
    if resumed is None:
        run_eval(0, 0)
        iteration = 0
    else:
        iteration = resumed.iteration
        global_step = resumed.global_step
        base_seconds = resumed.train_seconds
        first_iteration = iteration + 1
        print(
            f"resumed {run_dir} from iter {iteration}/{cfg.num_iterations}, step {global_step}",
            flush=True,
        )
    start_step = global_step  # SPS counts only the steps of this process

    for iteration in range(first_iteration, cfg.num_iterations + 1):
        lr = learning_rate_at(cfg, iteration)
        for opt in optimizers:
            opt.param_groups[0]["lr"] = lr
        warmup = critic_warmup_active(cfg, iteration)
        bc_coef = bc_coef_at(cfg, iteration)

        # --- Rollout ---------------------------------------------------------------------
        rollout_start = time.time()
        final_values = [torch.zeros((steps, n), device=device) for _ in agents]
        train_stats = EpisodeStats()
        iteration_nonfinite = 0
        for step in range(steps):
            global_step += n
            dones[step] = next_done
            actions = {}
            with torch.no_grad():
                for i, agent in enumerate(agents):
                    obs_buf[i][step] = policy_obs[i]
                    if hist_buf is not None and latent is not None:
                        hist_buf[i][step] = latent.history[i]
                        own_buf[i][step] = agent_obs[i]
                    action, logprob, _, value = agent.get_action_and_value(policy_obs[i])
                    act_buf[i][step] = action.reshape(n, -1)
                    logprob_buf[i][step] = logprob
                    value_buf[i][step] = value.flatten()
                    if discrete:
                        # TODO(cloud verify): Discrete action ids for the vector env step
                        # (dtype/device). No clipping: every id is a valid primitive choice.
                        actions[uids[i]] = action
                    else:
                        low, high = action_bounds[i]
                        actions[uids[i]] = torch.clamp(action, low, high)

            obs, reward, terminations, truncations, infos = envs.step(actions)
            # Envs whose GPU state blew up (non-finite obs/reward) are reset on their own, made
            # terminal with zero reward and kept out of the statistics; see _nonfinite.
            poisoned = None
            guard = guard_step(
                envs,
                obs,
                reward,
                infos,
                layout=builder.layout,
                actions=actions,
                describe=not tracker.reported,
            )
            if guard is not None:
                obs, reward, poisoned = guard.obs, guard.reward, guard.poisoned
                iteration_nonfinite += guard.count
                tracker.record("train", guard, f"iteration {iteration}, rollout step {step}")
            agent_obs = _build_agent_obs(builder, obs, infos)
            next_done = torch.logical_or(terminations, truncations).float()
            if poisoned is not None:
                next_done = torch.where(poisoned, torch.ones_like(next_done), next_done)
            if latent is not None and valid_next is not None:
                # The t -> t+1 transition feeds the aux loss only when the episode did
                # not end (poisoned envs were reset, their next obs is a new episode).
                valid_next[step] = 1.0 - next_done
                policy_obs = latent.step(agent_obs, next_done)
            else:
                policy_obs = agent_obs
            rewards[step] = reward.view(-1) * cfg.reward_scale
            diag.add(infos, None if poisoned is None else ~poisoned)

            if "final_info" in infos:
                train_stats.add(infos, exclude=poisoned)
                # Episodes that just ended were auto-reset. Time-limit truncations bootstrap
                # from their true last obs; terminations (success) are true terminals and keep
                # final_values = 0. (The ManiSkill baseline bootstraps both. With the FaceTurn
                # success bonus that would feed the bonus back through V(final obs) of the
                # success state and inflate the value function.) Poisoned envs never bootstrap.
                done_mask = infos["_final_info"] & ~terminations
                if poisoned is not None:
                    done_mask = done_mask & ~poisoned
                if done_mask.any():
                    with torch.no_grad():
                        if latent is not None:
                            # `predicted` inputs of the true last observation: roll the
                            # own-observation windows one more step (not committed -- the
                            # next rollout step builds its own history) over the FULL
                            # batch, then slice the done rows. The `none`-mode builder
                            # reads no info, so no oracle keys are needed here.
                            final_obs = _build_agent_obs(builder, infos["final_observation"], None)
                            final_inputs = latent.history_inputs(final_obs)
                            for i, agent in enumerate(agents):
                                final_values[i][step, done_mask] = agent.get_value(
                                    final_inputs[i][done_mask]
                                ).view(-1)
                        else:
                            # The oracle partner block must describe the FINAL (pre-reset)
                            # state of the done episodes. `final_observation` is pre-reset,
                            # but the top-level step infos of auto-reset envs already carry
                            # the NEW episode's values -- so the oracle keys are read from
                            # `final_info` (per-env dicts, pre-reset), never from the
                            # masked step infos.
                            final_rows = infos["final_info"][done_mask.detach().cpu().numpy()]
                            oracle_infos = {
                                key: torch.as_tensor(
                                    [row[key] for row in final_rows],
                                    dtype=torch.long,
                                    device=infos["final_observation"].device,
                                )
                                for key in (
                                    _skills_obs.INFO_PRIMITIVE_HOLDER,
                                    _skills_obs.INFO_PRIMITIVE_ROTATOR,
                                )
                            }
                            final_obs = _build_agent_obs(
                                builder,
                                infos["final_observation"][done_mask],
                                oracle_infos,
                            )
                            for i, agent in enumerate(agents):
                                final_values[i][step, done_mask] = agent.get_value(
                                    final_obs[i]
                                ).view(-1)
        rollout_time = time.time() - rollout_start

        # --- Advantages and per-agent PPO updates ----------------------------------------
        update_start = time.time()
        for i, agent in enumerate(agents):
            with torch.no_grad():
                next_value = agent.get_value(policy_obs[i]).reshape(1, -1)
                advantages, returns = compute_gae(
                    rewards,
                    value_buf[i],
                    dones,
                    final_values[i],
                    next_value,
                    next_done,
                    cfg.gamma,
                    cfg.gae_lambda,
                )
            batch = {
                "obs": obs_buf[i].reshape(-1, policy_obs_dims[i]),
                "actions": act_buf[i].reshape(-1, act_buf[i].shape[-1]),
                "logprobs": logprob_buf[i].reshape(-1),
                "advantages": advantages.reshape(-1),
                "returns": returns.reshape(-1),
                "values": value_buf[i].reshape(-1),
            }
            agent.train()
            metrics = ppo_update(
                agent,
                optimizers[i],
                batch,
                cfg,
                update_actor=not warmup,
                demo_batch=demo_batches[i],
                bc_coef=bc_coef,
            )
            if not all(np.isfinite(metrics[k]) for k in ("policy_loss", "value_loss", "entropy")):
                raise FloatingPointError(
                    f"{AGENT_NAMES[i]}: non-finite loss at iteration {iteration}: {metrics}"
                )
            logger.log_many(metrics, global_step, prefix=f"losses/{AGENT_NAMES[i]}/")
            if not discrete:
                logger.log(
                    f"policy/{AGENT_NAMES[i]}/action_std",
                    agent.actor_logstd.exp().mean().item(),
                    global_step,
                )
        update_time = time.time() - update_start

        # --- Bi-JEPA auxiliary update (`predicted`) --------------------------------------
        if bijepa is not None and bijepa_optimizer is not None and own_buf is not None:
            # Context: the own-observation windows of decision t; target: the partner's
            # own observation at decision t+1, same episode only (auto-reset envs).
            mask = valid_next[: steps - 1].bool()
            if bool(mask.any()):
                hist_a = hist_buf[0][: steps - 1][mask]
                hist_b = hist_buf[1][: steps - 1][mask]
                next_a = own_buf[0][1:][mask]
                next_b = own_buf[1][1:][mask]
                aux_metrics = aux_update(
                    bijepa,
                    bijepa_optimizer,
                    hist_a,
                    hist_b,
                    next_a,
                    next_b,
                    aux_coef=cfg.aux_coef,
                    max_grad_norm=cfg.max_grad_norm,
                )
                for tag, value in aux_metrics.items():
                    logger.log(tag, value, global_step)
                _last_aux["metrics"] = aux_metrics
            else:
                print("WARNING: no same-episode transition for the Bi-JEPA aux loss", flush=True)

        # --- Logging, evaluation, checkpoints ---------------------------------------------
        sps = (global_step - start_step) / (time.time() - start_time)
        logger.log_many(train_stats.means(), global_step, prefix="train/")
        logger.log("train/episodes", train_stats.num_episodes, global_step)
        diag_means, diag_maxes = diag.take()
        logger.log_many(diag_means, global_step, prefix="diag/")
        logger.log_many(_without_reward_terms(diag_maxes), global_step, prefix="diag_max/")
        logger.log("train/nonfinite_envs", iteration_nonfinite, global_step)
        logger.log("train/nonfinite_envs_total", tracker.totals["train"], global_step)
        logger.log("rollout/step_reward", rewards.mean(), global_step)
        logger.log("charts/learning_rate", lr, global_step)
        logger.log("charts/bc_coef", bc_coef, global_step)
        logger.log("charts/critic_warmup", float(warmup), global_step)
        logger.log("charts/SPS", sps, global_step)
        logger.log("time/rollout_time", rollout_time, global_step)
        logger.log("time/update_time", update_time, global_step)
        line = progress_line(
            logger,
            iteration,
            cfg.num_iterations,
            global_step,
            sps,
            train_stats.num_episodes,
            nonfinite=(iteration_nonfinite, tracker.totals["train"]),
        )
        if warmup:
            line += " | critic warm-up"
        if _last_aux["metrics"]:
            aux_m = _last_aux["metrics"]
            line += (
                f" | bijepa mse {aux_m['aux/mse']:.3f} probe_r2 "
                f"{aux_m.get('aux/probe/latent_r2', float('nan')):.2f} eff_rank "
                f"{aux_m['latent/effective_rank']:.1f}"
            )
        if bc_coef > 0 and not warmup:  # the BC loss is idle while the actors are frozen
            bc_losses = [logger.get(f"losses/{name}/bc_loss") for name in AGENT_NAMES]
            line += f" | bc coef {bc_coef:.3f} loss a/b {bc_losses[0]:.4f}/{bc_losses[1]:.4f}"
        print(line, flush=True)

        last = iteration == cfg.num_iterations or stop_requested
        if iteration % cfg.eval_freq == 0 or last:
            run_eval(iteration, global_step)
        if iteration % cfg.checkpoint_freq == 0 or last:
            checkpoint("latest.pt", iteration, global_step)
            print(f"saved {run_dir / 'latest.pt'}", flush=True)
        writer.flush()
        if stop_requested:
            break

    process_seconds = time.time() - start_time
    print(
        f"done: {iteration} iterations, {global_step} steps in {base_seconds + process_seconds:.0f}s "
        f"({(global_step - start_step) / process_seconds:.0f} sps) | "
        f"best eval {state['best_score']}",
        flush=True,
    )
    writer.close()
    return run_dir


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: `python -m callosum.experiments.arm.trainer [flags]`."""
    # The server runs this detached under nohup with stdout redirected to a file: flush per line.
    sys.stdout.reconfigure(line_buffering=True)
    run(parse_args(argv))


if __name__ == "__main__":
    main()
