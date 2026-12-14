"""IPPO trainer over the batched discrete skill tokens with BC initialisation (step A3).

The A3 learning loop of PLAN.md step 4: two independent policies (one per E1 role,
holder ``left`` and turner ``right``) choose one discrete primitive per decision round
from `skills_actions`; the reward is the shared logical-state progress of `skills_obs`
and everything runs in the batched GPU env of A1 (`skills_env.BatchedSkillsEnv`).

Design
------
* **IPPO, not MAPPO.** Each role has its own masked categorical actor-critic
  (`MaskedSkillPolicy`, a `common.categorical.CategoricalPolicy` whose logits are
  masked with the env's legal-token mask) and its own critic on its own observation;
  both consume the same team reward, GAE is computed per role with
  `common.ppo_core.compute_gae`. The clipped surrogate mirrors
  `common.ppo_core.ppo_update` (the discrete head needs masked logits, which that
  function does not take, so the update lives here; the value-loss form, advantage
  normalisation, entropy bonus and gradient clipping are the same).
* **One update = one whole batched episode.** `BatchedSkillsEnv` resets all worlds
  together and an episode's second half carries the reward, so fixed-length partial
  rollouts would never show the policy the turn it is learning. The trainer collects
  episodes until every world is done (the env's ``max_ticks`` timeout guarantees
  termination), marks finished worlds' padding steps invalid, computes GAE over the
  episode and updates. ``SkillsPPOConfig.rollout_rounds`` is therefore unused: a full
  episode at 64 worlds is ~2000 decision samples and ~3 s of physics.
* **BC initialisation.** ``bc_checkpoint`` loads the actor weights of a BC checkpoint
  (`skills_bc.py`), keeping the freshly initialised critics; ``check_warm_start_compat``
  rejects a checkpoint made for another observation layout or partner mode.
* **Ablation.** ``partner_obs`` is the grid cell (``none``/``oracle``/``linear``/
  ``predicted``), already implemented at the observation level of A1.
* **Metrics/logs/checkpoints** go through `common/logging.py` (MetricLogger +
  progress line), `common/checkpoint.py` (format 2 with optimizers: exact resume) and
  `runs/`: ``latest.pt``/``best.pt``, ``metrics.json`` (per-update rows + config) and
  ``metrics.csv``. The metrics are success rate and episode length per finished
  batched episode, team return, per-role policy entropy / approximate KL / clip
  fraction / value loss, the invalid-action rate reported by the env, and the
  wall-clock throughput (updates/s, decision rounds/s, world episodes/s).
* **Periodic held-out eval** uses `eval_skills.py`'s batched rollout with deterministic
  masked-argmax actions and an explicit evaluation seed offset.

No local runs: the whole module is exercised on the GPU pod only (see the smoke driver
``scripts/experiments/bicube/smoke_train_skills.py``), e.g.

    scripts/ops/pod_run.sh --no-push --dir /workspace/callosum-a3 \\
        --python /workspace/gpu-venv/bin/python \\
        --file callosum/experiments/bicube/train_skills.py:../callosum/experiments/bicube/train_skills.py \\
        -- -m callosum.experiments.bicube.train_skills \\
        --partner-mode none --num-envs 64 --updates 200 \\
        --bc-checkpoint /workspace/skills-a3/bc_none/bc.pt \\
        --out-dir /workspace/skills-a3/ippo_none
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
import torch
from torch.distributions.categorical import Categorical

from callosum.common import logging as common_logging
from callosum.common.categorical import CategoricalPolicy
from callosum.common.checkpoint import (
    AGENT_NAMES,
    check_warm_start_compat,
    load_checkpoint,
    save_checkpoint,
)
from callosum.common.cli import build_dataclass_parser
from callosum.common.ppo_core import compute_gae
from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.eval_skills import (
    EVAL_SEED_OFFSET,
    rollout_eval_batch,
    summarise_eval,
)
from callosum.experiments.bicube.skills_bc import ROLES, load_bc_actor_weights, to_jsonable
from callosum.experiments.bicube.skills_env import BatchedSkillsEnv, SkillsEnvConfig
from callosum.experiments.bicube.skills_ppo_config import SkillsPPOConfig, skills_ppo_config

NEG_LOGIT = -1.0e9
"""Finite stand-in for ``-inf`` in masked logits: `Categorical.entropy` stays NaN-free."""

NORM_ADV = True
"""Per-minibatch advantage normalisation (as `common.ppo_core.ppo_update`)."""
CLIP_VLOSS = True
"""Value-loss clipping (as `common.ppo_core.ppo_update`)."""
BC_EPOCHS_TRAINER = 0
"""Unused here: the BC pretraining itself lives in `skills_bc.train_bc`."""


# --- configuration ----------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainSkillsConfig:
    """Plant + IPPO + run configuration of one A3 training run (flat for the CLI).

    The plant/optimiser fields mirror `skills_ppo_config.SkillsPPOConfig` (and its
    ``SkillsEnvConfig``) so a run is described by one flat dataclass that
    :meth:`to_ppo_config` validates against the A3 config module. ``rollout_rounds`` of
    that module is intentionally absent: one PPO update is one whole batched episode
    (see the module docstring).
    """

    # -- plant (batched skill env) --
    num_envs: int = 64
    decision_ticks: int = 20
    max_ticks: int = 800
    num_variants: int = 8
    partner_obs: str = "none"
    device: str = "cuda"
    use_cuda_graph: bool = True
    settle: bool = True
    # -- IPPO / PPO --
    total_updates: int = 250
    update_epochs: int = 4
    num_minibatches: int = 4
    learning_rate: float = 3e-4
    anneal_learning_rate: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0
    # -- run --
    bc_checkpoint: str = ""
    output_dir: str = "runs/skills_ippo"
    eval_every: int = 25
    eval_episodes: int = 1
    log_every: int = 1
    min_success: float | None = None  # optional exit-code gate on the final eval

    def validate(self) -> None:
        """Raise ``ValueError`` on a configuration the trainer cannot run."""
        skills_obs.validate_partner_obs(self.partner_obs)
        self.to_ppo_config()  # validates the plant + PPO fields of the A3 config module
        if self.eval_every < 1:
            raise ValueError(f"eval_every must be >= 1, got {self.eval_every}")
        if self.eval_episodes < 1:
            raise ValueError(f"eval_episodes must be >= 1, got {self.eval_episodes}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be >= 1, got {self.log_every}")
        if self.min_success is not None and not 0.0 <= self.min_success <= 1.0:
            raise ValueError(f"min_success must be in [0, 1], got {self.min_success}")

    def env_config(self) -> SkillsEnvConfig:
        """The batched-env config built from this configuration."""
        return SkillsEnvConfig(
            num_envs=self.num_envs,
            decision_ticks=self.decision_ticks,
            max_ticks=self.max_ticks,
            partner_obs=self.partner_obs,
            num_variants=self.num_variants,
            seed=self.seed,
            device=self.device,
            use_cuda_graph=self.use_cuda_graph,
            settle=self.settle,
        )

    def to_ppo_config(self) -> SkillsPPOConfig:
        """The A3 `SkillsPPOConfig` of this run (validation/reporting view of the same knobs).

        ``rollout_rounds`` is set to 1 because the trainer's update unit is a whole
        episode, not a fixed-length rollout; the field is otherwise unused by A3.
        """
        return skills_ppo_config(
            env=self.env_config(),
            total_updates=self.total_updates,
            rollout_rounds=1,
            update_epochs=self.update_epochs,
            num_minibatches=self.num_minibatches,
            learning_rate=self.learning_rate,
            anneal_learning_rate=self.anneal_learning_rate,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            clip_coef=self.clip_coef,
            ent_coef=self.ent_coef,
            vf_coef=self.vf_coef,
            max_grad_norm=self.max_grad_norm,
            seed=self.seed,
        )

    def num_actions(self, role: str) -> int:
        """Size of ``role``'s token registry."""
        return skills_actions.num_skills(role)

    def obs_dims(self) -> dict[str, int]:
        """Per-role policy input width of this run's partner mode."""
        return {role: skills_obs.obs_dim(role, self.partner_obs) for role in ROLES}


# --- policy -----------------------------------------------------------------------------------


class MaskedSkillPolicy(CategoricalPolicy):
    """Categorical skill policy that only samples/evaluates legal tokens.

    Same torso/heads as `common.categorical.CategoricalPolicy`; the legal-token mask of
    the env fills the illegal logits with :data:`NEG_LOGIT` (finite, so the entropy is
    ``0 * const == 0`` instead of ``NaN``), which makes the distribution exactly the
    masked categorical the env's action-mask contract asks for.
    """

    def masked_logits(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Primitive logits of ``obs`` with the illegal tokens pushed to :data:`NEG_LOGIT`."""
        if obs.shape[0] != mask.shape[0]:
            raise ValueError(f"obs/mask batch sizes differ: {obs.shape[0]} != {mask.shape[0]}")
        return self.actor_logits(obs).masked_fill(~mask, NEG_LOGIT)

    def act_masked(
        self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(action, log_prob, entropy, value)`` of a masked categorical decision."""
        logits = self.masked_logits(obs, mask)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs)

    def evaluate_masked(
        self, obs: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(log_prob, entropy, value)`` of taken ``actions`` under the masked policy."""
        logits = self.masked_logits(obs, mask)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), self.critic(obs)


def build_agents(
    obs_dims: Mapping[str, int],
    num_actions: Mapping[str, int],
    device: Any,
    seed: int,
) -> list[MaskedSkillPolicy]:
    """Build the two per-role masked policies (seeded, so a run starts identically)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available() and str(device) != "cpu":
        torch.cuda.manual_seed_all(int(seed))
    return [
        MaskedSkillPolicy(int(obs_dims[role]), int(num_actions[role])).to(device) for role in ROLES
    ]


def copy_actor_weights(target: Sequence[MaskedSkillPolicy], source: Sequence[Any]) -> int:
    """Copy only the actor heads of ``source`` policies into ``target``; returns #tensors."""
    copied = 0
    for target_policy, source_policy in zip(target, source):
        state = source_policy.actor_logits.state_dict()
        target_policy.actor_logits.load_state_dict(state)
        copied += len(state)
    return copied


# --- rollout collection -----------------------------------------------------------------------


@dataclass
class EpisodeRollout:
    """One whole batched episode: per-role decision tensors plus the shared reward stream.

    All tensors are on the policy device and have the rollout's ``num_rounds`` as the
    leading dimension (``num_envs`` as the second):

    Attributes:
        obs: ``{role: (T, N, D)}`` decision observations.
        actions: ``{role: (T, N)}`` chosen token ids.
        logprobs: ``{role: (T, N)}`` log-probability of the taken token under the sampling
            policy (the PPO ratio's denominator).
        values: ``{role: (T, N)}`` critic values of ``obs`` when the action was taken.
        masks: ``{role: (T, N, n_actions)}`` legal-token masks of the decisions.
        entropies: ``{role: (T, N)}`` policy entropy of the masked distributions.
        rewards: ``(T, N)`` shared team reward.
        dones: ``(T, N)`` done flag *before* step ``t`` (0 at ``t=0``).
        valid: ``(T, N)`` ``~dones``: transitions of worlds that were still running.
        final: the env's `final_info` after the episode (all worlds done).
        invalid_actions: tokens the env replaced by ``WAIT`` (0 with masked sampling).
        num_rounds: number of decision rounds collected.
        wall_s: collect wall time (including the env reset).
    """

    obs: dict[str, torch.Tensor]
    actions: dict[str, torch.Tensor]
    logprobs: dict[str, torch.Tensor]
    values: dict[str, torch.Tensor]
    masks: dict[str, torch.Tensor]
    entropies: dict[str, torch.Tensor]
    rewards: torch.Tensor
    dones: torch.Tensor
    valid: torch.Tensor
    final: dict[str, Any]
    invalid_actions: int
    num_rounds: int
    wall_s: float


def collect_episode(
    env: Any,
    policies: Sequence[MaskedSkillPolicy],
    device: Any,
    seed: int,
) -> EpisodeRollout:
    """Run one whole batched episode with the current policies and record every decision.

    The loop stops when every world is done; the env's own ``max_ticks`` timeout (checked
    in `_finish_round`) guarantees that happens within ``ceil(max_ticks/decision_ticks)``
    rounds, so the rollout is always fully terminated and GAE needs no bootstrap.
    """
    num = int(env.num_worlds)
    decision_ticks = int(env.config.decision_ticks)
    max_rounds = int(np.ceil(float(env.config.max_ticks) / max(decision_ticks, 1)))
    obs = env.reset(seed=int(seed))
    masks = env.action_masks()
    data: dict[str, dict[str, list[torch.Tensor]]] = {
        key: {role: [] for role in ROLES}
        for key in ("obs", "actions", "logprobs", "values", "masks", "entropies")
    }
    rewards: list[torch.Tensor] = []
    dones: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    done = np.zeros(num, dtype=bool)
    done_before = np.zeros(num, dtype=bool)
    invalid_actions = 0
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(max_rounds):
            obs_tensors = {
                role: torch.as_tensor(
                    np.ascontiguousarray(obs[role]), dtype=torch.float32, device=device
                )
                for role in ROLES
            }
            mask_tensors = {
                role: torch.as_tensor(
                    np.ascontiguousarray(masks[role]), dtype=torch.bool, device=device
                )
                for role in ROLES
            }
            actions: dict[str, torch.Tensor] = {}
            for index, role in enumerate(ROLES):
                action, logprob, entropy, value = policies[index].act_masked(
                    obs_tensors[role], mask_tensors[role]
                )
                actions[role] = action
                data["obs"][role].append(obs_tensors[role])
                data["actions"][role].append(action)
                data["logprobs"][role].append(logprob)
                data["values"][role].append(value.view(-1))
                data["masks"][role].append(mask_tensors[role])
                data["entropies"][role].append(entropy)
            alive = ~done_before
            valid.append(torch.as_tensor(alive, dtype=torch.bool, device=device))
            dones.append(torch.as_tensor(done_before, dtype=torch.bool, device=device))
            obs_next, reward, done, info = env.step(actions)
            rewards.append(torch.as_tensor(np.asarray(reward), dtype=torch.float32, device=device))
            invalid_actions += int(info.get("invalid_actions", 0))
            done_before |= done
            if done.all():
                break
            obs, masks = obs_next, info["masks"]
    wall_s = time.perf_counter() - started
    if not done.all():  # pragma: no cover - the env timeout makes this unreachable
        raise RuntimeError(
            f"episode did not terminate within {max_rounds} rounds; GAE would need a bootstrap"
        )
    return EpisodeRollout(
        obs={role: torch.stack(data["obs"][role], dim=0) for role in ROLES},
        actions={role: torch.stack(data["actions"][role], dim=0) for role in ROLES},
        logprobs={role: torch.stack(data["logprobs"][role], dim=0) for role in ROLES},
        values={role: torch.stack(data["values"][role], dim=0) for role in ROLES},
        masks={role: torch.stack(data["masks"][role], dim=0) for role in ROLES},
        entropies={role: torch.stack(data["entropies"][role], dim=0) for role in ROLES},
        rewards=torch.stack(rewards, dim=0),
        dones=torch.stack(dones, dim=0).float(),
        valid=torch.stack(valid, dim=0),
        final=env.final_info(),
        invalid_actions=invalid_actions,
        num_rounds=len(rewards),
        wall_s=wall_s,
    )


def episode_stats(
    final: Mapping[str, Any],
    rewards: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, Any]:
    """Success / length / return statistics of a terminated batched episode."""
    success = np.asarray(final["success"], dtype=bool)
    ticks = np.asarray(final["ticks"], dtype=np.float64)
    returns = (rewards * valid.float()).sum(dim=0).cpu().numpy()
    reasons = np.asarray(final["reason"], dtype=str)
    failure_hist: dict[str, int] = {}
    for reason in reasons[~success]:
        failure_hist[str(reason)] = failure_hist.get(str(reason), 0) + 1
    episodes = int(success.size)
    return {
        "episodes": episodes,
        "successes": int(success.sum()),
        "success_rate": float(success.mean()) if episodes else 0.0,
        "mean_ticks": float(ticks.mean()) if episodes else 0.0,
        "mean_ticks_success": (float(ticks[success].mean()) if success.any() else None),
        "mean_return": float(returns.mean()) if episodes else 0.0,
        "mean_layer_angle_deg": float(
            np.asarray(final["layer_angle_deg"], dtype=np.float64).mean()
        ),
        "mean_cube_dev_mm": float(np.asarray(final["cube_dev_mm"], dtype=np.float64).mean()),
        "failure_reasons": dict(sorted(failure_hist.items())),
    }


def role_batch(
    rollout: EpisodeRollout,
    role: str,
    config: TrainSkillsConfig,
) -> dict[str, torch.Tensor]:
    """Flatten one role's valid transitions and add its GAE advantages/returns.

    ``compute_gae`` is called with a zero bootstrap (``next_done`` all ones): every world
    terminates inside the rollout, so no value of a next state exists.  Steps of worlds
    that had already finished are padding and are dropped through ``rollout.valid``.
    """
    num = int(rollout.rewards.shape[1])
    zeros = torch.zeros_like(rollout.rewards)
    advantages, returns = compute_gae(
        rollout.rewards,
        rollout.values[role],
        rollout.dones,
        zeros,
        torch.zeros((1, num), dtype=torch.float32, device=rollout.rewards.device),
        torch.ones(num, dtype=torch.float32, device=rollout.rewards.device),
        float(config.gamma),
        float(config.gae_lambda),
    )
    valid_flat = rollout.valid.reshape(-1)
    return {
        "obs": rollout.obs[role].reshape(-1, rollout.obs[role].shape[-1])[valid_flat],
        "actions": rollout.actions[role].reshape(-1)[valid_flat],
        "logprobs": rollout.logprobs[role].reshape(-1)[valid_flat],
        "values": rollout.values[role].reshape(-1)[valid_flat],
        "masks": rollout.masks[role].reshape(-1, rollout.masks[role].shape[-1])[valid_flat],
        "advantages": advantages.reshape(-1)[valid_flat],
        "returns": returns.reshape(-1)[valid_flat],
    }


def masked_ppo_update(
    policy: MaskedSkillPolicy,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, torch.Tensor],
    config: TrainSkillsConfig,
    seed: int,
) -> dict[str, float]:
    """Clipped-PPO update of one masked categorical policy (the `common.ppo_core` recipe).

    Same structure as `common.ppo_core.ppo_update` (epochs x shuffled minibatches,
    per-minibatch advantage normalisation, clipped surrogate, value clipping, entropy
    bonus, ``vf_coef``, global-norm gradient clipping), except that every forward pass
    re-applies the legal-token mask of the batch's decisions. Non-finite losses (a
    numerical failure, never expected) skip that minibatch and are counted.
    """
    size = int(batch["obs"].shape[0])
    device = batch["obs"].device
    minibatch_size = max(1, size // max(int(config.num_minibatches), 1))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    entropy_bonus = 0.0
    policy_loss = torch.zeros((), device=device)
    value_loss = torch.zeros((), device=device)
    approx_kl = torch.zeros((), device=device)
    total_clipfrac = 0.0
    clip_steps = 0
    skipped = 0
    steps = 0
    for _ in range(int(config.update_epochs)):
        permutation = torch.randperm(size, generator=generator).to(device)
        for start in range(0, size, minibatch_size):
            index = permutation[start : start + minibatch_size]
            logits = policy.masked_logits(batch["obs"][index], batch["masks"][index])
            distribution = Categorical(logits=logits)
            new_logprob = distribution.log_prob(batch["actions"][index])
            entropy = distribution.entropy()
            new_value = policy.critic(batch["obs"][index]).view(-1)
            log_ratio = (new_logprob - batch["logprobs"][index]).clamp(-20.0, 20.0)
            ratio = log_ratio.exp()
            advantages = batch["advantages"][index]
            if NORM_ADV and advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            policy_loss = torch.max(
                -advantages * ratio,
                -advantages * torch.clamp(ratio, 1 - config.clip_coef, 1 + config.clip_coef),
            ).mean()
            returns = batch["returns"][index]
            if CLIP_VLOSS:
                old_value = batch["values"][index]
                clipped = old_value + torch.clamp(
                    new_value - old_value, -config.clip_coef, config.clip_coef
                )
                value_loss = (
                    0.5 * torch.max((new_value - returns) ** 2, (clipped - returns) ** 2).mean()
                )
            else:  # pragma: no cover - CLIP_VLOSS is a module constant
                value_loss = 0.5 * ((new_value - returns) ** 2).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss - config.ent_coef * entropy_mean + config.vf_coef * value_loss
            if not bool(torch.isfinite(loss)):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(config.max_grad_norm))
            optimizer.step()
            with torch.no_grad():
                entropy_bonus += float(entropy_mean.item())
                approx_kl = ((ratio - 1) - log_ratio).mean()
                total_clipfrac += float(((ratio - 1.0).abs() > config.clip_coef).float().mean())
                clip_steps += 1
                steps += 1
    if steps == 0:  # pragma: no cover - only on a completely diverged run
        return {
            "policy_loss": float("nan"),
            "value_loss": float("nan"),
            "entropy": float("nan"),
            "approx_kl": float("nan"),
            "clipfrac": 0.0,
            "explained_variance": float("nan"),
            "skipped_fraction": 1.0,
            "num_samples": int(size),
        }
    y_pred = batch["values"].detach().cpu().numpy()
    y_true = batch["returns"].detach().cpu().numpy()
    variance = float(np.var(y_true))
    explained_variance = (
        float("nan") if variance == 0.0 else float(1.0 - np.var(y_true - y_pred) / variance)
    )
    return {
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": entropy_bonus / steps,
        "approx_kl": float(approx_kl.item()),
        "clipfrac": total_clipfrac / steps,
        "explained_variance": explained_variance,
        "skipped_fraction": skipped / max(skipped + steps, 1),
        "num_samples": int(size),
    }


# --- evaluation / checkpoints -----------------------------------------------------------------


def evaluate_policies(
    env: Any,
    policies: Sequence[MaskedSkillPolicy],
    episodes: int,
    seed: int,
    num_envs: int,
) -> dict[str, Any]:
    """Held-out deterministic evaluation of the current policies (see `eval_skills`)."""
    for policy in policies:
        policy.eval()
    batches = []
    wall_s = 0.0
    try:
        for episode in range(int(episodes)):
            batch, batch_wall = rollout_eval_batch(
                env, policies, int(seed) + EVAL_SEED_OFFSET + episode
            )
            batches.append(batch)
            wall_s += batch_wall
    finally:
        for policy in policies:
            policy.train()
    return summarise_eval(batches, wall_s, int(num_envs))


def _checkpoint_eval_metrics(eval_result: Mapping[str, Any]) -> dict[str, float]:
    """Flat float dict of an evaluation result for the checkpoint header."""
    values = {
        "success_once": float(eval_result["success_rate"]),
        "return": float(eval_result["mean_return"]),
        "mean_ticks": float(eval_result["mean_ticks"]),
    }
    for key, value in eval_result.get("failure_reasons", {}).items():
        values[f"fail/{key}"] = float(value)
    return values


def save_training_checkpoint(
    path: pathlib.Path,
    policies: Sequence[MaskedSkillPolicy],
    optimizers: Sequence[torch.optim.Optimizer],
    config: TrainSkillsConfig,
    update: int,
    global_rounds: int,
    eval_metrics: Mapping[str, float],
    best_score: tuple[float, float] | None,
    train_seconds: float,
) -> pathlib.Path:
    """Write a format-2 training checkpoint (weights + optimizers + counters + RNG)."""
    obs_dims = config.obs_dims()
    save_checkpoint(
        path,
        list(policies),
        config,
        [obs_dims[role] for role in ROLES],
        list(ROLES),
        int(update),
        int(global_rounds),
        dict(eval_metrics),
        optimizers=list(optimizers),
        best_score=best_score,
        train_seconds=float(train_seconds),
    )
    return path


def _write_metrics_csv(path: pathlib.Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the per-update training rows as a flat CSV (union of the row keys)."""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    lines = [",".join(columns)]
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, float):
                cells.append(f"{value:.6g}")
            elif value is None:
                cells.append("")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n")


# --- training loop ----------------------------------------------------------------------------


def _import_bc_checkpoint(
    config: TrainSkillsConfig,
    policies: Sequence[MaskedSkillPolicy],
) -> dict[str, Any]:
    """Load the optional BC warm start into ``policies``; returns a small report dict."""
    if not config.bc_checkpoint:
        return {"used": False}
    payload = load_checkpoint(config.bc_checkpoint)
    obs_dims = config.obs_dims()
    fields = {
        role: [name for name, _ in skills_obs.obs_layout(role, config.partner_obs)]
        for role in ROLES
    }
    check_warm_start_compat(
        payload,
        [obs_dims[role] for role in ROLES],
        obs_fields=[fields[role] for role in ROLES],
        partner_obs=config.partner_obs,
    )
    loaded = load_bc_actor_weights(payload, policies)
    print(
        f"BC warm start: loaded {len(loaded)} actor tensors per role from "
        f"{config.bc_checkpoint} (format {payload.get('format')})",
        flush=True,
    )
    return {"used": True, "checkpoint": config.bc_checkpoint, "tensors": len(loaded)}


def run_training(
    config: TrainSkillsConfig,
    *,
    env: Any | None = None,
    init_policies: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Run the A3 IPPO training loop and write the metrics/checkpoints; returns a summary.

    Args:
        config: the run configuration.
        env: optional pre-built batched env (or env-like wrapper, e.g. the grid's
            predicted-partner wrapper). ``None`` builds a `BatchedSkillsEnv`.
        init_policies: optional already-trained policies whose actor heads initialise the
            run (the grid passes in-memory BC policies; ``config.bc_checkpoint`` is the
            file-based equivalent of the CLI).

    Returns:
        The run summary: config, per-update rows, final evaluation, checkpoint paths,
        throughput and wall time.
    """
    config.validate()
    started = time.perf_counter()
    torch.manual_seed(int(config.seed))
    if torch.cuda.is_available() and str(config.device) != "cpu":
        torch.cuda.manual_seed_all(int(config.seed))
    owns_env = env is None
    if env is None:
        env = BatchedSkillsEnv(config=config.env_config())
    obs_dims = config.obs_dims()
    num_actions = {role: config.num_actions(role) for role in ROLES}
    policies = build_agents(obs_dims, num_actions, config.device, config.seed)
    bc_report = {"used": False}
    if init_policies is not None:
        copied = copy_actor_weights(policies, init_policies)
        bc_report = {"used": True, "source": "in-memory", "tensors": copied}
        print(f"BC warm start (in memory): loaded {copied} actor tensors", flush=True)
    else:
        bc_report = _import_bc_checkpoint(config, policies)
    optimizers = [
        torch.optim.Adam(policy.parameters(), lr=float(config.learning_rate)) for policy in policies
    ]
    out_dir = pathlib.Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = common_logging.MetricLogger()
    rows: list[dict[str, Any]] = []
    eval_result: dict[str, Any] = {}
    best_score: tuple[float, float] | None = None
    best_checkpoint: pathlib.Path | None = None
    global_rounds = 0
    total_episodes = 0
    checkpoint_path = out_dir / "latest.pt"
    final_eval_time = 0.0
    for update in range(1, int(config.total_updates) + 1):
        learning_rate = float(config.learning_rate)
        if config.anneal_learning_rate:
            learning_rate *= max(0.0, 1.0 - (update - 1) / max(int(config.total_updates), 1))
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        rollout = collect_episode(
            env, policies, config.device, int(config.seed) * 1_000_003 + update
        )
        stats = episode_stats(rollout.final, rollout.rewards, rollout.valid)
        total_episodes += stats["episodes"]
        global_rounds += rollout.num_rounds * int(config.num_envs)
        update_started = time.perf_counter()
        role_metrics: dict[str, dict[str, float]] = {}
        for index, role in enumerate(ROLES):
            batch = role_batch(rollout, role, config)
            role_metrics[role] = masked_ppo_update(
                policies[index],
                optimizers[index],
                batch,
                config,
                seed=int(config.seed) * 1_000_003 + update * 10 + index,
            )
        update_wall_s = time.perf_counter() - update_started
        wall_s = rollout.wall_s + update_wall_s
        control_ticks = rollout.num_rounds * int(config.num_envs) * int(config.decision_ticks)
        row: dict[str, Any] = {
            "update": update,
            "rounds": rollout.num_rounds,
            "valid_fraction": float(rollout.valid.float().mean()),
            "invalid_action_rate": (
                rollout.invalid_actions
                / max(rollout.num_rounds * int(config.num_envs) * len(ROLES), 1)
            ),
            "learning_rate": learning_rate,
            "success_rate": stats["success_rate"],
            "successes": stats["successes"],
            "episodes": stats["episodes"],
            "mean_ticks": stats["mean_ticks"],
            "mean_ticks_success": stats["mean_ticks_success"],
            "mean_return": stats["mean_return"],
            "mean_layer_angle_deg": stats["mean_layer_angle_deg"],
            "mean_cube_dev_mm": stats["mean_cube_dev_mm"],
            "collection_wall_s": round(rollout.wall_s, 4),
            "update_wall_s": round(update_wall_s, 4),
            "wall_s": round(wall_s, 4),
            "control_ticks_per_s": control_ticks / wall_s if wall_s > 0 else 0.0,
            "world_episodes_per_s": (stats["episodes"] / wall_s if wall_s > 0 else 0.0),
            "updates_per_s": 1.0 / wall_s if wall_s > 0 else 0.0,
            "policy_loss": role_metrics[ROLES[0]]["policy_loss"],
            "value_loss": role_metrics[ROLES[0]]["value_loss"],
            "entropy_left": role_metrics[ROLES[0]]["entropy"],
            "entropy_right": role_metrics[ROLES[1]]["entropy"],
            "approx_kl_left": role_metrics[ROLES[0]]["approx_kl"],
            "approx_kl_right": role_metrics[ROLES[1]]["approx_kl"],
            "clipfrac_left": role_metrics[ROLES[0]]["clipfrac"],
            "clipfrac_right": role_metrics[ROLES[1]]["clipfrac"],
            "explained_variance_left": role_metrics[ROLES[0]]["explained_variance"],
            "explained_variance_right": role_metrics[ROLES[1]]["explained_variance"],
            "skipped_fraction": max(
                role_metrics[ROLES[0]]["skipped_fraction"],
                role_metrics[ROLES[1]]["skipped_fraction"],
            ),
        }
        rows.append(row)
        logger.log("train/return", row["mean_return"], update)
        logger.log("train/success_once", row["success_rate"], update)
        logger.log("charts/learning_rate", learning_rate, update)
        for index, role in enumerate(ROLES):
            name = AGENT_NAMES[index]
            logger.log(f"losses/{name}/entropy", role_metrics[role]["entropy"], update)
            logger.log(f"losses/{name}/approx_kl", role_metrics[role]["approx_kl"], update)
            logger.log(f"losses/{name}/value_loss", role_metrics[role]["value_loss"], update)
        evaluated = update % int(config.eval_every) == 0 or update == int(config.total_updates)
        if evaluated:
            eval_started = time.perf_counter()
            eval_result = evaluate_policies(
                env,
                policies,
                int(config.eval_episodes),
                int(config.seed) * 1_000_003 + update,
                int(config.num_envs),
            )
            final_eval_time = time.perf_counter() - eval_started
            logger.log("eval/success_once", eval_result["success_rate"], update)
            logger.log("eval/return", eval_result["mean_return"], update)
            checkpoint_metrics = _checkpoint_eval_metrics(eval_result)
            save_training_checkpoint(
                checkpoint_path,
                policies,
                optimizers,
                config,
                update,
                global_rounds,
                checkpoint_metrics,
                best_score,
                time.perf_counter() - started,
            )
            score = (float(eval_result["success_rate"]), float(eval_result["mean_return"]))
            if best_score is None or score > best_score:
                best_score = score
                best_checkpoint = out_dir / "best.pt"
                save_training_checkpoint(
                    best_checkpoint,
                    policies,
                    optimizers,
                    config,
                    update,
                    global_rounds,
                    checkpoint_metrics,
                    best_score,
                    time.perf_counter() - started,
                )
            row["eval_success_rate"] = eval_result["success_rate"]
            row["eval_mean_return"] = eval_result["mean_return"]
            row["eval_mean_ticks"] = eval_result["mean_ticks"]
        if config.log_every > 0 and (update % int(config.log_every) == 0):
            sps = row["control_ticks_per_s"]
            print(
                common_logging.progress_line(
                    logger,
                    update,
                    int(config.total_updates),
                    global_rounds,
                    sps,
                    total_episodes,
                ),
                flush=True,
            )
    total_wall_s = time.perf_counter() - started
    if not eval_result:  # pragma: no cover - the last update always evaluates
        eval_result = evaluate_policies(
            env,
            policies,
            int(config.eval_episodes),
            int(config.seed) * 1_000_003,
            int(config.num_envs),
        )
        save_training_checkpoint(
            checkpoint_path,
            policies,
            optimizers,
            config,
            int(config.total_updates),
            global_rounds,
            _checkpoint_eval_metrics(eval_result),
            best_score,
            total_wall_s,
        )
    summary = {
        "config": to_jsonable(dataclasses.asdict(config)),
        "ppo_config": to_jsonable(config.to_ppo_config().as_dict()),
        "rows": to_jsonable(rows),
        "final_eval": to_jsonable(eval_result),
        "best_eval_score": None if best_score is None else list(best_score),
        "checkpoint": str(checkpoint_path),
        "best_checkpoint": None if best_checkpoint is None else str(best_checkpoint),
        "bc_init": to_jsonable(bc_report),
        "num_updates": int(config.total_updates),
        "num_episodes": total_episodes,
        "global_rounds": global_rounds,
        "wall_s": round(total_wall_s, 4),
        "eval_wall_s": round(final_eval_time, 4),
        "throughput": {
            "updates_per_s": float(config.total_updates) / max(total_wall_s, 1e-9),
            "world_episodes_per_s": total_episodes / max(total_wall_s, 1e-9),
            "decision_rounds_per_s": (global_rounds / max(total_wall_s, 1e-9)),
            "mean_update_wall_s": float(np.mean([row["wall_s"] for row in rows])),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    _write_metrics_csv(out_dir / "metrics.csv", rows)
    (out_dir / "config.json").write_text(
        json.dumps(to_jsonable(dataclasses.asdict(config)), indent=2)
    )
    if owns_env:
        env.close()
    print(
        f"[ippo] done: {config.total_updates} updates, {total_episodes} world episodes, "
        f"wall={total_wall_s:.1f}s ({summary['throughput']['updates_per_s']:.2f} updates/s), "
        f"final eval success={eval_result['success_rate']:.3f}",
        flush=True,
    )
    print(
        f"wrote {out_dir / 'metrics.json'}, {out_dir / 'metrics.csv'}, {checkpoint_path}",
        flush=True,
    )
    return summary


# --- CLI --------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Train the A3 IPPO policies, write metrics/checkpoints; 0 on success."""
    parser = build_dataclass_parser(
        TrainSkillsConfig,
        (__doc__ or "IPPO over the batched discrete skill tokens").splitlines()[0],
        choices={"partner_obs": skills_obs.PARTNER_OBS_MODES},
    )
    args = parser.parse_args(argv)
    config = dataclasses.replace(TrainSkillsConfig(), **vars(args))
    config.validate()
    print(
        f"== A3 IPPO == partner_obs={config.partner_obs} num_envs={config.num_envs} "
        f"updates={config.total_updates} seed={config.seed} bc={config.bc_checkpoint or '-'}",
        flush=True,
    )
    summary = run_training(config)
    final = summary["final_eval"]
    print(
        f"[ippo] final eval: success={final['success_rate']:.3f} "
        f"return={final['mean_return']:.3f} ticks={final['mean_ticks']:.1f} "
        f"reasons={final['failure_reasons']}",
        flush=True,
    )
    if config.min_success is None:
        print("IPPO PASS (no gate)", flush=True)
        return 0
    if float(final["success_rate"]) >= config.min_success:
        print(f"IPPO PASS: eval success {final['success_rate']:.3f} >= {config.min_success:.3f}")
        return 0
    print(f"IPPO FAILED: eval success {final['success_rate']:.3f} < {config.min_success:.3f}")
    return 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
