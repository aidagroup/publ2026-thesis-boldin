"""PPO/IPPO configuration of the skill-level bicube line (step A3, plant side stub).

The learning-loop stage of PLAN.md step 4 (`A3`: IPPO over the discrete skill tokens)
runs on the batched GPU environment built in A1 (`skills_env`).  This module holds
the plant + optimiser defaults in one immutable config so a run can be described,
logged and resumed from a single object: the A1 environment tunables
(`SkillsEnvConfig`), the two-agent IPPO hyper-parameters that match the repo's
`callosum/common/ppo_core.py` (clipped surrogate, GAE, no BC for the discrete head
of `callosum/common/categorical.py`), and the per-role action/observation facts
derived from the registries in `skills_actions`/`skills_obs`.

Only the configuration lives here: the trainer itself (`train_skills.py`) is a later
A3 artefact, and the ablation cells are selected by ``env.partner_obs``
(``none``/``oracle``/``linear``/``predicted``) plus the seed sets of the run grid.
Pure module (numpy only through the pure bicube modules): imports in CI.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.skills_env import SkillsEnvConfig


@dataclass(frozen=True)
class SkillsPPOConfig:
    """Plant + IPPO defaults of one skill-level training run."""

    env: SkillsEnvConfig = field(default_factory=SkillsEnvConfig)
    total_updates: int = 250  # PPO updates; A0 budgeted ~250 updates per grid cell
    rollout_rounds: int = 16  # decision rounds collected per PPO update per env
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

    def validate(self) -> None:
        """Raise ValueError on a configuration the trainer cannot run."""
        self.env.validate()
        if self.total_updates < 1:
            raise ValueError(f"total_updates must be >= 1, got {self.total_updates}")
        if self.rollout_rounds < 1:
            raise ValueError(f"rollout_rounds must be >= 1, got {self.rollout_rounds}")
        if self.update_epochs < 1:
            raise ValueError(f"update_epochs must be >= 1, got {self.update_epochs}")
        if self.num_minibatches < 1:
            raise ValueError(f"num_minibatches must be >= 1, got {self.num_minibatches}")
        if not 0.0 < self.learning_rate:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in [0, 1], got {self.gae_lambda}")
        if not 0.0 < self.clip_coef < 1.0:
            raise ValueError(f"clip_coef must be in (0, 1), got {self.clip_coef}")
        # IPPO: two independent categorical policies, one per role.
        if set(self.roles) != set(skills_actions.ROLES):
            raise ValueError(f"roles must be {skills_actions.ROLES}, got {self.roles}")

    @property
    def roles(self) -> tuple[str, ...]:
        """The two agent roles of the environment (same order as the env API)."""
        return skills_actions.ROLES

    def num_actions(self, role: str) -> int:
        """Categorical action count of ``role`` (independent of the partner mode)."""
        return skills_actions.num_skills(role)

    def obs_dim(self, role: str) -> int:
        """Policy input width of ``role`` (depends on the partner-observation mode)."""
        return skills_obs.obs_dim(role, self.env.partner_obs)

    def batch_rounds(self) -> int:
        """Decision rounds per PPO update (envs x rollout rounds)."""
        return int(self.env.num_envs) * int(self.rollout_rounds)

    def as_dict(self) -> dict[str, Any]:
        """Flat JSON-able description of the run configuration."""
        payload = dataclasses.asdict(self)
        payload["roles"] = list(self.roles)
        payload["num_actions"] = {role: self.num_actions(role) for role in self.roles}
        payload["obs_dim"] = {role: self.obs_dim(role) for role in self.roles}
        payload["batch_rounds"] = self.batch_rounds()
        return payload


def skills_ppo_config(**overrides: Any) -> SkillsPPOConfig:
    """Default `SkillsPPOConfig`, optionally with top-level field overrides."""
    config = SkillsPPOConfig()
    if not overrides:
        config.validate()
        return config
    config = dataclasses.replace(config, **overrides)
    config.validate()
    return config


def grid_cells() -> tuple[dict[str, Any], ...]:
    """The ablation grid of PLAN.md step 4 (A-stage): partner modes and their seeds.

    Core comparison ``none``/``oracle``/``predicted`` is 3 seeds x 64 envs and
    ``linear`` 2 seeds x 64 envs (the balanced G4 scale decided on 2026-12-14);
    the seed lists are what `run_skills_gate.py` will expand into runs.
    """
    return (
        {"partner_obs": "none", "seeds": (0, 1, 2)},
        {"partner_obs": "oracle", "seeds": (0, 1, 2)},
        {"partner_obs": "predicted", "seeds": (0, 1, 2)},
        {"partner_obs": "linear", "seeds": (0, 1)},
    )
