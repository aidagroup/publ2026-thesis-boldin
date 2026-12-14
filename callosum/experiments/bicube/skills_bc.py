"""Behaviour cloning of the scripted E1 oracle on the batched skill-level env (step A3).

The A3 trainer (`train_skills.py`) initialises its two IPPO policies from an expert:
the scripted E1 plan of `skills_actions.ORACLE_SCHEDULE`, executed by the batched
`skills_env.BatchedSkillsEnv`.  This module collects that expert data and runs the
cross-entropy behaviour-cloning (BC) pretraining:

* :func:`collect_oracle_dataset` rolls the oracle schedule out in the batched env and
  records, for every decision round of every world, the per-role observation, the
  oracle token, the legal-token mask and (for the partner modes that have a partner
  block) the partner block.  The collection is deterministic: the env reset seed
  selects the cube-jitter variant and the oracle schedule selects every token, so the
  same seed reproduces the same dataset bit for bit.
* :class:`BCDataset` is the flat, role-split dataset with validation, JSON metadata,
  tensor conversion and a `.pt` round trip (tensors only, so it loads with
  ``weights_only=True``).
* :func:`train_bc` trains one `callosum.common.categorical.CategoricalPolicy` per role
  with cross-entropy on the oracle tokens (optionally masked by the legal-token mask),
  splits episodes into train/validation, and reports loss / accuracy histories.
  It is deterministic for a given seed: CPU training, no dropout, seeded shuffles.
* :func:`partner_history_windows` turns a dataset into the one-step-ahead regression
  samples used by the A-grid's linear partner predictor (`skills_grid.py`): own
  observation history at rounds ``t-K+1..t`` predicts the partner block at round
  ``t+1`` (the same "predict the partner from my own history" framing as Bi-JEPA).
* :func:`save_bc_checkpoint` writes a format-1 checkpoint (`common.checkpoint`) so both
  the IPPO trainer (``--bc-checkpoint``) and `eval_skills.py` can read it.

Everything here is GPU-pod only for the *collection* part (there is no local run rule:
the pod command uses ``--python /workspace/gpu-venv/bin/python``); the dataset math,
the windows and the trainer are pure numpy/torch and unit-tested on the pod.

Pod smoke command (from the branch worktree):

    scripts/ops/pod_run.sh --no-push --dir /workspace/callosum-a3 \\
        --python /workspace/gpu-venv/bin/python \\
        --file callosum/experiments/bicube/skills_bc.py:../callosum/experiments/bicube/skills_bc.py \\
        -- -m callosum.experiments.bicube.skills_bc \\
        --num-envs 64 --episodes 2 --partner-obs none --epochs 200 \\
        --out-dir /workspace/skills-a3/bc_none
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from callosum.common.cli import build_dataclass_parser
from callosum.experiments.bicube import skills_actions, skills_obs
from callosum.experiments.bicube.skills_env import SkillsEnvConfig

ROLES: tuple[str, str] = skills_actions.ROLES
"""Agent order of the batched skill env (holder, turner)."""

PARTNER_PREFIX = "partner/"
"""Prefix of the partner-block fields in `skills_obs.obs_layout`."""

DEFAULT_BC_EPOCHS = 200
"""Default number of BC epochs (the expert is a deterministic schedule: 200 is plenty)."""


# --- small shared helpers ---------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/containers and paths into JSON-serialisable values."""
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):  # numpy array / scalar
        return to_jsonable(value.tolist())
    return str(value)


def oracle_round_actions(round_index: int) -> dict[str, int]:
    """Token index of both roles at decision round ``round_index`` of the oracle schedule.

    Rounds past the end of the schedule keep the last token (``WAIT``), which is the
    same convention as the A1 smoke driver.
    """
    schedule = skills_actions.oracle_schedule_actions()
    actions: dict[str, int] = {}
    for role in ROLES:
        indices = schedule[role]
        actions[role] = (
            int(indices[round_index])
            if round_index < len(indices)
            else (skills_actions.wait_index(role))
        )
    return actions


def partner_slice(role: str, partner_obs: str) -> slice | None:
    """Slice of the partner block in ``role``'s flat observation (``None`` for mode ``none``)."""
    layout = skills_obs.obs_layout(role, partner_obs)
    offset = 0
    start: int | None = None
    for name, width in layout:
        if name.startswith(PARTNER_PREFIX) and start is None:
            start = offset
        offset += width
    if start is None:
        return None
    return slice(start, offset)


def partner_width(role: str, partner_obs: str) -> int:
    """Width of the partner block of ``role`` under ``partner_obs`` (0 for mode ``none``)."""
    block = partner_slice(role, partner_obs)
    return 0 if block is None else block.stop - block.start


# --- dataset ----------------------------------------------------------------------------------


@dataclass
class BCDataset:
    """Flat behaviour-cloning dataset collected from the scripted oracle schedule.

    Attributes:
        obs: ``{role: (N, obs_dim) float32}`` observations at every kept decision round.
        actions: ``{role: (N,) int64}`` oracle token indices.
        masks: ``{role: (N, n_actions) bool}`` legal-token masks of those decisions.
        partner_blocks: ``{role: (N, partner_width) float32}`` true partner block, or
            ``None`` for ``partner_obs="none"`` (no partner block in the layout).
        episode: ``(N,) int64`` collected batched-episode index of every row.
        step: ``(N,) int64`` decision round inside that episode.
        partner_obs: partner-observation mode the data was collected with.
        roles: agent order (always :data:`ROLES`).
        meta: free-form collection metadata (wall time, success counts, ...).
    """

    obs: dict[str, np.ndarray]
    actions: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    partner_blocks: dict[str, np.ndarray] | None
    episode: np.ndarray
    step: np.ndarray
    partner_obs: str
    roles: tuple[str, ...] = ROLES
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Raise ``ValueError`` on a dataset whose parts do not fit its declared layout."""
        mode = skills_obs.validate_partner_obs(self.partner_obs)
        if tuple(self.roles) != ROLES:
            raise ValueError(f"roles must be {ROLES}, got {self.roles}")
        if len(self.episode) != len(self.step):
            raise ValueError(
                f"episode/step lengths differ: {len(self.episode)} != {len(self.step)}"
            )
        num = len(self.episode)
        if num == 0:
            raise ValueError("empty dataset")
        for role in ROLES:
            obs = np.asarray(self.obs[role])
            expected = skills_obs.obs_dim(role, mode)
            if obs.shape != (num, expected):
                raise ValueError(
                    f"{role} obs shape {obs.shape} != {(num, expected)} for mode {mode!r}"
                )
            actions = np.asarray(self.actions[role])
            if actions.shape != (num,):
                raise ValueError(f"{role} actions shape {actions.shape} != {(num,)}")
            actions_count = skills_actions.num_skills(role)
            if actions.min() < 0 or actions.max() >= actions_count:
                raise ValueError(
                    f"{role} actions must be in [0, {actions_count}), "
                    f"got [{actions.min()}, {actions.max()}]"
                )
            masks = np.asarray(self.masks[role])
            if masks.shape != (num, actions_count) or masks.dtype != np.bool_:
                raise ValueError(f"{role} masks shape {masks.shape} != {(num, actions_count)}")
            if not np.asarray(masks[np.arange(num), actions]).all():
                raise ValueError(f"{role} dataset contains an illegal oracle action")
            if self.partner_blocks is not None:
                width = partner_width(role, mode)
                blocks = np.asarray(self.partner_blocks[role])
                if blocks.shape != (num, width):
                    raise ValueError(
                        f"{role} partner blocks shape {blocks.shape} != {(num, width)}"
                    )
        if self.partner_blocks is not None and partner_width(ROLES[0], mode) == 0:
            raise ValueError("partner_blocks given for a mode without a partner block")

    def num_samples(self) -> int:
        """Number of decision rows in the dataset."""
        return len(self.episode)

    def obs_dim(self, role: str) -> int:
        """Flat observation width of ``role`` in this dataset."""
        return int(np.asarray(self.obs[role]).shape[1])

    def partner_width(self, role: str) -> int:
        """Width of the partner block of ``role`` in this dataset."""
        return partner_width(role, self.partner_obs)

    def own_width(self, role: str) -> int:
        """Width of ``role``'s observation without the partner block."""
        return self.obs_dim(role) - self.partner_width(role)

    def obs_fields(self) -> dict[str, list[str]]:
        """``{role: [field names]}`` of the flat observation layout (for checkpoint checks)."""
        return {
            role: [name for name, _ in skills_obs.obs_layout(role, self.partner_obs)]
            for role in ROLES
        }

    def num_episodes(self) -> int:
        """Number of collected batched episodes."""
        return len(np.unique(self.episode))

    def to_tensors(self, device: str | Any = "cpu") -> dict[str, Any]:
        """Torch tensor copy of the dataset (``obs``/``actions``/``masks``/``episode``/``step``)."""
        torch = _import_torch()
        return {
            "obs": {
                role: torch.as_tensor(np.ascontiguousarray(self.obs[role]), dtype=torch.float32).to(
                    device
                )
                for role in ROLES
            },
            "actions": {
                role: torch.as_tensor(
                    np.ascontiguousarray(self.actions[role]), dtype=torch.long
                ).to(device)
                for role in ROLES
            },
            "masks": {
                role: torch.as_tensor(np.ascontiguousarray(self.masks[role]), dtype=torch.bool).to(
                    device
                )
                for role in ROLES
            },
            "episode": torch.as_tensor(self.episode, dtype=torch.long).to(device),
            "step": torch.as_tensor(self.step, dtype=torch.long).to(device),
        }

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """Write the dataset as tensors plus JSON metadata to ``path`` (atomically)."""
        torch = _import_torch()
        path = pathlib.Path(path)
        payload = {
            "format": 1,
            "partner_obs": self.partner_obs,
            "roles": list(ROLES),
            "obs": {role: torch.as_tensor(self.obs[role], dtype=torch.float32) for role in ROLES},
            "actions": {
                role: torch.as_tensor(self.actions[role], dtype=torch.long) for role in ROLES
            },
            "masks": {role: torch.as_tensor(self.masks[role], dtype=torch.bool) for role in ROLES},
            "partner_blocks": (
                None
                if self.partner_blocks is None
                else {
                    role: torch.as_tensor(self.partner_blocks[role], dtype=torch.float32)
                    for role in ROLES
                }
            ),
            "episode": torch.as_tensor(self.episode, dtype=torch.long),
            "step": torch.as_tensor(self.step, dtype=torch.long),
            "meta_json": json.dumps(to_jsonable(self.meta)),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        return path


def load_dataset(path: str | pathlib.Path) -> BCDataset:
    """Read a dataset written by :meth:`BCDataset.save` (tensors/strings only)."""
    torch = _import_torch()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != 1:
        raise ValueError(f"unsupported dataset format {payload.get('format')!r} in {path}")
    blocks = payload.get("partner_blocks")
    dataset = BCDataset(
        obs={role: payload["obs"][role].numpy() for role in ROLES},
        actions={role: payload["actions"][role].numpy() for role in ROLES},
        masks={role: payload["masks"][role].numpy() for role in ROLES},
        partner_blocks=(None if blocks is None else {role: blocks[role].numpy() for role in ROLES}),
        episode=payload["episode"].numpy(),
        step=payload["step"].numpy(),
        partner_obs=str(payload["partner_obs"]),
        roles=tuple(payload.get("roles", ROLES)),
        meta=json.loads(payload.get("meta_json", "{}")),
    )
    dataset.validate()
    return dataset


# --- collection -------------------------------------------------------------------------------


def collect_oracle_dataset(
    env: Any,
    episodes: int = 1,
    seed: int = 0,
    max_rounds: int | None = None,
) -> BCDataset:
    """Roll the scripted oracle schedule out in the batched env and record its decisions.

    Args:
        env: a batched skill env (or an env-like wrapper) exposing ``num_worlds``,
            ``partner_obs``, ``config`` (with ``decision_ticks``/``max_ticks``),
            ``reset(seed)``, ``step(actions)``, ``action_masks()`` and ``final_info()``.
        episodes: number of batched episodes to collect (each contributes
            ``num_worlds`` world episodes).
        seed: first env reset seed; episode ``i`` uses ``seed + i``.
        max_rounds: safety cap on decision rounds per episode (defaults to
            ``ceil(max_ticks / decision_ticks)``, the env's own timeout).

    Returns:
        The flat :class:`BCDataset` of every world's decisions up to its terminal round.

    Raises:
        ValueError: if the env replaced an oracle token by ``WAIT`` (an illegal oracle
            action would corrupt the BC labels) or if no rows were collected.
    """
    mode = skills_obs.validate_partner_obs(env.partner_obs)
    env_config = env.config
    if max_rounds is None:
        max_rounds = math.ceil(float(env_config.max_ticks) / max(int(env_config.decision_ticks), 1))
    num = int(env.num_worlds)
    partner_enabled = skills_obs.partner_block_enabled(mode)
    obs_rows: dict[str, list[np.ndarray]] = {role: [] for role in ROLES}
    action_rows: dict[str, list[np.ndarray]] = {role: [] for role in ROLES}
    mask_rows: dict[str, list[np.ndarray]] = {role: [] for role in ROLES}
    partner_rows: dict[str, list[np.ndarray]] = {role: [] for role in ROLES}
    episode_rows: list[np.ndarray] = []
    step_rows: list[np.ndarray] = []
    rounds_per_episode: list[int] = []
    success_worlds = 0
    num_world_episodes = 0
    schedule = skills_actions.oracle_schedule_actions()
    started = time.perf_counter()
    for episode in range(int(episodes)):
        obs = env.reset(seed=int(seed) + episode)
        done_before = np.zeros(num, dtype=bool)
        done = np.zeros(num, dtype=bool)
        rounds_executed = 0
        speed = partner_slice(ROLES[0], mode)
        for round_index in range(max_rounds):
            if done.all():
                break
            masks = env.action_masks()
            actions = np.empty((len(ROLES), num), dtype=np.int64)
            for role_index, role in enumerate(ROLES):
                indices = schedule[role]
                actions[role_index] = (
                    int(indices[round_index])
                    if round_index < len(indices)
                    else skills_actions.wait_index(role)
                )
            alive = ~done_before
            for role_index, role in enumerate(ROLES):
                obs_rows[role].append(np.asarray(obs[role])[alive].astype(np.float32, copy=True))
                action_rows[role].append(actions[role_index][alive].copy())
                mask_rows[role].append(np.asarray(masks[role])[alive].copy())
                if partner_enabled:
                    if speed is None:  # pragma: no cover - guarded by the layout helper
                        raise AssertionError(f"no partner block for role {role!r} in mode {mode!r}")
                    partner_rows[role].append(
                        np.asarray(obs[role])[alive][:, speed].astype(np.float32, copy=True)
                    )
            kept = int(alive.sum())
            episode_rows.append(np.full(kept, episode, dtype=np.int64))
            step_rows.append(np.full(kept, round_index, dtype=np.int64))
            obs, _, done, info = env.step(
                {role: actions[role_index] for role_index, role in enumerate(ROLES)}
            )
            invalid = int(info.get("invalid_actions", 0))
            if invalid:
                raise ValueError(
                    f"the oracle schedule issued {invalid} illegal token(s) at episode "
                    f"{episode} round {round_index}; the BC labels would be corrupted "
                    f"(an env/mask mismatch, not a training problem)"
                )
            done_before |= done
            rounds_executed = round_index + 1
        rounds_per_episode.append(rounds_executed)
        final = env.final_info()
        success_worlds += int(np.asarray(final["success"]).sum())
        num_world_episodes += num
    wall_s = time.perf_counter() - started
    if not episode_rows:
        raise ValueError("collected no rows: every world was done before the first decision")
    num_rows = int(sum(len(rows) for rows in episode_rows))
    dataset = BCDataset(
        obs={role: np.concatenate(obs_rows[role], axis=0) for role in ROLES},
        actions={role: np.concatenate(action_rows[role], axis=0) for role in ROLES},
        masks={role: np.concatenate(mask_rows[role], axis=0) for role in ROLES},
        partner_blocks=(
            {role: np.concatenate(partner_rows[role], axis=0) for role in ROLES}
            if partner_enabled
            else None
        ),
        episode=np.concatenate(episode_rows, axis=0),
        step=np.concatenate(step_rows, axis=0),
        partner_obs=mode,
        roles=ROLES,
        meta={
            "episodes": int(episodes),
            "num_envs": num,
            "num_world_episodes": num_world_episodes,
            "success_worlds": success_worlds,
            "success_rate": (success_worlds / num_world_episodes) if num_world_episodes else 0.0,
            "decision_ticks": int(env_config.decision_ticks),
            "max_ticks": int(env_config.max_ticks),
            "rounds_per_episode": rounds_per_episode,
            "seed": int(seed),
            "partner_obs": mode,
            "wall_s": round(wall_s, 4),
            "rows": num_rows,
            "rows_per_s": round(num_rows / max(wall_s, 1e-9), 1),
        },
    )
    dataset.validate()
    return dataset


# --- one-step-ahead partner windows (for the linear/Bi-JEPA predictor) ------------------------


@dataclass(frozen=True)
class PartnerWindows:
    """Regression samples of `partner_history_windows` for one role.

    Attributes:
        features: ``(N, history_len * own_width)`` own-observation history ``t-K+1..t``.
        targets: ``(N, partner_width)`` the partner block at round ``t+1``.
        episode: ``(N,)`` episode index of the target row.
        step: ``(N,)`` decision round of the target row.
        own_width / partner_width: layout widths of the role.
    """

    features: np.ndarray
    targets: np.ndarray
    episode: np.ndarray
    step: np.ndarray
    own_width: int
    partner_width: int


def partner_history_windows(dataset: BCDataset, history_len: int = 2) -> dict[str, PartnerWindows]:
    """Build the one-step-ahead partner-prediction samples of a dataset.

    For every role, the input is the agent's own observation (everything but the
    partner block) over the ``history_len`` rounds ending at ``t``; the target is the
    partner block at round ``t+1`` of the same episode.  Missing early history is
    padded by repeating the first row, so every non-final round contributes one
    sample.  The last round of an episode has no ``t+1`` row and is dropped.

    Args:
        dataset: an oracle-mode dataset (a partner block is required).
        history_len: number of own-observation rounds in the input window (>= 1).

    Returns:
        ``{role: PartnerWindows}``.

    Raises:
        ValueError: if the dataset has no partner block or ``history_len < 1``.
    """
    if history_len < 1:
        raise ValueError(f"history_len must be >= 1, got {history_len}")
    if dataset.partner_blocks is None:
        raise ValueError(
            f"dataset collected with partner_obs={dataset.partner_obs!r} has no partner block; "
            "collect the predictor data in 'oracle' mode"
        )
    windows: dict[str, PartnerWindows] = {}
    for role in ROLES:
        own_width = dataset.own_width(role)
        partner_dim = dataset.partner_width(role)
        own = np.asarray(dataset.obs[role])[:, :own_width].astype(np.float64)
        blocks = np.asarray(dataset.partner_blocks[role]).astype(np.float64)
        feature_rows: list[np.ndarray] = []
        target_rows: list[np.ndarray] = []
        episode_rows: list[int] = []
        step_rows: list[int] = []
        for episode in np.unique(dataset.episode):
            rows = np.nonzero(dataset.episode == episode)[0]
            rows = rows[np.argsort(dataset.step[rows], kind="stable")]
            if rows.size < 2:
                continue
            for position in range(1, rows.size):
                index = int(rows[position])
                history = [
                    int(rows[max(0, position - offset - 1)])
                    for offset in reversed(range(history_len))
                ]
                feature_rows.append(own[history].reshape(-1))
                target_rows.append(blocks[index])
                episode_rows.append(int(episode))
                step_rows.append(int(dataset.step[index]))
        if not feature_rows:
            raise ValueError(f"no one-step-ahead samples for role {role!r}: episodes too short")
        windows[role] = PartnerWindows(
            features=np.stack(feature_rows).astype(np.float32),
            targets=np.stack(target_rows).astype(np.float32),
            episode=np.asarray(episode_rows, dtype=np.int64),
            step=np.asarray(step_rows, dtype=np.int64),
            own_width=own_width,
            partner_width=partner_dim,
        )
    return windows


# --- BC training ------------------------------------------------------------------------------


@dataclass(frozen=True)
class BCTrainConfig:
    """Collection + BC-pretraining configuration of one A3 run (flat, CLI-generatable).

    The fields mirror `callosum.experiments.bicube.skills_ppo_config.SkillsPPOConfig`'s
    plant defaults where they overlap (``num_envs``, ``decision_ticks``, ``max_ticks``,
    ``partner_obs``, ...), so a BC checkpoint and the IPPO run that consumes it agree.
    """

    # -- plant (collection env) --
    num_envs: int = 64
    decision_ticks: int = 20
    max_ticks: int = 800
    num_variants: int = 8
    partner_obs: str = "none"
    device: str = "cuda"
    use_cuda_graph: bool = True
    settle: bool = True
    # -- data --
    episodes: int = 2  # batched episodes collected per dataset
    dataset: str | None = None  # train from this saved dataset instead of collecting
    # -- trainer --
    epochs: int = DEFAULT_BC_EPOCHS
    batch_size: int = 256
    learning_rate: float = 1e-3
    val_fraction: float = 0.1
    train_device: str = "cpu"
    seed: int = 0
    log_every: int = 50
    min_val_accuracy: float = 0.5  # CLI exit code gate (a collapsed BC must fail loudly)
    output_dir: str = "runs/skills_bc"

    def validate(self) -> None:
        """Raise ``ValueError`` on a configuration the collector/trainer cannot run."""
        skills_obs.validate_partner_obs(self.partner_obs)
        self.env_config().validate()
        if self.episodes < 1:
            raise ValueError(f"episodes must be >= 1, got {self.episodes}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}")
        if not 0.0 <= self.min_val_accuracy <= 1.0:
            raise ValueError(f"min_val_accuracy must be in [0, 1], got {self.min_val_accuracy}")

    def env_config(self) -> SkillsEnvConfig:
        """The collection environment config built from this configuration."""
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


@dataclass
class BCResult:
    """Outcome of :func:`train_bc`: the trained policies, metrics and per-epoch history.

    Attributes:
        policies: one `CategoricalPolicy` per role (in :data:`ROLES` order).
        obs_dims: ``{role: obs width}`` the policies take.
        metrics: final per-role train/validation loss and accuracy (plus split sizes).
        history: one row per epoch with the same per-role metrics.
        wall_s: training wall time.
    """

    policies: list[Any]
    obs_dims: dict[str, int]
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    wall_s: float


def _import_torch() -> Any:
    """Import torch lazily (this module stays importable in CI, which has no torch)."""
    import torch

    return torch


def _split_rows(
    episodes: np.ndarray, seed: int, val_fraction: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Deterministic episode-level train/validation row split.

    Returns:
        ``(train_rows, val_rows, val_is_train)``: row index arrays.  With fewer than two
        episodes (or ``val_fraction == 0``) there is nothing to hold out and the
        validation metrics are computed on the training rows (``val_is_train`` True).
    """
    unique = np.unique(episodes)
    if val_fraction <= 0.0 or unique.size < 2:
        rows = np.arange(len(episodes), dtype=np.int64)
        return rows, rows, True
    rng = np.random.default_rng(int(seed) + 17)
    shuffled = rng.permutation(unique)
    num_val = round(float(val_fraction) * unique.size)
    num_val = min(max(num_val, 1), int(unique.size) - 1)
    val_episodes = shuffled[:num_val]
    train_episodes = shuffled[num_val:]
    train_rows = np.nonzero(np.isin(episodes, train_episodes))[0].astype(np.int64)
    val_rows = np.nonzero(np.isin(episodes, val_episodes))[0].astype(np.int64)
    return train_rows, val_rows, False


def _accuracy(
    logits: Any, actions: Any, masks: Any, rows: Any, torch: Any, batch_size: int = 2048
) -> tuple[float, float]:
    """Masked accuracy and cross-entropy of ``logits`` on the selected rows (no grad needed)."""
    neg = -1.0e9
    loss_sum = 0.0
    correct = 0
    count = 0
    for start in range(0, int(rows.numel()), batch_size):
        idx = rows[start : start + batch_size]
        selected = logits[idx].masked_fill(~masks[idx], neg)
        targets = actions[idx]
        loss_sum += float(
            torch.nn.functional.cross_entropy(selected, targets, reduction="sum").item()
        )
        correct += int((selected.argmax(dim=-1) == targets).sum().item())
        count += int(idx.numel())
    return (loss_sum / max(count, 1)), (correct / max(count, 1))


def train_bc(dataset: BCDataset, config: BCTrainConfig) -> BCResult:
    """Train one categorical policy per role on the oracle tokens (masked cross-entropy).

    Deterministic for a given ``config.seed``: policies are seeded, the episode split is
    seeded numpy, and every epoch's shuffle is generated from a derived torch seed.
    Runs on CPU by default (the nets are tiny) so the result does not depend on the
    GPU RNG; validation is episode-level (held-out episodes, not held-out rows).
    """
    torch = _import_torch()
    from callosum.common.categorical import CategoricalPolicy

    config.validate()
    dataset.validate()
    device = torch.device(config.train_device)
    obs_dims = {role: dataset.obs_dim(role) for role in ROLES}
    num_actions = {role: skills_actions.num_skills(role) for role in ROLES}
    tensors = dataset.to_tensors(device=device)
    train_rows_np, val_rows_np, val_is_train = _split_rows(
        dataset.episode, config.seed, config.val_fraction
    )
    train_rows = torch.as_tensor(train_rows_np, dtype=torch.long, device=device)
    val_rows = torch.as_tensor(val_rows_np, dtype=torch.long, device=device)
    torch.manual_seed(int(config.seed))
    policies = [CategoricalPolicy(obs_dims[role], num_actions[role]).to(device) for role in ROLES]
    optimizers = [
        torch.optim.Adam(policy.parameters(), lr=float(config.learning_rate)) for policy in policies
    ]
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(int(config.epochs)):
        row: dict[str, Any] = {"epoch": epoch + 1}
        for role_index, role in enumerate(ROLES):
            policy = policies[role_index]
            optimizer = optimizers[role_index]
            obs = tensors["obs"][role]
            actions = tensors["actions"][role]
            masks = tensors["masks"][role]
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(config.seed) * 1_000_003 + epoch * 17 + role_index)
            permutation = torch.randperm(int(train_rows.numel()), generator=generator).to(device)
            order = train_rows[permutation]
            loss_sum = 0.0
            correct = 0
            count = 0
            for start in range(0, int(order.numel()), int(config.batch_size)):
                idx = order[start : start + int(config.batch_size)]
                logits = policy.actor_logits(obs[idx])
                loss = torch.nn.functional.cross_entropy(logits, actions[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                with torch.no_grad():
                    loss_sum += float(loss.item()) * int(idx.numel())
                    correct += int((logits.argmax(dim=-1) == actions[idx]).sum().item())
                    count += int(idx.numel())
            with torch.no_grad():
                val_logits = policy.actor_logits(obs)
                val_loss, val_accuracy = _accuracy(val_logits, actions, masks, val_rows, torch)
            row[role] = {
                "train_loss": loss_sum / max(count, 1),
                "train_accuracy": correct / max(count, 1),
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        history.append(row)
        if config.log_every > 0 and (
            (epoch + 1) % int(config.log_every) == 0 or epoch == int(config.epochs) - 1
        ):
            left = row[ROLES[0]]
            right = row[ROLES[1]]
            print(
                f"[bc] epoch {epoch + 1}/{config.epochs} "
                f"loss {left['train_loss']:.4f}/{right['train_loss']:.4f} "
                f"train_acc {left['train_accuracy']:.4f}/{right['train_accuracy']:.4f} "
                f"val_acc {left['val_accuracy']:.4f}/{right['val_accuracy']:.4f}",
                flush=True,
            )
    wall_s = time.perf_counter() - started
    final = history[-1] if history else {}
    metrics = {
        "roles": {role: dict(final[role]) for role in ROLES if role in final},
        "num_train_samples": int(train_rows.numel()),
        "num_val_samples": int(val_rows.numel()),
        "val_is_train": bool(val_is_train),
        "epochs": int(config.epochs),
        "wall_s": round(wall_s, 4),
        "train_device": str(config.train_device),
    }
    return BCResult(
        policies=policies,
        obs_dims=obs_dims,
        metrics=metrics,
        history=history,
        wall_s=wall_s,
    )


def save_bc_checkpoint(
    path: str | pathlib.Path,
    result: BCResult,
    dataset: BCDataset,
    config: BCTrainConfig,
) -> pathlib.Path:
    """Write the BC policies as a format-1 checkpoint readable by the IPPO trainer/eval.

    The checkpoint's config keeps ``partner_obs`` at the top level, which
    `common.checkpoint.check_warm_start_compat` uses to reject a BC checkpoint made for
    another observation layout, and stores the per-role observation field names.
    """
    from callosum.common.checkpoint import save_weights_checkpoint

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dataset.obs_fields()
    save_weights_checkpoint(
        path,
        result.policies,
        config={
            "partner_obs": dataset.partner_obs,
            "roles": list(ROLES),
            "bc": dataclasses.asdict(config),
            "dataset_meta": to_jsonable(dataset.meta),
        },
        obs_dims=[result.obs_dims[role] for role in ROLES],
        agent_uids=list(ROLES),
        obs_fields=[fields[role] for role in ROLES],
        extra=to_jsonable(result.metrics),
    )
    return path


def load_bc_checkpoint(path: str | pathlib.Path) -> dict[str, Any]:
    """Read a BC (format-1) or IPPO (format-2) checkpoint payload."""
    from callosum.common.checkpoint import load_checkpoint

    return load_checkpoint(path)


def build_bc_policies(
    obs_dims: Mapping[str, int],
    device: str | Any = "cpu",
    seed: int = 0,
) -> list[Any]:
    """Build one seeded `CategoricalPolicy` per role on ``device``."""
    torch = _import_torch()
    from callosum.common.categorical import CategoricalPolicy

    torch.manual_seed(int(seed))
    return [
        CategoricalPolicy(int(obs_dims[role]), skills_actions.num_skills(role)).to(device)
        for role in ROLES
    ]


def load_bc_actor_weights(payload: Mapping[str, Any], policies: Sequence[Any]) -> list[str]:
    """Copy the BC-pretrained actor (policy) weights into ``policies``; returns loaded keys.

    The critic of a BC checkpoint was never trained (the BC loss only touches the policy
    head), so the IPPO trainer keeps its freshly initialised critics: only the
    ``actor_logits`` sub-state is transplanted.
    """
    from callosum.common.checkpoint import AGENT_NAMES

    loaded: list[str] = []
    for index, policy in enumerate(policies):
        state = payload["agents"][AGENT_NAMES[index]]
        actor_state = {
            key: value for key, value in state.items() if key.startswith("actor_logits.")
        }
        if not actor_state:
            raise ValueError(f"checkpoint has no actor_logits weights for {AGENT_NAMES[index]}")
        policy.load_state_dict(actor_state, strict=False)
        loaded.extend(sorted(actor_state))
    return loaded


# --- CLI --------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Collect (or load) a BC dataset, train, save the checkpoint/report; 0 on success."""
    parser = build_dataclass_parser(
        BCTrainConfig,
        (__doc__ or "Behaviour cloning of the scripted oracle").splitlines()[0],
        choices={"partner_obs": skills_obs.PARTNER_OBS_MODES},
    )
    args = parser.parse_args(argv)
    config = dataclasses.replace(BCTrainConfig(), **vars(args))
    config.validate()
    out_dir = pathlib.Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(
        f"== A3 BC == partner_obs={config.partner_obs} num_envs={config.num_envs} "
        f"epochs={config.epochs} device={config.device} train_device={config.train_device}",
        flush=True,
    )
    if config.dataset is not None:
        dataset = load_dataset(config.dataset)
        collect_wall_s = 0.0
        print(f"loaded dataset {config.dataset}: {dataset.num_samples()} rows", flush=True)
    else:
        from callosum.experiments.bicube.skills_env import BatchedSkillsEnv

        collect_started = time.perf_counter()
        env = BatchedSkillsEnv(config=config.env_config())
        try:
            dataset = collect_oracle_dataset(env, episodes=config.episodes, seed=config.seed)
        finally:
            env.close()
        collect_wall_s = time.perf_counter() - collect_started
        dataset_path = out_dir / "dataset.pt"
        dataset.save(dataset_path)
        print(
            f"collected dataset: rows={dataset.num_samples()} "
            f"world_episodes={dataset.meta['num_world_episodes']} "
            f"success={dataset.meta['success_rate']:.3f} "
            f"wall={collect_wall_s:.2f}s -> {dataset_path}",
            flush=True,
        )
    result = train_bc(dataset, config)
    checkpoint_path = save_bc_checkpoint(out_dir / "bc.pt", result, dataset, config)
    accuracy = {role: float(result.metrics["roles"][role]["val_accuracy"]) for role in ROLES}
    min_accuracy = min(accuracy.values())
    report = {
        "config": dataclasses.asdict(config),
        "dataset": {"meta": to_jsonable(dataset.meta), "num_samples": dataset.num_samples()},
        "training": to_jsonable(result.metrics),
        "history": to_jsonable(result.history),
        "accuracy": accuracy,
        "min_val_accuracy": min_accuracy,
        "collect_wall_s": round(collect_wall_s, 4),
        "wall_s": round(time.perf_counter() - started, 4),
        "checkpoint": str(checkpoint_path),
    }
    (out_dir / "bc_report.json").write_text(json.dumps(report, indent=2))
    print(
        f"[bc] val accuracy left={accuracy[ROLES[0]]:.4f} right={accuracy[ROLES[1]]:.4f} "
        f"val_is_train={result.metrics['val_is_train']} "
        f"wall={result.wall_s:.2f}s",
        flush=True,
    )
    print(f"wrote {checkpoint_path} and {out_dir / 'bc_report.json'}", flush=True)
    if min_accuracy >= config.min_val_accuracy:
        print("BC PASS", flush=True)
        return 0
    print(
        f"BC FAILED: min val accuracy {min_accuracy:.4f} < {config.min_val_accuracy:.4f}",
        flush=True,
    )
    return 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
