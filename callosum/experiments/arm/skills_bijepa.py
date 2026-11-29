"""Bi-JEPA integration for the skill-level (FaceTurnSkills) line (issue #3).

Replaces the `predicted` zero stub: each agent's categorical policy input becomes
``[own block, z_hat_partner]`` where ``z_hat_partner`` is predicted by
:class:`callosum.common.bijepa.BiJEPA` from the agent's OWN observation history only,
and the encoder/predictor pair is trained by an auxiliary latent loss whose target is
the partner's observation of the NEXT decision through the partner's EMA target encoder
(the skill-level analogue of "predict the partner's next latent"; the Bi-JEPA module
itself does no time shifting, so the next-step alignment lives here).

Design (mirrors the reduced-cube integration, `callosum.experiments.cube_wrench.train`):

* the env / obs builder stay at `partner_mode="none"` -- the policy never sees a
  ground-truth partner block, the latent is the ONLY partner information;
* the produced ``z_hat`` is a fixed, no-grad feature of the observation for the policy
  update; the encoders/predictors are trained only by the auxiliary loss;
* episode boundaries reset the history windows, so a predictor with ``history_len > 1``
  never mixes two episodes;
* checkpoints: the trainer saves the module and its optimizer next to its policy
  checkpoints as ``bijepa_latest.pt`` / ``bijepa_best.pt`` (the common format-2 payload
  stays untouched); the BC script stores the module in its weights checkpoint's
  ``extra`` block.

Pure torch + numpy (no mani_skill), so this module is unit-tested on macOS/CI.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from callosum.common.bijepa import BiJEPA, latent_stats
from callosum.common.bijepa_config import BiJEPAConfig
from callosum.experiments.arm.skills import Role, num_primitives

DEFAULT_LATENT_DIM = 32
"""Default width of the predicted partner latent (matches the reduced-cube line)."""

DEFAULT_HISTORY_LEN = 4
"""Default own-observation window (decisions) fed to the partner predictor.

One decision is many sim steps, and the partner's primitive progression is only visible
over several decisions, so K=1 (the cube default) would hide exactly the timing signal
the probes score; 4 keeps the flatten predictor cheap."""


def bijepa_config(
    latent_dim: int = DEFAULT_LATENT_DIM, history_len: int = DEFAULT_HISTORY_LEN
) -> BiJEPAConfig:
    """The Bi-JEPA hyperparameters of the skill line (shared encoder off: the own blocks
    of the two roles have different widths)."""
    return BiJEPAConfig(latent_dim=latent_dim, history_len=history_len)


def build_bijepa(
    own_obs_dims: Sequence[int],
    latent_dim: int = DEFAULT_LATENT_DIM,
    history_len: int = DEFAULT_HISTORY_LEN,
) -> BiJEPA:
    """The two-agent Bi-JEPA over per-role own-observation widths `[holder, rotator]`.

    Args:
        own_obs_dims: `[own_block_size(holder), own_block_size(rotator)]`, i.e. the
            `none`-mode policy input widths of the two roles.
        latent_dim: width of the predicted partner latent.
        history_len: own-observation decisions per predictor window.
    """
    if len(own_obs_dims) != 2:
        raise ValueError(f"expected [holder, rotator] own obs dims, got {list(own_obs_dims)}")
    return BiJEPA(
        bijepa_config(latent_dim, history_len), int(own_obs_dims[0]), int(own_obs_dims[1])
    )


def policy_input_dims(own_obs_dims: Sequence[int], latent_dim: int) -> list[int]:
    """Per-role policy input widths of a `predicted` run: own block + latent."""
    return [int(d) + latent_dim for d in own_obs_dims]


class SkillsLatentBuilder:
    """Rolling own-observation windows and the `[own, z_hat_partner]` policy inputs.

    The torch counterpart of the reduced-cube `LatentInputBuilder`, adapted to the
    skills contract: the inputs are the `SkillsObsBuilder`'s `none`-mode outputs (a
    list `[holder_own, rotator_own]`, one `(batch, own_dim)` tensor per role), and the
    history is one `(batch, history_len, own_dim)` window per role. An episode boundary
    (the done flags of the step that just ended) resets the affected envs' windows to
    repetitions of the fresh observation.

    Every method runs under `torch.no_grad()`: the latent is a fixed feature for the
    policy update; the module is trained by the auxiliary loss (`aux_update`).
    """

    def __init__(self, bijepa: BiJEPA) -> None:
        """Wrap a Bi-JEPA module; `history_len` / `latent_dim` / obs widths come from it."""
        self.bijepa = bijepa
        self.history_len = bijepa.cfg.history_len
        self.latent_dim = bijepa.cfg.latent_dim
        self.obs_dims = list(bijepa.obs_dims)
        self.history: list[Tensor] = []

    @property
    def input_dims(self) -> list[int]:
        """Per-role policy input widths: own block + latent."""
        return policy_input_dims(self.obs_dims, self.latent_dim)

    def _check_batch(self, own_inputs: Sequence[Tensor]) -> None:
        """Both roles' observations must describe the same env batch."""
        batches = {tuple(own.shape[:-1]) for own in own_inputs}
        if len(batches) != 1:
            raise ValueError(
                f"both roles' observations must share one batch shape, got {sorted(batches)}"
            )

    @torch.no_grad()
    def reset(self, own_inputs: Sequence[Tensor]) -> list[Tensor]:
        """Start a new rollout: every window is `history_len` copies of the observation."""
        self._check_batch(own_inputs)
        self.history = [
            own.unsqueeze(1).expand(-1, self.history_len, -1).contiguous() for own in own_inputs
        ]
        return self.augment()

    @torch.no_grad()
    def step(self, own_inputs: Sequence[Tensor], done: Tensor | None) -> list[Tensor]:
        """Advance the windows by `own_inputs` (resetting the `done` envs) and augment.

        Args:
            own_inputs: the next `none`-mode observations `[holder, rotator]`; for done
                envs these are the fresh first observations of the auto-reset episode.
            done: `(batch,)` 0/1 flags of the step that just finished (`None`: no reset).
        """
        self._check_batch(own_inputs)
        rolled: list[Tensor] = []
        for window, own in zip(self.history, own_inputs, strict=True):
            nxt = torch.cat([window[:, 1:, :], own.unsqueeze(1)], dim=1)
            if done is not None:
                mask = done.bool().view(-1, 1, 1)
                fresh = own.unsqueeze(1).expand(-1, self.history_len, -1)
                nxt = torch.where(mask, fresh, nxt)
            rolled.append(nxt)
        self.history = rolled
        return self.augment()

    @torch.no_grad()
    def history_inputs(self, own_inputs: Sequence[Tensor]) -> list[Tensor]:
        """Inputs as if `own_inputs` came next, WITHOUT committing them to the history.

        Used for the GAE truncation bootstrap: `final_observation` is the true last
        observation of the episode, so its value must be computed from the window that
        ends at it. The full batch is rolled; the caller slices the rows it needs.
        """
        rolled = []
        for window, own in zip(self.history, own_inputs, strict=True):
            rolled.append(torch.cat([window[:, 1:, :], own.unsqueeze(1)], dim=1))
        return self._augment(rolled)

    @torch.no_grad()
    def augment(self) -> list[Tensor]:
        """`[own observation, z_hat_partner]` per role from the committed history."""
        return self._augment(self.history)

    def _augment(self, history: Sequence[Tensor]) -> list[Tensor]:
        z_hist = [self.bijepa.encode(window, agent) for agent, window in enumerate(history)]
        inputs = []
        for agent, window in enumerate(history):
            z_hat = self.bijepa.predict_partner(z_hist[agent], agent)
            inputs.append(torch.cat([window[:, -1, :], z_hat], dim=-1))
        return inputs


# --- auxiliary loss ------------------------------------------------------------------------


def aux_loss_terms(
    bijepa: BiJEPA,
    hist_a: Tensor,
    hist_b: Tensor,
    next_a: Tensor,
    next_b: Tensor,
    aux_coef: float = 1.0,
) -> dict[str, Tensor]:
    """Weighted Bi-JEPA auxiliary loss, both directions, next-step targets.

    Args:
        bijepa: the online Bi-JEPA module.
        hist_a / hist_b: own-observation windows ending at decision t,
            `(B, history_len, own_dim)` per role.
        next_a / next_b: each role's own observation at decision t+1 (same episode),
            `(B, own_dim)`; the partner's row is the OTHER role's prediction target.
        aux_coef: weight of the returned `loss`.

    Returns:
        A flat tensor dict like the reduced-cube `compute_aux_loss`: `loss` (the tensor
        to backward), `mse` / `var` / `cov` means, per-direction `mse_a` / `mse_b`, and
        the per-direction `z_self_*` / `z_pred_*` / `z_target_*` for the logger/probes.
        The target of direction i is `sg(E_target_partner(o_partner^{t+1}))` -- the
        partner's NEXT-decision observation through the partner's EMA target encoder.
    """
    out_a = bijepa.forward(hist_a, next_b, agent=0)
    out_b = bijepa.forward(hist_b, next_a, agent=1)
    a, b = out_a, out_b
    return {
        "loss": aux_coef * 0.5 * (a["loss"] + b["loss"]),
        "mse": 0.5 * (a["loss_pred"] + b["loss_pred"]),
        "var": 0.5 * (a["loss_var"] + b["loss_var"]),
        "cov": 0.5 * (a["loss_cov"] + b["loss_cov"]),
        "mse_a": a["loss_pred"],
        "mse_b": b["loss_pred"],
        "z_self_a": a["z_self"],
        "z_self_b": b["z_self"],
        "z_pred_a": a["z_partner_pred"],
        "z_pred_b": b["z_partner_pred"],
        "z_target_a": a["z_partner_target"],
        "z_target_b": b["z_partner_target"],
    }


def aux_update(
    bijepa: BiJEPA,
    optimizer: torch.optim.Optimizer,
    hist_a: Tensor,
    hist_b: Tensor,
    next_a: Tensor,
    next_b: Tensor,
    *,
    aux_coef: float = 1.0,
    max_grad_norm: float = 0.5,
    probe_partner_next: Tensor | None = None,
    n_partner_primitives: tuple[int, int] | None = None,
) -> dict[str, float]:
    """One auxiliary optimizer step + EMA target update; returns logged scalars.

    The policy optimizers never see these parameters: the encoders/predictors are
    trained only by this loss and the produced `z_hat` is a fixed policy input.

    Args:
        bijepa: the online Bi-JEPA module.
        optimizer: its Adam (built from `bijepa.trainable_parameters()`).
        hist_a / hist_b / next_a / next_b: as in :func:`aux_loss_terms`.
        aux_coef: loss weight.
        max_grad_norm: gradient clip of the auxiliary step.
        probe_partner_next: optional `(B, 2)` tensor of the two roles' partner NEXT
            primitive ids (holder column = the rotator's next id, rotator column = the
            holder's next id) for the classification probe block.
        n_partner_primitives: `(partner registry size of holder, of rotator)`; needed
            with `probe_partner_next`.

    Returns:
        TensorBoard-ready floats: `aux/loss`, `aux/mse`, `aux/var`, `aux/cov`, the
        per-direction `aux/mse_a`/`aux/mse_b`, `latent/std`, `latent/std_min`,
        `latent/effective_rank`, the latent-probe block (`aux/probe/latent_*`) and,
        with partner ids, the next-primitive accuracy block
        (`aux/probe/next_primitive_a/b`).

    Raises:
        FloatingPointError: if a loss/metric is not finite (same guard as the PPO step).
    """
    terms = aux_loss_terms(bijepa, hist_a, hist_b, next_a, next_b, aux_coef)
    optimizer.zero_grad(set_to_none=True)
    terms["loss"].backward()
    nn.utils.clip_grad_norm_(bijepa.trainable_parameters(), max_grad_norm)
    optimizer.step()
    bijepa.update_target()
    metrics = {f"aux/{k}": float(v.detach()) for k, v in terms.items() if k in _SCALAR_TERMS}
    bad = [tag for tag, value in metrics.items() if not np.isfinite(value)]
    if bad:
        raise FloatingPointError(f"non-finite Bi-JEPA loss: {bad} ({metrics})")
    with torch.no_grad():
        z_self = torch.cat(
            [
                terms["z_self_a"].reshape(-1, bijepa.cfg.latent_dim),
                terms["z_self_b"].reshape(-1, bijepa.cfg.latent_dim),
            ]
        )
        z_pred = torch.cat([terms["z_pred_a"], terms["z_pred_b"]])
        z_target = torch.cat([terms["z_target_a"], terms["z_target_b"]])
    stats = latent_stats(z_self)
    metrics["latent/std"] = stats["std_mean"]
    metrics["latent/std_min"] = stats["std_min"]
    metrics["latent/effective_rank"] = stats["eff_rank"]
    metrics["latent/pred_std"] = latent_stats(z_pred)["std_mean"]
    metrics.update(latent_probe(z_pred, z_target))
    if probe_partner_next is not None and n_partner_primitives is not None:
        for agent, name in enumerate(("a", "b")):
            acc = ridge_class_accuracy(
                terms[f"z_pred_{name}"].detach(),
                probe_partner_next[:, agent].to(torch.long),
                n_partner_primitives[agent],
            )
            metrics[f"aux/probe/next_primitive_{name}"] = acc
    return metrics


_SCALAR_TERMS = ("loss", "mse", "var", "cov", "mse_a", "mse_b")


def latent_probe(features: Tensor, targets: Tensor) -> dict[str, float]:
    """Held-out ridge probe `z_hat -> stop-grad target latent` (in-training diagnostic).

    Thin wrapper around `callosum.common.bijepa_probe.ridge_probe`, reported as the
    `aux/probe/latent_{mse,r2}` pair: the auxiliary objective itself, in probe units,
    so the training curve and the probe number can be compared across runs.
    """
    from callosum.common.bijepa_probe import ridge_probe

    out = ridge_probe(features, targets)
    return {
        "aux/probe/latent_mse": out["mse"],
        "aux/probe/latent_r2": out["r2"],
    }


# --- linear probes (numpy; unit-tested on macOS) -------------------------------------------


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = np.where(train.std(axis=0) < 1e-8, 1.0, train.std(axis=0))
    return (train - mean) / std, (test - mean) / std


def ridge_class_accuracy(
    features: Tensor | np.ndarray,
    labels: Tensor | np.ndarray,
    n_classes: int,
    *,
    ridge: float = 1.0,
    test_fraction: float = 0.25,
    seed: int = 0,
    split: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """Top-1 accuracy of a ridge one-hot probe `features -> labels` on a held-out split.

    `split` overrides the default deterministic random row split with explicit
    `(train_idx, test_idx)` (the BC pipeline passes an episode-wise split, so the probe
    never scores rows of the episodes it was fitted on). A constant-label set returns
    NaN (the caller reports "no signal to measure" rather than a meaningless 1.0).
    """
    x = features.detach().cpu().numpy() if torch.is_tensor(features) else np.asarray(features)
    y = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    x, y = x.astype(np.float64), y.astype(np.int64).reshape(-1)
    if x.shape[0] != y.shape[0] or x.shape[0] < 4:
        return float("nan")
    if split is None:
        order = np.random.default_rng(seed).permutation(x.shape[0])
        n_test = max(1, round(x.shape[0] * test_fraction))
        train_idx, test_idx = order[n_test:], order[:n_test]
    else:
        train_idx, test_idx = split
    if np.unique(y[train_idx]).size < 2 or len(test_idx) == 0:
        return float("nan")
    train_s, test_s = _standardize(x[train_idx], x[test_idx])
    targets = np.eye(n_classes, dtype=np.float64)[y[train_idx]]
    design = np.concatenate([train_s, np.ones((len(train_s), 1))], axis=1)
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    weights = np.linalg.solve(gram, design.T @ targets)
    test_design = np.concatenate([test_s, np.ones((len(test_s), 1))], axis=1)
    predictions = (test_design @ weights).argmax(axis=1)
    return float((predictions == y[test_idx]).mean())


def rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC from ranks with ties averaged; NaN when only one class is present."""
    if labels.size == 0 or labels.min() == labels.max():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    sorted_scores = scores[order]
    start = 0
    for end in range(1, len(sorted_scores) + 1):
        if end == len(sorted_scores) or sorted_scores[end] != sorted_scores[start]:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
    positives = labels == 1
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def event_auc(
    features: Tensor | np.ndarray,
    labels: np.ndarray,
    *,
    ridge: float = 1.0,
    test_fraction: float = 0.25,
    seed: int = 0,
    split: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """ROC-AUC of a ridge probe `features -> binary partner-event labels`, held-out split.

    `split` overrides the random row split with explicit `(train_idx, test_idx)` (the BC
    pipeline passes an episode-wise split).
    """
    x = features.detach().cpu().numpy() if torch.is_tensor(features) else np.asarray(features)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if x.shape[0] != y.shape[0] or x.shape[0] < 4:
        return float("nan")
    if split is None:
        order = np.random.default_rng(seed).permutation(x.shape[0])
        n_test = max(1, round(x.shape[0] * test_fraction))
        train_idx, test_idx = order[n_test:], order[:n_test]
    else:
        train_idx, test_idx = split
    if np.unique(y[train_idx]).size < 2 or np.unique(y[test_idx]).size < 2:
        return float("nan")
    train_s, test_s = _standardize(x[train_idx].astype(float), x[test_idx].astype(float))
    design = np.concatenate([train_s, np.ones((len(train_s), 1))], axis=1)
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    weights = np.linalg.solve(gram, design.T @ y[train_idx][:, None])
    scores = (np.concatenate([test_s, np.ones((len(test_s), 1))], axis=1) @ weights)[:, 0]
    return rank_auc(scores, y[test_idx])


# --- checkpoints ----------------------------------------------------------------------------


def save_bijepa_checkpoint(
    path: str | Path,
    bijepa: BiJEPA,
    optimizer: torch.optim.Optimizer,
    *,
    meta: dict | None = None,
) -> None:
    """Write the Bi-JEPA module, its optimizer state and `meta` to `path` atomically.

    The trainer stores these next to its format-2 policy checkpoints
    (`bijepa_latest.pt` / `bijepa_best.pt`); the payload keeps tensors and plain
    containers only, so `torch.load(weights_only=True)` accepts it.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "bijepa": bijepa.state_dict(),
            "bijepa_optimizer": optimizer.state_dict(),
            "bijepa_config": {
                "latent_dim": bijepa.cfg.latent_dim,
                "history_len": bijepa.cfg.history_len,
                "obs_dims": list(bijepa.obs_dims),
            },
            "meta": dict(meta or {}),
        },
        tmp,
    )
    tmp.replace(path)


def load_bijepa_checkpoint(
    path: str | Path, bijepa: BiJEPA, optimizer: torch.optim.Optimizer | None = None
) -> dict:
    """Load a :func:`save_bijepa_checkpoint` payload into `bijepa` (and `optimizer`).

    The saved widths must match the module (a `predicted` run resumed with another
    `--latent-dim` fails loudly instead of feeding a differently shaped latent).
    Returns the payload's `meta` dict.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    saved_cfg = payload.get("bijepa_config", {})
    saved_dims = list(saved_cfg.get("obs_dims", bijepa.obs_dims))
    if saved_dims != list(bijepa.obs_dims):
        raise ValueError(
            f"bijepa checkpoint was made for obs dims {saved_dims}, this run uses "
            f"{list(bijepa.obs_dims)}"
        )
    saved_latent = saved_cfg.get("latent_dim", bijepa.cfg.latent_dim)
    if int(saved_latent) != bijepa.cfg.latent_dim:
        raise ValueError(
            f"bijepa checkpoint was made with latent_dim={saved_latent}, this run uses "
            f"{bijepa.cfg.latent_dim}"
        )
    saved_history = saved_cfg.get("history_len", bijepa.cfg.history_len)
    if int(saved_history) != bijepa.cfg.history_len:
        raise ValueError(
            f"bijepa checkpoint was made with history_len={saved_history}, this run uses "
            f"{bijepa.cfg.history_len}"
        )
    bijepa.load_state_dict(payload["bijepa"])
    if optimizer is not None and payload.get("bijepa_optimizer") is not None:
        optimizer.load_state_dict(payload["bijepa_optimizer"])
    return dict(payload.get("meta", {}))


# --- episode-sequence helpers (BC pipeline) -------------------------------------------------


def episode_windows(own: np.ndarray, history_len: int) -> np.ndarray:
    """Per-decision own-observation windows of ONE episode, start-padded.

    Args:
        own: `(T, own_dim)` the episode's own observations (decision order).
        history_len: K of the predictor.

    Returns:
        `(T, history_len, own_dim)` windows: row t is `own[t-K+1 .. t]`, with the rows
        before the episode start repeating the first observation -- the same convention
        as :meth:`SkillsLatentBuilder.reset`, so offline (BC) and online (IPPO) runs
        feed the predictor identically shaped context.
    """
    t, dim = own.shape
    windows = np.empty((t, history_len, dim), dtype=own.dtype)
    for i in range(t):
        lo = max(0, i - history_len + 1)
        segment = own[lo : i + 1]
        if len(segment) < history_len:
            pad = np.repeat(own[:1], history_len - len(segment), axis=0)
            segment = np.concatenate([pad, segment], axis=0)
        windows[i] = segment
    return windows


def partner_ids_of(role: Role) -> int:
    """Registry size of `role`'s partner (probe bookkeeping sugar)."""
    return num_primitives(Role.ROTATOR if role is Role.HOLDER else Role.HOLDER)
