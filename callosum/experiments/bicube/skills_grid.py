"""A-grid harness of the A3 stage: four partner-observation cells over one skill task.

PLAN.md step 4 compares four partner-observation cells of the same batched skill env
(the A1 environment, which already implements all four observation modes):

* ``none``      -- no partner block (the no-partner control),
* ``oracle``    -- the true partner state (privileged upper end),
* ``linear``    -- a *trained linear predicator* replaces the partner block with a
                   one-step-ahead prediction of the partner's state from the agent's own
                   observation history (the linear baseline of the Bi-JEPA comparison),
* ``predicted`` -- the Bi-JEPA cell.  Bi-JEPA (A4) is not landed yet, so this cell runs
                   the same trained linear predictor as ``linear`` and is marked
                   ``predicted_fallback: true`` / ``"linear (A4 placeholder)"`` in the
                   JSON; swapping in the Bi-JEPA encoder/predictor later only changes
                   the predictor object, not the harness.

Each cell is a full training run of `train_skills.run_training`: collect oracle
transitions in the cell's partner mode, fit the linear predictor for the prediction
cells (trained on one-step-ahead windows of an oracle-mode dataset), BC-pretrain the
policies on the cell's observations, run the configured number of IPPO updates and
evaluate on held-out seeds.  The grid is configurable in cells, seeds, updates and
episodes and writes one JSON summary (`grid_summary.json`) plus per-cell metrics.

The predictor/harness layer (`parse_cells`, `LinearPartnerPredictor`,
`PredictedPartnerEnv`, `partner_history_windows` windows) is pure numpy and unit-tested
without a GPU; the training itself needs the GPU pod like the rest of A3.

Pod command for a smoke grid (the A4 gate itself will use the full seed/update budget):

    scripts/ops/pod_run.sh --no-push --dir /workspace/callosum-a3 \\
        --python /workspace/gpu-venv/bin/python \\
        -- -m callosum.experiments.bicube.skills_grid \\
        --cells none,oracle,linear,predicted --seeds 0 --updates 10 \\
        --bc-epochs 50 --out-dir /workspace/skills-a3/grid_smoke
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

from callosum.common.cli import build_dataclass_parser
from callosum.experiments.bicube import skills_obs
from callosum.experiments.bicube.skills_bc import (
    ROLES,
    BCDataset,
    BCTrainConfig,
    collect_oracle_dataset,
    partner_history_windows,
    to_jsonable,
    train_bc,
)
from callosum.experiments.bicube.skills_ppo_config import grid_cells

PREDICTED_FALLBACK_NOTE = (
    "A4 (Bi-JEPA) is not landed: the 'predicted' cell runs the same trained linear "
    "partner predictor as the 'linear' cell; replace the predictor object in A4."
)
"""What the `predicted` grid cell actually runs until A4 is implemented."""

CELL_ORDER: tuple[str, ...] = skills_obs.PARTNER_OBS_MODES
"""Stable cell order of the A-grid (none, oracle, linear, predicted)."""

PREDICTOR_MODES: tuple[str, ...] = ("linear", "predicted")
"""Grid cells whose partner block is replaced by a trained prediction."""


# --- grid cell parsing (pure) -----------------------------------------------------------------


@dataclass(frozen=True)
class CellSpec:
    """One cell of the A-grid: a partner mode trained with one seed.

    Attributes:
        partner_obs: partner-observation mode (the cell).
        seed: training seed of this cell.
        predictor: ``None`` or ``"linear"``: the trained predictor that replaces the
            partner block of this cell.
        predicted_fallback: True for the ``predicted`` cell until A4 lands.
    """

    partner_obs: str
    seed: int
    predictor: str | None
    predicted_fallback: bool


def resolve_predictor(mode: str) -> tuple[str | None, bool]:
    """``(predictor kind, is_a4_placeholder)`` of a partner mode.

    ``none``/``oracle`` have no predictor; ``linear`` uses the trained linear predictor;
    ``predicted`` (Bi-JEPA, A4) currently falls back to that same linear predictor and is
    flagged, so the grid runs end-to-end today.
    """
    mode = skills_obs.validate_partner_obs(mode)
    if mode in ("none", "oracle"):
        return None, False
    if mode == "linear":
        return "linear", False
    return "linear", True


def default_seeds_by_mode() -> dict[str, tuple[int, ...]]:
    """The planned A-stage seed sets per cell (`skills_ppo_config.grid_cells`)."""
    return {
        cell["partner_obs"]: tuple(int(seed) for seed in cell["seeds"]) for cell in grid_cells()
    }


def parse_cells(cells_spec: str, seeds_spec: str) -> tuple[CellSpec, ...]:
    """Expand the ``--cells``/``--seeds`` CLI strings into the explicit grid cells.

    Args:
        cells_spec: comma list of partner modes (``"none,oracle"``) or ``""``/``"auto"``
            for every cell of :data:`CELL_ORDER`.
        seeds_spec: comma list of integer seeds applied to every requested cell, or
            ``""`` to use the planned per-cell seed sets of
            `skills_ppo_config.grid_cells` (3 seeds for the core cells, 2 for linear).

    Returns:
        The cells in requested order (mode-major, seed-minor).

    Raises:
        ValueError: on an unknown mode or an empty/invalid seed list.
    """
    if not cells_spec.strip() or cells_spec.strip().lower() == "auto":
        modes = list(CELL_ORDER)
    else:
        modes = []
        for item in cells_spec.replace(",", " ").split():
            mode = skills_obs.validate_partner_obs(item)
            if mode not in modes:
                modes.append(mode)
        if not modes:
            raise ValueError(f"no grid cells in {cells_spec!r}")
    if seeds_spec.strip():
        seeds = [int(item) for item in seeds_spec.replace(",", " ").split()]
        if not seeds:
            raise ValueError(f"no seeds in {seeds_spec!r}")
        planned = {mode: tuple(seeds) for mode in modes}
    else:
        planned = default_seeds_by_mode()
    cells: list[CellSpec] = []
    for mode in modes:
        predictor, fallback = resolve_predictor(mode)
        for seed in planned[mode]:
            cells.append(
                CellSpec(
                    partner_obs=mode,
                    seed=int(seed),
                    predictor=predictor,
                    predicted_fallback=fallback,
                )
            )
    return tuple(cells)


# --- linear partner predictor (pure numpy model, torch least-squares fit) ---------------------


@dataclass(frozen=True)
class LinearPartnerPredictor:
    """Linear one-step-ahead predictor of a partner block from own-observation history.

    The model is the ``out = x @ weight.T + bias`` map of a ``torch.nn.Linear``; the
    weights are stored as numpy arrays so the harness and its unit tests stay torch-free
    (the fitting function imports torch and returns these objects).  ``history_len``
    own-observation rows (oldest first, padded by repeating the first row when the
    episode just started) are flattened into the input.

    Attributes:
        weight: ``(partner_width, history_len * own_width)`` linear weights.
        bias: ``(partner_width,)`` linear bias.
        own_width: width of the agent's own (non-partner) observation.
        partner_width: width of the partner block it predicts.
        history_len: number of own-observation rounds in the input window.
    """

    weight: np.ndarray
    bias: np.ndarray
    own_width: int
    partner_width: int
    history_len: int

    def input_dim(self) -> int:
        """Flattened input width of the predictor."""
        return int(self.history_len) * int(self.own_width)

    def validate(self) -> None:
        """Raise ``ValueError`` on a predictor whose arrays do not match its metadata."""
        if self.weight.shape != (self.partner_width, self.input_dim()):
            raise ValueError(
                f"weight shape {self.weight.shape} != {(self.partner_width, self.input_dim())}"
            )
        if self.bias.shape != (self.partner_width,):
            raise ValueError(f"bias shape {self.bias.shape} != {(self.partner_width,)}")
        if self.own_width < 1 or self.partner_width < 1 or self.history_len < 1:
            raise ValueError("predictor widths and history_len must be >= 1")

    def predict_history(self, history: Sequence[np.ndarray]) -> np.ndarray:
        """Predict the next partner block from the last ``history_len`` own observations.

        Args:
            history: own-observation rows ``(num_worlds, own_width)``, oldest first; the
                sequence is truncated to its last ``history_len`` rows and padded by
                repeating the first row when shorter (episode start).

        Returns:
            ``(num_worlds, partner_width) float32`` prediction.
        """
        if len(history) == 0:
            raise ValueError("predict_history needs at least one own-observation row")
        rows = [np.asarray(row, dtype=np.float64) for row in history][-int(self.history_len) :]
        while len(rows) < int(self.history_len):
            rows.insert(0, rows[0])
        for row in rows:
            if row.ndim != 2 or row.shape[1] != self.own_width:
                raise ValueError(
                    f"history row shape {row.shape} does not match own_width {self.own_width}"
                )
        features = np.concatenate(rows, axis=1)
        prediction = features @ self.weight.T + self.bias[None, :]
        return prediction.astype(np.float32)

    def to_torch_module(self) -> Any:
        """The same map as a ``torch.nn.Linear`` (proves the fit is a real linear layer)."""
        import torch

        module = torch.nn.Linear(self.input_dim(), self.partner_width, bias=True)
        with torch.no_grad():
            module.weight.copy_(torch.as_tensor(self.weight, dtype=torch.float32))
            module.bias.copy_(torch.as_tensor(self.bias, dtype=torch.float32))
        return module

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """Write the predictor as JSON (weights + metadata)."""
        self.validate()
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "format": 1,
                    "weight": self.weight.tolist(),
                    "bias": self.bias.tolist(),
                    "own_width": int(self.own_width),
                    "partner_width": int(self.partner_width),
                    "history_len": int(self.history_len),
                },
                indent=2,
            )
        )
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> LinearPartnerPredictor:
        """Read a predictor written by :meth:`save`."""
        payload = json.loads(pathlib.Path(path).read_text())
        if payload.get("format") != 1:
            raise ValueError(f"unsupported predictor format {payload.get('format')!r}")
        predictor = cls(
            weight=np.asarray(payload["weight"], dtype=np.float64),
            bias=np.asarray(payload["bias"], dtype=np.float64),
            own_width=int(payload["own_width"]),
            partner_width=int(payload["partner_width"]),
            history_len=int(payload["history_len"]),
        )
        predictor.validate()
        return predictor


def fit_linear_partner_predictors(
    dataset: BCDataset,
    history_len: int = 2,
    ridge: float = 1e-3,
) -> tuple[dict[str, LinearPartnerPredictor], dict[str, dict[str, float]]]:
    """Fit one ridge-regularised linear partner predictor per role on oracle transitions.

    The training samples are `skills_bc.partner_history_windows`: own observation history
    at rounds ``t-K+1..t`` -> the partner block at round ``t+1`` of the same episode.  The
    fit is the closed-form least-squares optimum of the ``torch.nn.Linear`` MSE objective
    (ridge ``ridge`` for numerical stability under the small sample count), computed in
    float64 on the pod's CPU; the returned predictors store those weights as numpy.

    Args:
        dataset: oracle-mode dataset with the partner block (e.g. 1-2 batched episodes).
        history_len: own-observation history length ``K`` (>= 1).
        ridge: L2 regularisation strength added to the normal equations.

    Returns:
        ``({role: predictor}, {role: fit metrics})`` with ``train_mse``, ``target_var``
        and ``r2`` (``1 - mse / target_var``) of the one-step-ahead target.
    """
    import torch

    if dataset.partner_blocks is None:
        raise ValueError("linear partner predictors need an oracle-mode dataset")
    if ridge < 0.0:
        raise ValueError(f"ridge must be >= 0, got {ridge}")
    windows = partner_history_windows(dataset, history_len)
    predictors: dict[str, LinearPartnerPredictor] = {}
    metrics: dict[str, dict[str, float]] = {}
    for role in ROLES:
        window = windows[role]
        features = torch.as_tensor(window.features, dtype=torch.float64)
        targets = torch.as_tensor(window.targets, dtype=torch.float64)
        num, input_dim = features.shape
        if num < input_dim + 1:
            raise ValueError(
                f"role {role!r}: only {num} prediction samples for {input_dim} features; "
                "collect more oracle episodes"
            )
        design = torch.cat([features, torch.ones(num, 1, dtype=torch.float64)], dim=1)
        gram = design.T @ design + float(ridge) * torch.eye(input_dim + 1, dtype=torch.float64)
        solution = torch.linalg.solve(gram, design.T @ targets)
        weight = solution[:-1].T.contiguous()
        bias = solution[-1].contiguous()
        module = torch.nn.Linear(input_dim, int(window.partner_width), bias=True)
        with torch.no_grad():
            module.weight.copy_(weight.float())
            module.bias.copy_(bias.float())
        prediction = design @ solution
        mse = float(((prediction - targets) ** 2).mean())
        target_var = float(targets.var(unbiased=False))
        predictors[role] = LinearPartnerPredictor(
            weight=weight.detach().cpu().numpy().astype(np.float64),
            bias=bias.detach().cpu().numpy().astype(np.float64),
            own_width=int(window.own_width),
            partner_width=int(window.partner_width),
            history_len=int(history_len),
        )
        predictors[role].validate()
        metrics[role] = {
            "num_samples": int(num),
            "input_dim": int(input_dim),
            "train_mse": mse,
            "target_var": target_var,
            "r2": float(1.0 - mse / target_var) if target_var > 0.0 else 0.0,
            "history_len": int(history_len),
            "ridge": float(ridge),
        }
    return predictors, metrics


# --- predicted-partner env wrapper -------------------------------------------------------------


class PredictedPartnerEnv:
    """Env-like wrapper replacing the partner block with the one-step-ahead prediction.

    The A1 env builds the partner block of the cell's ``partner_obs`` mode itself
    (camera-visible state for ``linear``/``predicted``); this wrapper keeps the agent's
    own/shared observation and overwrites that block with the trained linear predictor's
    prediction of the partner's *next* decision state, made before the round from the
    agent's own observation history.  The prediction is causal: at decision round
    ``t+1`` the wrapper injects the prediction computed from the history ending at round
    ``t`` (the reset observation bootstraps round 0).  Only ``reset``/``step`` are
    rewritten; masks, terminal info and metadata are delegated to the wrapped env.
    """

    def __init__(
        self,
        env: Any,
        predictors: Mapping[str, LinearPartnerPredictor],
    ) -> None:
        self.env = env
        self.predictors = dict(predictors)
        for role in ROLES:
            if role not in self.predictors:
                raise ValueError(f"missing partner predictor for role {role!r}")
            predictor = self.predictors[role]
            if skills_obs.obs_dim(role, env.partner_obs) != (
                predictor.own_width + predictor.partner_width
            ):
                raise ValueError(
                    f"{role}: env obs width {skills_obs.obs_dim(role, env.partner_obs)} != "
                    f"predictor input {predictor.own_width} + output {predictor.partner_width}"
                )
        self._histories: dict[str, list[np.ndarray]] = {role: [] for role in ROLES}

    # -- env-like API ------------------------------------------------------------------
    @property
    def config(self) -> Any:
        """The wrapped env's config (max_ticks/decision_ticks used by rollout helpers)."""
        return self.env.config

    @property
    def partner_obs(self) -> str:
        """The wrapped env's partner mode (prediction replaces its block)."""
        return self.env.partner_obs

    @property
    def num_worlds(self) -> int:
        """Number of worlds of the wrapped env."""
        return int(self.env.num_worlds)

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        """Reset the wrapped env and return the observations with predicted partner blocks."""
        obs = self.env.reset(seed=seed)
        self._histories = {role: [] for role in ROLES}
        out: dict[str, np.ndarray] = {}
        for role in ROLES:
            own = self._own(obs[role], role)
            self._histories[role] = [own]
            out[role] = self._compose(role, own, self.predictors[role].predict_history([own]))
        return out

    def step(
        self, actions: Mapping[str, Any]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
        """Step the wrapped env and return the observations with predicted partner blocks."""
        obs, reward, done, info = self.env.step(actions)
        out: dict[str, np.ndarray] = {}
        for role in ROLES:
            own = self._own(obs[role], role)
            history = (self._histories[role] + [own])[-int(self.predictors[role].history_len) :]
            self._histories[role] = history
            out[role] = self._compose(role, own, self.predictors[role].predict_history(history))
        return out, reward, done, info

    def action_masks(self) -> dict[str, np.ndarray]:
        """Legal-token masks of the wrapped env's next decision."""
        return self.env.action_masks()

    def final_info(self) -> dict[str, np.ndarray]:
        """Terminal metrics of the wrapped env's last episode."""
        return self.env.final_info()

    def observe(self) -> dict[str, np.ndarray]:
        """Fresh observation of the wrapped env, partner block replaced by the last prediction."""
        obs = self.env.observe()
        out: dict[str, np.ndarray] = {}
        for role in ROLES:
            own = self._own(obs[role], role)
            out[role] = self._compose(
                role, own, self.predictors[role].predict_history(self._histories[role] + [own])
            )
        return out

    def diagnostics(self) -> dict[str, Any]:
        """Static diagnostics of the wrapped env (plus the wrapper marker)."""
        payload = self.env.diagnostics()
        payload["predicted_partner"] = True
        return payload

    def close(self) -> None:
        """Close the wrapped env."""
        self.env.close()

    # -- internals ---------------------------------------------------------------------
    def _own(self, obs: np.ndarray, role: str) -> np.ndarray:
        """The own/shared part of ``role``'s observation (everything but the partner block)."""
        width = int(self.predictors[role].own_width)
        return np.asarray(obs, dtype=np.float32)[:, :width]

    def _compose(self, role: str, own: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        """Own observation + predicted partner block, as the cell's flat obs vector."""
        return np.concatenate(
            [np.asarray(own, dtype=np.float32), np.asarray(prediction, dtype=np.float32)], axis=1
        )


# --- grid configuration / runner --------------------------------------------------------------


@dataclass(frozen=True)
class GridConfig:
    """CLI configuration of the A-grid run (flat so `common.cli` generates its flags)."""

    cells: str = ""  # ""/"auto" = all four cells; else comma list of partner modes
    seeds: str = ""  # "" = planned per-cell seeds; else comma list applied to all cells
    updates: int = 10  # IPPO updates per cell (the A4 gate will use the full budget)
    bc_epochs: int = 50
    bc_batch_size: int = 256
    collect_episodes: int = 1  # batched episodes collected for BC / the linear predictor
    history_len: int = 2
    ridge: float = 1e-3
    eval_episodes: int = 1
    num_envs: int = 64
    decision_ticks: int = 20
    max_ticks: int = 800
    num_variants: int = 8
    device: str = "cuda"
    use_cuda_graph: bool = True
    settle: bool = True
    seed: int = 0
    learning_rate: float = 3e-4
    output_dir: str = "runs/skills_grid"

    def validate(self) -> None:
        """Raise ``ValueError`` on a configuration the grid cannot run."""
        if self.updates < 1:
            raise ValueError(f"updates must be >= 1, got {self.updates}")
        if self.bc_epochs < 1:
            raise ValueError(f"bc_epochs must be >= 1, got {self.bc_epochs}")
        if self.collect_episodes < 1:
            raise ValueError(f"collect_episodes must be >= 1, got {self.collect_episodes}")
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        if self.eval_episodes < 1:
            raise ValueError(f"eval_episodes must be >= 1, got {self.eval_episodes}")
        # validates the env fields (num_envs, decision_ticks, max_ticks, partner mode, ...)
        from callosum.experiments.bicube.skills_env import SkillsEnvConfig

        SkillsEnvConfig(
            num_envs=self.num_envs,
            decision_ticks=self.decision_ticks,
            max_ticks=self.max_ticks,
            partner_obs="none",
            num_variants=self.num_variants,
            device=self.device,
        ).validate()
        parse_cells(self.cells, self.seeds)

    def env_config(self, partner_obs: str, seed: int) -> Any:
        """The batched-env config of one cell."""
        from callosum.experiments.bicube.skills_env import SkillsEnvConfig

        return SkillsEnvConfig(
            num_envs=self.num_envs,
            decision_ticks=self.decision_ticks,
            max_ticks=self.max_ticks,
            partner_obs=partner_obs,
            num_variants=self.num_variants,
            seed=int(seed),
            device=self.device,
            use_cuda_graph=self.use_cuda_graph,
            settle=self.settle,
        )

    def bc_config(self, cell: CellSpec) -> BCTrainConfig:
        """The BC-pretraining config of one cell."""
        return BCTrainConfig(
            num_envs=self.num_envs,
            decision_ticks=self.decision_ticks,
            max_ticks=self.max_ticks,
            num_variants=self.num_variants,
            partner_obs=cell.partner_obs,
            device=self.device,
            use_cuda_graph=self.use_cuda_graph,
            settle=self.settle,
            episodes=self.collect_episodes,
            epochs=self.bc_epochs,
            batch_size=self.bc_batch_size,
            seed=int(cell.seed),
            output_dir=str(pathlib.Path(self.output_dir) / f"bc_{cell.partner_obs}_s{cell.seed}"),
        )

    def train_config(self, cell: CellSpec) -> Any:
        """The IPPO trainer config of one cell."""
        from callosum.experiments.bicube.train_skills import TrainSkillsConfig

        return TrainSkillsConfig(
            num_envs=self.num_envs,
            decision_ticks=self.decision_ticks,
            max_ticks=self.max_ticks,
            num_variants=self.num_variants,
            partner_obs=cell.partner_obs,
            device=self.device,
            use_cuda_graph=self.use_cuda_graph,
            settle=self.settle,
            total_updates=self.updates,
            learning_rate=self.learning_rate,
            seed=int(cell.seed) + int(self.seed),
            eval_every=max(1, min(self.updates, 5)),
            eval_episodes=self.eval_episodes,
            log_every=1,
            output_dir=str(pathlib.Path(self.output_dir) / f"ippo_{cell.partner_obs}_s{cell.seed}"),
        )


def _predictor_dataset(config: GridConfig, seed: int) -> BCDataset:
    """Collect the oracle-mode transitions the linear partner predictors are fitted on."""
    from callosum.experiments.bicube.skills_env import BatchedSkillsEnv

    env = BatchedSkillsEnv(config=config.env_config("oracle", seed))
    try:
        return collect_oracle_dataset(env, episodes=config.collect_episodes, seed=int(seed) + 7)
    finally:
        env.close()


def run_cell(cell: CellSpec, config: GridConfig) -> dict[str, Any]:
    """Run one grid cell: prediction fit (if any), BC pretraining, IPPO, held-out eval."""
    from callosum.experiments.bicube.skills_env import BatchedSkillsEnv
    from callosum.experiments.bicube.train_skills import run_training

    started = time.perf_counter()
    out_dir = pathlib.Path(config.output_dir) / f"cell_{cell.partner_obs}_s{cell.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor_metrics: dict[str, Any] | None = None
    predictors: dict[str, LinearPartnerPredictor] | None = None
    if cell.predictor is not None:
        pilot = _predictor_dataset(config, seed=int(cell.seed) + int(config.seed))
        predictors, predictor_metrics = fit_linear_partner_predictors(
            pilot, history_len=config.history_len, ridge=config.ridge
        )
        for role, predictor in predictors.items():
            predictor.save(out_dir / f"predictor_{role}.json")
        (out_dir / "predictor_fit.json").write_text(
            json.dumps(
                {
                    "predictor": cell.predictor,
                    "predicted_fallback": cell.predicted_fallback,
                    "metrics": to_jsonable(predictor_metrics),
                    "pilot_dataset": to_jsonable(pilot.meta),
                    "note": PREDICTED_FALLBACK_NOTE if cell.predicted_fallback else "",
                },
                indent=2,
            )
        )
        print(
            f"[grid] {cell.partner_obs} s{cell.seed}: linear predictor fit "
            f"mse left={predictor_metrics[ROLES[0]]['train_mse']:.5f} "
            f"r2 left={predictor_metrics[ROLES[0]]['r2']:.3f} "
            f"r2 right={predictor_metrics[ROLES[1]]['r2']:.3f}",
            flush=True,
        )
    env: Any = BatchedSkillsEnv(config=config.env_config(cell.partner_obs, cell.seed))
    if predictors is not None:
        env = PredictedPartnerEnv(env, predictors)
    try:
        dataset = collect_oracle_dataset(
            env, episodes=config.collect_episodes, seed=int(cell.seed) + int(config.seed)
        )
        dataset.save(out_dir / "bc_dataset.pt")
        bc_config = config.bc_config(cell)
        bc_result = train_bc(dataset, bc_config)
        bc_accuracy = {
            role: float(bc_result.metrics["roles"][role]["val_accuracy"]) for role in ROLES
        }
        print(
            f"[grid] {cell.partner_obs} s{cell.seed}: BC val accuracy "
            f"left={bc_accuracy[ROLES[0]]:.3f} right={bc_accuracy[ROLES[1]]:.3f} "
            f"wall={bc_result.wall_s:.1f}s",
            flush=True,
        )
        train_config = config.train_config(cell)
        train_summary = run_training(train_config, env=env, init_policies=bc_result.policies)
    finally:
        env.close()
    final_eval = train_summary["final_eval"]
    rows = train_summary["rows"]
    result = {
        "cell": cell.partner_obs,
        "seed": int(cell.seed),
        "predictor": cell.predictor,
        "predicted_fallback": bool(cell.predicted_fallback),
        "note": PREDICTED_FALLBACK_NOTE if cell.predicted_fallback else "",
        "predictor_fit": predictor_metrics,
        "bc_val_accuracy": bc_accuracy,
        "bc_wall_s": round(bc_result.wall_s, 4),
        "updates": int(config.updates),
        "train_success_last": (float(rows[-1]["success_rate"]) if rows else 0.0),
        "train_success_curve": [
            {"update": int(row["update"]), "success_rate": float(row["success_rate"])}
            for row in rows
        ],
        "eval": final_eval,
        "updates_per_s": train_summary["throughput"]["updates_per_s"],
        "wall_s": round(time.perf_counter() - started, 4),
        "train": train_summary,
    }
    (out_dir / "cell_summary.json").write_text(json.dumps(to_jsonable(result), indent=2))
    print(
        f"[grid] {cell.partner_obs} s{cell.seed}: eval success="
        f"{final_eval['success_rate']:.3f} train_success_last="
        f"{result['train_success_last']:.3f} wall={result['wall_s']:.1f}s",
        flush=True,
    )
    return result


def run_grid(config: GridConfig) -> dict[str, Any]:
    """Run every requested cell and write ``grid_summary.json``; returns the summary."""
    config.validate()
    cells = parse_cells(config.cells, config.seeds)
    out_dir = pathlib.Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(
        f"== A3 grid == cells={[cell.partner_obs for cell in cells]} seeds="
        f"{[cell.seed for cell in cells]} updates={config.updates} "
        f"num_envs={config.num_envs}",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    for cell in cells:
        results.append(run_cell(cell, config))
        # keep the summary current after every cell, not only at the end
        (out_dir / "grid_summary.json").write_text(
            json.dumps(
                to_jsonable(
                    {
                        "config": dataclasses.asdict(config),
                        "cells": results,
                        "note": PREDICTED_FALLBACK_NOTE,
                        "wall_s": time.perf_counter() - started,
                        "finished": False,
                    }
                ),
                indent=2,
            )
        )
    summary = {
        "config": to_jsonable(dataclasses.asdict(config)),
        "cells": to_jsonable(results),
        "note": PREDICTED_FALLBACK_NOTE,
        "wall_s": round(time.perf_counter() - started, 4),
        "finished": True,
    }
    (out_dir / "grid_summary.json").write_text(json.dumps(summary, indent=2))
    print("== A3 grid summary ==")
    for result in results:
        eval_result = result["eval"]
        print(
            f"{result['cell']:<10} seed={result['seed']} predictor={result['predictor']} "
            f"eval_success={eval_result['success_rate']:.3f} "
            f"train_success_last={result['train_success_last']:.3f} "
            f"wall={result['wall_s']:.1f}s"
        )
    print(f"wrote {out_dir / 'grid_summary.json'}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the A-grid; 0 when every cell finished and wrote its summary."""
    parser = build_dataclass_parser(
        GridConfig,
        (__doc__ or "A-grid harness of the A3 stage").splitlines()[0],
    )
    args = parser.parse_args(argv)
    config = dataclasses.replace(GridConfig(), **vars(args))
    run_grid(config)
    print("GRID PASS", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
