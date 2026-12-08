"""Analytic two-agent docking task `Docking-v0`: pure torch, no MuJoCo/Warp.

`Docking-v0` (`PLAN.md` "B. Docking-v0") is the second research line's task: two point ships fly
in a 2D plane around a round station and have to park at their OWN berth at the same time, where
every episode hands each ship a random distinct berth that the partner does not observe. The
physics is fixed and analytic (bounded thrust, semi-implicit Euler, no drag, no rotation), so
the whole environment is tensor algebra: it runs on CUDA for the pod's training runs and on the
CPU for unit tests and short smokes, with no simulator and no optional dependency.

The batched env contract is the coop suite's (`callosum.experiments.coop_tasks.env_gpu`):

* `reset(seed)` resets every world (world `i` with episode seed `seed + i`) and returns the first
  observation of the new episodes;
* `step({"left": ..., "right": ...})` advances all worlds by one control step, auto-resets the
  finished ones with fresh seeds from the wrapper's stream (`base seed + num_envs` onwards) and
  collects their episode statistics (`finished_returns`/`finished_lengths`/
  `finished_successes`/`finished_angles`/`finished_infos`);
* `terminated` marks success/failure terminals, `truncated` the `max_control_steps` time limit;
  `final_obs` is the observation at the END of the episode (the truncation bootstrap), the
  returned `obs` is the input of the next policy call (done worlds already restarted);
* `torch_io = True` marks the tensor contract for
  `callosum.experiments.cube_wrench.train` / `evaluate_greedy`.

The observation layout, the start/berth sampling and the success/failure/reward/potential rules
are NOT duplicated here as a specification: the layout width comes from
`callosum.experiments.docking.logic.obs_size`, the episodes are sampled by its pure stdlib
sampler (on the host, then uploaded), and `_build_observations` asserts the assembled width
against the layout. The layout is `DockingConfig.observe_partner_velocity`-dependent: the
original 13/19-wide observation includes the partner velocity block, the no-velocity variant
(11/17) omits it. The pure reference `logic.build_observation` builds the same vector from
role-tagged values, and the tests pin the env's tensor output against it.

Observation delay (`PLAN.md` "A. Режим задержки наблюдения"): `config.obs_delay_steps = K` lags
the policy-input observation of both agents by `K` control steps through the shared pure
`callosum.common.obs_delay.ObservationDelayBuffer` -- the SAME class the coop suite uses, not a
scripted second implementation. `reset` returns the undelayed initial observation and pre-fills
the ring (so the first `K` steps return it), `step` pushes this step's observation once and
returns the `K`-back one, an auto-reset world refills its own ring with its new initial
observation (`ObservationDelayBuffer.refill`), and `final_obs` stays undelayed. `K = 0` does not
allocate a ring and is behaviour-identical. The buffer is numpy, so a `K > 0` step copies the
small observation batch through the host (a `(num_envs, obs_dim)` array); that is a few tens of
microseconds and irrelevant for this analytic task, while `K = 0` runs never leave the device.

The per-world seeding pattern is the coop backend's: `reset(seed)` installs episode seeds
`seed + i`, an auto-reset batch continues one global counter, and an episode is a pure function
of its seed -- so a run is reproducible from its base seed, and two instances constructed with
the same base seed produce identical observations (also across a CPU and a CUDA instance).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from callosum.common.obs_delay import ObservationDelayBuffer, validate_obs_delay_steps
from callosum.experiments.docking.config import DockingConfig, docking_config
from callosum.experiments.docking.logic import (
    ACTION_DIM,
    AGENT_KEYS,
    BERTH_POSITIONS,
    N_BERTHS,
    obs_size,
    partner_of,
    validate_partner_mode,
)


@dataclass
class DockingStep:
    """One control step of all worlds (the auto-reset contract is in the module docstring).

    The field names and types mirror `callosum.experiments.coop_tasks.env_gpu.CoopGpuStep`, so
    the trainer's backend-agnostic rollout (`torch_io = True`) and
    `callosum.experiments.docking.eval` consume both backends through the same duck-typed
    contract.

    Attributes:
        obs: Next-step observation per role, `(num_envs, obs_dim)`; done worlds already
            restarted, so `obs` is always the input of the next policy call.
        reward: Shared team reward, `(num_envs,)` float32.
        terminated: Success/failure flags, `(num_envs,)` bool.
        truncated: Time-limit flags, `(num_envs,)` bool.
        final_obs: Per-role observation at the END of the episode, `(num_envs, obs_dim)`; only
            the rows of done worlds are meaningful (the truncation bootstrap reads the
            `truncated` ones).
        finished_returns: Undiscounted returns of the episodes that ended on this step.
        finished_lengths: Lengths (control steps) of those episodes.
        finished_successes: Success flags of those episodes.
        finished_angles: Final primary diagnostic of those episodes -- `0.0` for every docking
            episode: the task has no angle (the field exists for the shared trainer contract).
        finished_infos: The terminal info dicts (success, berth distances, separation, failure
            flags) of those episodes, in the same order as the other `finished_*` lists.
    """

    obs: dict[str, torch.Tensor]
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    final_obs: dict[str, torch.Tensor]
    finished_returns: list[float] = field(default_factory=list)
    finished_lengths: list[int] = field(default_factory=list)
    finished_successes: list[bool] = field(default_factory=list)
    finished_angles: list[float] = field(default_factory=list)
    finished_infos: list[dict] = field(default_factory=list)

    @property
    def done(self) -> torch.Tensor:
        """`terminated | truncated`, `(num_envs,)` bool."""
        return torch.logical_or(self.terminated, self.truncated)


class DockingBatchGPU:
    """`num_envs` analytic docking worlds stepped together on one torch device.

    The class name keeps the suite's "batch backend" convention (`CoopBatchGPU`,
    `WrenchCubeBatchGPU`) even though this task needs no GPU: the same code runs on the CPU for
    unit tests, CI and short smokes, and on CUDA for the pod's training/evaluation runs. The
    `--backend warp` spelling of the trainer therefore only selects the CUDA device for docking,
    and `--backend cpu` selects the CPU device.

    Attributes:
        torch_io: Marker for the trainer/evaluator: `reset`/`step` consume and return tensors.
        num_envs: Number of worlds stepped together.
        obs_dim: Width of one agent's flat observation (13 under `none`, 19 under `oracle`;
            11/17 when the config hides the partner velocity).
        action_dim: Width of one action (2: the normalized `(ux, uy)` thrust direction).
        config: The validated `DockingConfig` of the run.
        partner_mode: `"none"` or `"oracle"` (the env's partner visibility).
        device: The torch device string the worlds live on.
    """

    torch_io = True

    def __init__(
        self,
        num_envs: int,
        partner_mode: str = "none",
        config: DockingConfig | None = None,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        """Allocate the per-world state on `device` and the episode-randomisation counters.

        Args:
            num_envs: Number of worlds stepped together (>= 1).
            partner_mode: `"none"` (13-field observation) or `"oracle"` (19-field, adds the
                partner berth one-hot and the partner APPLIED action). The partner velocity
                block is included only when the config's `observe_partner_velocity` is `True`;
                otherwise the observation is 2 fields narrower (11/17).
            config: The task config; `docking_config()`'s defaults when `None`.
            seed: Base episode seed of the auto-reset stream (`reset(seed)` seeds world `i`
                with `seed + i`; auto-resets continue from `seed + num_envs`, exactly like
                `CoopBatchGPU`/`VecCoopEnv`).
            device: Torch device (`"cpu"`, `"cuda"` or `"cuda:N"`). A CUDA device that is not
                available raises immediately instead of failing mid-run.

        Raises:
            ValueError: on a bad `num_envs`/`partner_mode`/`seed` or a config of another task.
            RuntimeError: if a CUDA device was requested but is not available.
        """
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        validate_partner_mode(partner_mode)
        if int(seed) < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        self.num_envs = int(num_envs)
        self.partner_mode = partner_mode
        self.config = config if config is not None else docking_config()
        if getattr(self.config, "task", None) != "docking":
            raise ValueError(
                f"config is for task {getattr(self.config, 'task', None)!r}, but the docking "
                "env only accepts a DockingConfig(task='docking')"
            )
        self.device = str(device)
        self._torch_device = torch.device(device)
        if self._torch_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"DockingBatchGPU asked for device={device!r}, but no CUDA device is available; "
                "run the CPU smoke/tests with device='cpu' (the pod runs the sweeps on CUDA)"
            )
        self.obs_dim = obs_size(
            partner_mode, observe_partner_velocity=self.config.observe_partner_velocity
        )
        self.action_dim = ACTION_DIM
        # Deterministic observation delay (the shared regime): one `K` per run for both agents.
        self.obs_delay_steps = validate_obs_delay_steps(self.config.obs_delay_steps)
        self._obs_delay: ObservationDelayBuffer | None = (
            ObservationDelayBuffer(self.obs_delay_steps) if self.obs_delay_steps > 0 else None
        )
        self._base_seed = int(seed)
        self._next_seed = self._base_seed + self.num_envs

        device_ = self._torch_device
        self._berth_table = torch.tensor(BERTH_POSITIONS, dtype=torch.float32, device=device_)
        self._position = {
            role: torch.zeros((self.num_envs, 2), dtype=torch.float32, device=device_)
            for role in AGENT_KEYS
        }
        self._velocity = {
            role: torch.zeros((self.num_envs, 2), dtype=torch.float32, device=device_)
            for role in AGENT_KEYS
        }
        self._berth = {
            role: torch.zeros(self.num_envs, dtype=torch.long, device=device_)
            for role in AGENT_KEYS
        }
        self._last_applied = {
            role: torch.zeros((self.num_envs, self.action_dim), dtype=torch.float32, device=device_)
            for role in AGENT_KEYS
        }
        self._step = torch.zeros(self.num_envs, dtype=torch.int64, device=device_)
        self._time_fraction = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=device_)
        self._prev_potential = torch.zeros(self.num_envs, dtype=torch.float32, device=device_)
        self._episode_return = torch.zeros(self.num_envs, dtype=torch.float64, device=device_)
        self._episode_length = torch.zeros(self.num_envs, dtype=torch.int64, device=device_)
        self._zero = torch.zeros((), dtype=torch.float32, device=device_)
        self._reward_success = torch.tensor(
            self.config.success_bonus, dtype=torch.float32, device=device_
        )
        self._reward_failure = torch.tensor(
            self.config.failure_penalty, dtype=torch.float32, device=device_
        )
        self._reward_step = torch.tensor(
            -self.config.step_penalty, dtype=torch.float32, device=device_
        )
        self._ready = False

    # --- episode randomisation ----------------------------------------------------------
    def _install_episodes(self, seeds: list[int], rows: torch.Tensor | None) -> None:
        """Sample the episodes of `seeds` and install them in the worlds `rows` (all if None).

        The pure host sampler decides the start positions and the ordered berth pair, so the
        whole episode is a function of its seed; the env only uploads the resulting tensors.
        The ships start at rest, the applied-action block is cleared and the episode counters
        and potential baseline are reset for the affected worlds.
        """
        records = [self.config.sample_episode(seed) for seed in seeds]
        device_ = self._torch_device
        positions = torch.tensor(
            [record.positions for record in records], dtype=torch.float32, device=device_
        )
        berths = torch.tensor(
            [record.berths for record in records], dtype=torch.long, device=device_
        )
        if rows is None:
            rows = torch.arange(self.num_envs, device=device_)
        for slot, role in enumerate(AGENT_KEYS):
            self._position[role][rows] = positions[:, slot]
            self._velocity[role][rows] = 0.0
            self._berth[role][rows] = berths[:, slot]
            self._last_applied[role][rows] = 0.0
        self._step[rows] = 0
        self._episode_return[rows] = 0.0
        self._episode_length[rows] = 0
        self._prev_potential[rows] = self._potential()[rows]

    def _reset_worlds(self, indices: torch.Tensor) -> None:
        """Auto-reset the finished worlds with fresh seeds from the wrapper's seed stream."""
        count = int(indices.numel())
        seeds = list(range(self._next_seed, self._next_seed + count))
        self._next_seed += count
        self._install_episodes(seeds, indices)

    # --- observations -------------------------------------------------------------------
    def _build_observations(self) -> dict[str, torch.Tensor]:
        """Both agents' flat observation vectors for the CURRENT state and step counters.

        The blocks are the layout of `callosum.experiments.docking.logic.DOCKING_SPEC`: own
        `p`/`v`, own berth one-hot, partner `p`, the partner velocity block only when
        `config.observe_partner_velocity` is set, the time fraction, and for `oracle` the
        partner berth one-hot plus the partner's applied action. The assembled width is
        asserted against the same layout, so the flag and the spec cannot drift apart.
        """
        self._time_fraction[:, 0] = self._step.to(torch.float32) / self.config.max_control_steps
        one_hot = {
            role: torch.nn.functional.one_hot(self._berth[role], N_BERTHS).to(torch.float32)
            for role in AGENT_KEYS
        }
        observe_partner_velocity = bool(self.config.observe_partner_velocity)
        observed_width = obs_size(
            self.partner_mode, observe_partner_velocity=observe_partner_velocity
        )
        observations: dict[str, torch.Tensor] = {}
        for role in AGENT_KEYS:
            partner = partner_of(role)
            parts = [
                self._position[role],
                self._velocity[role],
                one_hot[role],
                self._position[partner],
            ]
            if observe_partner_velocity:
                parts.append(self._velocity[partner])
            parts.append(self._time_fraction)
            if self.partner_mode == "oracle":
                parts.extend((one_hot[partner], self._last_applied[partner]))
            observation = torch.cat(parts, dim=1)
            if observation.shape[1] != observed_width:
                raise RuntimeError(
                    f"assembled a {observation.shape[1]}-wide observation, but the "
                    f"{self.partner_mode!r} layout is {observed_width} wide"
                )
            observations[role] = observation
        return observations

    def _numpy_observations(self, observations: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """The observation tensors as the `(num_envs, obs_dim)` numpy arrays of the delay ring."""
        return {
            role: observation.detach().cpu().numpy() for role, observation in observations.items()
        }

    # --- task rules (the batched transcription of `docking.logic`) ----------------------
    def _berth_displacement(self, role: str) -> torch.Tensor:
        """`(num_envs, 2)` vector from `role`'s ship to its assigned berth."""
        return self._position[role] - self._berth_table[self._berth[role]]

    def _success_mask(self) -> torch.Tensor:
        """`(num_envs,)` bool: BOTH ships parked at their own berth on this step (inclusive)."""
        cfg = self.config
        success = torch.ones(self.num_envs, dtype=torch.bool, device=self._torch_device)
        for role in AGENT_KEYS:
            success &= self._berth_displacement(role).norm(dim=1) <= cfg.position_tolerance
            success &= self._velocity[role].norm(dim=1) <= cfg.velocity_tolerance
        return success

    def _failure_flags(self) -> dict[str, torch.Tensor]:
        """The three failure flags of the current state (`(num_envs,)` bool each)."""
        cfg = self.config
        left, right = AGENT_KEYS
        separation = (self._position[left] - self._position[right]).norm(dim=1)
        radii = [self._position[role].norm(dim=1) for role in AGENT_KEYS]
        return {
            "collision": separation < cfg.collision_distance,
            "station": (radii[0] < cfg.station_radius) | (radii[1] < cfg.station_radius),
            "arena": (radii[0] > cfg.arena_radius) | (radii[1] > cfg.arena_radius),
        }

    def _failure_mask(self) -> torch.Tensor:
        """`(num_envs,)` bool: any of the design's failure bounds was crossed."""
        flags = self._failure_flags()
        return flags["collision"] | flags["station"] | flags["arena"]

    def _potential(self) -> torch.Tensor:
        """`(num_envs,)` team potential `phi` of the current state (the shaping baseline)."""
        cfg = self.config
        distance = sum(self._berth_displacement(role).norm(dim=1) for role in AGENT_KEYS)
        speed = sum(self._velocity[role].norm(dim=1) for role in AGENT_KEYS)
        return -cfg.position_shaping_coef * distance - cfg.velocity_shaping_coef * speed

    # --- gym-like API -------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict[str, torch.Tensor]:
        """Reset every world and return the first observation of the new episodes.

        Mirrors `CoopBatchGPU.reset`: world `i` is reset with episode seed `seed + i` (the
        constructor's base seed when `seed` is `None`), so `reset` with the same seed replays
        the same episodes.

        Args:
            seed: Base episode seed; `None` uses the constructor's seed.

        Returns:
            `{role: (num_envs, obs_dim)}` first observation of each world. It is NEVER delayed
            (it is the start of the new episode); it pre-fills the delay ring, so the first
            `obs_delay_steps` steps then return it, exactly like the coop envs.
        """
        base = self._base_seed if seed is None else int(seed)
        self._install_episodes([base + index for index in range(self.num_envs)], None)
        self._ready = True
        observations = self._build_observations()
        if self._obs_delay is not None:
            self._obs_delay.reset(self._numpy_observations(observations))
        return observations

    def step(self, actions: dict[str, torch.Tensor | np.ndarray]) -> DockingStep:
        """Advance all worlds by one control step (auto-resetting the finished ones).

        The applied action of a ship is exactly its command (docking has no actuation latency):
        the semi-implicit Euler step `v += THRUST * u * dt; p += v * dt` runs once, then the
        success/failure rules of `docking.logic` decide the terminal flags with FAILURE taking
        priority over success on the same step.

        Args:
            actions: `{role: (num_envs, 2)}` normalized thrust commands, torch tensors or numpy
                arrays; clipped to `[-1, 1]` like the env's action box.

        Returns:
            The `DockingStep` with the next-step observations, reward, flags and episode stats.

        Raises:
            RuntimeError: if `reset` was not called first.
            ValueError: if the action dict does not have exactly the two agent keys or a
                command has the wrong shape.
        """
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        cfg = self.config
        commands = self._parse_actions(actions)
        self._last_applied = commands
        for role in AGENT_KEYS:
            self._velocity[role] = self._velocity[role] + cfg.thrust * cfg.dt * commands[role]
            self._position[role] = self._position[role] + cfg.dt * self._velocity[role]
        failed = self._failure_mask()
        succeeded = self._success_mask() & ~failed
        self._step += 1

        observations = self._build_observations()
        delayed = (
            self._obs_delay.push(self._numpy_observations(observations))
            if self._obs_delay is not None
            else None
        )
        potential_now = self._potential()
        reward = torch.where(
            succeeded,
            self._reward_success,
            torch.where(failed, self._reward_failure, self._reward_step),
        )
        non_terminal = ~(succeeded | failed)
        reward = reward + torch.where(
            non_terminal, potential_now - self._prev_potential, self._zero
        )
        self._prev_potential = potential_now
        self._episode_return += reward.to(torch.float64)
        self._episode_length += 1

        terminated = succeeded | failed
        truncated = non_terminal & (self._step >= cfg.max_control_steps)
        final_obs = observations
        done = terminated | truncated
        done_rows = done.nonzero(as_tuple=False).flatten()
        finished_returns: list[float] = []
        finished_lengths: list[int] = []
        finished_successes: list[bool] = []
        finished_angles: list[float] = []
        finished_infos: list[dict] = []
        if int(done_rows.numel()) > 0:
            (
                finished_returns,
                finished_lengths,
                finished_successes,
                finished_angles,
                finished_infos,
            ) = self._finished_statistics(done_rows, succeeded)
            self._reset_worlds(done_rows)
        # The returned observation: the auto-reset worlds show their new episode's initial
        # observation (undelayed), every other world the delayed policy input of `K` steps ago.
        observations = self._build_observations()
        if delayed is not None:
            if int(done_rows.numel()) > 0:
                fresh = self._numpy_observations(observations)
                done_np = done_rows.detach().cpu().numpy()
                self._obs_delay.refill(done_np, fresh)
                for role in AGENT_KEYS:
                    # The ring was refilled with the new episode: its initial observation is
                    # what the policy must see now, not the previous episode's history.
                    delayed[role][done_np] = fresh[role][done_np]
            observations = {
                role: torch.as_tensor(delayed[role], dtype=torch.float32, device=self._torch_device)
                for role in AGENT_KEYS
            }
        return DockingStep(
            obs=observations,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            final_obs=final_obs,
            finished_returns=finished_returns,
            finished_lengths=finished_lengths,
            finished_successes=finished_successes,
            finished_angles=finished_angles,
            finished_infos=finished_infos,
        )

    def _parse_actions(
        self, actions: dict[str, torch.Tensor | np.ndarray]
    ) -> dict[str, torch.Tensor]:
        """Validate the action dict and return clipped float32 tensors on the env device."""
        if not isinstance(actions, dict):
            raise TypeError(f"actions must be a dict with keys {AGENT_KEYS}, got {type(actions)}")
        if set(actions) != set(AGENT_KEYS):
            raise ValueError(f"action keys must be exactly {AGENT_KEYS}, got {sorted(actions)}")
        expected = (self.num_envs, self.action_dim)
        parsed: dict[str, torch.Tensor] = {}
        for role in AGENT_KEYS:
            value = actions[role]
            tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"action[{role!r}] must have shape {expected}, got {tuple(tensor.shape)}"
                )
            parsed[role] = tensor.to(device=self._torch_device, dtype=torch.float32).clamp(
                -1.0, 1.0
            )
        return parsed

    # --- episode statistics --------------------------------------------------------------
    def _finished_statistics(
        self, rows: torch.Tensor, succeeded: torch.Tensor
    ) -> tuple[list[float], list[int], list[bool], list[float], list[dict]]:
        """Gather the finished worlds' episode statistics and the terminal infos.

        Called BEFORE the auto-reset, so `rows` still hold the terminal state of their episode.
        """
        columns = torch.stack(
            (
                self._episode_return[rows],
                self._episode_length[rows].to(torch.float64),
                succeeded[rows].to(torch.float64),
            ),
            dim=1,
        )
        rows_list = columns.detach().cpu().tolist()
        infos = self._finished_infos(rows, succeeded)
        finished_returns: list[float] = []
        finished_lengths: list[int] = []
        finished_successes: list[bool] = []
        for episode_return, length, success in rows_list:
            finished_returns.append(float(episode_return))
            finished_lengths.append(int(length))
            finished_successes.append(bool(success))
        # The task has no angle: the field exists only for the shared trainer/eval contract.
        finished_angles = [0.0] * len(finished_returns)
        return (
            finished_returns,
            finished_lengths,
            finished_successes,
            finished_angles,
            infos,
        )

    def _finished_infos(self, rows: torch.Tensor, succeeded: torch.Tensor) -> list[dict]:
        """The terminal info dicts (success, distances, failure flags) of `rows`."""
        cfg = self.config
        flags = self._failure_flags()
        left, right = AGENT_KEYS
        left_distance = self._berth_displacement(left).norm(dim=1)
        right_distance = self._berth_displacement(right).norm(dim=1)
        separation = (self._position[left] - self._position[right]).norm(dim=1)
        values = torch.stack(
            (
                left_distance[rows].to(torch.float64),
                right_distance[rows].to(torch.float64),
                (left_distance + right_distance)[rows].to(torch.float64),
                separation[rows].to(torch.float64),
                self._velocity[left][rows].norm(dim=1).to(torch.float64),
                self._velocity[right][rows].norm(dim=1).to(torch.float64),
                flags["collision"][rows].to(torch.float64),
                flags["station"][rows].to(torch.float64),
                flags["arena"][rows].to(torch.float64),
                self._step[rows].to(torch.float64) * cfg.control_dt,
            ),
            dim=1,
        )
        keys = (
            "left_distance",
            "right_distance",
            "total_distance",
            "separation",
            "left_speed",
            "right_speed",
            "collision",
            "station_hit",
            "arena_exit",
            "time",
        )
        success = succeeded[rows].detach().cpu().tolist()
        infos: list[dict] = []
        for index, row_values in enumerate(values.detach().cpu().tolist()):
            info = {"success": bool(success[index])}
            info.update(zip(keys, (float(value) for value in row_values)))
            if info["collision"] > 0.0:
                info["failure_reason"] = "collision"
            elif info["station_hit"] > 0.0:
                info["failure_reason"] = "station"
            elif info["arena_exit"] > 0.0:
                info["failure_reason"] = "arena"
            else:
                info["failure_reason"] = ""
            infos.append(info)
        return infos

    # --- inspection / utils -------------------------------------------------------------
    def state(self) -> dict[str, dict[str, torch.Tensor] | torch.Tensor]:
        """Zero-copy views of the world state, keyed by role (`CoopBatchGPU.state` analogue).

        Returns:
            `{"positions": {role: (num_envs, 2)}, "velocities": {role: (num_envs, 2)},
            "berths": {role: (num_envs,)}, "steps": (num_envs,)}`. The entries are views: a test
            that wants a snapshot must `.clone()` them, and writing through them (the terminal
            rule tests do, to set up berth assignments) modifies the env state on purpose.
        """
        return {
            "positions": {role: self._position[role] for role in AGENT_KEYS},
            "velocities": {role: self._velocity[role] for role in AGENT_KEYS},
            "berths": {role: self._berth[role] for role in AGENT_KEYS},
            "steps": self._step,
        }

    def set_world_state(
        self,
        positions: dict[str, torch.Tensor | np.ndarray],
        velocities: dict[str, torch.Tensor | np.ndarray] | None = None,
        *,
        rows: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """Overwrite the worlds' ship positions/velocities in place (test hook).

        The task's terminal rules are only reachable from specific geometric configurations
        (a collision, a station hit, an arena exit), which random start positions reach rarely,
        so the unit tests place the ships directly. The episode counters and the assigned
        berths are kept (only the state and the shaping baseline move), so this behaves like
        teleporting the ships inside the current episode.

        Args:
            positions: `{role: (num_envs, 2)}` positions, in the world frame.
            velocities: The same shape for the velocities; zeros when omitted.
            rows: The world rows to overwrite (a tensor/array of indices, or `None` for all).

        Raises:
            ValueError: on missing keys or a wrong shape.
        """
        if set(positions) != set(AGENT_KEYS):
            raise ValueError(
                f"positions keys must be exactly {AGENT_KEYS}, got {sorted(positions)}"
            )
        if velocities is not None and set(velocities) != set(AGENT_KEYS):
            raise ValueError(
                f"velocities keys must be exactly {AGENT_KEYS}, got {sorted(velocities)}"
            )
        if rows is None:
            rows = torch.arange(self.num_envs, device=self._torch_device)
        for role in AGENT_KEYS:
            position = torch.as_tensor(
                positions[role], dtype=torch.float32, device=self._torch_device
            )
            if tuple(position.shape) != (self.num_envs, 2):
                raise ValueError(
                    f"position[{role!r}] must have shape ({self.num_envs}, 2), got "
                    f"{tuple(position.shape)}"
                )
            self._position[role][rows] = position[rows]
            if velocities is None:
                self._velocity[role][rows] = 0.0
            else:
                velocity = torch.as_tensor(
                    velocities[role], dtype=torch.float32, device=self._torch_device
                )
                if tuple(velocity.shape) != (self.num_envs, 2):
                    raise ValueError(
                        f"velocity[{role!r}] must have shape ({self.num_envs}, 2), got "
                        f"{tuple(velocity.shape)}"
                    )
                self._velocity[role][rows] = velocity[rows]
        self._prev_potential[rows] = self._potential()[rows]

    def software_versions(self) -> str:
        """One-line software summary the trainer prints at the start of a run."""
        device = self._torch_device
        name = "cuda" if device.type == "cuda" else device.type
        return f"docking analytic env (no simulator) | torch {torch.__version__} | device {name}"

    def close(self) -> None:
        """Release nothing (kept for symmetry with the suite's vec envs)."""
