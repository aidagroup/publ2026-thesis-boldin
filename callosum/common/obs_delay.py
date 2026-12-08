"""Deterministic observation delay shared by the coop suite and `Docking-v0` (numpy only).

The delay regime (`PLAN.md` "A. Режим задержки наблюдения" and "B. Docking-v0") lags the WHOLE
observation vector of both agents by a deterministic per-run `K` control steps: the observation
the env returns at control step `t` is the one it assembled at step `t - K` (`K = 0` is the
unchanged behaviour). During the first `K` steps after a reset the buffer returns the episode's
initial observation (its warm-up padding), and an auto-reset world refills its own history, so
one episode's observation can never leak into the next. `final_obs` -- the env's last
observation of an episode, used for the truncation bootstrap and the evaluation bookkeeping --
is never delayed: only the policy input goes through this buffer.

The delay is applied in every partner mode, so the privileged `oracle` partner block is delayed
together with the rest: `none`, `oracle` and the trainer's `predicted` arm all share the same
sensing latency, and the observation width is unchanged (old checkpoints stay compatible).

`ObservationDelayBuffer` is the pure per-agent ring buffer that implements this. It was moved
here from `callosum.experiments.coop_tasks.logic` when the second research line (`Docking-v0`)
started using the same delay, so both experiments now share one implementation and one
docstring. The coop suite's CPU env (`CoopTaskEnv`), the coop GPU backend (a plain-torch mirror
outside the captured graph) and the docking env all reproduce its semantics.

Pure numpy (no simulator/torch), like the rest of `callosum/common`'s pure helpers: it must
import and be unit-tested on macOS/CI.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MAX_OBS_DELAY_STEPS = 8
"""Maximum observation delay (control steps) of the delay regime (`PLAN.md` regime A).

`K` is one integer per run (both agents). The bound is validated in the pure logic, in the task
configs and in the trainer config from this single constant; it keeps the delay short against
the suite's episode budgets, so a delayed observation still leaves the episode informative.
"""

DELAY_AGENT_KEYS = ("left", "right")
"""The two agent keys the delay buffer tracks, in the envs' action-/observation-space order.

The convention is suite-wide: the coop tasks and `Docking-v0` both use `"left"`/`"right"`, so
one buffer serves both lines without a per-task configuration.
"""


def validate_obs_delay_steps(steps: int) -> int:
    """Validate an observation delay against `[0, MAX_OBS_DELAY_STEPS]` and return it.

    Like the suite's `validate_occlusion`, this validator RETURNS the validated value, so the
    envs and the batch backend can write the safe assignment
    `self.obs_delay_steps = validate_obs_delay_steps(config.obs_delay_steps)`.

    Args:
        steps: The delay `K` in whole control steps.

    Returns:
        `steps` unchanged, so the caller can store it.

    Raises:
        ValueError: if `steps` is negative or above `MAX_OBS_DELAY_STEPS`.
    """
    if not 0 <= steps <= MAX_OBS_DELAY_STEPS:
        raise ValueError(
            f"obs_delay_steps must be in [0, MAX_OBS_DELAY_STEPS={MAX_OBS_DELAY_STEPS}], "
            f"got {steps}"
        )
    return steps


class ObservationDelayBuffer:
    """Deterministic per-agent observation delay (numpy only).

    One ring buffer per agent key (`DELAY_AGENT_KEYS`), each of capacity `delay_steps + 1`,
    holding the last `delay_steps + 1` whole observation arrays of that agent. `reset(obs)` fills
    every slot with the episode's initial observation, so the warm-up padding of the first
    `delay_steps` `push` calls is exactly that initial observation; `push(obs)` writes the step's
    observation exactly once and returns the observation from `delay_steps` control steps back
    (`K = 0` returns the value just pushed, i.e. the unchanged behaviour).

    An "observation" is either one agent's flat vector `(width,)` (the single-instance CPU envs)
    or a batch of them `(num_envs, width)` (the batched `DockingBatchGPU`): the buffer treats the
    trailing axes as opaque, so one implementation serves both. `refill(rows, obs)` is the
    auto-reset hook of a batched env -- it replaces only the given batch rows' whole history
    with their new episode's initial observation, so the previous episode's history never leaks.

    The delay applies to the WHOLE observation vector, in every partner mode: the privileged
    `partner_mode="oracle"` block is delayed together with the rest, so `none`, `oracle` and the
    trainer's `predicted` arm all share the same sensing latency (`oracle` stays the privileged
    upper bound, built from the same delayed facts). The observation width is unchanged, so
    checkpoints trained without the delay stay compatible; `final_obs` (bootstrapping /
    evaluation bookkeeping) is NOT delayed -- the envs pass only the policy input through this
    buffer.
    """

    def __init__(self, delay_steps: int) -> None:
        """Create an empty (not yet reset) buffer.

        Args:
            delay_steps: The delay `K` in whole control steps, `0..MAX_OBS_DELAY_STEPS`.

        Raises:
            ValueError: if `delay_steps` is out of domain.
        """
        self._delay_steps = validate_obs_delay_steps(delay_steps)
        self._slots: dict[str, np.ndarray] = {}
        self._position = 0

    @property
    def delay_steps(self) -> int:
        """The validated delay `K` in whole control steps (`0` = no delay)."""
        return self._delay_steps

    def reset(self, obs: dict[str, np.ndarray]) -> None:
        """Start a new episode: fill every slot with the episode's initial observation.

        Args:
            obs: `{agent: observation}` with exactly `DELAY_AGENT_KEYS` keys; every array is
                copied into all `delay_steps + 1` slots of its agent's ring.

        Raises:
            ValueError: if the observation dict does not have exactly the `DELAY_AGENT_KEYS`
                keys, or the agents' observation shapes differ (the buffer assumes one layout).
        """
        self._validate_keys(obs)
        vectors = {key: np.asarray(obs[key], dtype=np.float32) for key in DELAY_AGENT_KEYS}
        shapes = {vector.shape for vector in vectors.values()}
        if len(shapes) != 1:
            raise ValueError(f"agents must share one observation shape, got {sorted(shapes)}")
        capacity = self._delay_steps + 1
        self._slots = {
            key: np.broadcast_to(vector, (capacity, *vector.shape)).copy()
            for key, vector in vectors.items()
        }
        self._position = 0

    def push(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Write this step's observation once and return the one `delay_steps` steps back.

        Args:
            obs: `{agent: observation}` with exactly `DELAY_AGENT_KEYS` keys; the observation
                the env assembled on this control step.

        Returns:
            `{agent: delayed observation}` -- the array pushed `delay_steps` control steps ago,
            or the initial observation while the ring is still warming up.

        Raises:
            ValueError: if the observation dict does not have exactly the `DELAY_AGENT_KEYS`
                keys or an array's shape differs from the one `reset` stored.
            RuntimeError: if the buffer has not been reset.
        """
        if not self._slots:
            raise RuntimeError("call reset() before push()")
        self._validate_keys(obs)
        capacity = self._delay_steps + 1
        read_position = (self._position - self._delay_steps) % capacity
        delayed: dict[str, np.ndarray] = {}
        for key in DELAY_AGENT_KEYS:
            vector = np.asarray(obs[key], dtype=np.float32)
            slots = self._slots[key]
            if vector.shape != slots.shape[1:]:
                raise ValueError(
                    f"observation[{key!r}] has shape {vector.shape}, expected "
                    f"{slots.shape[1:]} (the shape stored at reset)"
                )
            slots[self._position] = vector
            # A copy, so the caller cannot mutate the stored history through the result.
            delayed[key] = slots[read_position].copy()
        self._position = (self._position + 1) % capacity
        return delayed

    def refill(self, rows: Sequence[int] | np.ndarray, obs: dict[str, np.ndarray]) -> None:
        """Replace the whole history of some batch rows with their new initial observation.

        This is the auto-reset hook of a batched env: when a world finishes and restarts, its
        ring must not return the previous episode's observation. `refill` overwrites every slot
        of the selected rows with the new episode's initial observation, exactly like `reset`
        does for all rows.

        Args:
            rows: The batch rows to refill: an integer index sequence or a boolean mask over the
                leading axis of the stored observations.
            obs: `{agent: observation}` with exactly `DELAY_AGENT_KEYS` keys; each array has the
                full batch shape of the ring (only `rows` are read).

        Raises:
            ValueError: if the observation dict / shapes do not match the ring, or if the ring
                holds a single unbatched vector (there are no rows to refill).
            RuntimeError: if the buffer has not been reset.
        """
        if not self._slots:
            raise RuntimeError("call reset() before refill()")
        self._validate_keys(obs)
        rows_array = np.asarray(rows)
        for key in DELAY_AGENT_KEYS:
            slots = self._slots[key]
            vector = np.asarray(obs[key], dtype=np.float32)
            if slots.ndim != 3:
                raise ValueError(
                    "refill() needs a batched observation (num_envs, width); reset() stored "
                    f"{slots.shape[1:]}"
                )
            if vector.shape != slots.shape[1:]:
                raise ValueError(
                    f"observation[{key!r}] has shape {vector.shape}, expected "
                    f"{slots.shape[1:]} (the shape stored at reset)"
                )
            if rows_array.dtype == bool:
                if rows_array.shape != (slots.shape[1],):
                    raise ValueError(
                        f"boolean rows must have shape ({slots.shape[1]},), got {rows_array.shape}"
                    )
            elif rows_array.ndim != 1:
                raise ValueError(f"rows must be a 1-D index array, got shape {rows_array.shape}")
            slots[:, rows_array] = vector[rows_array]

    @staticmethod
    def _validate_keys(obs: dict[str, np.ndarray]) -> None:
        """Raise ValueError unless `obs` has exactly the `DELAY_AGENT_KEYS` keys."""
        if set(obs) != set(DELAY_AGENT_KEYS):
            raise ValueError(
                f"observation keys must be exactly {DELAY_AGENT_KEYS}, got {sorted(obs)}"
            )
