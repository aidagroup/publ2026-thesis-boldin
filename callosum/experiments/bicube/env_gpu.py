"""Batched GPU backend of the bicube G1 probe (`mujoco_warp`; optional `sandbox-gpu` extra).

The CPU harness (`BiCubeEnv`) drives ONE world; this module is the batched twin:
`nworld` copies of `cube2_separate.xml` (or `cube2_halves.xml`) live in ONE
`mujoco_warp` `Model`/`Data` pair and the scripted G1 turn protocol runs for all
worlds at once. This is the harness for `scripts/experiments/bicube/check_cube2_gpu.py`;
it is structured like the archived coop backend so it can later grow into the RL env.

Turn protocol (SYNCHRONOUS across worlds -- a conscious simplification, see the
`eq_data` facts below): settle -> (separate) un-weld the layer cubelets from the
root and weld them to the layer frame at their PRE-turn pose -> servo the hinge
with a FIXED number of physics steps -> hold -> measure -> (separate) commit the
root welds at the post-turn relpose ONLY for worlds whose servo reached the target
and did not hard-fail -> rewind the unloaded hinge with a fixed step count. The
fixed-length phases (no data-dependent loops) keep the CUDA graph static; the
honest difference to the CPU protocol is that the CPU servo stops at a tolerance
(`servo_tol_rad`) while the GPU phase always runs exactly `servo_steps` steps and
the reached flag is computed from the final angle. Keep `servo_steps` comfortably
above the CPU convergence horizon (the default 600 = 1.2 s at timestep 0.002 is
far beyond it) or GPU-vs-CPU parity degrades for protocol reasons, not physics.

Metrics are per world per turn: cubelet drift (mm), hinge angle error (deg) and
cubelet orientation error (deg), all in the cube-ROOT frame -- with gravity 0 the
free root counter-rotates under the servo reaction torque, so the root frame (not
the world frame) is where the welds hold. Small per-world arrays are downloaded
to the host once per turn and reduced with numpy.

Per-world vs shared model fields in mujoco_warp 4.0.1 (verified against the
installed package source; re-printed at construction via `diagnostics()`):

* `data.eq_active` is ALWAYS per-world, shape `(nworld, neq)` bool: every world can
  toggle its welds independently -- this is what makes the turn protocol possible
  on the GPU at all, including a per-world commit mask;
* `model.eq_data` is batchable: its array spec is `(*, neq, vec12)` and every
  consumer indexes it as `eq_data[worldid % eq_data.shape[0], eqid]`. With the
  default `put_model` it is SHARED (shape `(1, neq, 12)`): one relpose row for all
  worlds, which is exactly right for the synchronous protocol (one value written
  per commit). `batch_eq_data=True` instead creates the `(nworld, neq, 12)` form
  the future RL stage needs (independent relpose updates per world); both forms
  are exercised by the check script;
* weld equalities are supported (`_equality_weld` kernel) with the SAME `eq_data`
  layout as CPU MuJoCo: `[anchor(3), relpose pos(3), relpose quat(4, wxyz),
  torquescale(1), marker(1)]`. The marker (index 11) only enables the qpos0
  auto-recompute in `set_const` when nonzero; this model keeps it at 0, so runtime
  relpose writes survive.

CUDA graph: one physics step is captured once (`warp.ScopedCapture`) and replayed
per step of a phase; the replay reads the torch-written `qpos`/`ctrl`/`eq_active`/
`eq_data` in device memory, so host-side writes between replays are seen by the
next replay. Capture needs CUDA: on a CPU warp device (or a capture failure) the
env falls back to the eager loop and records the reason in `cuda_graph_error`.

Install (GPU pod only): `uv pip install --python /root/.callosum/venv/bin/python
mujoco-warp==4.0.1`. The module imports `mujoco`/`mujoco_warp`/`warp`/`torch`
lazily in the constructor, so importing it on a machine without the GPU stack is
safe (CI installs only the dev extra); the numpy helpers below are pure and
unit-tested there. A CPU warp device (`--device cpu`) is supported for tiny local
smokes but is NOT a GPU-semantics check.
"""

from __future__ import annotations

import math
import pathlib
import warnings
from dataclasses import dataclass

import numpy as np

try:  # `torch` is part of the `train` extra; the module must still import without it.
    import torch
except ImportError:  # pragma: no cover - only reachable without the train extra
    torch = None  # type: ignore[assignment]

try:  # optional Linux/CUDA-only backend (`sandbox-gpu` extra); absent on macOS/CI.
    import warp as wp
except ImportError:  # pragma: no cover - only reachable without the GPU stack
    wp = None  # type: ignore[assignment]

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.env import LAYOUTS, default_xml_path

HALF_PI = 0.5 * math.pi
CUBELET_COUNT = len(logic.cubelet_names())


# --- pure numpy helpers (unit-tested in CI without mujoco_warp) ---------------------------


def quats_to_mats(quats: np.ndarray) -> np.ndarray:
    """Rotation matrices `(N, 3, 3)` from `(N, 4)` (w, x, y, z) quaternions."""
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    mats = np.empty((q.shape[0], 3, 3))
    mats[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mats[:, 0, 1] = 2.0 * (x * y - w * z)
    mats[:, 0, 2] = 2.0 * (x * z + w * y)
    mats[:, 1, 0] = 2.0 * (x * y + w * z)
    mats[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mats[:, 1, 2] = 2.0 * (y * z - w * x)
    mats[:, 2, 0] = 2.0 * (x * z - w * y)
    mats[:, 2, 1] = 2.0 * (y * z + w * x)
    mats[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return mats


def expected_turn_poses(
    cumulative_before_rad: float, direction: int, pitch: float
) -> tuple[np.ndarray, np.ndarray]:
    """Expected cubelet poses AFTER a scripted turn, in the cube-root frame.

    Returns `(expected_pos, expected_quats)`: cubelet centres `(8, 3)` and
    orientations `(8, 4)` (w, x, y, z) in `logic.cubelet_names()` order -- the
    layer cubelets rotated by `direction * 90 deg` from `cumulative_before_rad`,
    the static cubelets unchanged. Mirrors the CPU harness's expectations.
    """
    quat_after = logic.quat_about_axis("z", cumulative_before_rad + direction * HALF_PI)
    nominal = logic.nominal_positions(pitch)
    names = logic.cubelet_names()
    layer = set(logic.layer_cubelets(nominal, "z", +1))
    expected_pos = np.stack(
        [logic.quat_rotate(quat_after, nominal[n]) if n in layer else nominal[n] for n in names]
    )
    identity = logic.quat_identity()
    expected_quats = np.stack([quat_after if n in layer else identity for n in names])
    return expected_pos, expected_quats


def drift_mm_np(pos_root: np.ndarray, expected_pos: np.ndarray) -> np.ndarray:
    """Max cubelet deviation (mm) from the expected positions, per world.

    `pos_root`: `(nworld, 8, 3)` cubelet centres in each world's ROOT frame;
    `expected_pos`: `(8, 3)`. Returns `(nworld,)`.
    """
    diff = pos_root - expected_pos[None, :, :]
    return 1000.0 * np.linalg.norm(diff, axis=-1).max(axis=-1)


def orient_err_deg_np(mat_root: np.ndarray, expected_quats: np.ndarray) -> np.ndarray:
    """Max cubelet orientation error (deg) vs the expected quats, per world.

    `mat_root`: `(nworld, 8, 3, 3)` cubelet rotation matrices in each world's
    ROOT frame; `expected_quats`: `(8, 4)` (w, x, y, z). Returns `(nworld,)`.
    """
    expected_mats = quats_to_mats(expected_quats)
    rel = np.einsum("gij,ngjk->ngik", expected_mats.transpose(0, 2, 1), mat_root)
    cos_half = np.clip((np.einsum("ngii->ng", rel) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_half)).max(axis=-1)


def angle_error_deg_np(angles_rad: np.ndarray, target_rad: float) -> np.ndarray:
    """Per-world absolute hinge-angle error (deg), wrapped to ``[0, pi]``."""
    diff = np.mod(np.asarray(angles_rad, dtype=np.float64) - target_rad, 2.0 * np.pi)
    diff = np.minimum(diff, 2.0 * np.pi - diff)
    return np.degrees(diff)


@dataclass(frozen=True)
class BatchTurnResult:
    """Per-world metrics of one batched scripted turn (the GPU `logic.TurnResult`)."""

    index: int
    direction: int  # +1 or -1: sign of the commanded layer motion
    drift_mm: np.ndarray  # (nworld,) max cubelet deviation from the expected pose (root frame)
    angle_err_deg: np.ndarray  # (nworld,) |hinge angle - target| at measurement time
    orient_err_deg: np.ndarray  # (nworld,) max cubelet orientation error (root frame)
    finite: np.ndarray  # (nworld,) state stayed finite
    servo_reached: np.ndarray  # (nworld,) final hinge angle within servo tolerance
    servo_steps: int  # fixed GPU servo phase length (the CPU protocol is tolerance-driven)
    angle_deg: np.ndarray  # (nworld,) measured hinge angle (diagnostics/parity)

    def ok(self, cfg: BiCubeConfig) -> np.ndarray:
        """G1 success predicate per world (mirrors `logic.TurnResult.ok`)."""
        return (
            self.finite
            & self.servo_reached
            & (self.drift_mm < cfg.drift_tol_mm)
            & (self.angle_err_deg <= cfg.angle_tol_deg)
            & (self.orient_err_deg <= cfg.orient_tol_deg)
        )

    def failed(self, cfg: BiCubeConfig) -> np.ndarray:
        """Hard-failure predicate per world (mirrors `logic.TurnResult.failed`)."""
        return (~self.finite) | (self.drift_mm > cfg.fail_drift_mm)

    def summary(self, cfg: BiCubeConfig | None = None) -> dict[str, float | int | bool]:
        """Aggregate the per-world arrays for printing (max over worlds + counts)."""
        cfg = cfg if cfg is not None else BiCubeConfig()
        drift = np.asarray(self.drift_mm)
        return {
            "worlds": int(drift.shape[0]),
            "max_drift_mm": float(drift.max()),
            "max_angle_err_deg": float(np.asarray(self.angle_err_deg).max()),
            "max_orient_err_deg": float(np.asarray(self.orient_err_deg).max()),
            "worst_world": int(drift.argmax()),
            "n_failed": int(self.failed(cfg).sum()),
            "n_unreached": int((~self.servo_reached).sum()),
        }


# --- the batch env ------------------------------------------------------------------------


def _normalize_device(device: str) -> str:
    """Normalize a device string for Warp (`"cuda"` -> `"cuda:0"`; `"cpu"` allowed)."""
    normalized = str(device)
    if normalized == "cuda":
        normalized = "cuda:0"
    if not (normalized == "cpu" or normalized.startswith("cuda")):
        raise ValueError(
            f"BiCubeBatchGPU runs on a warp device: 'cuda', 'cuda:N' or 'cpu', got {device!r}"
        )
    return normalized


class BiCubeBatchGPU:
    """`nworld` copies of the bicube stepped together on a warp device.

    Not an RL environment: the G1 scripted-turn harness of the 2x2 bicube, batched.
    All state lives in one `mujoco_warp` `Model`/`Data` pair; host code writes it
    through zero-copy torch views, and one `run_turn()` advances all worlds through
    the synchronous turn protocol (see the module docstring for the protocol and
    the per-world/shared model-field facts).
    """

    def __init__(
        self,
        cfg: BiCubeConfig | None = None,
        layout: str = "separate",
        num_envs: int = 1,
        device: str = "cuda",
        xml_path: str | pathlib.Path | None = None,
        use_cuda_graph: bool = True,
        batch_eq_data: bool = False,
        servo_steps: int = 600,
        rewind_steps: int = 600,
    ) -> None:
        """Build the warp model/data pair and capture the step graph (CUDA only).

        Args:
            cfg: The bicube config (default `BiCubeConfig()`).
            layout: MJCF layout, `"separate"` (switchable welds; the interesting
                one) or `"halves"` (rigid half, trivial no-equality mode).
            num_envs: Number of worlds stepped together (>= 1).
            device: Warp device: `"cuda"`, `"cuda:N"` or `"cpu"` (local smokes only).
            xml_path: Explicit MJCF path (default: the committed layout asset).
            use_cuda_graph: Capture one physics step into a CUDA graph and replay
                it per phase step; `False` (or a CPU device / capture failure)
                runs the eager loop instead.
            batch_eq_data: Make `model.eq_data` per-world (`(nworld, neq, 12)`)
                instead of shared (`(1, neq, 12)`). The synchronous protocol writes
                identical values either way; the flag exercises the per-world form
                the future RL stage needs.
            servo_steps: Fixed servo phase length (physics steps; the CPU protocol
                stops at a tolerance instead). 600 = 1.2 s at the default timestep.
            rewind_steps: Fixed hinge-rewind phase length (physics steps).

        Raises:
            ValueError: on a bad layout/num_envs/device or missing MJCF objects.
            ImportError: when torch/mujoco/mujoco_warp/warp are not installed.
        """
        if torch is None:  # pragma: no cover - only reachable without the train extra
            raise ImportError("BiCubeBatchGPU needs torch; install the `train` extra")
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if servo_steps < 1 or rewind_steps < 1:
            raise ValueError("servo_steps and rewind_steps must be >= 1")
        device = _normalize_device(device)
        try:
            import mujoco
            import mujoco_warp
        except ImportError as exc:  # pragma: no cover - only reachable without the stack
            raise ImportError(
                "BiCubeBatchGPU needs mujoco + mujoco-warp (GPU pod: install "
                "`mujoco-warp==4.0.1` into the venv; CI/macOS dev syncs do not)"
            ) from exc
        if wp is None:  # pragma: no cover - defined only when warp imports
            raise ImportError("BiCubeBatchGPU needs warp; install mujoco-warp==4.0.1")

        wp.init()
        wp.set_device(device)
        self._warp = wp
        self._mujoco_warp = mujoco_warp
        self._mujoco = mujoco
        self.device = device
        self._torch_device = torch.device("cpu" if device == "cpu" else device)
        self.cfg = cfg if cfg is not None else BiCubeConfig()
        self.layout = layout
        self.xml_path = pathlib.Path(xml_path) if xml_path else default_xml_path(layout)
        self.num_envs = int(num_envs)
        self._servo_steps = int(servo_steps)
        self._rewind_steps = int(rewind_steps)
        self._eq_data_batched = bool(batch_eq_data)
        self._software_versions = {
            "mujoco": mujoco.__version__,
            "mujoco_warp": getattr(mujoco_warp, "__version__", "unknown"),
            "warp": wp.__version__,
            "torch": torch.__version__,
        }

        # --- host model: load, resolve ids, snapshot the fields we mutate ----------------
        model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self._host_model = model
        self._resolve_model_ids(model)
        # Runtime-mutated model fields (`eq_data`) are NOT reset by anything on the
        # warp side; reset() restores them from this snapshot (CPU env does the same).
        self._eq_data_init = np.asarray(model.eq_data, dtype=np.float32).copy()
        self._eq_active_init = np.asarray(model.eq_active0, dtype=bool).copy()

        # --- device model/data -------------------------------------------------------------
        batch_sizes = {"eq_data": self.num_envs} if self._eq_data_batched else None
        self._model = mujoco_warp.put_model(model, batch_sizes=batch_sizes)
        host_data = mujoco.MjData(model)
        mujoco.mj_forward(model, host_data)  # sane nefc/ncon counters for put_data
        self._data = mujoco_warp.put_data(model, host_data, nworld=self.num_envs)

        # Zero-copy torch views of the device state (the arrays are never reallocated).
        self._t_qpos = wp.to_torch(self._data.qpos)
        self._t_qvel = wp.to_torch(self._data.qvel)
        self._t_ctrl = wp.to_torch(self._data.ctrl)
        self._t_eq_active = wp.to_torch(self._data.eq_active)
        self._t_eq_data = wp.to_torch(self._model.eq_data)
        self._t_warmstart = wp.to_torch(self._data.qacc_warmstart)
        self._t_time = wp.to_torch(self._data.time)
        self._t_geom_xpos = wp.to_torch(self._data.geom_xpos)
        self._t_geom_xmat = wp.to_torch(self._data.geom_xmat)
        self._t_xpos = wp.to_torch(self._data.xpos)
        self._t_xmat = wp.to_torch(self._data.xmat)
        self._t_qacc = wp.to_torch(self._data.qacc)

        # --- CUDA graph: one physics step, replayed per phase step -----------------------
        self._graph = None
        self._cuda_graph_error: str | None = None
        if use_cuda_graph:
            if wp.get_device().is_cuda:
                self._graph, self._cuda_graph_error = self._capture_step_graph()
                if self._graph is None:
                    warnings.warn(
                        "CUDA graph capture of the bicube physics step failed "
                        f"({self._cuda_graph_error}); falling back to the eager loop",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                self._cuda_graph_error = "cpu warp device: CUDA graph not applicable"

        self._cumulative_rad = 0.0
        self._turn_count = 0
        self.reset()

    # --- setup helpers -------------------------------------------------------------------

    def _resolve_model_ids(self, model) -> None:
        """Resolve body/joint/actuator/geom/equality ids; every id must exist."""
        import mujoco

        def obj_id(obj: int, name: str) -> int:
            return int(mujoco.mj_name2id(model, obj, name))

        self._root_body = obj_id(mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
        hinge_id = obj_id(mujoco.mjtObj.mjOBJ_JOINT, logic.LAYER_HINGE)
        self._actuator_id = obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, logic.LAYER_SERVO)
        names = logic.cubelet_names()
        self._cubelet_names = names
        self._geom_ids = np.array(
            [obj_id(mujoco.mjtObj.mjOBJ_GEOM, logic.geom_name(n)) for n in names], dtype=np.int64
        )
        root_welds: dict[str, int] = {}
        layer_welds: dict[str, int] = {}
        if self.layout == "separate":
            root_welds = {
                n: obj_id(mujoco.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(n)) for n in names
            }
            layer_welds = {
                n: obj_id(mujoco.mjtObj.mjOBJ_EQUALITY, logic.layer_weld_name(n)) for n in names
            }
        nominal = logic.nominal_positions(self.cfg.pitch)
        layer_names = logic.layer_cubelets(nominal, "z", +1)
        self._layer_names = layer_names
        self._static_names = [n for n in names if n not in layer_names]
        self._root_weld_ids = np.array(
            [root_welds[n] for n in names] if root_welds else [], dtype=np.int64
        )
        self._layer_weld_ids = np.array(
            [layer_welds[n] for n in names] if layer_welds else [], dtype=np.int64
        )
        # Only the LAYER cubelets' welds are toggled (the static cubelets keep their
        # root welds the whole run, exactly like the CPU harness).
        self._layer_weld_layer_ids = np.array(
            [layer_welds[n] for n in layer_names] if layer_welds else [], dtype=np.int64
        )
        self._root_layer_ids = np.array(
            [root_welds[n] for n in layer_names] if root_welds else [], dtype=np.int64
        )
        self._hinge_qposadr = int(model.jnt_qposadr[hinge_id])
        expected = {
            logic.ROOT_BODY: self._root_body,
            logic.LAYER_HINGE: hinge_id,
            logic.LAYER_SERVO: self._actuator_id,
            **{logic.geom_name(n): g for n, g in zip(names, self._geom_ids)},
        }
        if self.layout == "separate":
            expected.update(
                {logic.root_weld_name(n): w for n, w in zip(names, self._root_weld_ids)}
            )
            expected.update(
                {logic.layer_weld_name(n): w for n, w in zip(names, self._layer_weld_ids)}
            )
        missing = [name for name, obj in expected.items() if obj < 0]
        if missing:
            raise ValueError(f"{self.xml_path}: missing objects {missing}")

    def _capture_step_graph(self) -> tuple[object | None, str | None]:
        """Capture one physics step into a CUDA graph (or fail soft, like the coop backend)."""
        try:
            self._mujoco_warp.step(self._model, self._data)  # warmup: lazy kernel compilation
            with self._warp.ScopedCapture() as capture:
                self._mujoco_warp.step(self._model, self._data)
            return capture.graph, None
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - toolkit-dependent
            return None, f"{type(exc).__name__}: {exc}"

    # --- state access ----------------------------------------------------------------------

    def reset(self) -> None:
        """Reset every world to the nominal configuration.

        Writes qpos = qpos0, zero qvel/ctrl/warmstart/time, restores `eq_active`
        from `eq_active0` and `eq_data` from the construction snapshot (the commit
        mutated relposes live in the warp MODEL, which nothing else resets).
        """
        dev = self._torch_device
        self._t_qpos.copy_(torch.as_tensor(self._host_model.qpos0, dtype=torch.float32, device=dev))
        self._t_qvel.zero_()
        self._t_ctrl.zero_()
        self._t_warmstart.zero_()
        self._t_time.zero_()
        self._t_qacc.zero_()
        self._t_eq_active.copy_(torch.as_tensor(self._eq_active_init, device=dev))
        self._t_eq_data.copy_(torch.as_tensor(self._eq_data_init, dtype=torch.float32, device=dev))
        self._cumulative_rad = 0.0
        self._turn_count = 0

    @property
    def nworld(self) -> int:
        """Number of batched worlds."""
        return self.num_envs

    @property
    def eq_data_batched(self) -> bool:
        """Whether `model.eq_data` is per-world (`(nworld, neq, 12)`) or shared."""
        return self._eq_data_batched

    @property
    def cumulative_rad(self) -> float:
        """Layer orientation (rad about z, root frame) BEFORE the next turn."""
        return self._cumulative_rad

    @property
    def turn_count(self) -> int:
        """Number of turns run since the last reset."""
        return self._turn_count

    @property
    def cuda_graph(self) -> bool:
        """Whether the physics step is replayed from a captured CUDA graph."""
        return self._graph is not None

    @property
    def cuda_graph_error(self) -> str | None:
        """Why CUDA graph capture is inactive (`None` when the graph is active)."""
        return self._cuda_graph_error

    def software_versions(self) -> str:
        """Simulator/GPU software versions, for check-script startup logs."""
        return " | ".join(f"{name} {version}" for name, version in self._software_versions.items())

    def diagnostics(self) -> dict[str, str]:
        """The per-world/shared layout facts of this construction (probe output)."""
        dev = self._warp.get_device()
        m = self._host_model
        return {
            "device": f"{dev.name} (is_cuda={dev.is_cuda})",
            "versions": self.software_versions(),
            "model": (
                f"layout={self.layout} nq={m.nq} nv={m.nv} neq={m.neq} nu={m.nu} "
                f"ngeom={m.ngeom} nworld={self.num_envs}"
            ),
            "eq_data": (
                f"shape={tuple(self._model.eq_data.shape)} "
                f"({'per-world' if self._eq_data_batched else 'SHARED across worlds'})"
            ),
            "eq_active": f"shape={tuple(self._data.eq_active.shape)} (per-world)",
            "cuda_graph": f"active={self._graph is not None} error={self._cuda_graph_error!r}",
            "phases": (
                f"settle={self.cfg.settle_steps} servo={self._servo_steps} "
                f"hold={self.cfg.hold_steps} rewind={self._rewind_steps} "
                f"(fixed-length steps; CPU protocol servos until tolerance instead)"
            ),
        }

    def efc_probe(self) -> dict[str, np.ndarray]:
        """Per-world equality-constraint counters across a weld-toggle cycle.

        Runs eager forwards (no time advance) at three configurations: the
        baseline (root welds active), ALL welds off, and the restored baseline.
        `separate` expects 6 rows per active weld (48 baseline, 0 all-off);
        `halves` has no equalities (always 0). This is the proof that the weld
        constraints actually exist in the warp solver and respond to per-world
        `eq_active` toggles.
        """
        out: dict[str, np.ndarray] = {}
        self._mujoco_warp.forward(self._model, self._data)
        out["baseline_ne"] = self._t_int(self._data.ne)
        out["baseline_nefc"] = self._t_int(self._data.nefc)
        saved = self._t_eq_active.detach().clone()
        self._t_eq_active[:, :] = False
        self._mujoco_warp.forward(self._model, self._data)
        out["all_off_nefc"] = self._t_int(self._data.nefc)
        self._t_eq_active.copy_(saved)
        self._mujoco_warp.forward(self._model, self._data)
        out["restored_nefc"] = self._t_int(self._data.nefc)
        return out

    def _t_int(self, array) -> np.ndarray:
        """Download a small int warp array (via its torch view) to numpy."""
        return wp.to_torch(array).detach().cpu().numpy().copy()

    def state(self) -> dict[str, np.ndarray]:
        """Full per-world state as numpy arrays (determinism comparison)."""
        return {
            "qpos": self._t_qpos.detach().cpu().numpy().copy(),
            "qvel": self._t_qvel.detach().cpu().numpy().copy(),
            "eq_active": self._t_eq_active.detach().cpu().numpy().copy(),
            "eq_data": self._t_eq_data.detach().cpu().numpy().copy(),
            "time": self._t_time.detach().cpu().numpy().copy(),
        }

    # --- stepping --------------------------------------------------------------------------

    def _physics_step(self) -> None:
        """One physics step: CUDA graph replay when available, eager otherwise."""
        if self._graph is not None:
            self._warp.capture_launch(self._graph)
        else:
            self._mujoco_warp.step(self._model, self._data)

    def _run_phase(self, steps: int) -> None:
        """Run a fixed-length phase: `steps` identical physics steps (graph-static)."""
        for _ in range(steps):
            self._physics_step()

    def _hinge_angles(self) -> np.ndarray:
        """Per-world hinge angle (rad), downloaded (small array)."""
        return self._t_qpos[:, self._hinge_qposadr].detach().cpu().numpy().astype(np.float64).copy()

    # --- scripted turn (G1 harness, batched) -------------------------------------------------

    def run_turn(self, direction: int = 1) -> BatchTurnResult:
        """Run one scripted 90-degree layer turn for ALL worlds (synchronous).

        `separate`: un-weld the layer from the root, weld it to the layer frame at
        the pre-turn pose, servo +90 deg with a fixed step count, hold, measure,
        commit the root welds (only where the servo reached the target and the
        world did not hard-fail) and rewind the unloaded hinge. `halves`: the
        servo motion only; alternate the direction between turns (R/R').

        Returns the per-world metrics; `worlds = res.ok(cfg).all()` is the G1 gate.
        """
        if self.layout == "separate" and direction != 1:
            # The hinge range is [0, 90 deg] and rewinds to 0 after each commit,
            # so a -90 deg sweep is mechanically impossible in this layout.
            raise ValueError("direction=-1 is only supported by the halves layout")
        cfg = self.cfg
        index = self._turn_count
        self._turn_count += 1
        cumulative_before = self._cumulative_rad
        quat_before = logic.quat_about_axis("z", cumulative_before)
        target_rad = HALF_PI if direction == 1 else 0.0

        self._run_phase(cfg.settle_steps)
        if self.layout == "separate":
            self._attach_layer(quat_before)

        lo, hi = (float(v) for v in self._host_model.actuator_ctrlrange[self._actuator_id])
        self._t_ctrl[:, self._actuator_id] = min(max(target_rad, lo), hi)
        self._run_phase(self._servo_steps)
        angles = self._hinge_angles()
        reached = np.abs(angles - target_rad) < cfg.servo_tol_rad
        self._run_phase(cfg.hold_steps)

        result = self._measure(index, direction, target_rad, reached, cumulative_before)

        if self.layout == "separate":
            commit = result.servo_reached & ~result.failed(cfg)
            if commit.any():
                quat_after = logic.quat_about_axis("z", cumulative_before + direction * HALF_PI)
                self._commit_layer(quat_after, commit)
            # Rewind the unloaded hinge for the next turn (fixed steps; the CPU
            # protocol rewinds with a tolerance loop instead).
            self._t_ctrl[:, self._actuator_id] = 0.0
            self._run_phase(self._rewind_steps)
        self._cumulative_rad = logic.normalize_angle(cumulative_before + direction * HALF_PI)
        return result

    def _weld_relpose_rows(
        self, weld_ids: np.ndarray, names: list[str], quat: np.ndarray
    ) -> torch.Tensor:
        """`(k, 12)` eq_data rows with relpose pos/quat set from the rotated nominal pose.

        `weld_ids` and `names` are aligned (a weld per cubelet). Keeps the anchor
        and torquescale from the construction snapshot (MJCF torquescale defaults
        to 1.0 and must be preserved). Layout: `[anchor(3), pos(3), quat(4, wxyz),
        torquescale, marker]`, identical to CPU MuJoCo's weld eq_data.
        """
        nominal = logic.nominal_positions(self.cfg.pitch)
        rows = self._eq_data_init[weld_ids].copy()  # (k, 12) float32
        for row, name in zip(rows, names):
            row[3:6] = logic.quat_rotate(quat, nominal[name])
            row[6:10] = quat
        return torch.as_tensor(rows, dtype=torch.float32, device=self._torch_device)

    def _attach_layer(self, quat_before: np.ndarray) -> None:
        """Weld the layer cubelets to the layer frame at their PRE-turn pose."""
        idx_layer = torch.as_tensor(self._layer_weld_layer_ids, device=self._torch_device)
        idx_root_layer = torch.as_tensor(self._root_layer_ids, device=self._torch_device)
        rows = self._weld_relpose_rows(self._layer_weld_layer_ids, self._layer_names, quat_before)
        self._t_eq_data[:, idx_layer, :] = rows  # broadcasts over the shared or batched dim
        self._t_eq_active[:, idx_layer] = True
        self._t_eq_active[:, idx_root_layer] = False

    def _commit_layer(self, quat_after: np.ndarray, commit_mask: np.ndarray) -> None:
        """Freeze the layer at its post-turn pose via the root welds (committed worlds only)."""
        idx_layer = torch.as_tensor(self._layer_weld_layer_ids, device=self._torch_device)
        idx_root_layer = torch.as_tensor(self._root_layer_ids, device=self._torch_device)
        mask = torch.as_tensor(commit_mask, device=self._torch_device)
        rows = self._weld_relpose_rows(self._root_layer_ids, self._layer_names, quat_after)
        # Shared eq_data: one row for all worlds (they are in sync by design);
        # batched eq_data: the same values written per world (the RL-stage form).
        self._t_eq_data[:, idx_root_layer, :] = rows
        # World indices (n_sel,) x weld indices (4,) as an (n_sel, 1) x (4,) outer
        # selection: only the committed worlds re-engage their root welds.
        world_idx = mask.nonzero(as_tuple=True)[0].unsqueeze(-1)
        self._t_eq_active[world_idx, idx_root_layer] = True
        self._t_eq_active[world_idx, idx_layer] = False

    def _measure(
        self,
        index: int,
        direction: int,
        target_rad: float,
        reached: np.ndarray,
        cumulative_before: float,
    ) -> BatchTurnResult:
        """Per-world metrics after the hold phase (downloads small arrays once)."""
        geom_xpos = (
            self._t_geom_xpos.detach().cpu().numpy()[:, self._geom_ids, :].astype(np.float64)
        )
        geom_xmat = (
            self._t_geom_xmat.detach().cpu().numpy()[:, self._geom_ids, :, :].astype(np.float64)
        )
        root_pos = self._t_xpos.detach().cpu().numpy()[:, self._root_body, :].astype(np.float64)
        root_mat = self._t_xmat.detach().cpu().numpy()[:, self._root_body, :, :].astype(np.float64)
        qpos = self._t_qpos.detach().cpu().numpy().astype(np.float64)
        qvel = self._t_qvel.detach().cpu().numpy().astype(np.float64)

        # Cube-root frame (the free root counter-rotates under the servo reaction).
        delta = geom_xpos - root_pos[:, None, :]
        pos_root = np.einsum("nji,ngj->ngi", root_mat, delta)
        mat_root = np.einsum("nji,ngjk->ngik", root_mat, geom_xmat)

        expected_pos, expected_quats = expected_turn_poses(
            cumulative_before, direction, self.cfg.pitch
        )
        finite = np.isfinite(qpos).all(axis=-1) & np.isfinite(qvel).all(axis=-1)
        return BatchTurnResult(
            index=index,
            direction=direction,
            drift_mm=drift_mm_np(pos_root, expected_pos),
            angle_err_deg=angle_error_deg_np(qpos[:, self._hinge_qposadr], target_rad),
            orient_err_deg=orient_err_deg_np(mat_root, expected_quats),
            finite=finite,
            servo_reached=reached,
            servo_steps=self._servo_steps,
            angle_deg=np.degrees(qpos[:, self._hinge_qposadr]),
        )
