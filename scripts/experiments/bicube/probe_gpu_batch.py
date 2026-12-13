"""A0 probe: batched GPU path (`mujoco_warp`) for the full bicube scenes.

PLAN.md step 4, A0: the skill-level learning stage needs a batched simulator (the
verified single-world CPU harness runs ~1 episode/s, which cannot train IPPO on the
planned grid). This probe answers the three A0 questions with pod measurements:

1. **Can the full scenes be compiled and stepped in ONE batched `mujoco_warp`
   model?** Scenes: the committed `assets/scene2.xml` (E0: two arms + table + stand
   + cube), the E1 unified scene generated on the fly from `E1Config()` (no stand,
   cube lying on the table -- the learning-stage scene), and the cube-only
   `assets/cube2_separate.xml` (the asset of the already-verified G1 GPU backend,
   as a scaling reference).
2. **Throughput scaling** for nworld = 16/32/64/128/256: batched physics steps/s,
   world physics steps/s, control ticks/s and E1 episodes/hour, plus GPU memory and
   the one-off build/JIT/CUDA-graph costs. Both the CUDA-graph replay path (what a
   training loop uses) and the eager Python-loop path are measured.
3. **Scene-element compatibility**: meshes, the switchable per-world equality welds
   (`root_weld_*` / `layer_weld_*`, the mechanism of the physical layer turn),
   the gripper mimic `joint` equalities, position actuators, contact forces, and
   sensors. The per-world weld switch + a batched 90 deg layer turn are exercised
   directly (even worlds turned, odd worlds held) because that is the A0 risk: if
   the welds could not be switched per world in batch, the layer turn would have to
   move to an analytic model.

Everything here runs on the GPU pod only (user rule: no local runs). Run it from
the pod checkout root with the isolated GPU venv, e.g.:

    scripts/ops/pod_run.sh --dir /workspace/impl-gpubatch --no-push \
        --python /workspace/gpu-venv/bin/python \
        --script scripts/experiments/bicube/probe_gpu_batch.py -- \
        --scenes committed e1 --worlds 16 32 64 128 256 --steps 200 \
        --out /workspace/gpu-batch-probe/probe_gpu_batch.json

Definitions used in the JSON and the printed table:

* ``sim_steps_per_s`` -- batched ``mujoco_warp.step`` calls per second (one call
  advances all worlds one physics step);
* ``env_steps_per_s`` -- world physics steps per second = ``sim_steps_per_s * nworld``;
* ``control_steps_per_s`` -- RL control ticks per second = ``env_steps_per_s /
  substeps`` where ``substeps = control_dt / timestep`` (5 for the bicube scene,
  ``control_dt = 0.01 s``, ``timestep = 0.002 s``);
* ``e1_episodes_per_hour`` -- ``control_steps_per_s`` divided by the E1 episode
  length in control ticks (the sum of the ``dur_*_s`` phase durations / control_dt).

The scene MJCF is compiled by the host ``mujoco`` (CPU, model loading only -- no
CPU simulation is used for the physics: every stepped state lives in the warp
model/data on the GPU). The host ``mj_forward`` in the constructor only provides
sane ``nefc``/contact counters for ``put_data``, exactly like the verified
``callosum/experiments/bicube/env_gpu.BiCubeBatchGPU``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import time
import uuid
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_config import build_scene_xml_text
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import default_scene_path

DEFAULT_WORLDS: tuple[int, ...] = (16, 32, 64, 128, 256)
SCENES: tuple[str, ...] = ("committed", "e1", "cube")
CUBE_ASSET = "cube2_separate.xml"

PITCH = BiCubeConfig().pitch
CUBELETS = logic.cubelet_names()
NOMINAL = logic.nominal_positions(PITCH)
LAYER_CUBELETS = tuple(logic.layer_cubelets(NOMINAL, "z", +1))
QUAT_TURN = logic.quat_about_axis("z", 0.5 * np.pi)
HALF_PI = 0.5 * np.pi

# Per-world constraint/contact capacity passed to `mujoco_warp.put_data`. The
# library default is derived from the host state and can be too small once the
# scene develops contacts during a rollout (it then silently pads/drops rows and
# prints `nefc overflow`); the full scene needs ~50 equality rows + dof friction/
# limit rows + a few contacts, so 512 rows and 128 contacts leave a wide headroom.
DEFAULT_NJMAX = 512
DEFAULT_NCONMAX = 128
_LIMITS: dict[str, int] = {"njmax": DEFAULT_NJMAX, "nconmax": DEFAULT_NCONMAX}
# GPU memory used after the interpreter imports/CUDA context but before any scene
# build; per-scene footprints in the report are deltas against it.
_MEM_BASELINE_MB = 0.0


# --- scene descriptions -------------------------------------------------------------------


@dataclass(frozen=True)
class SceneSpec:
    """One benchmarked scene: its MJCF path and the reset pose of the cube."""

    name: str
    xml_path: pathlib.Path
    cube_center: tuple[float, float, float]
    cube_quat: np.ndarray
    description: str


def _scene_specs(names: list[str]) -> contextlib.AbstractContextManager[list[SceneSpec]]:
    """Yield the requested scene specs; deletes the generated E1 MJCF on exit."""
    specs: list[SceneSpec] = []
    created: list[pathlib.Path] = []
    for name in names:
        if name == "committed":
            specs.append(
                SceneSpec(
                    name,
                    default_scene_path(),
                    (0.0, 0.0, Scene2Config().stand_top_z + PITCH),
                    np.array(logic.quat_identity(), dtype=np.float64),
                    "committed E0 scene: two arms + table + stand + cube",
                )
            )
        elif name == "e1":
            # The E1 scene only exists as a generated configuration (no committed
            # asset); it must be written next to the assets because the MJCF resolves
            # the arm meshes through a relative `compiler meshdir`.
            cfg = E1Config()
            path = default_scene_path().with_name(f"scene2_a0probe_{uuid.uuid4().hex[:8]}.xml")
            path.write_text(build_scene_xml_text(cfg))
            created.append(path)
            quat = logic.quat_multiply(
                logic.quat_about_axis("z", 0.0),
                logic.quat_about_axis("x", cfg.cube_lay_tilt_rad),
            )
            specs.append(
                SceneSpec(
                    name,
                    path,
                    (0.0, 0.0, cfg.table_cube_center_z),
                    quat,
                    "E1 unified scene: two arms + table + cube lying on it (no stand)",
                )
            )
        elif name == "cube":
            specs.append(
                SceneSpec(
                    name,
                    default_scene_path().with_name(CUBE_ASSET),
                    (0.0, 0.0, 0.0),
                    np.array(logic.quat_identity(), dtype=np.float64),
                    "cube-only G1 asset (gravity off): scaling reference",
                )
            )
        else:  # pragma: no cover - guarded by argparse choices
            raise ValueError(f"unknown scene {name!r}")
    return _scene_specs_ctx(specs, created)


@contextlib.contextmanager
def _scene_specs_ctx(specs: list[SceneSpec], created: list[pathlib.Path]) -> Any:
    """Context manager wrapper that always removes the generated scene files."""
    try:
        yield specs
    finally:
        for path in created:
            path.unlink(missing_ok=True)


# --- environment helpers ------------------------------------------------------------------


def _import_stack() -> tuple[Any, Any, Any, Any]:
    """Import the GPU stack lazily (the module must import without warp/mujoco)."""
    import mujoco
    import mujoco_warp
    import torch
    import warp as wp

    return mujoco, mujoco_warp, torch, wp


_WARP_READY = False


def _init_warp(wp: Any, device: str) -> None:
    """Initialise warp and select the compute device exactly once per process."""
    global _WARP_READY
    if not _WARP_READY:
        wp.init()
        _WARP_READY = True
    if device == "cuda":
        device = "cuda:0"
    wp.set_device(device)


def _substeps(timestep: float) -> int:
    """Physics substeps per control tick of the bicube scenes."""
    return max(1, round(Scene2Config().control_dt / timestep))


def e1_episode_ticks() -> int:
    """Number of control ticks of one E1 episode (sum of the phase durations)."""
    cfg = E1Config()
    durations = [
        getattr(cfg, name) for name in dir(cfg) if name.startswith("dur_") and name.endswith("_s")
    ]
    ticks = sum(max(1, round(float(d) / Scene2Config().control_dt)) for d in durations)
    return int(ticks)


def _mem_used_mb(torch: Any) -> float:
    """GPU memory currently used (MiB), via the device-level free-memory counter."""
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024.0 * 1024.0)


def _capture_mem_baseline() -> float:
    """Record the pre-build GPU memory baseline used for the per-scene footprints."""
    global _MEM_BASELINE_MB
    _, _, torch, _ = _import_stack()
    torch.cuda.synchronize()
    _MEM_BASELINE_MB = _mem_used_mb(torch)
    return _MEM_BASELINE_MB


def _fmt(value: float, digits: int = 1) -> str:
    """Compact number formatting for the printed table."""
    if value == 0.0:
        return "0"
    if abs(value) >= 1000.0:
        return f"{value:.0f}"
    if abs(value) >= 1.0:
        return f"{value:.{digits}f}"
    return f"{value:.3g}"


def _warp_scalar(value: Any) -> int:
    """Read a scalar (or one-element) warp/array value as an int."""
    if hasattr(value, "numpy"):
        return int(np.asarray(value.numpy()).reshape(-1)[0])
    return int(value)


def _contact_type_values(mujoco: Any) -> tuple[int, ...]:
    """`mjtConstraint` values used by the contact constraint rows."""
    enum = getattr(mujoco, "mjtConstraint", None)
    if enum is None:  # pragma: no cover - older bindings only
        return (0, 1, 2)
    names = (
        "mjCNSTR_CONTACT_FRICTIONLESS",
        "mjCNSTR_CONTACT_PYRAMIDAL",
        "mjCNSTR_CONTACT_ELLIPTIC",
    )
    values = [int(getattr(enum, name)) for name in names if hasattr(enum, name)]
    return tuple(values) if values else (0, 1, 2)


# --- batched scene ------------------------------------------------------------------------


class BatchScene:
    """One `mujoco_warp` Model/Data pair holding ``nworld`` copies of one scene.

    Host-side mutations go through zero-copy torch views of the warp arrays; the
    physics step is replayed from a captured CUDA graph when available (the
    training-loop configuration). Not an RL environment: it exposes the raw reset /
    step / state primitives the A0 probe needs.
    """

    def __init__(
        self,
        spec: SceneSpec,
        num_envs: int,
        device: str = "cuda",
        batch_eq_data: bool = False,
        use_cuda_graph: bool = True,
        nconmax: int | None = None,
        njmax: int | None = None,
    ) -> None:
        """Load the scene, build the batched warp model/data pair, capture the step."""
        nconmax = _LIMITS["nconmax"] if nconmax is None else int(nconmax)
        njmax = _LIMITS["njmax"] if njmax is None else int(njmax)
        self.nconmax = nconmax
        self.njmax = njmax
        self.spec = spec
        self.num_envs = int(num_envs)
        self.device = device
        self.batch_eq_data = bool(batch_eq_data)
        self.use_cuda_graph = bool(use_cuda_graph)
        mujoco, mujoco_warp, torch, wp = _import_stack()
        self._mujoco = mujoco
        self._mw = mujoco_warp
        self._torch = torch
        self._wp = wp
        _init_warp(wp, device)
        self._torch_device = torch.device(device)
        self._software = {
            "mujoco": mujoco.__version__,
            "mujoco_warp": getattr(mujoco_warp, "__version__", "unknown"),
            "warp": wp.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        self._mem_before_mb = _mem_used_mb(torch)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            host_model = mujoco.MjModel.from_xml_path(str(spec.xml_path))
        self.host_model = host_model
        self._warnings = [str(w.message) for w in caught]
        timings["load_s"] = time.perf_counter() - t0
        self._ids()
        self._eq_data_snapshot = np.array(host_model.eq_data, dtype=np.float32, copy=True)
        self._eq_active_snapshot = np.array(host_model.eq_active0, dtype=bool, copy=True)
        self._initial_qpos = self._compute_initial_qpos()
        self._initial_ctrl = self._compute_initial_ctrl()

        # Host data only sizes the warp allocations and provides the reset counters
        # (no CPU physics is used: every stepped state lives on the GPU).
        host_data = mujoco.MjData(host_model)
        host_data.qpos[:] = self._initial_qpos
        mujoco.mj_forward(host_model, host_data)

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            batch_sizes = {"eq_data": self.num_envs} if self.batch_eq_data else None
            self.model = mujoco_warp.put_model(host_model, batch_sizes=batch_sizes)
        self._warnings += [str(w.message) for w in caught]
        timings["put_model_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.data = mujoco_warp.put_data(
                host_model, host_data, nworld=self.num_envs, nconmax=nconmax, njmax=njmax
            )
        self._warnings += [str(w.message) for w in caught]
        timings["put_data_s"] = time.perf_counter() - t0
        self._mem_after_build_mb = _mem_used_mb(torch)
        self.timings = timings

        self._make_views()
        self.reset()
        self._graph = None
        self._capture_error: str | None = None
        t0 = time.perf_counter()
        self._step_eager()  # first call compiles the warp kernels of this scene
        wp.synchronize()
        timings["first_step_s"] = time.perf_counter() - t0
        if self.use_cuda_graph:
            if wp.get_device().is_cuda:
                t0 = time.perf_counter()
                try:
                    with wp.ScopedCapture() as capture:
                        self._step_eager()
                    self._graph = capture.graph
                except Exception as exc:  # noqa: BLE001 - report, do not hide
                    self._capture_error = f"{type(exc).__name__}: {exc}"
                timings["capture_s"] = time.perf_counter() - t0
            else:
                self._capture_error = "warp device is not CUDA"
        self.reset()

    # -- construction helpers ----------------------------------------------------------

    def _make_views(self) -> None:
        """Create the zero-copy torch views used by the probe."""
        wp = self._wp
        d = self.data
        self.t_qpos = wp.to_torch(d.qpos)
        self.t_qvel = wp.to_torch(d.qvel)
        self.t_ctrl = wp.to_torch(d.ctrl)
        self.t_warmstart = wp.to_torch(d.qacc_warmstart)
        self.t_eq_active = wp.to_torch(d.eq_active)
        self.t_eq_data = wp.to_torch(self.model.eq_data)
        self.t_time = wp.to_torch(d.time)
        self.t_ne = wp.to_torch(d.ne)
        self.t_nefc = wp.to_torch(d.nefc)
        self.t_xpos = wp.to_torch(d.xpos)
        self.t_xmat = wp.to_torch(d.xmat)
        self.t_geom_xpos = wp.to_torch(d.geom_xpos)
        self.t_qacc = wp.to_torch(d.qacc)
        self.t_efc_type = wp.to_torch(d.efc.type)
        self.t_efc_force = wp.to_torch(d.efc.force)
        if hasattr(d, "overflow"):
            self.t_overflow = wp.to_torch(d.overflow)

    def _ids(self) -> None:
        """Resolve the ids the probe needs (body/joint/actuator/equality/geom)."""
        mujoco = self._mujoco
        m = self.host_model

        def oid(kind: Any, name: str) -> int:
            return int(mujoco.mj_name2id(m, kind, name))

        self._root_body = oid(mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
        self._hinge_joint = oid(mujoco.mjtObj.mjOBJ_JOINT, logic.LAYER_HINGE)
        self._servo_act = oid(mujoco.mjtObj.mjOBJ_ACTUATOR, logic.LAYER_SERVO)
        self._cubelet_geoms = [oid(mujoco.mjtObj.mjOBJ_GEOM, logic.geom_name(n)) for n in CUBELETS]
        self._layer_welds = [
            oid(mujoco.mjtObj.mjOBJ_EQUALITY, logic.layer_weld_name(n)) for n in LAYER_CUBELETS
        ]
        self._root_layer_welds = [
            oid(mujoco.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(n)) for n in LAYER_CUBELETS
        ]
        self._eq_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i) for i in range(m.neq)
        ]

    def _compute_initial_qpos(self) -> np.ndarray:
        """Reference reset state: cube at the scene's canonical pose, arms at qpos0."""
        mujoco = self._mujoco
        m = self.host_model
        qpos = np.array(m.qpos0, dtype=np.float64, copy=True)
        center = np.asarray(self.spec.cube_center, dtype=np.float64)
        quat = np.asarray(self.spec.cube_quat, dtype=np.float64)
        root_jnt = int(
            m.body_jntadr[int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY))]
        )
        adr = int(m.jnt_qposadr[root_jnt])
        qpos[adr : adr + 3] = center
        qpos[adr + 3 : adr + 7] = quat
        for name in CUBELETS:
            body = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name))
            adr = int(m.jnt_qposadr[int(m.body_jntadr[body])])
            qpos[adr : adr + 3] = center + logic.quat_rotate(quat, NOMINAL[name])
            qpos[adr + 3 : adr + 7] = quat
        # Gripper jaws open (the env's reset pose) when the scene has the arms.
        open_q = float(Scene2Config().gripper_open_q)
        for side in ("left", "right"):
            for suffix, sign in (("right_clamp", 1.0), ("left_clamp", -1.0)):
                jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{suffix}"))
                if jid >= 0:
                    qpos[int(m.jnt_qposadr[jid])] = sign * open_q
        return qpos

    def _compute_initial_ctrl(self) -> np.ndarray:
        """Hold ctrl: every position servo targets its reset joint angle, clipped."""
        m = self.host_model
        ctrl = np.zeros(m.nu, dtype=np.float64)
        for i in range(m.nu):
            if int(m.actuator_trntype[i]) != int(self._mujoco.mjtTrn.mjTRN_JOINT):
                continue
            jid = int(m.actuator_trnid[i, 0])
            target = self._initial_qpos[int(m.jnt_qposadr[jid])]
            lo, hi = (float(v) for v in m.actuator_ctrlrange[i])
            ctrl[i] = min(max(target, lo), hi)
        return ctrl

    # -- state access ------------------------------------------------------------------

    @property
    def nworld(self) -> int:
        """Number of batched worlds."""
        return self.num_envs

    @property
    def graph_active(self) -> bool:
        """Whether the step is replayed from a captured CUDA graph."""
        return self._graph is not None

    def sync(self) -> None:
        """Block until the warp device finished all queued work."""
        self._wp.synchronize()

    def step(self) -> None:
        """Advance all worlds by one physics step (graph replay or eager launch)."""
        if self._graph is not None:
            self._wp.capture_launch(self._graph)
        else:
            self._step_eager()

    def _step_eager(self) -> None:
        """One eager `mujoco_warp.step` (also the CUDA-graph capture body)."""
        self._mw.step(self.model, self.data)

    def run(self, steps: int) -> None:
        """Advance all worlds by ``steps`` physics steps."""
        for _ in range(int(steps)):
            self.step()

    def forward(self) -> None:
        """Constraint/kinematics forward pass without time advance (for probes)."""
        self._mw.forward(self.model, self.data)

    def reset(self) -> None:
        """Restore the reference reset state (qpos, qvel, ctrl, eq_active, eq_data)."""
        torch = self._torch
        dev = self._torch_device
        n = self.num_envs
        self.t_qpos.copy_(
            torch.as_tensor(self._initial_qpos, dtype=torch.float32, device=dev)[None]
        )
        self.t_qvel.zero_()
        self.t_warmstart.zero_()  # a leftover solver warmstart breaks run-to-run replay
        self.t_time.zero_()
        self.t_ctrl.copy_(
            torch.as_tensor(self._initial_ctrl, dtype=torch.float32, device=dev)[None]
        )
        self.t_eq_active.copy_(
            torch.as_tensor(self._eq_active_snapshot, device=dev)[None].expand(n, -1).clone()
        )
        eq_data = torch.as_tensor(self._eq_data_snapshot, dtype=torch.float32, device=dev)
        if self.batch_eq_data:
            self.t_eq_data.copy_(eq_data[None].expand(n, -1, -1).clone())
        else:
            self.t_eq_data.copy_(eq_data)
        self.sync()

    def read(self, name: str) -> np.ndarray:
        """Download one per-world state array (numpy, float64 or matching dtype)."""
        view = getattr(self, f"t_{name}", None)
        if view is None:  # pragma: no cover - defensive
            raise AttributeError(f"no torch view for data field {name!r}")
        return view.detach().cpu().numpy().copy()

    def eq_names(self) -> list[str]:
        """Names of the model equalities (welds + gripper mimic joints)."""
        return list(self._eq_names)

    def diagnostics(self) -> dict[str, Any]:
        """Static facts of the batched build (versions, model dims, limits)."""
        m = self.host_model
        wp = self._wp
        dev = wp.get_device()
        return {
            "scene": self.spec.name,
            "xml": str(self.spec.xml_path.name),
            "description": self.spec.description,
            "nworld": self.num_envs,
            "device": f"{dev.name} (is_cuda={dev.is_cuda})",
            "versions": self._software,
            "model": {
                "nq": int(m.nq),
                "nv": int(m.nv),
                "nbody": int(m.nbody),
                "ngeom": int(m.ngeom),
                "nmesh": int(m.nmesh),
                "neq": int(m.neq),
                "nu": int(m.nu),
                "nsensor": int(m.nsensor),
                "nfree": int((m.jnt_type == 0).sum()),
                "timestep": float(m.opt.timestep),
                "gravity": [float(v) for v in m.opt.gravity],
            },
            "warp_arrays": {
                "eq_active": list(self.t_eq_active.shape),
                "eq_data": list(self.t_eq_data.shape),
                "requested_njmax": self.njmax,
                "requested_nconmax": self.nconmax,
                "njmax": _warp_scalar(self.data.njmax),
                "naconmax": _warp_scalar(self.data.naconmax),
                "naccdmax": _warp_scalar(self.data.naccdmax),
            },
            "cuda_graph": {
                "active": self.graph_active,
                "error": self._capture_error,
            },
            "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
            "memory_mb": {
                "used_before_build": round(self._mem_before_mb, 1),
                "build_delta": round(self._mem_after_build_mb - self._mem_before_mb, 1),
                "used_after_build": round(self._mem_after_build_mb, 1),
                "baseline": round(_MEM_BASELINE_MB, 1),
                "footprint": round(max(0.0, self._mem_after_build_mb - _MEM_BASELINE_MB), 1),
            },
            "warnings": self._warnings,
        }

    # -- measurements ------------------------------------------------------------------

    def memory_mb(self) -> float:
        """Current GPU memory used (MiB); the delta after a build is its footprint."""
        return _mem_used_mb(self._torch)

    def hinge_angles(self) -> np.ndarray:
        """Per-world layer hinge angle (rad)."""
        m = self.host_model
        return self.read("qpos")[:, int(m.jnt_qposadr[self._hinge_joint])]

    def cubelet_drift_mm(self, turned_worlds: np.ndarray | None = None) -> np.ndarray:
        """Max cubelet deviation (mm) from the expected pose, in each cube-root frame.

        ``turned_worlds`` (bool, (nworld,)) selects worlds whose +z layer has been
        turned 90 deg, so the expected layer pose is the rotated nominal pose there.
        """
        mujoco, torch = self._mujoco, self._torch
        _ = mujoco, torch  # no host simulation is used; kept for symmetry with readers
        n = self.num_envs
        if turned_worlds is None:
            turned_worlds = np.zeros(n, dtype=bool)
        turned_worlds = np.asarray(turned_worlds, dtype=bool)
        geo_pos = self.read("geom_xpos")[:, self._cubelet_geoms, :].astype(np.float64)
        root_pos = self.read("xpos")[:, self._root_body, :].astype(np.float64)
        root_mat = self.read("xmat")[:, self._root_body, :, :].astype(np.float64)
        delta = geo_pos - root_pos[:, None, :]
        pos_root = np.einsum("nji,ngj->ngi", root_mat, delta)
        expected = np.empty((n, len(CUBELETS), 3), dtype=np.float64)
        layer_set = set(LAYER_CUBELETS)
        for w in range(n):
            for g, name in enumerate(CUBELETS):
                base = NOMINAL[name]
                if turned_worlds[w] and name in layer_set:
                    base = logic.quat_rotate(QUAT_TURN, base)
                expected[w, g] = base
        drift = np.linalg.norm(pos_root - expected, axis=-1).max(axis=-1)
        return 1000.0 * drift

    def constraint_rows(self) -> dict[str, np.ndarray]:
        """Per-world constraint counters and the contact-row force summary."""
        nefc = self.read("nefc").astype(np.int64)
        ne = self.read("ne").astype(np.int64)
        efc_type = self.read("efc_type").astype(np.int64)
        efc_force = self.read("efc_force").astype(np.float64)
        contact_types = _contact_type_values(self._mujoco)
        nworld = self.nworld
        contact_rows = np.zeros(nworld, dtype=np.int64)
        max_force = np.zeros(nworld, dtype=np.float64)
        sum_force = np.zeros(nworld, dtype=np.float64)
        type_hist: dict[int, int] = {}
        for w in range(nworld):
            rows = min(int(nefc[w]), efc_type.shape[1])
            types = efc_type[w, :rows]
            forces = efc_force[w, :rows]
            for t in types:
                type_hist[int(t)] = type_hist.get(int(t), 0) + 1
            contact = np.isin(types, contact_types)
            contact_rows[w] = int(contact.sum())
            if contact_rows[w]:
                max_force[w] = float(np.abs(forces[contact]).max())
                sum_force[w] = float(np.abs(forces[contact]).sum())
        return {
            "ne": ne,
            "nefc": nefc,
            "contact_rows": contact_rows,
            "max_abs_force": max_force,
            "sum_abs_force": sum_force,
            "type_histogram": type_hist,
        }


# --- compatibility checks -----------------------------------------------------------------


def check_weld_toggle(scene: BatchScene) -> dict[str, Any]:
    """Per-world equality toggling: ne/nefc change for one world only."""
    scene.reset()
    scene.forward()
    scene.sync()
    base_ne = scene.read("ne")
    base_nefc = scene.read("nefc")
    base_eq_active = scene.read("eq_active")
    scene.t_eq_active[0, :] = False
    scene.sync()
    scene.forward()
    scene.sync()
    off_ne = scene.read("ne")
    off_nefc = scene.read("nefc")
    scene.reset()
    nworld_isolated = bool(off_ne[0] == 0 and np.array_equal(off_ne[1:], base_ne[1:]))
    # ... and the layer welds can be re-attached per world (even worlds only).
    world_even = np.nonzero(np.arange(scene.nworld) % 2 == 0)[0]
    layer_ids = np.asarray(scene._layer_welds, dtype=np.int64)
    root_ids = np.asarray(scene._root_layer_welds, dtype=np.int64)
    scene.t_eq_active[world_even[:, None], root_ids[None, :]] = False
    scene.t_eq_active[world_even[:, None], layer_ids[None, :]] = True
    scene.sync()
    scene.forward()
    scene.sync()
    toggled = scene.read("eq_active")
    readback_ok = bool(toggled[world_even][:, layer_ids].all())
    scene.reset()
    return {
        "baseline_ne": [int(v) for v in base_ne],
        "baseline_nefc": [int(v) for v in base_nefc],
        "world0_all_off_ne": [int(v) for v in off_ne],
        "world0_all_off_nefc": [int(v) for v in off_nefc],
        "base_eq_active_sum": int(base_eq_active.sum()),
        "per_world_isolated": nworld_isolated,
        "layer_weld_readback_ok": readback_ok,
        "pass": bool(nworld_isolated and readback_ok),
    }


def check_eq_data_per_world(spec: SceneSpec, device: str, nworld: int = 4) -> dict[str, Any]:
    """Runtime `eq_data` (weld relpose) updates are per-world only with `batch_eq_data`."""
    batched = BatchScene(spec, nworld, device, batch_eq_data=True, use_cuda_graph=False)
    shared = BatchScene(spec, nworld, device, batch_eq_data=False, use_cuda_graph=False)
    eq_id = int(batched._root_layer_welds[0])
    offsets = np.arange(nworld, dtype=np.float32) * 0.002
    result: dict[str, Any] = {
        "eq_data_shape_batched": list(batched.t_eq_data.shape),
        "eq_data_shape_shared": list(shared.t_eq_data.shape),
    }
    for tag, scene in (("batched", batched), ("shared", shared)):
        scene.reset()
        scene.forward()
        scene.sync()
        qacc_before = scene.read("qacc").astype(np.float64)
        baseline_spread = float(np.abs(qacc_before - qacc_before[0]).max())
        if scene.batch_eq_data:
            scene.t_eq_data[:, eq_id, 3] += scene._torch.as_tensor(
                offsets, device=scene._torch_device
            )
        else:
            scene.t_eq_data[0, eq_id, 3] += float(offsets[-1])
        scene.sync()
        scene.forward()
        scene.sync()
        qacc_after = scene.read("qacc").astype(np.float64)
        world_spread = float(np.abs(qacc_after - qacc_after[0]).max())
        state_change = float(np.abs(qacc_after - qacc_before).max())
        result[f"{tag}_qacc_baseline_spread"] = baseline_spread
        result[f"{tag}_qacc_world_spread"] = world_spread
        result[f"{tag}_qacc_state_change"] = state_change
        scene.reset()
    result["per_world_effective"] = bool(
        result["batched_qacc_world_spread"]
        > max(1e-3, 10.0 * result["batched_qacc_baseline_spread"])
    )
    # A shared eq_data row can never differentiate the worlds: its spread stays at
    # the run-to-run float noise floor (a fraction of the batched effect).
    result["shared_is_shared"] = bool(
        result["shared_qacc_world_spread"]
        < max(1e-4, 1e-3 * max(result["batched_qacc_world_spread"], 1.0))
    )
    result["pass"] = bool(result["per_world_effective"] and result["shared_is_shared"])
    return result


def check_joint_equalities(scene: BatchScene) -> dict[str, Any]:
    """Gripper mimic `joint` equalities (q_left = -q_right) hold in batch."""
    mujoco = scene._mujoco
    m = scene.host_model
    if int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_left_clamp")) < 0:
        return {"skipped": "scene has no arm mimic joints"}
    scene.reset()
    scene.run(100)
    scene.sync()
    qpos = scene.read("qpos")
    sums: list[float] = []
    for side in ("left", "right"):
        jl = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_left_clamp"))
        jr = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_right_clamp"))
        pair = qpos[:, int(m.jnt_qposadr[jl])] + qpos[:, int(m.jnt_qposadr[jr])]
        sums.append(float(np.abs(pair).max()))
    act = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_right_clamp"))
    scene.t_ctrl[:, act] += 0.01
    scene.sync()
    scene.run(100)
    scene.sync()
    qpos2 = scene.read("qpos")
    sums2: list[float] = []
    per_world_move = []
    for side in ("left", "right"):
        jl = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_left_clamp"))
        jr = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_right_clamp"))
        sums2.append(
            float(np.abs(qpos2[:, int(m.jnt_qposadr[jl])] + qpos2[:, int(m.jnt_qposadr[jr])]).max())
        )
        per_world_move.append(
            float(np.abs(qpos2[:, int(m.jnt_qposadr[jl])] - qpos[:, int(m.jnt_qposadr[jl])]).max())
        )
    scene.reset()
    max_coupling_err = max(sums + sums2)
    return {
        "max_abs_q_left_plus_q_right_rad": max_coupling_err,
        "max_jaw_motion_rad": max(per_world_move),
        "pass": bool(max_coupling_err < 1e-3),
    }


def check_actuators(scene: BatchScene) -> dict[str, Any]:
    """Per-world position-servo targets move only their own world."""
    mujoco = scene._mujoco
    m = scene.host_model
    act = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_base_link_to_link1"))
    if act < 0:
        return {"skipped": "scene has no arm actuators"}
    jid = int(m.actuator_trnid[act, 0])
    adr = int(m.jnt_qposadr[jid])
    scene.reset()
    ctrl = scene.read("ctrl")
    even = np.arange(scene.nworld) % 2 == 0
    ctrl[even, act] += 0.15
    scene.t_ctrl.copy_(scene._torch.as_tensor(ctrl, device=scene._torch_device))
    scene.sync()
    scene.run(150)
    scene.sync()
    qpos = scene.read("qpos")[:, adr]
    spread = float(np.abs(qpos[even].mean() - qpos[~even].mean()))
    finite = bool(np.isfinite(scene.read("qpos")).all())
    scene.reset()
    return {
        "qpos_spread_between_worlds_rad": spread,
        "finite": finite,
        "pass": bool(spread > 0.02 and finite),
    }


def check_contacts(scene: BatchScene, settle_steps: int) -> dict[str, Any]:
    """Contact constraints + forces on the full scene (mesh geoms against table/stand)."""
    scene.reset()
    scene.run(int(settle_steps))
    scene.sync()
    stats = scene.constraint_rows()
    qpos_a = scene.read("qpos")
    scene.run(100)
    scene.sync()
    qpos_b = scene.read("qpos")
    root = scene._root_body
    z_drift_mm = 1000.0 * np.abs(
        scene.read("xpos")[:, root, 2] - np.asarray(scene.spec.cube_center)[2]
    )
    overflow = scene.read("overflow") if hasattr(scene, "t_overflow") else np.zeros(1, np.int32)
    finite = bool(np.isfinite(qpos_b).all())
    scene.reset()
    return {
        "contact_rows_per_world": [int(v) for v in stats["contact_rows"]],
        "ne": [int(v) for v in stats["ne"]],
        "nefc": [int(v) for v in stats["nefc"]],
        "max_abs_constraint_force": float(stats["max_abs_force"].max()),
        "sum_abs_contact_force_per_world": [round(float(v), 3) for v in stats["sum_abs_force"]],
        "constraint_type_histogram": {str(k): int(v) for k, v in stats["type_histogram"].items()},
        "cube_z_drift_mm": [round(float(v), 4) for v in z_drift_mm],
        "constraint_overflow": bool(np.any(overflow)),
        "qpos_motion_norm": float(np.abs(qpos_b - qpos_a).max()),
        "finite": finite,
        "pass": bool(
            finite
            and not np.any(overflow)
            and (stats["contact_rows"].max() > 0 or scene.spec.name == "cube")
        ),
    }


def check_layer_turn(
    spec: SceneSpec,
    device: str,
    nworld: int = 8,
    settle_steps: int = 100,
    servo_steps: int = 600,
) -> dict[str, Any]:
    """Batched physical layer turn: per-world weld switch + servo roll of even worlds.

    Even worlds: the four +z cubelets are un-welded from `cube_root`, welded to the
    (passive) layer frame and the layer servo is commanded +90 deg. Odd worlds keep
    the default root welds and a 0 deg servo target. The check passes when the even
    worlds reach the 90 deg stop, the odd worlds do not move the hinge, the cube
    stays welded together (small drift) and nothing becomes non-finite.
    """
    scene = BatchScene(spec, nworld, device, batch_eq_data=True, use_cuda_graph=True)
    scene.reset()
    scene.run(int(settle_steps))
    scene.sync()
    even = np.arange(nworld) % 2 == 0
    world_even = np.nonzero(even)[0]
    eq_active = scene.read("eq_active")
    layer_ids = np.asarray(scene._layer_welds, dtype=np.int64)
    root_ids = np.asarray(scene._root_layer_welds, dtype=np.int64)
    eq_active[world_even[:, None], layer_ids[None, :]] = True
    eq_active[world_even[:, None], root_ids[None, :]] = False
    scene.t_eq_active.copy_(scene._torch.as_tensor(eq_active, device=scene._torch_device))
    ctrl = scene.read("ctrl")
    ctrl[even, scene._servo_act] = HALF_PI
    scene.t_ctrl.copy_(scene._torch.as_tensor(ctrl, device=scene._torch_device))
    scene.sync()
    scene.run(int(servo_steps))
    scene.sync()
    angles_deg = np.degrees(scene.hinge_angles())
    drift = scene.cubelet_drift_mm(turned_worlds=even)
    stats = scene.constraint_rows()
    finite = bool(np.isfinite(scene.read("qpos")).all())
    even_err = float(np.abs(angles_deg[even] - 90.0).max())
    odd_err = float(np.abs(angles_deg[~even] - 0.0).max())
    # The E1 scene turns its layer with the wrist roll (the layer servo is disabled
    # in `E1CubeEnv`); the servo turn is therefore only meaningful where gravity is
    # aligned with the hinge (committed stand scene) or absent (cube asset).
    result = {
        "scene": spec.name,
        "nworld": nworld,
        "servo_steps": int(servo_steps),
        "hinge_deg_turned_worlds": [round(float(v), 3) for v in angles_deg[even]],
        "hinge_deg_held_worlds": [round(float(v), 3) for v in angles_deg[~even]],
        "turned_hinge_err_deg": round(even_err, 3),
        "held_hinge_err_deg": round(odd_err, 3),
        "cubelet_drift_mm": [round(float(v), 3) for v in drift],
        "contact_rows": [int(v) for v in stats["contact_rows"]],
        "finite": finite,
        "pass": bool(even_err < 5.0 and odd_err < 1.0 and drift.max() < 1.0 and finite),
    }
    scene.reset()
    return result


def check_determinism(scene: BatchScene, steps: int = 100) -> dict[str, Any]:
    """Two identical runs from the same reset replay to float-noise accuracy.

    The repo's GPU gate convention is tolerance-based determinism (see the
    `check_cube2_gpu.py` determinism command): CUDA graphs + float32 kernels may
    reorder a few accumulations between runs, so the gate is a tight tolerance,
    not bitwise equality.
    """
    scene.reset()
    scene.run(int(steps))
    scene.sync()
    first = scene.read("qpos")
    scene.reset()
    scene.run(int(steps))
    scene.sync()
    second = scene.read("qpos")
    max_diff = float(np.abs(first - second).max())
    scene.reset()
    return {
        "bitwise_equal": bool(np.array_equal(first, second)),
        "max_abs_diff": max_diff,
        "tolerance": 1e-6,
        "pass": bool(max_diff < 1e-6),
    }


# --- throughput ---------------------------------------------------------------------------


def measure(scene: BatchScene, steps: int, warmup: int) -> dict[str, float]:
    """Wall-clock throughput of ``steps`` batched physics steps after a warmup."""
    scene.reset()
    scene.run(int(warmup))
    scene.sync()
    t0 = time.perf_counter()
    scene.run(int(steps))
    scene.sync()
    elapsed = time.perf_counter() - t0
    sim_steps_per_s = float(steps) / elapsed
    substeps = _substeps(float(scene.host_model.opt.timestep))
    env_steps_per_s = sim_steps_per_s * scene.nworld
    control_steps_per_s = env_steps_per_s / substeps
    return {
        "elapsed_s": round(elapsed, 6),
        "ms_per_sim_step": round(1000.0 * elapsed / float(steps), 4),
        "sim_steps_per_s": sim_steps_per_s,
        "env_steps_per_s": env_steps_per_s,
        "control_steps_per_s": control_steps_per_s,
        "substeps": substeps,
        "memory_mb": round(scene.memory_mb(), 1),
    }


def sweep(
    spec: SceneSpec,
    worlds: list[int],
    device: str,
    steps: int,
    warmup: int,
    settle_steps: int,
) -> list[dict[str, Any]]:
    """Throughput sweep over nworld for one scene, graph and eager paths."""
    rows: list[dict[str, Any]] = []
    for nworld in worlds:
        print(f"[{spec.name}] build nworld={nworld} (graph) ...", flush=True)
        graph_scene = BatchScene(spec, nworld, device, use_cuda_graph=True)
        graph_scene.reset()
        graph_scene.run(int(settle_steps))
        graph = measure(graph_scene, steps, warmup)
        graph["timings_s"] = {k: round(v, 3) for k, v in graph_scene.timings.items()}
        graph["graph_active"] = graph_scene.graph_active
        graph["build_memory_delta_mb"] = round(
            graph_scene.diagnostics()["memory_mb"]["build_delta"], 1
        )
        graph["nefc_max"] = int(graph_scene.read("nefc").max())
        graph["ncon_overflow"] = (
            bool(graph_scene.read("overflow").any()) if hasattr(graph_scene, "t_overflow") else None
        )
        graph["gpu_used_mb"] = round(graph_scene.memory_mb(), 1)
        diagnostics = graph_scene.diagnostics()
        del graph_scene
        print(f"[{spec.name}] build nworld={nworld} (eager) ...", flush=True)
        eager_scene = BatchScene(spec, nworld, device, use_cuda_graph=False)
        eager_scene.reset()
        eager_scene.run(int(settle_steps))
        eager = measure(eager_scene, steps, warmup)
        eager["graph_active"] = False
        del eager_scene
        rows.append(
            {
                "scene": spec.name,
                "nworld": int(nworld),
                "graph": graph,
                "eager": eager,
                "diagnostics": diagnostics,
            }
        )
        print(
            f"[{spec.name}] nworld={nworld}: graph {_fmt(graph['env_steps_per_s'])} env-steps/s"
            f" ({_fmt(graph['control_steps_per_s'])} control/s), "
            f"eager {_fmt(eager['env_steps_per_s'])} env-steps/s, "
            f"nefc_max {graph['nefc_max']}/{diagnostics['warp_arrays']['njmax']}, "
            f"overflow {graph['ncon_overflow']}, "
            f"gpu {graph['gpu_used_mb']} MB (build +{graph['build_memory_delta_mb']} MB)",
            flush=True,
        )
    return rows


# --- report -------------------------------------------------------------------------------


def _environment(device: str) -> dict[str, Any]:
    """Device/software facts recorded once per run."""
    mujoco, mujoco_warp, torch, wp = _import_stack()
    _init_warp(wp, device)
    dev = wp.get_device()
    props = torch.cuda.get_device_properties(0)
    return {
        "warp_device": {"name": dev.name, "is_cuda": bool(dev.is_cuda)},
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco_warp": getattr(mujoco_warp, "__version__", "unknown"),
            "warp": wp.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "numpy": np.__version__,
        },
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_mb": round(props.total_memory / (1024.0 * 1024.0), 1),
        },
        "cuda_available": bool(torch.cuda.is_available()),
    }


def _print_table(rows: list[dict[str, Any]], episode_ticks: int) -> None:
    """Print the throughput table (graph path; eager in the JSON)."""
    header = (
        f"{'scene':<10} {'N':>4} {'sim_steps/s':>12} {'env_steps/s':>12} "
        f"{'control/s':>12} {'E1 ep/h':>10} {'gpu MB':>8} {'build s':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        graph = row["graph"]
        ep_per_hour = graph["control_steps_per_s"] / episode_ticks * 3600.0
        build = row["diagnostics"]["timings_s"]
        print(
            f"{row['scene']:<10} {row['nworld']:>4} {_fmt(graph['sim_steps_per_s']):>12} "
            f"{_fmt(graph['env_steps_per_s']):>12} {_fmt(graph['control_steps_per_s']):>12} "
            f"{_fmt(ep_per_hour):>10} {graph['gpu_used_mb']:>8} "
            f"{_fmt(build.get('put_model_s', 0.0) + build.get('put_data_s', 0.0)):>8}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the probe CLI."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=["committed", "e1"])
    parser.add_argument("--worlds", nargs="+", type=int, default=list(DEFAULT_WORLDS))
    parser.add_argument("--device", default="cuda", help="warp device: cuda, cuda:N or cpu")
    parser.add_argument("--steps", type=int, default=200, help="timed steps per nworld")
    parser.add_argument("--warmup", type=int, default=50, help="warmup steps (not timed)")
    parser.add_argument("--settle-steps", type=int, default=100)
    parser.add_argument("--servo-steps", type=int, default=600)
    parser.add_argument("--check-worlds", type=int, default=8, help="nworld of the checks")
    parser.add_argument("--no-checks", action="store_true", help="skip the compatibility checks")
    parser.add_argument("--nconmax", type=int, default=DEFAULT_NCONMAX)
    parser.add_argument("--njmax", type=int, default=DEFAULT_NJMAX)
    parser.add_argument("--out", type=pathlib.Path, default=None, help="JSON report path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the sweep + compatibility checks and write/print the report."""
    args = parse_args(argv)
    if args.worlds == []:
        raise SystemExit("--worlds must not be empty")
    _LIMITS["nconmax"] = int(args.nconmax)
    _LIMITS["njmax"] = int(args.njmax)
    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": _environment(args.device),
        "episode": {"control_ticks": e1_episode_ticks()},
        "scenes": {},
        "throughput": [],
        "checks": {},
    }
    print(f"environment: {json.dumps(report['environment'], sort_keys=True)}", flush=True)
    _capture_mem_baseline()
    print(f"E1 episode: {report['episode']['control_ticks']} control ticks", flush=True)

    with _scene_specs(list(args.scenes)) as specs:
        for spec in specs:
            print(f"=== scene {spec.name}: {spec.description} ===", flush=True)
            scene = BatchScene(spec, 1, args.device, use_cuda_graph=False)
            report["scenes"][spec.name] = scene.diagnostics()
            print(
                f"model: {json.dumps(scene.diagnostics()['model'], sort_keys=True)}",
                flush=True,
            )
            print(f"warnings: {scene.diagnostics()['warnings']}", flush=True)
            del scene

        if not args.no_checks:
            committed = next((spec for spec in specs if spec.name == "committed"), specs[0])
            print("=== compatibility checks ===", flush=True)
            checks: dict[str, Any] = {}
            check_scene = BatchScene(committed, args.check_worlds, args.device, use_cuda_graph=True)
            checks["eq_names"] = check_scene.eq_names()
            checks["eq_active_shape"] = list(check_scene.t_eq_active.shape)
            checks["weld_toggle"] = check_weld_toggle(check_scene)
            checks["joint_equalities"] = check_joint_equalities(check_scene)
            checks["actuators"] = check_actuators(check_scene)
            checks["contacts"] = check_contacts(check_scene, args.settle_steps)
            checks["determinism"] = check_determinism(check_scene)
            del check_scene
            checks["eq_data_per_world"] = check_eq_data_per_world(committed, args.device)
            for name, turns in (("committed", True), ("cube", True), ("e1", False)):
                if any(spec.name == name for spec in specs) and turns:
                    turn = check_layer_turn(
                        next(spec for spec in specs if spec.name == name),
                        args.device,
                        nworld=args.check_worlds,
                        settle_steps=args.settle_steps,
                        servo_steps=args.servo_steps,
                    )
                    checks[f"layer_turn_{name}"] = turn
            if any(spec.name == "e1" for spec in specs):
                e1_spec = next(spec for spec in specs if spec.name == "e1")
                checks["eq_data_per_world_e1"] = check_eq_data_per_world(e1_spec, args.device)
            checks["pass"] = all(
                value.get("pass", True) for value in checks.values() if isinstance(value, dict)
            )
            report["checks"] = checks
            print(f"checks: {json.dumps(checks, sort_keys=True)}", flush=True)

        print("=== throughput sweep ===", flush=True)
        report["throughput"] = []
        for spec in specs:
            report["throughput"].extend(
                sweep(
                    spec, list(args.worlds), args.device, args.steps, args.warmup, args.settle_steps
                )
            )

    report["episode"]["control_ticks"] = e1_episode_ticks()
    report["derived"] = [
        {
            "scene": row["scene"],
            "nworld": row["nworld"],
            "e1_episodes_per_hour": row["graph"]["control_steps_per_s"]
            / report["episode"]["control_ticks"]
            * 3600.0,
            "eager_over_graph": (
                row["graph"]["sim_steps_per_s"] / row["eager"]["sim_steps_per_s"]
                if row["eager"]["sim_steps_per_s"]
                else None
            ),
        }
        for row in report["throughput"]
    ]
    print()
    _print_table(report["throughput"], report["episode"]["control_ticks"])
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
        print(f"\nJSON report: {args.out}")
    checks = report.get("checks", {})
    if checks:
        failed = [
            name
            for name, value in checks.items()
            if isinstance(value, dict) and not value.get("pass", True)
        ]
        print(f"\ncompatibility checks: {'PASS' if not failed else 'FAIL ' + ', '.join(failed)}")
        return 0 if not failed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
