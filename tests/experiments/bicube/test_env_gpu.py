"""Tests of the batched bicube GPU backend.

The pure numpy helpers and the result dataclass run everywhere (CI installs only
the dev extra). The warp-backed tests are skipped unless `mujoco_warp` is
installed (GPU pod, or a local CPU-warp smoke env); they run on the `cpu` warp
device, so they exercise the env machinery but NOT the CUDA-graph/GPU semantics --
that is the pod check script's job (`scripts/experiments/bicube/check_cube2_gpu.py`).
"""

import importlib.util
import math

import numpy as np
import pytest

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig

HALF_PI = 0.5 * math.pi
CFG = BiCubeConfig()

HAS_MUJOCO_WARP = importlib.util.find_spec("mujoco_warp") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

requires_warp = pytest.mark.skipif(
    not (HAS_MUJOCO_WARP and HAS_TORCH),
    reason="mujoco-warp + torch not installed (GPU pod or a local CPU-warp smoke env)",
)


# --- pure helpers ---------------------------------------------------------------------------


def test_quats_to_mats_identity_and_quarter_turn() -> None:
    from callosum.experiments.bicube.env_gpu import quats_to_mats

    identity = quats_to_mats(np.array([logic.quat_identity(), [1.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(identity, np.eye(3)[None].repeat(2, axis=0), atol=1e-12)

    quarter = quats_to_mats(np.array([logic.quat_about_axis("z", HALF_PI)]))
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(quarter[0], expected, atol=1e-12)


def test_expected_turn_poses_layer_rotates_static_stays() -> None:
    from callosum.experiments.bicube.env_gpu import expected_turn_poses

    pos, quats = expected_turn_poses(0.0, 1, CFG.pitch)
    nominal = logic.nominal_positions(CFG.pitch)
    layer = set(logic.layer_cubelets(nominal, "z", +1))
    quat_after = logic.quat_about_axis("z", HALF_PI)
    for i, name in enumerate(logic.cubelet_names()):
        if name in layer:
            assert np.allclose(pos[i], logic.quat_rotate(quat_after, nominal[name]), atol=1e-12)
            assert np.allclose(quats[i], quat_after, atol=1e-12)
        else:
            assert np.allclose(pos[i], nominal[name], atol=1e-12)
            assert np.allclose(quats[i], logic.quat_identity(), atol=1e-12)


def test_expected_turn_poses_cumulative_composes() -> None:
    """A turn at cumulative=90 deg rotates the layer to its 180-deg pose."""
    from callosum.experiments.bicube.env_gpu import expected_turn_poses

    pos, quats = expected_turn_poses(HALF_PI, 1, CFG.pitch)
    nominal = logic.nominal_positions(CFG.pitch)
    layer = set(logic.layer_cubelets(nominal, "z", +1))
    quat_180 = logic.quat_about_axis("z", HALF_PI + HALF_PI)
    for i, name in enumerate(logic.cubelet_names()):
        if name in layer:
            assert np.allclose(pos[i], logic.quat_rotate(quat_180, nominal[name]), atol=1e-12)
            assert np.allclose(quats[i], quat_180, atol=1e-12)
        else:
            assert np.allclose(pos[i], nominal[name], atol=1e-12)


def test_drift_mm_np_zero_and_known_offset() -> None:
    from callosum.experiments.bicube.env_gpu import drift_mm_np

    expected = np.zeros((2, 3))
    pos = np.zeros((3, 2, 3))  # 3 worlds
    assert np.allclose(drift_mm_np(pos, expected), 0.0)
    pos[1, 0, 0] = 2.0  # world 1, cubelet 0, x offset 2 m
    drift = drift_mm_np(pos, expected)
    assert drift[0] == 0.0
    assert drift[1] == pytest.approx(2000.0)  # 2 m -> 2000 mm
    assert drift[2] == 0.0


def test_orient_err_deg_np_zero_and_quarter_turn() -> None:
    from callosum.experiments.bicube.env_gpu import orient_err_deg_np, quats_to_mats

    quat = logic.quat_about_axis("z", 0.25)
    expected = np.stack([quat, logic.quat_identity()])
    mats = quats_to_mats(expected)
    err = orient_err_deg_np(mats[None], expected)
    assert err[0] == pytest.approx(0.0, abs=1e-9)

    mismatch = quats_to_mats(np.stack([logic.quat_about_axis("z", HALF_PI), logic.quat_identity()]))
    err = orient_err_deg_np(mismatch[None], expected)
    assert err[0] == pytest.approx(math.degrees(HALF_PI - 0.25), abs=1e-6)
    assert err[0] <= 90.0 + 1e-9


def test_angle_error_deg_np_wraps() -> None:
    from callosum.experiments.bicube.env_gpu import angle_error_deg_np

    angles = np.array([0.0, 0.5 * math.pi, 2.0 * math.pi + 0.01, -0.5 * math.pi])
    err = angle_error_deg_np(angles, 0.0)
    assert err[0] == pytest.approx(0.0)
    assert err[1] == pytest.approx(90.0)
    assert err[2] == pytest.approx(math.degrees(0.01), abs=1e-9)
    assert err[3] == pytest.approx(90.0)


def test_batch_turn_result_gates_and_summary() -> None:
    from callosum.experiments.bicube.env_gpu import BatchTurnResult

    n = 4
    result = BatchTurnResult(
        index=3,
        direction=1,
        drift_mm=np.array([0.1, 5.0, 0.1, 20.0]),
        angle_err_deg=np.array([0.1, 0.1, 3.0, 0.1]),
        orient_err_deg=np.array([0.1, 0.1, 0.1, 0.1]),
        finite=np.array([True, True, True, False]),
        servo_reached=np.array([True, True, True, True]),
        servo_steps=600,
        angle_deg=np.full(n, 90.0),
    )
    ok = result.ok(CFG)
    assert ok[0]
    assert not ok[1]  # drift 5 mm > drift_tol 2 mm
    assert not ok[2]  # angle 3 deg > angle_tol 2 deg
    assert not ok[3]  # non-finite
    failed = result.failed(CFG)
    assert failed.tolist() == [False, False, False, True]  # only the non-finite world
    summary = result.summary()
    assert summary["worlds"] == n
    assert summary["max_drift_mm"] == pytest.approx(20.0)
    assert summary["worst_world"] == 3
    assert summary["n_failed"] == 1
    assert summary["n_unreached"] == 0


def test_constructor_requires_gpu_stack() -> None:
    """Without mujoco_warp the constructor fails with an actionable ImportError."""
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    if HAS_MUJOCO_WARP:
        pytest.skip("mujoco_warp installed: the ImportError path is not reachable")
    if not HAS_TORCH:
        pytest.skip("torch missing: the torch guard fires first")
    with pytest.raises(ImportError, match="mujoco-warp"):
        BiCubeBatchGPU(layout="separate", num_envs=1)


def test_module_imports_without_gpu_stack() -> None:
    """The module (and its pure helpers) imports fine, with or without warp installed."""
    import sys

    warp_installed = importlib.util.find_spec("warp") is not None
    saved = sys.modules.pop("warp", None)
    try:
        from callosum.experiments.bicube import env_gpu

        assert (env_gpu.wp is not None) == warp_installed
        assert callable(env_gpu.drift_mm_np)
    finally:
        if saved is not None:
            sys.modules["warp"] = saved


# --- warp-backed smokes (cpu device; GPU semantics are the pod check script's job) ----------


@pytest.fixture
def gpu_env():
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    env = BiCubeBatchGPU(layout="separate", num_envs=2, device="cpu", use_cuda_graph=False)
    yield env
    del env


@requires_warp
def test_smoke_reset_settle_and_efc(gpu_env) -> None:
    probe = gpu_env.efc_probe()
    assert np.all(probe["baseline_nefc"] == 48)  # 8 active welds x 6 rows
    assert np.all(probe["all_off_nefc"] == 0)
    assert np.all(probe["restored_nefc"] == 48)
    # eq_active is per-world (nworld, neq); eq_data is shared by default (1, neq, 12)
    assert gpu_env._data.eq_active.shape == (2, 16)
    assert gpu_env._model.eq_data.shape == (1, 16)
    assert not gpu_env.cuda_graph  # cpu device: no CUDA graph
    assert gpu_env._t_qpos.shape == (2, 64)


@requires_warp
def test_smoke_per_world_toggle(gpu_env) -> None:
    t_eq_active = gpu_env._t_eq_active
    saved = t_eq_active.detach().clone()
    t_eq_active[0, :] = False
    gpu_env._mujoco_warp.forward(gpu_env._model, gpu_env._data)
    nefc = gpu_env._t_int(gpu_env._data.nefc)
    t_eq_active.copy_(saved)
    assert nefc.tolist() == [0, 48]


@requires_warp
def test_smoke_single_turn_passes_gate(gpu_env) -> None:
    res = gpu_env.run_turn(+1)
    assert res.index == 0
    assert np.all(res.finite)
    ok = res.ok(CFG)
    assert np.all(ok), (res.drift_mm, res.angle_err_deg, res.orient_err_deg, res.servo_reached)
    assert float(res.drift_mm.max()) < CFG.drift_tol_mm
    assert float(res.angle_err_deg.max()) <= CFG.angle_tol_deg
    assert float(res.orient_err_deg.max()) <= CFG.orient_tol_deg
    # After the commit the layer sits at 90 deg in the root frame: the next expected
    # pose composes the cumulative angle (tracked internally).
    assert gpu_env.cumulative_rad == pytest.approx(HALF_PI)
    # Hinge rewound for the next turn.
    assert float(gpu_env._hinge_angles().max()) < CFG.servo_tol_rad


@requires_warp
def test_smoke_two_turns_cumulative(gpu_env) -> None:
    first = gpu_env.run_turn(+1)
    second = gpu_env.run_turn(+1)
    assert np.all(first.ok(CFG)) and np.all(second.ok(CFG))
    assert second.index == 1
    assert gpu_env.cumulative_rad == pytest.approx(math.pi)  # two turns: 180 deg


@requires_warp
def test_smoke_determinism_two_runs(gpu_env) -> None:
    for _ in range(2):
        gpu_env.run_turn(+1)
    first = gpu_env.state()
    gpu_env.reset()
    for _ in range(2):
        gpu_env.run_turn(+1)
    second = gpu_env.state()
    for key, a in first.items():
        assert np.array_equal(a.view(np.uint8), second[key].view(np.uint8)), key


@requires_warp
def test_smoke_batched_eq_data_shape() -> None:
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    env = BiCubeBatchGPU(
        layout="separate", num_envs=2, device="cpu", use_cuda_graph=False, batch_eq_data=True
    )
    assert env.eq_data_batched
    assert env._model.eq_data.shape == (2, 16)
    res = env.run_turn(+1)
    assert np.all(res.ok(CFG))
    # The commit wrote the same relpose values to every world row (sync protocol).
    rows = env.state()["eq_data"][:, env._root_layer_ids, :]
    assert np.allclose(rows[0], rows[1])


@requires_warp
def test_smoke_separate_rejects_negative_direction(gpu_env) -> None:
    from callosum.experiments.bicube.env_gpu import BiCubeBatchGPU

    with pytest.raises(ValueError, match="halves"):
        gpu_env.run_turn(-1)
    halves = BiCubeBatchGPU(layout="halves", num_envs=1, device="cpu", use_cuda_graph=False)
    try:
        res = halves.run_turn(+1)
        assert np.all(res.ok(CFG))
        res = halves.run_turn(-1)  # R then R': the alternating halves sweep
        assert np.all(res.ok(CFG))
        assert halves.cumulative_rad == pytest.approx(0.0)
    finally:
        del halves
