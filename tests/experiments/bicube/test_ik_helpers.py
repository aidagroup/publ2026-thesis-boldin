"""IK helper tests: periodic-branch wrapping and the weighted DLS priority.

The wrapping cases are pure Python. The weighted-DLS case compiles the
committed scene and solves the E0 side-grasp pose with kinematics only (no
`mj_step`): the E0 grasp pose is a few millimetres outside the exact 6-D
reachable set, and the solver must trade the hand yaw for the TCP position
instead of stopping short along the jaw axis.
"""

import math

import numpy as np
import pytest

from callosum.experiments.bicube import ik
from callosum.experiments.bicube.scene_config import Scene2Config

CFG = Scene2Config()


# -- pure: wrap_into_range -----------------------------------------------------


def test_wrap_maps_positive_overshoot_into_the_limit_window() -> None:
    # 5.194 rad is the same posture as -1.089 rad: the analytic seed may derive
    # the +2*pi branch, and the old code dropped it as "outside the limits".
    assert ik.wrap_into_range(5.194, -1.5, 1.5) == pytest.approx(-1.089, abs=1e-3)


def test_wrap_maps_negative_overshoot_into_the_limit_window() -> None:
    assert ik.wrap_into_range(-5.24, -1.5, 1.5) == pytest.approx(1.043, abs=1e-3)


def test_wrap_returns_none_when_no_branch_fits() -> None:
    # a +-1 rad window: 10 rad has no +2*pi*k image inside it
    assert ik.wrap_into_range(10.0, -1.0, 1.0) is None


def test_wrap_is_periodic_and_keeps_in_window_values() -> None:
    for value in (0.0, 0.7, -1.2):
        wrapped = ik.wrap_into_range(value, -1.5, 1.5)
        assert wrapped == pytest.approx(value)
        shifted = ik.wrap_into_range(value + 2.0 * math.pi, -1.5, 1.5)
        assert shifted == pytest.approx(value)


def test_wrap_rejects_window_wider_than_two_pi() -> None:
    with pytest.raises(ValueError):
        ik.wrap_into_range(0.0, -math.pi, math.pi)


# -- static: weighted DLS gives position priority ------------------------------


@pytest.fixture(scope="module")
def model():
    """The committed scene model (mujoco-gated; kinematics only, no stepping)."""
    mujoco = pytest.importorskip("mujoco")
    from callosum.experiments.bicube.scene_xml import default_scene_path

    return mujoco.MjModel.from_xml_path(str(default_scene_path()))


def _solve_grasp(model, side: str, pos_weight: float, rot_weight: float):
    """Solve the nominal E0 side-grasp pose with the given DLS weights."""
    from callosum.experiments.bicube import oracle

    solver = ik.ArmIK(
        model,
        side,
        damping=CFG.ik_damping,
        max_iters=CFG.ik_max_iters,
        step_limit=CFG.ik_step_limit,
        tol_pos=CFG.ik_tol_pos,
        tol_rot=CFG.ik_tol_rot,
        pos_weight=pos_weight,
        rot_weight=rot_weight,
    )
    cube = oracle.CubePose((0.0, 0.0, CFG.cube_center_z), 0.0)
    target = oracle.grasp_target(cube, side, CFG)
    q_seed = np.zeros(model.nq)
    return solver.solve_with_seeds(np.asarray(target.pos), np.asarray(target.quat), q_seed)


@pytest.mark.parametrize("side", ["left", "right"])
def test_weighted_dls_puts_position_above_rotation(model, side: str) -> None:
    """The E0 weighted solve converges with a small TCP error (position first)."""
    ok, _q, err_pos, err_rot = _solve_grasp(model, side, CFG.ik_pos_weight, CFG.ik_rot_weight)
    assert ok, f"{side}: weighted solve did not converge ({err_pos * 1000:.1f} mm)"
    assert err_pos <= CFG.ik_tol_pos
    assert err_rot <= CFG.ik_tol_rot
    # the residual is the legal ~1.4 deg hand yaw, not a millimetre-scale
    # position shortfall (measured ~2.2 mm): the position weight must keep the
    # TCP inside its tolerance instead of stopping ~8 mm short on the jaw axis
    assert err_pos < 0.75 * CFG.ik_tol_pos
    assert err_rot > 5.0 * err_pos  # radians vs metres: a small yaw is cheaper


def test_equal_weights_are_not_better_in_position(model) -> None:
    """Equal position/rotation weights cannot beat the weighted solve on position."""
    for side in ("left", "right"):
        ok_w, _q, pos_w, _rot_w = _solve_grasp(model, side, CFG.ik_pos_weight, CFG.ik_rot_weight)
        ok_e, _q, pos_e, _rot_e = _solve_grasp(model, side, 1.0, 1.0)
        assert ok_w
        assert pos_w <= pos_e + 1e-6, (
            f"{side}: weighted {pos_w * 1000:.2f} mm vs equal {pos_e * 1000:.2f} mm"
        )
        if ok_e:
            # when the equal-weight solve converges it stops farther along the
            # jaw axis (the unweighted optimum is unreachable, so it trades)
            assert pos_e >= pos_w - 1e-6
