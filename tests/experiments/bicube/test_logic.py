"""Pure tests of the bicube logic (no mujoco)."""

import math

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig

CFG = BiCubeConfig()
HALF_PI = 0.5 * math.pi


def test_cubelet_names_roundtrip() -> None:
    names = logic.cubelet_names()
    assert len(names) == 8
    assert len(set(names)) == 8
    for name in names:
        sx, sy, sz = logic.cubelet_signs(name)
        assert logic.cubelet_name(sx, sy, sz) == name


def test_nominal_positions_corner_octants() -> None:
    pos = logic.nominal_positions(CFG.pitch)
    half = 0.5 * CFG.pitch
    assert np.allclose(pos["nX_nY_nZ"], [-half, -half, -half])
    assert np.allclose(pos["pX_pY_pZ"], [half, half, half])
    for p in pos.values():
        assert np.all(np.abs(p) == half)


def test_layer_groups_xyz_identity() -> None:
    pos = logic.nominal_positions(CFG.pitch)
    for axis in logic.AXES:
        plus = logic.layer_cubelets(pos, axis, +1)
        minus = logic.layer_cubelets(pos, axis, -1)
        assert len(plus) == 4 and len(minus) == 4
        assert not set(plus) & set(minus)
        assert set(plus) | set(minus) == set(logic.cubelet_names())
    # z axis at identity orientation: the layer is the sign-z octants.
    assert logic.layer_cubelets(pos, "z", +1) == [
        "nX_nY_pZ",
        "nX_pY_pZ",
        "nY_pX_pZ",
        "pX_pY_pZ",
    ]


def test_layer_group_tracks_cube_orientation() -> None:
    """After a 90-degree z turn (x, y) -> (-y, x) the old +y layer becomes the -x
    layer in the rotated frame; the turned +z layer is unchanged."""
    pos0 = logic.nominal_positions(CFG.pitch)
    qz90 = logic.quat_about_axis("z", HALF_PI)
    pos1 = logic.rotate_positions(pos0, qz90)
    old_plus_y = set(logic.layer_cubelets(pos0, "y", +1))
    assert set(logic.layer_cubelets(pos1, "x", -1)) == old_plus_y
    # The turned layer (+z) is unchanged by a z rotation.
    assert set(logic.layer_cubelets(pos1, "z", +1)) == set(logic.layer_cubelets(pos0, "z", +1))


def test_layer_group_90deg_turns_xyz() -> None:
    """For a 90-degree turn about any axis, the layer and its complement stay the
    four-cubelet halves, and turned layer positions land on the nominal octants."""
    pos = logic.nominal_positions(CFG.pitch)
    for axis in logic.AXES:
        q90 = logic.quat_about_axis(axis, HALF_PI)
        layer = logic.layer_cubelets(pos, axis, +1)
        turned = logic.rotate_positions({n: pos[n] for n in layer}, q90)
        for p in turned.values():
            assert np.allclose(np.abs(p), 0.5 * CFG.pitch)
            assert p[logic.AXES.index(axis)] > 0


def test_quat_helpers() -> None:
    assert np.allclose(
        logic.quat_multiply(logic.quat_identity(), logic.quat_identity()), [1, 0, 0, 0]
    )
    qz90 = logic.quat_about_axis("z", HALF_PI)
    assert np.allclose(qz90, [math.cos(0.25 * math.pi), 0, 0, math.sin(0.25 * math.pi)])
    qz180 = logic.quat_multiply(qz90, qz90)
    assert np.allclose(np.abs(logic.quat_rotate(qz180, [1, 0, 0])), [1, 0, 0], atol=1e-12)
    assert np.allclose(logic.quat_rotate(qz90, [1, 0, 0]), [0, 1, 0], atol=1e-12)
    assert np.allclose(logic.quat_rotate(qz90, [0, 0, 1]), [0, 0, 1], atol=1e-12)


def test_normalize_angle() -> None:
    assert logic.normalize_angle(0.0) == 0.0
    assert math.isclose(logic.normalize_angle(-HALF_PI), 1.5 * math.pi)
    assert math.isclose(logic.normalize_angle(2 * math.pi), 0.0)
    assert math.isclose(logic.normalize_angle(3.5 * math.pi), 1.5 * math.pi)
    assert 0.0 <= logic.normalize_angle(-100.0) < 2 * math.pi


def test_angle_error_deg() -> None:
    assert logic.angle_error_deg(HALF_PI, HALF_PI) == 0.0
    assert math.isclose(
        logic.angle_error_deg(HALF_PI + 0.01, HALF_PI), math.degrees(0.01), abs_tol=1e-9
    )
    assert math.isclose(logic.angle_error_deg(0.0, 1.5 * math.pi), 90.0)  # wrap 270 -> 90
    assert logic.angle_error_deg(HALF_PI + 0.5, HALF_PI) > logic.angle_error_deg(
        HALF_PI + 0.01, HALF_PI
    )


def test_quat_angle_deg() -> None:
    q_id = logic.quat_identity()
    qz90 = logic.quat_about_axis("z", HALF_PI)
    qz180 = logic.quat_about_axis("z", math.pi)
    assert logic.quat_angle_deg(q_id, q_id) == 0.0
    assert math.isclose(logic.quat_angle_deg(q_id, qz90), 90.0, abs_tol=1e-9)
    assert math.isclose(logic.quat_angle_deg(q_id, qz180), 180.0, abs_tol=1e-9)
    # Sign ambiguity of quaternions must not affect the distance.
    assert math.isclose(logic.quat_angle_deg(qz90, -qz90), 0.0, abs_tol=1e-9)


def test_mjcf_name_helpers() -> None:
    assert logic.ROOT_BODY == "cube_root" and logic.LAYER_HINGE == "layer_hinge"
    assert logic.geom_name("nX_nY_nZ") == "nX_nY_nZ_geom"
    assert logic.root_weld_name("nX_nY_nZ") == "root_weld_nX_nY_nZ"
    assert logic.layer_weld_name("nX_nY_nZ") == "layer_weld_nX_nY_nZ"


def test_turn_ok_boundaries() -> None:
    def res(drift_mm: float, err_deg: float, finite: bool = True, reached: bool = True):
        return logic.TurnResult(
            index=0,
            direction=1,
            drift_mm=drift_mm,
            angle_err_deg=err_deg,
            finite=finite,
            servo_steps=100,
            servo_reached=reached,
        )

    assert res(1.0, 1.0).ok(CFG)
    # Drift gate is strict (< tol).
    assert not res(CFG.drift_tol_mm, 1.0).ok(CFG)
    assert not res(CFG.drift_tol_mm + 0.01, 1.0).ok(CFG)
    # Angle gate is non-strict (<= tol).
    assert res(1.0, CFG.angle_tol_deg).ok(CFG)
    assert not res(1.0, CFG.angle_tol_deg + 0.01).ok(CFG)
    assert not res(1.0, 1.0, finite=False).ok(CFG)
    assert not res(1.0, 1.0, reached=False).ok(CFG)


def test_turn_failed_boundaries() -> None:
    def res(drift_mm: float, finite: bool = True):
        return logic.TurnResult(
            index=0,
            direction=1,
            drift_mm=drift_mm,
            angle_err_deg=0.1,
            finite=finite,
            servo_steps=100,
            servo_reached=True,
        )

    assert not res(CFG.drift_tol_mm).failed(CFG)  # in-tolerance drift is not a failure
    assert not res(CFG.fail_drift_mm).failed(CFG)  # failure gate is strict (>)
    assert res(CFG.fail_drift_mm + 0.01).failed(CFG)
    assert res(0.0, finite=False).failed(CFG)
