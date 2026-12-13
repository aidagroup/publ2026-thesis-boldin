"""Pure tests of the E0 v2 oracle phase machine (no mujoco)."""

import math

import numpy as np
import pytest

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = Scene2Config()
PITCH = BiCubeConfig().pitch

CUBE = oracle.CubePose((0.001, -0.002, CFG.cube_center_z), math.radians(-2.0))

PHASE_NAMES = [
    "A1_holder_descend_1",
    "A1_holder_descend_2",
    "A1_holder_descend_3",
    "A2_holder_squeeze",
    "B1_receiver_descend_1",
    "B1_receiver_descend_2",
    "B1_receiver_descend_3",
    "B2_receiver_squeeze",
    "B3_joint_hold",
    "C1_holder_release",
    "C2_holder_retreat_1",
    "C2_holder_retreat_2",
    "C2_holder_retreat_3",
    "D1_receiver_lift_1",
    "D1_receiver_lift_2",
    "D1_receiver_lift_3",
    "D2_settle",
]

PHASE_CHECKS = [
    None,  # A1_holder_descend_1
    None,  # A1_holder_descend_2
    None,  # A1_holder_descend_3
    oracle.CHECK_HOLDER_GRIP,
    None,  # B1_receiver_descend_1
    None,  # B1_receiver_descend_2
    None,  # B1_receiver_descend_3
    oracle.CHECK_RECEIVER_GRIP,
    oracle.CHECK_JOINT_HOLD,
    oracle.CHECK_HOLDER_RELEASED,
    None,  # C2_holder_retreat_1
    None,  # C2_holder_retreat_2
    None,  # C2_holder_retreat_3
    None,  # D1_receiver_lift_1
    None,  # D1_receiver_lift_2
    oracle.CHECK_LIFTED,
    None,  # D2_settle
]


@pytest.fixture
def plan() -> list[oracle.Phase]:
    return oracle.build_e0_plan(CUBE, CFG)


def _by_name(plan: list[oracle.Phase]) -> dict[str, oracle.Phase]:
    return {ph.name: ph for ph in plan}


# -- the plan structure --------------------------------------------------------


def test_phase_order_and_names(plan) -> None:
    assert [ph.name for ph in plan] == PHASE_NAMES


def test_phase_checks(plan) -> None:
    assert [ph.check for ph in plan] == PHASE_CHECKS


def test_check_constants_are_stable_labels() -> None:
    """The env dispatches on these exact strings: a rename must fail here."""
    assert oracle.CHECK_HOLDER_GRIP == "holder_grip"
    assert oracle.CHECK_RECEIVER_GRIP == "receiver_grip"
    assert oracle.CHECK_JOINT_HOLD == "both_grip"
    assert oracle.CHECK_HOLDER_RELEASED == "holder_released"
    assert oracle.CHECK_LIFTED == "lifted"


def test_roles_are_fixed() -> None:
    assert oracle.HOLDER == "left"
    assert oracle.RECEIVER == "right"
    for ph in oracle.build_e0_plan(CUBE, CFG):
        assert set(ph.side_cmds) == {"left", "right"}


def test_phase_durations_are_control_quanta(plan) -> None:
    """Every phase is a multiple of the control quantum and >= the 5 Hz rate."""
    for ph in plan:
        assert ph.duration_s >= 0.2, ph.name
        ticks = ph.duration_s / CFG.control_dt
        assert ticks == int(ticks), ph.name
    assert oracle.plan_duration_s(plan) == pytest.approx(13.1)  # with the defaults


def test_plan_duration_budget(plan) -> None:
    """The full episode stays well under the ~40 s local sim budget."""
    assert 8.0 < oracle.plan_duration_s(plan) < 32.0


def test_plan_is_deterministic() -> None:
    p1 = oracle.build_e0_plan(CUBE, CFG)
    p2 = oracle.build_e0_plan(CUBE, CFG)
    for a, b in zip(p1, p2, strict=True):
        assert a == b


def test_each_phase_duration_comes_from_its_config_field() -> None:
    by_name = _by_name(oracle.build_e0_plan(CUBE, CFG))
    for name in ("A1_holder_descend_1", "A1_holder_descend_2", "A1_holder_descend_3"):
        assert by_name[name].duration_s == CFG.dur_descend_seg
    for name in ("B1_receiver_descend_1", "B1_receiver_descend_2", "B1_receiver_descend_3"):
        assert by_name[name].duration_s == CFG.dur_descend_seg
    for name in ("C2_holder_retreat_1", "C2_holder_retreat_2", "C2_holder_retreat_3"):
        assert by_name[name].duration_s == CFG.dur_retreat_seg
    for name in ("D1_receiver_lift_1", "D1_receiver_lift_2", "D1_receiver_lift_3"):
        assert by_name[name].duration_s == CFG.dur_lift_seg
    assert by_name["A2_holder_squeeze"].duration_s == CFG.dur_squeeze
    assert by_name["B2_receiver_squeeze"].duration_s == CFG.dur_squeeze
    assert by_name["B3_joint_hold"].duration_s == CFG.dur_joint_hold
    assert by_name["C1_holder_release"].duration_s == CFG.dur_release
    assert by_name["D2_settle"].duration_s == CFG.dur_settle


# -- no wrist rotation: home orientation == grasp orientation -------------------


def _grasp_quat(side: str) -> np.ndarray:
    return grasp_quat_world(side, CUBE.yaw_rad, CFG.grasp_tilt_rad, CFG.azimuth_rad(side))


def test_home_orientation_equals_grasp_orientation() -> None:
    for side in ("left", "right"):
        home = oracle.home_target(side, CUBE, CFG)
        grasp = oracle.grasp_target(CUBE, side, CFG)
        assert np.asarray(home.quat) == pytest.approx(np.asarray(grasp.quat), abs=1e-12)
        assert np.asarray(home.quat) == pytest.approx(_grasp_quat(side), abs=1e-12)


def test_plan_contains_no_wrist_rotation(plan) -> None:
    """Every target of every phase carries its side's grasp orientation."""
    quats = {side: np.asarray(_grasp_quat(side)) for side in ("left", "right")}
    for ph in plan:
        for side in ("left", "right"):
            assert np.asarray(ph.side_cmds[side].quat) == pytest.approx(quats[side], abs=1e-12), (
                ph.name,
                side,
            )


def test_home_is_straight_above_the_grasp() -> None:
    for side in ("left", "right"):
        home = oracle.home_target(side, CUBE, CFG)
        grasp = oracle.grasp_target(CUBE, side, CFG)
        assert home.pos[0] == pytest.approx(grasp.pos[0], abs=1e-12)
        assert home.pos[1] == pytest.approx(grasp.pos[1], abs=1e-12)
        assert home.pos[2] == pytest.approx(grasp.pos[2] + CFG.home_lift_z, abs=1e-12)
        assert home.gripper_q == CFG.gripper_open_q
        # the vertical motion is purely along z: the descent never swings sideways
        assert abs(home.pos[2] - grasp.pos[2]) == pytest.approx(CFG.home_lift_z)


# -- grasp targets follow the jittered cube ------------------------------------


def test_grasp_target_position_and_orientation() -> None:
    for side in ("left", "right"):
        grasp = oracle.grasp_target(CUBE, side, CFG)
        center = np.asarray(CUBE.center)
        az = CFG.azimuth_rad(side) + CUBE.yaw_rad
        base_dir = np.array([math.cos(az), math.sin(az), 0.0])
        expected = center + base_dir * CFG.grasp_offset_y
        expected = expected + np.array([0.0, 0.0, CFG.grasp_z_offset])
        assert np.asarray(grasp.pos) == pytest.approx(expected, abs=1e-9)
        assert np.asarray(grasp.quat) == pytest.approx(_grasp_quat(side), abs=1e-12)
        assert grasp.gripper_q == CFG.gripper_open_q


def test_grasp_target_z_offset_argument() -> None:
    base = oracle.grasp_target(CUBE, "left", CFG)
    lifted = oracle.grasp_target(CUBE, "left", CFG, z_offset=CFG.lift_height)
    assert lifted.pos[2] == pytest.approx(base.pos[2] + CFG.lift_height, abs=1e-12)


def test_holder_and_receiver_grasp_opposite_sides_of_the_faces() -> None:
    """Diametral layout: the TCPs are 2*grasp_offset_y apart along +-y here."""
    left = oracle.grasp_target(CUBE, "left", CFG)
    right = oracle.grasp_target(CUBE, "right", CFG)
    delta = np.asarray(right.pos) - np.asarray(left.pos)
    assert float(np.linalg.norm(delta[:2])) == pytest.approx(2.0 * CFG.grasp_offset_y, abs=1e-9)
    assert left.pos[2] == pytest.approx(right.pos[2], abs=1e-12)


def test_face_band_offset_keeps_the_pad_patches_apart() -> None:
    """The two arms' contact bands are separated by 2*grasp_offset_y."""
    az_l = CFG.azimuth_rad("left") + CUBE.yaw_rad
    az_r = CFG.azimuth_rad("right") + CUBE.yaw_rad
    left = oracle.grasp_target(CUBE, "left", CFG)
    right = oracle.grasp_target(CUBE, "right", CFG)
    # TCP offset from the cube centre along each own approach direction
    lhs = np.asarray(left.pos) - np.asarray(CUBE.center)
    rhs = np.asarray(right.pos) - np.asarray(CUBE.center)
    assert float(lhs @ np.array([math.cos(az_l), math.sin(az_l), 0.0])) == pytest.approx(
        CFG.grasp_offset_y
    )
    assert float(rhs @ np.array([math.cos(az_r), math.sin(az_r), 0.0])) == pytest.approx(
        CFG.grasp_offset_y
    )


# -- descend / retreat / lift series -------------------------------------------


def test_holder_descend_is_three_vertical_steps(plan) -> None:
    by_name = _by_name(plan)
    home = oracle.home_target(oracle.HOLDER, CUBE, CFG)
    grasp = oracle.grasp_target(CUBE, oracle.HOLDER, CFG)
    targets = [by_name[f"A1_holder_descend_{i}"].side_cmds["left"] for i in (1, 2, 3)]
    step = (grasp.pos[2] - home.pos[2]) / CFG.descend_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(home.pos[2] + step * i, abs=1e-12)
        assert target.pos[0] == pytest.approx(grasp.pos[0], abs=1e-12)
        assert target.pos[1] == pytest.approx(grasp.pos[1], abs=1e-12)
        assert target.gripper_q == CFG.gripper_open_q
    assert targets[-1].pos[2] == pytest.approx(grasp.pos[2], abs=1e-12)


def test_receiver_descend_is_three_vertical_steps(plan) -> None:
    by_name = _by_name(plan)
    home = oracle.home_target(oracle.RECEIVER, CUBE, CFG)
    grasp = oracle.grasp_target(CUBE, oracle.RECEIVER, CFG)
    targets = [by_name[f"B1_receiver_descend_{i}"].side_cmds["right"] for i in (1, 2, 3)]
    step = (grasp.pos[2] - home.pos[2]) / CFG.descend_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(home.pos[2] + step * i, abs=1e-12)
    assert targets[-1].pos[2] == pytest.approx(grasp.pos[2], abs=1e-12)
    assert targets[0].pos[2] > targets[-1].pos[2]  # descending


def test_holder_retreat_returns_home(plan) -> None:
    by_name = _by_name(plan)
    home = oracle.home_target(oracle.HOLDER, CUBE, CFG)
    grasp = oracle.grasp_target(CUBE, oracle.HOLDER, CFG)
    targets = [by_name[f"C2_holder_retreat_{i}"].side_cmds["left"] for i in (1, 2, 3)]
    step = (home.pos[2] - grasp.pos[2]) / CFG.descend_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(grasp.pos[2] + step * i, abs=1e-12)
        assert target.gripper_q == CFG.gripper_open_q
    assert targets[-1].pos == pytest.approx(home.pos, abs=1e-12)


def test_receiver_lift_raises_the_closed_grasp(plan) -> None:
    by_name = _by_name(plan)
    grasp = oracle.grasp_target(CUBE, oracle.RECEIVER, CFG)
    targets = [by_name[f"D1_receiver_lift_{i}"].side_cmds["right"] for i in (1, 2, 3)]
    step = CFG.lift_height / CFG.lift_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(grasp.pos[2] + step * i, abs=1e-12)
        assert target.pos[0] == pytest.approx(grasp.pos[0], abs=1e-12)
        assert target.pos[1] == pytest.approx(grasp.pos[1], abs=1e-12)
        assert target.gripper_q == CFG.gripper_close_q  # the cube is carried closed
    assert targets[-1].pos[2] == pytest.approx(grasp.pos[2] + CFG.lift_height, abs=1e-12)


def test_settle_keeps_the_cube_lifted(plan) -> None:
    """D2 must hold the receiver at the lifted pose (sending it home drops the cube)."""
    by_name = _by_name(plan)
    lifted = by_name["D1_receiver_lift_3"].side_cmds["right"]
    settle = by_name["D2_settle"].side_cmds["right"]
    assert settle == lifted
    assert by_name["D2_settle"].side_cmds["left"].pos == pytest.approx(
        oracle.home_target(oracle.HOLDER, CUBE, CFG).pos, abs=1e-12
    )


# -- gripper schedule ----------------------------------------------------------


def test_gripper_schedule(plan) -> None:
    """Holder closes at A2 and opens at C1; receiver closes at B2 and stays closed."""
    by_name = _by_name(plan)
    holder_closed = (
        "A2_holder_squeeze",
        "B1_receiver_descend_1",
        "B1_receiver_descend_2",
        "B1_receiver_descend_3",
        "B2_receiver_squeeze",
        "B3_joint_hold",
    )
    holder_open = (
        "A1_holder_descend_1",
        "A1_holder_descend_2",
        "A1_holder_descend_3",
        "C1_holder_release",
        "C2_holder_retreat_1",
        "C2_holder_retreat_2",
        "C2_holder_retreat_3",
        "D1_receiver_lift_1",
        "D1_receiver_lift_2",
        "D1_receiver_lift_3",
        "D2_settle",
    )
    for name in holder_closed:
        assert by_name[name].side_cmds["left"].gripper_q == CFG.gripper_close_q, name
    for name in holder_open:
        assert by_name[name].side_cmds["left"].gripper_q == CFG.gripper_open_q, name
    receiver_open = PHASE_NAMES[: PHASE_NAMES.index("B2_receiver_squeeze")]
    for name in receiver_open:
        assert by_name[name].side_cmds["right"].gripper_q == CFG.gripper_open_q, name
    for name in PHASE_NAMES[PHASE_NAMES.index("B2_receiver_squeeze") :]:
        assert by_name[name].side_cmds["right"].gripper_q == CFG.gripper_close_q, name


def test_parked_arm_targets_are_unchanged_between_phases(plan) -> None:
    """A parked arm repeats its target exactly (env2 skips the redundant IK solve)."""
    by_name = _by_name(plan)
    # the receiver is parked at home through the holder's descent and squeeze
    home_receiver = oracle.home_target(oracle.RECEIVER, CUBE, CFG)
    for name in ("A1_holder_descend_1", "A1_holder_descend_2", "A1_holder_descend_3"):
        assert by_name[name].side_cmds["right"] == home_receiver, name
    assert by_name["A2_holder_squeeze"].side_cmds["right"] == home_receiver
    # the holder holds its closed grasp through the receiver's descend and hold
    holder_grasp = oracle.grasp_target(CUBE, oracle.HOLDER, CFG)
    holder_close = oracle.ArmTarget(holder_grasp.pos, holder_grasp.quat, CFG.gripper_close_q)
    for name in (
        "B1_receiver_descend_1",
        "B1_receiver_descend_2",
        "B1_receiver_descend_3",
        "B2_receiver_squeeze",
    ):
        assert by_name[name].side_cmds["left"] == holder_close, name


# -- final success predicate ---------------------------------------------------


def _success_kwargs() -> dict:
    center = np.array([0.001, -0.001, CFG.cube_center_z + CFG.lift_height])
    return {
        "pads_touching_cube": 2,
        "holder_pads_touching_cube": 0,
        "joint_hold_ticks": CFG.joint_hold_min_ticks,
        "cube_center": center,
        "grasp_center_z": float(center[2]),
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
        "weld_drift_mm": 0.05,
        "cfg": CFG,
    }


def test_final_success_predicate() -> None:
    ok, violations = oracle.final_success(**_success_kwargs())
    assert ok and violations == []


def test_final_success_requires_the_joint_hold() -> None:
    common = _success_kwargs()
    ok, violations = oracle.final_success(
        **{**common, "joint_hold_ticks": CFG.joint_hold_min_ticks - 1}
    )
    assert not ok
    assert any(v.startswith("joint_hold_ticks") for v in violations)
    ok, _violations = oracle.final_success(
        **{**common, "joint_hold_ticks": CFG.joint_hold_min_ticks}
    )
    assert ok


def test_final_success_rejects_a_still_touching_holder() -> None:
    ok, violations = oracle.final_success(**{**_success_kwargs(), "holder_pads_touching_cube": 1})
    assert not ok
    assert any(v.startswith("holder_still_touching") for v in violations)


def test_final_success_violations() -> None:
    center = np.asarray(_success_kwargs()["cube_center"])
    cases = [
        ({"pads_touching_cube": 1}, "receiver_grip_contacts"),
        ({"cube_center": center + np.array([0.05, 0.0, 0.0])}, "xy_off"),
        ({"cube_center": center + np.array([0.0, 0.0, -0.05])}, "z_off"),
        ({"cubelet_speed": 0.1}, "speed"),
        ({"cubelet_wspeed": 1.0}, "wspeed"),
        ({"finite": False}, "nonfinite"),
        ({"torques_saturated": True}, "torque_saturated"),
        ({"forbidden_contacts": True}, "forbidden_contact"),
        ({"weld_drift_mm": 5.0}, "weld_drift_mm"),
    ]
    for override, fragment in cases:
        ok, violations = oracle.final_success(**{**_success_kwargs(), **override})
        assert not ok, fragment
        assert any(v.startswith(fragment) for v in violations), (fragment, violations)


def test_final_success_nominal_xy_override() -> None:
    center = np.array([0.05, -0.05, CFG.cube_center_z + CFG.lift_height])
    kwargs = {**_success_kwargs(), "cube_center": center}
    ok, _violations = oracle.final_success(**kwargs)
    assert not ok  # the default nominal centre is the origin
    ok, _violations = oracle.final_success(**{**kwargs, "nom_center": (0.05, -0.05)})
    assert ok


# -- contact bands and helpers -------------------------------------------------


def test_grasp_bands_do_not_overlap_on_the_shared_faces() -> None:
    """The two pad strips sit 2*grasp_offset_y apart along the shared face."""
    left = oracle.grasp_target(CUBE, "left", CFG)
    right = oracle.grasp_target(CUBE, "right", CFG)
    separation = float(np.linalg.norm(np.asarray(left.pos) - np.asarray(right.pos)))
    pad_band = 2.0 * CFG.pad_face_half
    assert separation == pytest.approx(2.0 * CFG.grasp_offset_y, abs=1e-9)
    assert pad_band <= separation  # 35 mm bands on a 40 mm separation stay distinct


def test_old_wrist_rotation_phases_are_gone(plan) -> None:
    names = {ph.name for ph in plan}
    assert not any("rotate" in name or "roll" in name for name in names)


def test_grasp_orientation_helper_matches_the_scene_builder() -> None:
    """The oracle and the scene/build probes share the same grasp orientation."""
    for side in ("left", "right"):
        expected = grasp_quat_world(side, CUBE.yaw_rad, CFG.grasp_tilt_rad, CFG.azimuth_rad(side))
        grasp = oracle.grasp_target(CUBE, side, CFG)
        assert np.asarray(grasp.quat) == pytest.approx(np.asarray(expected), abs=1e-12)
