"""Pure tests of the E0 v3 oracle phase machine (no mujoco).

E0 v3 is a real hand-to-hand transfer: the holder takes the cube off the stand,
lifts it by `cfg.lift_height`, the receiver takes it in the air, both hold it
simultaneously, the holder releases and retreats, and the receiver lowers the
cube back onto the stand and lets go. Every target keeps its side's grasp
orientation, so the plan has no wrist-rotation phase and the arms only move
vertically.
"""

import inspect
import math

import numpy as np
import pytest

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = Scene2Config()
SIDES = ("left", "right")

CUBE = oracle.CubePose((0.001, -0.002, CFG.cube_center_z), math.radians(-2.0))

PHASE_NAMES = [
    "A1_holder_descend_1",
    "A1_holder_descend_2",
    "A1_holder_descend_3",
    "A2_holder_squeeze",
    "A3_holder_lift_1",
    "A3_holder_lift_2",
    "A3_holder_lift_3",
    "B1_receiver_descend_1",
    "B1_receiver_descend_2",
    "B1_receiver_descend_3",
    "B2_receiver_squeeze",
    "B3_joint_hold",
    "C1_holder_release",
    "C2_holder_retreat_1",
    "C2_holder_retreat_2",
    "C2_holder_retreat_3",
    "D1_receiver_lower_1",
    "D1_receiver_lower_2",
    "D1_receiver_lower_3",
    "D2_receiver_release",
    "D3_settle",
]

PHASE_CHECKS = [
    None,  # A1_holder_descend_1
    None,  # A1_holder_descend_2
    None,  # A1_holder_descend_3
    oracle.CHECK_HOLDER_GRIP,
    None,  # A3_holder_lift_1
    None,  # A3_holder_lift_2
    oracle.CHECK_HOLDER_LIFTED,
    None,  # B1_receiver_descend_1
    None,  # B1_receiver_descend_2
    None,  # B1_receiver_descend_3
    oracle.CHECK_RECEIVER_GRIP,
    oracle.CHECK_JOINT_HOLD,
    oracle.CHECK_HOLDER_RELEASED,
    None,  # C2_holder_retreat_1
    None,  # C2_holder_retreat_2
    None,  # C2_holder_retreat_3
    None,  # D1_receiver_lower_1
    None,  # D1_receiver_lower_2
    oracle.CHECK_PLACED,
    None,  # D2_receiver_release
    None,  # D3_settle
]

# Gate-physics defaults: 3+1+3+3+1+1+1+3+3+1+1 phases, 15.4 s in total.
EXPECTED_PLAN_DURATION_S = 15.4

# Order ranges used by the gripper-schedule and parked-arm tests.
HOLDER_CLOSED = slice(3, 12)  # A2_holder_squeeze .. B3_joint_hold
RECEIVER_CLOSED = slice(10, 19)  # B2_receiver_squeeze .. D1_receiver_lower_3


@pytest.fixture
def plan() -> list[oracle.Phase]:
    return oracle.build_e0_plan(CUBE, CFG)


def _by_name(plan: list[oracle.Phase]) -> dict[str, oracle.Phase]:
    return {ph.name: ph for ph in plan}


def _lifted_cube() -> oracle.CubePose:
    """The cube pose after the holder's lift (same xy/yaw, raised by lift_height)."""
    return oracle.CubePose(
        (CUBE.center[0], CUBE.center[1], CUBE.center[2] + CFG.lift_height), CUBE.yaw_rad
    )


# -- the plan structure --------------------------------------------------------


def test_phase_count_and_order(plan) -> None:
    assert len(plan) == 21
    assert [ph.name for ph in plan] == PHASE_NAMES


def test_phase_checks(plan) -> None:
    assert [ph.check for ph in plan] == PHASE_CHECKS


def test_check_constants_are_stable_labels() -> None:
    """The env dispatches on these exact strings: a rename must fail here."""
    assert oracle.CHECK_HOLDER_GRIP == "holder_grip"
    assert oracle.CHECK_HOLDER_LIFTED == "holder_lifted"
    assert oracle.CHECK_RECEIVER_GRIP == "receiver_grip"
    assert oracle.CHECK_JOINT_HOLD == "both_grip"
    assert oracle.CHECK_HOLDER_RELEASED == "holder_released"
    assert oracle.CHECK_PLACED == "placed_on_stand"
    # E0 v3 dropped the v2 "lifted" check: the receiver now lowers the cube back
    assert not hasattr(oracle, "CHECK_LIFTED")


def test_roles_are_fixed() -> None:
    assert oracle.HOLDER == "left"
    assert oracle.RECEIVER == "right"
    for ph in oracle.build_e0_plan(CUBE, CFG):
        assert set(ph.side_cmds) == {"left", "right"}


def test_phase_durations_are_control_quanta(plan) -> None:
    """Every phase is a multiple of the control quantum and >= the 5 Hz target rate."""
    for ph in plan:
        assert ph.duration_s >= 0.2, ph.name
        ticks = ph.duration_s / CFG.control_dt
        assert ticks == int(ticks), ph.name


def test_plan_duration_matches_the_config_fields(plan) -> None:
    expected = (
        3 * CFG.dur_descend_seg  # A1 holder descend
        + CFG.dur_squeeze  # A2 holder squeeze
        + 3 * CFG.dur_lift_seg  # A3 holder lift
        + 3 * CFG.dur_descend_seg  # B1 receiver descend
        + CFG.dur_squeeze  # B2 receiver squeeze
        + CFG.dur_joint_hold  # B3 joint hold
        + CFG.dur_release  # C1 holder release
        + 3 * CFG.dur_retreat_seg  # C2 holder retreat
        + 3 * CFG.dur_lift_seg  # D1 receiver lower
        + CFG.dur_release  # D2 receiver release
        + CFG.dur_settle  # D3 settle
    )
    assert oracle.plan_duration_s(plan) == pytest.approx(expected, abs=1e-12)
    assert oracle.plan_duration_s(plan) == pytest.approx(EXPECTED_PLAN_DURATION_S, abs=0.02)


def test_plan_duration_budget(plan) -> None:
    """The full episode stays well under the ~40 s local sim budget."""
    assert 8.0 < oracle.plan_duration_s(plan) < 32.0


def test_plan_is_deterministic() -> None:
    p1 = oracle.build_e0_plan(CUBE, CFG)
    p2 = oracle.build_e0_plan(CUBE, CFG)
    for a, b in zip(p1, p2, strict=True):
        assert a == b


def test_each_phase_duration_comes_from_its_config_field(plan) -> None:
    per_series = {
        "A1": CFG.dur_descend_seg,
        "A3": CFG.dur_lift_seg,
        "B1": CFG.dur_descend_seg,
        "C2": CFG.dur_retreat_seg,
        "D1": CFG.dur_lift_seg,
    }
    specials = {
        "A2_holder_squeeze": CFG.dur_squeeze,
        "B2_receiver_squeeze": CFG.dur_squeeze,
        "B3_joint_hold": CFG.dur_joint_hold,
        "C1_holder_release": CFG.dur_release,
        "D2_receiver_release": CFG.dur_release,
        "D3_settle": CFG.dur_settle,
    }
    for ph in plan:
        prefix = ph.name.split("_")[0]
        expected = specials[ph.name] if ph.name in specials else per_series[prefix]
        assert ph.duration_s == expected, ph.name


# -- no wrist rotation: home orientation == grasp orientation -------------------


def _grasp_quat(side: str) -> np.ndarray:
    return grasp_quat_world(side, CUBE.yaw_rad, CFG.grasp_tilt_rad, CFG.azimuth_rad(side))


def test_home_orientation_equals_grasp_orientation() -> None:
    for side in SIDES:
        home = oracle.home_target(side, CUBE, CFG)
        grasp = oracle.grasp_target(CUBE, side, CFG)
        assert np.asarray(home.quat) == pytest.approx(np.asarray(grasp.quat), abs=1e-12)
        assert np.asarray(home.quat) == pytest.approx(_grasp_quat(side), abs=1e-12)


def test_plan_contains_no_wrist_rotation(plan) -> None:
    """Every target of every phase carries its side's grasp orientation."""
    quats = {side: np.asarray(_grasp_quat(side)) for side in SIDES}
    for ph in plan:
        for side in SIDES:
            assert np.asarray(ph.side_cmds[side].quat) == pytest.approx(quats[side], abs=1e-12), (
                ph.name,
                side,
            )


def test_home_is_straight_above_the_grasp() -> None:
    for side in SIDES:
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
    for side in SIDES:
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


def test_receiver_takes_the_airborne_cube_at_lift_height() -> None:
    """The receiver's descent target is the stand-level grasp raised by lift_height."""
    stand = oracle.grasp_target(CUBE, oracle.RECEIVER, CFG)
    airborne = oracle.grasp_target(_lifted_cube(), oracle.RECEIVER, CFG)
    assert airborne.pos[2] - stand.pos[2] == pytest.approx(CFG.lift_height, abs=1e-12)
    assert airborne.pos[:2] == pytest.approx(stand.pos[:2], abs=1e-12)
    assert np.asarray(airborne.quat) == pytest.approx(np.asarray(stand.quat), abs=1e-12)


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


# -- descend / lift / retreat / lower series -----------------------------------


def test_holder_descends_three_steps_from_home_to_the_grasp(plan) -> None:
    by_name = _by_name(plan)
    home = oracle.home_target(oracle.HOLDER, CUBE, CFG)
    grasp = oracle.grasp_target(CUBE, oracle.HOLDER, CFG)
    targets = [by_name[f"A1_holder_descend_{i}"].side_cmds[oracle.HOLDER] for i in (1, 2, 3)]
    step = (grasp.pos[2] - home.pos[2]) / CFG.descend_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(home.pos[2] + step * i, abs=1e-12)
        assert target.pos[:2] == pytest.approx(grasp.pos[:2], abs=1e-12)
        assert np.asarray(target.quat) == pytest.approx(np.asarray(grasp.quat), abs=1e-12)
        assert target.gripper_q == CFG.gripper_open_q
    assert targets[-1].pos == pytest.approx(grasp.pos, abs=1e-12)
    assert home.pos[2] - targets[0].pos[2] == pytest.approx(
        CFG.home_lift_z / CFG.descend_segments, abs=1e-12
    )
    assert targets[-1].pos[2] < targets[0].pos[2]  # strictly descending


def test_holder_lifts_the_closed_grasp_three_steps(plan) -> None:
    by_name = _by_name(plan)
    grasp = oracle.grasp_target(CUBE, oracle.HOLDER, CFG)
    targets = [by_name[f"A3_holder_lift_{i}"].side_cmds[oracle.HOLDER] for i in (1, 2, 3)]
    step = CFG.lift_height / CFG.lift_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(grasp.pos[2] + step * i, abs=1e-12)
        assert target.pos[:2] == pytest.approx(grasp.pos[:2], abs=1e-12)
        assert target.gripper_q == CFG.gripper_close_q  # the cube is carried closed
        assert np.asarray(target.quat) == pytest.approx(np.asarray(grasp.quat), abs=1e-12)
    assert targets[-1].pos[2] == pytest.approx(grasp.pos[2] + CFG.lift_height, abs=1e-12)
    # the lift check sits on the last step
    assert by_name["A3_holder_lift_3"].check == oracle.CHECK_HOLDER_LIFTED


def test_receiver_descends_three_steps_to_the_airborne_cube(plan) -> None:
    by_name = _by_name(plan)
    home = oracle.home_target(oracle.RECEIVER, CUBE, CFG)
    airborne = oracle.grasp_target(_lifted_cube(), oracle.RECEIVER, CFG)
    targets = [by_name[f"B1_receiver_descend_{i}"].side_cmds[oracle.RECEIVER] for i in (1, 2, 3)]
    step = (airborne.pos[2] - home.pos[2]) / CFG.descend_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(home.pos[2] + step * i, abs=1e-12)
        assert target.pos[:2] == pytest.approx(airborne.pos[:2], abs=1e-12)
        assert np.asarray(target.quat) == pytest.approx(np.asarray(airborne.quat), abs=1e-12)
        assert target.gripper_q == CFG.gripper_open_q
    assert targets[-1].pos == pytest.approx(airborne.pos, abs=1e-12)
    # the receiver comes down to the lifted cube, i.e. above the stand-level grasp
    stand = oracle.grasp_target(CUBE, oracle.RECEIVER, CFG)
    assert targets[-1].pos[2] == pytest.approx(stand.pos[2] + CFG.lift_height, abs=1e-12)
    assert targets[0].pos[2] > targets[-1].pos[2]  # descending


def test_holder_retreats_three_steps_back_home(plan) -> None:
    by_name = _by_name(plan)
    home = oracle.home_target(oracle.HOLDER, CUBE, CFG)
    lifted = by_name["C1_holder_release"].side_cmds[oracle.HOLDER]  # open jaw, lifted pose
    targets = [by_name[f"C2_holder_retreat_{i}"].side_cmds[oracle.HOLDER] for i in (1, 2, 3)]
    step = (home.pos[2] - lifted.pos[2]) / CFG.descend_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(lifted.pos[2] + step * i, abs=1e-12)
        assert target.pos[:2] == pytest.approx(lifted.pos[:2], abs=1e-12)
        assert target.gripper_q == CFG.gripper_open_q
    assert targets[-1].pos == pytest.approx(home.pos, abs=1e-12)
    assert targets[0].pos[2] > lifted.pos[2]  # retreating upwards


def test_receiver_lowers_the_closed_grasp_three_steps_to_the_stand(plan) -> None:
    by_name = _by_name(plan)
    airborne = by_name["B2_receiver_squeeze"].side_cmds[oracle.RECEIVER]  # closed, lifted
    stand = oracle.grasp_target(CUBE, oracle.RECEIVER, CFG)
    targets = [by_name[f"D1_receiver_lower_{i}"].side_cmds[oracle.RECEIVER] for i in (1, 2, 3)]
    step = (stand.pos[2] - airborne.pos[2]) / CFG.lift_segments
    for i, target in enumerate(targets, start=1):
        assert target.pos[2] == pytest.approx(airborne.pos[2] + step * i, abs=1e-12)
        assert target.pos[:2] == pytest.approx(stand.pos[:2], abs=1e-12)
        assert target.gripper_q == CFG.gripper_close_q  # the cube is carried closed
        assert np.asarray(target.quat) == pytest.approx(np.asarray(stand.quat), abs=1e-12)
    assert targets[-1].pos == pytest.approx(stand.pos, abs=1e-12)
    # the stand contact is checked on the last lowering step
    assert by_name["D1_receiver_lower_3"].check == oracle.CHECK_PLACED
    assert targets[0].pos[2] > targets[-1].pos[2]  # lowering


# -- gripper schedule ----------------------------------------------------------


def test_gripper_schedule(plan) -> None:
    """Holder closes A2..B3, receiver closes B2..D1; each then opens and stays open."""
    by_name = _by_name(plan)
    for ph in plan[HOLDER_CLOSED]:
        assert ph.side_cmds[oracle.HOLDER].gripper_q == CFG.gripper_close_q, ph.name
    for ph in plan[: HOLDER_CLOSED.start] + plan[HOLDER_CLOSED.stop :]:
        assert ph.side_cmds[oracle.HOLDER].gripper_q == CFG.gripper_open_q, ph.name
    for ph in plan[RECEIVER_CLOSED]:
        assert ph.side_cmds[oracle.RECEIVER].gripper_q == CFG.gripper_close_q, ph.name
    for ph in plan[: RECEIVER_CLOSED.start] + plan[RECEIVER_CLOSED.stop :]:
        assert ph.side_cmds[oracle.RECEIVER].gripper_q == CFG.gripper_open_q, ph.name
    # the hand-over itself: holder opens at C1, receiver opens at D2
    assert by_name["C1_holder_release"].side_cmds[oracle.HOLDER].gripper_q == CFG.gripper_open_q
    assert by_name["D2_receiver_release"].side_cmds[oracle.RECEIVER].gripper_q == CFG.gripper_open_q


def test_parked_arm_targets_are_unchanged_between_phases(plan) -> None:
    """A parked arm repeats its target exactly (env2 skips the redundant IK solve)."""
    by_name = _by_name(plan)
    # the receiver stays home through the holder's descend, squeeze and lift
    home_receiver = oracle.home_target(oracle.RECEIVER, CUBE, CFG)
    for name in (
        "A1_holder_descend_1",
        "A1_holder_descend_2",
        "A1_holder_descend_3",
        "A2_holder_squeeze",
        "A3_holder_lift_1",
        "A3_holder_lift_2",
        "A3_holder_lift_3",
    ):
        assert by_name[name].side_cmds[oracle.RECEIVER] == home_receiver, name
    # the holder holds its closed lifted grip through the receiver's descend and hold
    lifted_closed = by_name["A3_holder_lift_3"].side_cmds[oracle.HOLDER]
    for name in (
        "B1_receiver_descend_1",
        "B1_receiver_descend_2",
        "B1_receiver_descend_3",
        "B2_receiver_squeeze",
        "B3_joint_hold",
    ):
        assert by_name[name].side_cmds[oracle.HOLDER] == lifted_closed, name
    # the joint hold is a static phase: neither arm target changes from B2
    assert (
        by_name["B3_joint_hold"].side_cmds[oracle.RECEIVER]
        == by_name["B2_receiver_squeeze"].side_cmds[oracle.RECEIVER]
    )
    # the receiver keeps the closed airborne grip while the holder lets go and retreats
    receiver_closed = by_name["B2_receiver_squeeze"].side_cmds[oracle.RECEIVER]
    for name in (
        "C1_holder_release",
        "C2_holder_retreat_1",
        "C2_holder_retreat_2",
        "C2_holder_retreat_3",
    ):
        assert by_name[name].side_cmds[oracle.RECEIVER] == receiver_closed, name
    # the holder is home while the receiver lowers the cube and releases it
    home_holder = oracle.home_target(oracle.HOLDER, CUBE, CFG)
    for name in (
        "D1_receiver_lower_1",
        "D1_receiver_lower_2",
        "D1_receiver_lower_3",
        "D2_receiver_release",
        "D3_settle",
    ):
        assert by_name[name].side_cmds[oracle.HOLDER] == home_holder, name


def test_settle_keeps_the_receiver_at_the_release_pose(plan) -> None:
    """D3 must hold the released pose (moving the arm during the settle would disturb it)."""
    by_name = _by_name(plan)
    assert by_name["D3_settle"].side_cmds == by_name["D2_receiver_release"].side_cmds
    assert by_name["D3_settle"].side_cmds[oracle.RECEIVER].gripper_q == CFG.gripper_open_q


# -- final success predicate ---------------------------------------------------


def _success_kwargs() -> dict:
    """A successful v3 outcome: cube back on the stand, both hands off."""
    return {
        "holder_pads_touching_cube": 0,
        "receiver_pads_touching_cube": 0,
        "joint_hold_ticks": CFG.joint_hold_min_ticks,
        "cube_center": np.array([0.001, -0.001, CFG.cube_center_z]),
        "nominal_center_z": CFG.cube_center_z,
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
        "weld_drift_mm": 0.05,
        "cfg": CFG,
    }


def test_final_success_signature_matches_the_v3_contract() -> None:
    """The env passes the final measurements by keyword; v2-only arguments are gone."""
    params = inspect.signature(oracle.final_success).parameters
    assert set(params) == {
        "holder_pads_touching_cube",
        "receiver_pads_touching_cube",
        "joint_hold_ticks",
        "cube_center",
        "nominal_center_z",
        "cubelet_speed",
        "cubelet_wspeed",
        "finite",
        "torques_saturated",
        "forbidden_contacts",
        "weld_drift_mm",
        "cfg",
        "nom_center",
    }
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params.values())
    assert "pads_touching_cube" not in params  # v2: receiver grip as the success criterion
    assert "grasp_center_z" not in params  # v2: the cube had to stay lifted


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


def test_final_success_requires_the_cube_back_on_the_stand() -> None:
    """v3: the cube must end on the stand, not still lifted by the receiver."""
    center = np.asarray(_success_kwargs()["cube_center"])
    lifted = center + np.array([0.0, 0.0, CFG.lift_height])
    ok, violations = oracle.final_success(**{**_success_kwargs(), "cube_center": lifted})
    assert not ok
    assert any(v.startswith("z_off") for v in violations)


def test_final_success_rules_out_both_still_touching_hands() -> None:
    holder_touch, violations = oracle.final_success(
        **{**_success_kwargs(), "holder_pads_touching_cube": 1}
    )
    assert not holder_touch
    assert any(v.startswith("holder_still_touching") for v in violations)
    receiver_touch, violations = oracle.final_success(
        **{**_success_kwargs(), "receiver_pads_touching_cube": 2}
    )
    assert not receiver_touch
    assert any(v.startswith("receiver_still_touching") for v in violations)


def test_final_success_z_tolerance_is_a_gate() -> None:
    center = np.asarray(_success_kwargs()["cube_center"])
    inside = center + np.array([0.0, 0.0, 0.9 * CFG.success_z_tol])
    outside = center + np.array([0.0, 0.0, 1.1 * CFG.success_z_tol])
    ok, _violations = oracle.final_success(**{**_success_kwargs(), "cube_center": inside})
    assert ok
    ok, violations = oracle.final_success(**{**_success_kwargs(), "cube_center": outside})
    assert not ok
    assert any(v.startswith("z_off") for v in violations)


def test_final_success_violations() -> None:
    center = np.asarray(_success_kwargs()["cube_center"])
    cases = [
        ({"cube_center": center + np.array([0.05, 0.0, 0.0])}, "xy_off"),
        ({"cube_center": center + np.array([0.0, -0.05, 0.0])}, "xy_off"),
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


def test_final_success_is_a_conjunction() -> None:
    """Several broken criteria are all reported (the gate is one conjunction)."""
    common = _success_kwargs()
    ok, violations = oracle.final_success(
        **{
            **common,
            "joint_hold_ticks": 0,
            "holder_pads_touching_cube": 2,
            "receiver_pads_touching_cube": 2,
            "cubelet_speed": 1.0,
        }
    )
    assert not ok
    assert len(violations) == 4, violations


def test_final_success_nominal_xy_override() -> None:
    center = np.array([0.05, -0.05, CFG.cube_center_z])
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
    assert pad_band <= separation  # 35 mm bands on a 48 mm separation stay distinct


def test_old_v2_and_wrist_rotation_phases_are_gone(plan) -> None:
    names = {ph.name for ph in plan}
    assert not any("rotate" in name or "roll" in name for name in names)
    # v2 named the receiver's lift D1_receiver_lift_* and the settle D2_settle
    assert not any("receiver_lift" in name for name in names)
    assert "D2_settle" not in names


def test_grasp_orientation_helper_matches_the_scene_builder() -> None:
    """The oracle and the scene/build probes share the same grasp orientation."""
    for side in SIDES:
        expected = grasp_quat_world(side, CUBE.yaw_rad, CFG.grasp_tilt_rad, CFG.azimuth_rad(side))
        grasp = oracle.grasp_target(CUBE, side, CFG)
        assert np.asarray(grasp.quat) == pytest.approx(np.asarray(expected), abs=1e-12)
