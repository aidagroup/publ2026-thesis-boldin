"""Pure tests of the E0-table oracle (no mujoco).

E0-table is the E0 handover primitive on the unified table scene: the holder
(left) picks the cube off the tabletop and lifts it to the E1 working height, the
receiver (right) grips it in the air, both hands hold it, the holder releases and
retreats, and the episode ends with the receiver holding the cube at the working
height (no lowering phase). The tests pin the geometry of every target (the dual
grip is the E0 v3 one, moved to the unified scene), the phase machine, the
gripper schedule, the canonical presentation pose and the success predicate.
"""

import math

import numpy as np
import pytest

from callosum.experiments.bicube import oracle, oracle_e0_table
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_table_config import E0TableConfig
from callosum.experiments.bicube.scene_config import EE_SITE_POS
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = E0TableConfig()
PITCH = BiCubeConfig().pitch
SIDES = ("left", "right")

# The cube lies upright on the table, nominally in the middle of the tabletop,
# with an xy/yaw reset jitter.
POSE = oracle.CubePose((0.001, -0.002, CFG.table_cube_center_z), math.radians(-2.0))
POSE0 = oracle.CubePose((0.001, -0.002, CFG.table_cube_center_z), 0.0)

PHASE_NAMES = [
    "A1_holder_descend",
    "A2_holder_squeeze",
    "A3_holder_lift",
    "B1_receiver_descend",
    "B2_receiver_squeeze",
    "B3_joint_hold",
    "C1_holder_release",
    "C2_holder_retreat",
    "D_end_settle",
]

PHASE_CHECKS = [
    None,
    oracle_e0_table.CHECK_HOLDER_GRIP,
    oracle_e0_table.CHECK_HOLDER_LIFTED,
    None,
    oracle_e0_table.CHECK_RECEIVER_GRIP,
    oracle_e0_table.CHECK_JOINT_HOLD,
    oracle_e0_table.CHECK_HOLDER_RELEASED,
    None,
    None,
]

# E0-table phase durations: 0.7+0.4+0.8+0.6+0.4+0.6+0.8+0.8+0.7 s
EXPECTED_PLAN_DURATION_S = 5.8


# -- cube presentation ---------------------------------------------------------


def test_reset_poses_are_the_tabletop_and_the_working_height() -> None:
    nominal = oracle_e0_table.nominal_table_pose(CFG)
    assert nominal.center == pytest.approx((0.0, 0.0, CFG.table_cube_center_z))
    assert nominal.yaw_rad == pytest.approx(0.0)
    presented = oracle_e0_table.presentation_pose(CFG)
    assert presented.center == pytest.approx((*CFG.presentation_xy, CFG.work_height))
    assert presented.yaw_rad == pytest.approx(0.0)
    # the lifted pose is exactly the E1 working height, i.e. the old E0 stand height
    assert presented.center[2] - nominal.center[2] == pytest.approx(CFG.table_lift_height)


# -- grasp targets -------------------------------------------------------------


def test_holder_grasp_tracks_the_jittered_table_pose() -> None:
    grasp = oracle_e0_table.holder_grasp(POSE, CFG)
    assert grasp == oracle.grasp_target(POSE, "left", CFG)
    assert grasp.pos[2] == pytest.approx(CFG.table_cube_center_z)
    assert grasp.gripper_q == pytest.approx(CFG.gripper_open_q)
    # the hand orientation is the E0 side grasp for this side (+45 deg tilt)
    ref = grasp_quat_world("left", POSE.yaw_rad, CFG.grasp_tilt_rad, CFG.azimuth_rad("left"))
    assert grasp.quat == pytest.approx(tuple(ref))


def test_holder_lift_target_is_the_canonical_working_height() -> None:
    table = oracle_e0_table.holder_grasp(POSE, CFG)
    lifted = oracle_e0_table.holder_grasp(POSE, CFG, lifted=True)
    assert lifted.pos[2] == pytest.approx(CFG.work_height)
    # canonical xy and yaw: the reset jitter is lifted away
    nominal = oracle_e0_table.holder_grasp(
        oracle_e0_table.nominal_table_pose(CFG), CFG, lifted=True
    )
    assert lifted == nominal
    # the lift target follows the E0 grasp of the *presented* (canonical-yaw)
    # cube: the reset yaw jitter is removed by the lift, exactly like E1's lift
    presented = oracle_e0_table.holder_grasp(oracle_e0_table.presentation_pose(CFG), CFG)
    assert lifted.quat == presented.quat
    assert lifted.quat != table.quat  # POSE is yawed by 2 deg
    assert lifted.gripper_q == table.gripper_q
    # the lift target of a yawed reset pose is identical (only the pick follows the jitter)
    yawed = oracle_e0_table.holder_grasp(
        oracle.CubePose(POSE.center, math.radians(3.0)), CFG, lifted=True
    )
    assert yawed == lifted


def test_receiver_grasp_is_the_e0_grasp_of_the_airborne_cube() -> None:
    grasp = oracle_e0_table.receiver_grasp(CFG)
    lifted = oracle.CubePose((CFG.presentation_xy[0], CFG.presentation_xy[1], CFG.work_height), 0.0)
    assert grasp == oracle.grasp_target(lifted, "right", CFG)
    assert grasp.pos[2] == pytest.approx(CFG.work_height)
    # mirrored E0 grasp: the TCP sits grasp_offset_y from the cube centre towards +y
    assert grasp.pos == pytest.approx((0.0, CFG.grasp_offset_y, CFG.work_height))
    ref = grasp_quat_world("right", 0.0, CFG.grasp_tilt_rad, CFG.azimuth_rad("right"))
    assert grasp.quat == pytest.approx(tuple(ref))


def test_homes_are_the_first_grasps_raised_vertically() -> None:
    homes = oracle_e0_table.home_targets(CFG)
    holder = oracle_e0_table.holder_grasp(oracle_e0_table.nominal_table_pose(CFG), CFG)
    receiver = oracle_e0_table.receiver_grasp(CFG)
    assert homes["left"].pos == pytest.approx(
        (holder.pos[0], holder.pos[1], holder.pos[2] + CFG.holder_home_lift_z)
    )
    assert homes["right"].pos == pytest.approx(
        (receiver.pos[0], receiver.pos[1], receiver.pos[2] + CFG.receiver_home_lift_z)
    )
    assert homes["left"].quat == holder.quat
    assert homes["right"].quat == receiver.quat
    # the receiver home is above the AIRBORNE grasp (not above the tabletop cube)
    assert homes["right"].pos[2] == pytest.approx(CFG.work_height + CFG.receiver_home_lift_z)
    assert homes["right"].pos[2] > CFG.work_height
    assert homes["right"].pos[2] > homes["left"].pos[2]
    for side in SIDES:
        assert homes[side].gripper_q == pytest.approx(CFG.gripper_open_q)
    # canonical: a jittered reset pose does not move the homes
    assert oracle_e0_table.home_targets(CFG) == homes


def test_gripper_closing_law() -> None:
    assert oracle_e0_table.holder_close_q(CFG) == pytest.approx(PITCH - 0.006)
    assert oracle_e0_table.receiver_close_q(CFG) == pytest.approx(PITCH - 0.009)
    holder = oracle_e0_table.holder_grasp(POSE0, CFG)
    closed = oracle_e0_table.with_gripper(holder, oracle_e0_table.holder_close_q(CFG))
    assert closed.pos == holder.pos and closed.quat == holder.quat
    assert closed.gripper_q == pytest.approx(oracle_e0_table.holder_close_q(CFG))


# -- phase machine -------------------------------------------------------------


def test_plan_phase_names_checks_and_durations() -> None:
    plan = oracle_e0_table.build_e0_table_plan(POSE, CFG)
    assert [p.name for p in plan] == PHASE_NAMES
    assert [p.check for p in plan] == PHASE_CHECKS
    assert oracle_e0_table.plan_duration_s(plan) == pytest.approx(EXPECTED_PLAN_DURATION_S)
    assert all(p.duration_s >= 0.2 for p in plan)
    for ph in plan:
        assert set(ph.side_cmds) == set(SIDES)


def test_plan_gripper_schedule() -> None:
    plan = oracle_e0_table.build_e0_table_plan(POSE, CFG)
    holder_closed = oracle_e0_table.holder_close_q(CFG)
    receiver_closed = oracle_e0_table.receiver_close_q(CFG)
    open_q = CFG.gripper_open_q
    expected = [
        (open_q, open_q),  # A1 both open
        (holder_closed, open_q),  # A2 holder squeezes on the table
        (holder_closed, open_q),  # A3 holder lifts
        (holder_closed, open_q),  # B1 receiver descends
        (holder_closed, receiver_closed),  # B2 receiver squeezes in the air
        (holder_closed, receiver_closed),  # B3 joint hold
        (open_q, receiver_closed),  # C1 holder releases
        (open_q, receiver_closed),  # C2 holder retreats
        (open_q, receiver_closed),  # D receiver keeps the cube
    ]
    for ph, (left_q, right_q) in zip(plan, expected, strict=True):
        assert ph.side_cmds["left"].gripper_q == pytest.approx(left_q), ph.name
        assert ph.side_cmds["right"].gripper_q == pytest.approx(right_q), ph.name


def test_plan_lifts_the_cube_once_and_keeps_it_up() -> None:
    plan = oracle_e0_table.build_e0_table_plan(POSE, CFG)
    lift_index = PHASE_NAMES.index("A3_holder_lift")
    release_index = PHASE_NAMES.index("C1_holder_release")
    # the holder starts on the table grasp and stays at the working height from
    # the lift until it releases: the cube is never lowered again
    assert plan[0].side_cmds["left"].pos[2] == pytest.approx(CFG.table_cube_center_z)
    assert plan[1].side_cmds["left"].pos[2] == pytest.approx(CFG.table_cube_center_z)
    for ph in plan[lift_index : release_index + 1]:
        assert ph.side_cmds["left"].pos[2] == pytest.approx(CFG.work_height), ph.name
    # the receiver only moves after the lift; from B2 on it holds and never reopens
    assert plan[1].side_cmds["right"] == oracle_e0_table.home_targets(CFG)["right"]
    closed_from = PHASE_NAMES.index("B2_receiver_squeeze")
    for ph in plan[closed_from:]:
        assert ph.side_cmds["right"].gripper_q == pytest.approx(
            oracle_e0_table.receiver_close_q(CFG)
        ), ph.name
    assert plan[-1].side_cmds["right"].pos[2] == pytest.approx(CFG.work_height)


def test_plan_holder_release_and_retreat() -> None:
    plan = oracle_e0_table.build_e0_table_plan(POSE, CFG)
    lift_index = PHASE_NAMES.index("A3_holder_lift")
    release_index = PHASE_NAMES.index("C1_holder_release")
    retreat_index = PHASE_NAMES.index("C2_holder_retreat")
    homes = oracle_e0_table.home_targets(CFG)
    lifted = plan[lift_index].side_cmds["left"]
    released = plan[release_index].side_cmds["left"]
    # the release happens at the lifted pose (same EE target, jaws open)
    assert released.pos == lifted.pos and released.quat == lifted.quat
    assert released.gripper_q == pytest.approx(CFG.gripper_open_q)
    # the retreat ends exactly at the holder home; the end settle keeps it there
    assert plan[retreat_index].side_cmds["left"] == homes["left"]
    assert plan[-1].side_cmds["left"] == homes["left"]


def test_only_the_holder_pick_and_squeeze_follow_the_reset_pose() -> None:
    yawed = oracle.CubePose(POSE.center, math.radians(3.0))
    straight = oracle_e0_table.build_e0_table_plan(POSE, CFG)
    turned = oracle_e0_table.build_e0_table_plan(yawed, CFG)
    # the holder's table grasp follows the reset pose ...
    assert (
        np.linalg.norm(
            np.asarray(straight[0].side_cmds["left"].pos)
            - np.asarray(turned[0].side_cmds["left"].pos)
        )
        > 1e-3
    )
    # ... every later target is canonical (jitter-free)
    for index in range(2, len(straight)):
        for side in SIDES:
            assert straight[index].side_cmds[side] == turned[index].side_cmds[side], (
                straight[index].name,
                side,
            )
    # the receiver sees only canonical targets
    for index in range(len(straight)):
        assert straight[index].side_cmds["right"] == turned[index].side_cmds["right"]


def test_plan_has_no_wrist_rotation() -> None:
    """No phase turns a wrist: each arm keeps one orientation after the lift.

    The single exception is the holder's lift (A1/A2 -> A3), which removes the
    +/-3 deg reset yaw jitter from the cube - the same canonicalisation the E1
    lift performs (no dedicated wrist-roll phase anywhere).
    """
    plan = oracle_e0_table.build_e0_table_plan(POSE, CFG)
    lift_index = PHASE_NAMES.index("A3_holder_lift")
    for side in SIDES:
        first_canonical = tuple(plan[lift_index].side_cmds[side].quat)
        for ph in plan[lift_index:]:
            assert tuple(ph.side_cmds[side].quat) == first_canonical, (side, ph.name)
    # the holder pick phases share the jittered grasp orientation
    assert plan[0].side_cmds["left"].quat == plan[1].side_cmds["left"].quat
    # the receiver grasp orientation is the E0 45 deg tilted hand (pads parallel
    # to the cube faces); only the wrist-site off-axis term is kept honest here
    assert np.linalg.norm(np.asarray(EE_SITE_POS)) > 0.1
    assert math.radians(40.0) < CFG.grasp_tilt_rad < math.radians(50.0)


# -- success predicate ---------------------------------------------------------


def _gate_kwargs(**overrides: object) -> dict:
    kwargs = {
        "holder_pads_touching_cube": 0,
        "receiver_pads_touching_cube": 2,
        "joint_hold_ticks": 60,
        "cube_center": np.array([0.001, -0.001, CFG.work_height]),
        "min_cube_z": CFG.table_cube_center_z,
        "max_cube_rotation_deg": 3.0,
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "weld_drift_mm": 0.3,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
        "cfg": CFG,
    }
    kwargs.update(overrides)
    return kwargs


def test_verified_episode_numbers_pass_the_gate() -> None:
    ok, violations = oracle_e0_table.final_success(**_gate_kwargs())
    assert ok is True
    assert violations == []


@pytest.mark.parametrize(
    ("override", "label"),
    [
        ({"joint_hold_ticks": 10}, "joint_hold_ticks"),
        ({"holder_pads_touching_cube": 1}, "holder_still_touching"),
        ({"receiver_pads_touching_cube": 1}, "receiver_pads"),
        ({"cube_center": np.array([0.001, -0.001, CFG.work_height - 0.02])}, "z_off"),
        ({"cube_center": np.array([0.05, 0.0, CFG.work_height])}, "xy_off"),
        ({"min_cube_z": CFG.table_cube_center_z - 0.02}, "cube_dropped"),
        ({"max_cube_rotation_deg": 12.0}, "cube_rotation"),
        ({"cubelet_speed": 0.5}, "speed"),
        ({"cubelet_wspeed": 5.0}, "wspeed"),
        ({"finite": False}, "nonfinite"),
        ({"torques_saturated": True}, "torque_saturated"),
        ({"forbidden_contacts": True}, "forbidden_contact"),
        ({"weld_drift_mm": 3.0}, "weld_drift_mm"),
    ],
)
def test_gate_rejects_each_violation(override: dict, label: str) -> None:
    ok, violations = oracle_e0_table.final_success(**_gate_kwargs(**override))
    assert ok is False
    assert any(v.startswith(label) for v in violations), violations


def test_rotation_tolerance_is_inclusive() -> None:
    assert oracle_e0_table.final_success(**_gate_kwargs(max_cube_rotation_deg=10.0))[0] is True
    assert oracle_e0_table.final_success(**_gate_kwargs(max_cube_rotation_deg=10.1))[0] is False


def test_gate_center_follows_the_presentation_xy() -> None:
    shifted = E0TableConfig(presentation_xy=(0.05, 0.0))
    kwargs = _gate_kwargs(cfg=shifted, cube_center=np.array([0.051, 0.001, shifted.work_height]))
    assert oracle_e0_table.final_success(**kwargs)[0] is True
    kwargs["cube_center"] = np.array([0.0, 0.0, shifted.work_height])
    assert oracle_e0_table.final_success(**kwargs)[0] is False
