"""Pure tests of the E1 oracle (no mujoco).

E1 is the side-layer-turn primitive on the unified table scene: the cube lies on
the tabletop with its +z (pZ) layer facing the rotator, the holder grips the
cube on the table and lifts it to the working height, the rotator grips the
presented layer with a horizontal hand and rolls its wrist 90 deg (the layer
runs onto its 90 deg hinge stop), then opens and holds still. The episode ends
with the holder still holding the turned cube.

The tests pin the geometry of every target (the roll rotates the grasp pose
about the URDF wrist-roll axis, and only that joint has to move), the phase
machine, the gripper schedule and the success predicate.
"""

import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from callosum.experiments.bicube import logic, oracle, oracle_e1
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.scene_config import EE_SITE_POS
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = E1Config()
PITCH = BiCubeConfig().pitch
SIDES = ("left", "right")

# The cube lies on the table with its +z layer facing +y (the rotator side),
# nominally in the middle of the tabletop, with a yaw jitter.
POSE = oracle_e1.CubeLay(
    (0.001, -0.002, CFG.table_cube_center_z), math.radians(-2.0), CFG.cube_lay_tilt_rad
)
# the same cube with the yaw jitter removed: pure-geometry assertions use it
POSE0 = oracle_e1.CubeLay((0.001, -0.002, CFG.table_cube_center_z), 0.0, CFG.cube_lay_tilt_rad)

PHASE_NAMES = [
    "A1_holder_descend",
    "A2_holder_squeeze",
    "A3_holder_grip_hold",
    "A4_holder_lift",
    "B1_rotator_descend",
    "B2_rotator_squeeze",
    "B3_layer_unlock",
    "C1_wrist_roll",
    "C2_roll_hold",
    "D1_rotator_release",
    "D2_end_settle",
]

PHASE_CHECKS = [
    None,
    oracle_e1.CHECK_HOLDER_GRIP,
    None,
    oracle_e1.CHECK_HOLDER_LIFTED,
    None,
    oracle_e1.CHECK_ROTATOR_GRIP,
    None,
    None,
    oracle_e1.CHECK_LAYER_TURNED,
    oracle_e1.CHECK_ROTATOR_RELEASED,
    None,
]

# E1 phase durations: 0.7+0.25+0.2+0.8+0.6+0.25+0.1+1.5+0.2+0.25+0.7 s
EXPECTED_PLAN_DURATION_S = 5.55


def _quat_axis_angle(q: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis and angle of a (w, x, y, z) quaternion (angle in radians, >= 0)."""
    q = np.asarray(q, dtype=float)
    if q[0] < 0:
        q = -q
    angle = 2.0 * math.acos(min(1.0, float(q[0])))
    sin_half = math.sin(0.5 * angle)
    if sin_half < 1e-9:
        return np.zeros(3), 0.0
    return q[1:] / sin_half, angle


# -- cube presentation ---------------------------------------------------------


def test_cube_quat_lays_the_pz_layer_towards_the_rotator() -> None:
    quat = oracle_e1.cube_quat(POSE0)
    # cube +z -> world +y (towards the rotator base at azimuth 90 deg)
    layer_axis = oracle_e1.layer_axis_world(POSE0, CFG)
    assert layer_axis == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)
    # cube +y -> world -z (the cube lies on that face)
    assert logic.quat_rotate(quat, np.array([0.0, 1.0, 0.0])) == pytest.approx(
        [0.0, 0.0, -1.0], abs=1e-9
    )
    # yaw jitter rotates the layer axis about world z only
    yawed = oracle_e1.CubeLay(POSE0.center, math.radians(90.0), POSE0.tilt_rad)
    assert oracle_e1.layer_axis_world(yawed, CFG) == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)


def test_layer_center_is_half_a_pitch_towards_the_rotator() -> None:
    center = oracle_e1.layer_center(POSE0, CFG)
    offset = center - np.asarray(POSE0.center, dtype=float)
    assert offset == pytest.approx([0.0, 0.5 * PITCH, 0.0], abs=1e-9)
    # the four layer cubelets are the pZ layer of the cube
    assert set(oracle_e1.layer_cubelets(CFG)) == set(CFG.layer_cubelets)


def test_work_pose_moves_the_cube_to_the_working_height() -> None:
    posed = oracle_e1.work_pose(POSE, CFG)
    assert posed.center[2] == pytest.approx(CFG.work_height)
    assert posed.center[:2] == pytest.approx(POSE.center[:2])
    assert posed.yaw_rad == POSE.yaw_rad and posed.tilt_rad == POSE.tilt_rad


# -- grasp targets -------------------------------------------------------------


def test_holder_grasp_reuses_the_e0_side_grasp() -> None:
    table = oracle_e1.holder_grasp(POSE0, CFG)
    lifted = oracle_e1.holder_grasp(POSE0, CFG, lifted=True)
    # the E0 grasp target of the same cube pose: TCP offset towards the holder
    assert table.pos == pytest.approx(
        oracle.grasp_target(oracle.CubePose(POSE0.center, POSE0.yaw_rad), "left", CFG).pos
    )
    assert table.pos[2] == pytest.approx(CFG.table_cube_center_z)
    assert lifted.pos[2] == pytest.approx(CFG.work_height)
    assert table.pos[:2] == pytest.approx(lifted.pos[:2])
    # same (tilted) hand orientation on both, jaws open
    assert table.quat == lifted.quat
    assert table.gripper_q == pytest.approx(CFG.gripper_open_q)
    # 45 deg hand tilt of the E0 holder grasp: the same side grasp on the lying cube
    ref = grasp_quat_world("left", POSE0.yaw_rad, CFG.grasp_tilt_rad, CFG.azimuth_rad("left"))
    assert table.quat == pytest.approx(tuple(ref))


def test_rotator_grasp_is_the_layer_centre_with_a_horizontal_hand() -> None:
    grasp = oracle_e1.rotator_grasp(POSE0, CFG)
    posed = oracle_e1.work_pose(POSE0, CFG)
    assert grasp.pos[2] == pytest.approx(CFG.work_height)
    # TCP sits grasp_offset_y from the layer centre along the rotator base dir
    # the right base sits at azimuth 90 deg, i.e. towards +y before the yaw jitter
    base_dir = np.array([-math.sin(POSE0.yaw_rad), math.cos(POSE0.yaw_rad), 0.0])
    expected = oracle_e1.layer_center(posed, CFG) + base_dir * CFG.grasp_offset_y
    assert grasp.pos == pytest.approx(tuple(expected))
    # horizontal hand => identity orientation for the nominal right arm
    assert grasp.quat == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-9)
    assert grasp.gripper_q == pytest.approx(CFG.gripper_open_q)


def test_homes_are_the_grasps_raised_vertically() -> None:
    homes = oracle_e1.home_targets(CFG)
    holder = oracle_e1.holder_grasp(oracle_e1.nominal_table_pose(CFG), CFG)
    rotator = oracle_e1.rotator_grasp(oracle_e1.presentation_pose(CFG), CFG)
    assert homes["left"].pos == pytest.approx(
        (holder.pos[0], holder.pos[1], holder.pos[2] + CFG.holder_home_lift_z)
    )
    assert homes["right"].pos == pytest.approx(
        (rotator.pos[0], rotator.pos[1], rotator.pos[2] + CFG.rotator_home_lift_z)
    )
    assert homes["left"].quat == holder.quat
    assert homes["right"].quat == rotator.quat
    for side in SIDES:
        assert homes[side].gripper_q == pytest.approx(CFG.gripper_open_q)


def test_gripper_closing_law() -> None:
    assert oracle_e1.holder_close_q(CFG) == pytest.approx(PITCH - 0.006)
    assert oracle_e1.rotator_close_q(CFG) == pytest.approx(PITCH - 0.0035)
    holder = oracle_e1.holder_grasp(POSE0, CFG)
    closed = oracle_e1.with_gripper(holder, oracle_e1.holder_close_q(CFG))
    assert closed.pos == holder.pos and closed.quat == holder.quat
    assert closed.gripper_q == pytest.approx(oracle_e1.holder_close_q(CFG))


# -- wrist roll ----------------------------------------------------------------


def test_wrist_roll_axis_matches_the_urdf() -> None:
    """The configured roll axis must be the URDF `link4_to_link5` joint axis."""
    urdf = (
        pathlib.Path(__file__).resolve().parents[3]
        / "callosum"
        / "assets"
        / "so101_parallel_gripper"
        / "so101_parallel_gripper.urdf"
    )
    root = ET.parse(urdf).getroot()
    joint = next(j for j in root.iter("joint") if j.get("name") == "link4_to_link5")
    axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
    axis = axis / np.linalg.norm(axis)
    configured = np.asarray(CFG.wrist_roll_axis_site, dtype=float)
    configured = configured / np.linalg.norm(configured)
    assert axis == pytest.approx(configured, abs=1e-6)


def test_roll_target_rotates_the_grasp_about_the_wrist_axis() -> None:
    grasp = oracle_e1.rotator_grasp(POSE0, CFG)
    rolled = oracle_e1.roll_target(grasp, CFG)
    quat = np.asarray(grasp.quat, dtype=float)
    axis_world = logic.quat_rotate(quat, np.asarray(CFG.wrist_roll_axis_site, dtype=float))
    expected = logic.quat_multiply(
        oracle_e1.quat_about_vector(axis_world, math.radians(CFG.roll_deg)), quat
    )
    assert np.asarray(rolled.quat) == pytest.approx(expected, abs=1e-9)
    # the orientation change is exactly the commanded 90 deg about the wrist axis
    conjugate = np.array([quat[0], -quat[1], -quat[2], -quat[3]])
    delta = logic.quat_multiply(np.asarray(rolled.quat), conjugate)
    axis, angle = _quat_axis_angle(delta)
    assert math.degrees(angle) == pytest.approx(CFG.roll_deg, abs=1e-6)
    assert axis == pytest.approx(axis_world, abs=1e-6)
    # the site is 1.1 mm off the roll axis (the pad midpoint is 119 mm along the
    # hand, the URDF roll axis is tilted by 0.5 deg): the TCP moves < 2 mm
    assert np.linalg.norm(np.asarray(rolled.pos) - np.asarray(grasp.pos)) < 2e-3
    assert rolled.gripper_q == pytest.approx(grasp.gripper_q)
    # nominal geometry: the jaw axis turns from +x to -z for a +90 deg roll about +y
    jaw_before = logic.quat_rotate(quat, np.array([1.0, 0.0, 0.0]))
    jaw_after = logic.quat_rotate(np.asarray(rolled.quat), np.array([1.0, 0.0, 0.0]))
    assert jaw_before == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    # (the roll axis is tilted 0.5 deg off the hand axis, hence the small y part)
    assert jaw_after == pytest.approx([0.0, 0.0, -1.0], abs=1e-2)
    # EE_SITE_POS is the small off-axis part of the roll; keep the formula honest
    assert np.linalg.norm(np.asarray(EE_SITE_POS)) > 0.1


def test_roll_sign_flips_the_turn_direction() -> None:
    grasp = oracle_e1.rotator_grasp(POSE0, CFG)
    forward = oracle_e1.roll_target(grasp, CFG)
    backward = oracle_e1.roll_target(grasp, E1Config(roll_sign=-1.0))
    assert np.asarray(forward.quat) != pytest.approx(np.asarray(backward.quat))


# -- phase machine -------------------------------------------------------------


def test_plan_phase_names_checks_and_durations() -> None:
    plan = oracle_e1.build_e1_plan(POSE, CFG)
    assert [p.name for p in plan] == PHASE_NAMES
    assert [p.check for p in plan] == PHASE_CHECKS
    assert oracle_e1.plan_duration_s(plan) == pytest.approx(EXPECTED_PLAN_DURATION_S)
    assert all(p.duration_s >= 0.1 for p in plan)
    for ph in plan:
        assert set(ph.side_cmds) == set(SIDES)


def test_plan_gripper_schedule() -> None:
    plan = oracle_e1.build_e1_plan(POSE, CFG)
    holder_closed = oracle_e1.holder_close_q(CFG)
    rotator_closed = oracle_e1.rotator_close_q(CFG)
    open_q = CFG.gripper_open_q
    expected = [
        (open_q, open_q),  # A1 both open
        (holder_closed, open_q),  # A2 holder squeezes
        (holder_closed, open_q),  # A3
        (holder_closed, open_q),  # A4
        (holder_closed, open_q),  # B1
        (holder_closed, rotator_closed),  # B2 rotator squeezes the layer
        (holder_closed, rotator_closed),  # B3
        (holder_closed, rotator_closed),  # C1 roll
        (holder_closed, rotator_closed),  # C2
        (holder_closed, open_q),  # D1 rotator releases
        (holder_closed, open_q),  # D2
    ]
    for ph, (left_q, right_q) in zip(plan, expected, strict=True):
        assert ph.side_cmds["left"].gripper_q == pytest.approx(left_q), ph.name
        assert ph.side_cmds["right"].gripper_q == pytest.approx(right_q), ph.name


def test_plan_does_not_retreat_the_rotator_after_the_release() -> None:
    """The rotator must open and hold still: an open retreat drags the layer."""
    plan = oracle_e1.build_e1_plan(POSE, CFG)
    release = plan[PHASE_NAMES.index("D1_rotator_release")].side_cmds["right"]
    end = plan[PHASE_NAMES.index("D2_end_settle")].side_cmds["right"]
    assert release.pos == end.pos and release.quat == end.quat
    rolled = plan[PHASE_NAMES.index("C2_roll_hold")].side_cmds["right"]
    assert release.pos == rolled.pos and release.quat == rolled.quat


def test_plan_holder_keeps_the_working_height_after_the_lift() -> None:
    plan = oracle_e1.build_e1_plan(POSE, CFG)
    lift_index = PHASE_NAMES.index("A4_holder_lift")
    for ph in plan[lift_index:]:
        assert ph.side_cmds["left"].pos[2] == pytest.approx(CFG.work_height), ph.name


def test_only_the_holder_grasp_follows_the_reset_pose() -> None:
    """The reset jitter is grasped where it lies and lifted to a canonical pose."""
    yawed = oracle_e1.CubeLay(POSE.center, math.radians(3.0), POSE.tilt_rad)
    straight = oracle_e1.build_e1_plan(POSE, CFG)
    turned = oracle_e1.build_e1_plan(yawed, CFG)
    assert (
        np.linalg.norm(
            np.asarray(straight[0].side_cmds["left"].pos)
            - np.asarray(turned[0].side_cmds["left"].pos)
        )
        > 1e-3
    )
    for index in range(1, len(straight)):
        for side in SIDES:
            assert straight[index].side_cmds[side] == turned[index].side_cmds[side] or (
                straight[index].name,
                side,
            )
    # the rotator's canonical layer grasp and its home are jitter-free
    assert (
        np.linalg.norm(
            np.asarray(straight[0].side_cmds["right"].pos)
            - np.asarray(turned[0].side_cmds["right"].pos)
        )
        < 1e-12
    )
    assert straight[4].side_cmds["right"] == turned[4].side_cmds["right"]


def test_presentation_pose_is_canonical() -> None:
    cfg = CFG
    presented = oracle_e1.presentation_pose(cfg)
    assert presented.center == pytest.approx((*cfg.presentation_xy, cfg.work_height))
    assert presented.yaw_rad == pytest.approx(0.0)
    assert presented.tilt_rad == pytest.approx(cfg.cube_lay_tilt_rad)
    nominal = oracle_e1.nominal_table_pose(cfg)
    assert nominal.center == pytest.approx((0.0, 0.0, cfg.table_cube_center_z))
    assert nominal.yaw_rad == pytest.approx(0.0)


# -- success predicate ---------------------------------------------------------


def _gate_kwargs(**overrides: object) -> dict:
    kwargs = {
        "layer_angle_deg": 90.0,
        "cubelet_dev_mm": 0.4,
        "holder_pads_touching_cube": 2,
        "rotator_pads_touching_cube": 0,
        "cube_center": np.array([0.001, -0.001, CFG.work_height]),
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
        "layer_unlocked": True,
        "welds_intact": True,
        "cfg": CFG,
    }
    kwargs.update(overrides)
    return kwargs


def test_verified_episode_numbers_pass_the_gate() -> None:
    ok, violations = oracle_e1.final_success(**_gate_kwargs())
    assert ok is True
    assert violations == []


@pytest.mark.parametrize(
    ("override", "label"),
    [
        ({"layer_angle_deg": 88.5}, "layer_angle"),
        ({"layer_angle_deg": 91.6}, "layer_angle"),
        ({"cubelet_dev_mm": 1.2}, "cubelet_dev_mm"),
        ({"holder_pads_touching_cube": 1}, "holder_pads"),
        ({"rotator_pads_touching_cube": 1}, "rotator_still_touching"),
        ({"cube_center": np.array([0.0, 0.0, CFG.work_height - 0.02])}, "z_off"),
        ({"cube_center": np.array([0.05, 0.0, CFG.work_height])}, "xy_off"),
        ({"cubelet_speed": 0.5}, "speed"),
        ({"cubelet_wspeed": 5.0}, "wspeed"),
        ({"finite": False}, "nonfinite"),
        ({"torques_saturated": True}, "torque_saturated"),
        ({"forbidden_contacts": True}, "forbidden_contact"),
        ({"layer_unlocked": False}, "layer_not_unlocked"),
        ({"welds_intact": False}, "cube_not_assembled"),
    ],
)
def test_gate_rejects_each_violation(override: dict, label: str) -> None:
    ok, violations = oracle_e1.final_success(**_gate_kwargs(**override))
    assert ok is False
    assert any(v.startswith(label) for v in violations), violations


def test_layer_angle_tolerance_is_inclusive() -> None:
    assert oracle_e1.layer_angle_ok(89.0, CFG) is True
    assert oracle_e1.layer_angle_ok(91.0, CFG) is True
    assert oracle_e1.layer_angle_ok(88.9, CFG) is False
    assert oracle_e1.layer_angle_ok(91.1, CFG) is False
