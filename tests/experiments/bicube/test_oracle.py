"""Pure tests of the E0 oracle phase machine (no mujoco)."""

import math

import numpy as np
import pytest

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = Scene2Config()
PITCH = BiCubeConfig().pitch

CUBE = oracle.CubePose((0.001, -0.002, CFG.table_top_z + PITCH), math.radians(-2.0))


@pytest.fixture
def plan() -> list[oracle.Phase]:
    return oracle.build_e0_plan(CUBE, CFG)


def test_phase_order_and_names(plan) -> None:
    names = [p.name for p in plan]
    assert names == [
        "A0_holder_rotate",
        "A1_holder_hover",
        "A2_holder_pregrasp",
        "A3_holder_approach",
        "A4_holder_squeeze",
        "B1_lift",
        "B2_lift",
        "B3_lift",
        "B4_lift",
        "B5_lift",
        "B6_lift",
        "C1_lower",
        "C2_lower",
        "C3_lower",
        "C4_lower",
        "C5_lower",
        "C6_lower",
        "D_holder_release",
        "D2_holder_retreat",
        "D3_holder_roll_home",
        "E0_receiver_rotate",
        "E1_receiver_hover",
        "E2_receiver_pregrasp",
        "E3_receiver_approach",
        "E4_receiver_squeeze",
        "F1_receiver_lift",
        "F2_receiver_lift",
        "F3_receiver_lift",
        "F4_receiver_lift",
        "F5_receiver_lift",
        "F6_receiver_lift",
        "G_settle",
    ]


def test_phase_checks(plan) -> None:
    checks = [p.check for p in plan]
    assert checks == [
        None,  # A0 holder rotate
        None,  # A1 holder hover
        None,  # A2 holder pregrasp
        None,  # A3 holder approach
        oracle.CHECK_HOLDER_GRIP,
        None,  # B1 lift
        None,  # B2 lift
        None,  # B3 lift
        None,  # B4 lift
        None,  # B5 lift
        oracle.CHECK_LIFTED,
        None,  # C1 lower
        None,  # C2 lower
        None,  # C3 lower
        None,  # C4 lower
        None,  # C5 lower
        None,  # C6 lower
        oracle.CHECK_PLACED,
        None,  # D2 holder retreat
        None,  # D3 holder roll home
        None,  # E0 receiver rotate
        None,  # E1 receiver hover
        None,  # E2 receiver pregrasp
        None,  # E3 receiver approach
        oracle.CHECK_RECEIVER_GRIP,
        None,  # F1 receiver lift
        None,  # F2 receiver lift
        None,  # F3 receiver lift
        None,  # F4 receiver lift
        None,  # F5 receiver lift
        oracle.CHECK_LIFTED,
        None,  # G settle
    ]


def test_phase_durations_are_control_quanta(plan) -> None:
    """Every phase is a multiple of the 0.2 s decision quantum (>= 0.2 s)."""
    for ph in plan:
        assert ph.duration_s >= 0.2
        ticks = ph.duration_s / CFG.control_dt
        assert ticks == int(ticks)
    assert oracle.plan_duration_s(plan) == pytest.approx(sum(p.duration_s for p in plan))


def test_holder_grasps_before_receiver(plan) -> None:
    by_name = {p.name: p for p in plan}
    # the holder closes at its squeeze and holds through the lift/lower
    for name in (
        "A4_holder_squeeze",
        "B1_lift",
        "B2_lift",
        "B3_lift",
        "B4_lift",
        "B5_lift",
        "B6_lift",
        "C1_lower",
        "C2_lower",
        "C3_lower",
        "C4_lower",
        "C5_lower",
        "C6_lower",
    ):
        assert by_name[name].side_cmds["left"].gripper_q == CFG.gripper_close_q
    assert by_name["D_holder_release"].side_cmds["left"].gripper_q == CFG.gripper_open_q
    # the receiver stays open until its squeeze, then stays closed
    for name in (
        "A0_holder_rotate",
        "A1_holder_hover",
        "A2_holder_pregrasp",
        "A3_holder_approach",
        "A4_holder_squeeze",
        "B1_lift",
        "B2_lift",
        "B3_lift",
        "B4_lift",
        "B5_lift",
        "B6_lift",
        "C1_lower",
        "C2_lower",
        "C3_lower",
        "C4_lower",
        "C5_lower",
        "C6_lower",
        "D_holder_release",
        "D2_holder_retreat",
        "D3_holder_roll_home",
        "E0_receiver_rotate",
        "E1_receiver_hover",
        "E2_receiver_pregrasp",
        "E3_receiver_approach",
    ):
        assert by_name[name].side_cmds["right"].gripper_q == CFG.gripper_open_q
    for name in (
        "E4_receiver_squeeze",
        "F1_receiver_lift",
        "F2_receiver_lift",
        "F3_receiver_lift",
        "G_settle",
    ):
        assert by_name[name].side_cmds["right"].gripper_q == CFG.gripper_close_q


def test_grasp_site_follows_the_jittered_cube(plan) -> None:
    """The lift target = the grasp target raised by lift_height, same xy."""
    by_name = {p.name: p for p in plan}
    grasp = by_name["A3_holder_approach"].side_cmds["left"]
    lift = by_name["B6_lift"].side_cmds["left"]
    assert lift.pos[0] == pytest.approx(grasp.pos[0])
    assert lift.pos[1] == pytest.approx(grasp.pos[1])
    assert lift.pos[2] == pytest.approx(grasp.pos[2] + CFG.lift_height)
    # grasp depth: 31 mm toward the holder from the cube centre, along its yaw
    c = np.asarray(CUBE.center)
    yaw = CUBE.yaw_rad
    expected_y = c[1] - CFG.grasp_offset_y * math.cos(yaw)
    assert grasp.pos[1] == pytest.approx(expected_y, abs=1e-9)
    assert grasp.pos[2] == pytest.approx(c[2])


def test_receiver_grasps_at_the_table_pose(plan) -> None:
    """The receiver's table-level grasp TCP sits along its own base direction."""
    by_name = {p.name: p for p in plan}
    r_grasp = by_name["E3_receiver_approach"].side_cmds["right"]
    yaw = CUBE.yaw_rad
    # the receiver stands on +x (azimuth 0): its TCP offset is along +x
    expected_x = CUBE.center[0] + CFG.grasp_offset_y * math.cos(yaw)
    expected_y = CUBE.center[1] + CFG.grasp_offset_y * math.sin(yaw)
    assert r_grasp.pos[0] == pytest.approx(expected_x, abs=1e-9)
    assert r_grasp.pos[1] == pytest.approx(expected_y, abs=1e-9)
    assert r_grasp.pos[2] == pytest.approx(CUBE.center[2] + CFG.grasp_z_offset, abs=1e-9)
    # the receiver's final lift mirrors the holder's (same band, same height)
    r_lift = by_name["F6_receiver_lift"].side_cmds["right"]
    assert r_lift.pos[2] == pytest.approx(r_grasp.pos[2] + CFG.lift_height)


def test_pregrasp_backs_off_along_fingers(plan) -> None:
    by_name = {p.name: p for p in plan}
    pre = by_name["A2_holder_pregrasp"].side_cmds["left"]
    grasp = by_name["A3_holder_approach"].side_cmds["left"]
    delta = np.asarray(grasp.pos) - np.asarray(pre.pos)
    assert np.linalg.norm(delta) == pytest.approx(CFG.approach_depth, abs=1e-9)
    # the back-off is along the finger direction (-y of the site frame)
    fingers = np.asarray(logic_rot(grasp.quat))
    assert delta == pytest.approx(CFG.approach_depth * fingers, abs=1e-9)


def logic_rot(quat):
    from callosum.experiments.bicube import logic

    return logic.quat_rotate(np.asarray(quat), np.array([0.0, -1.0, 0.0]))  # fingers = -y_site


def test_grasp_orientation_yaws_with_the_cube() -> None:
    """The site closing direction must stay perpendicular to the yawed faces."""
    grasp = oracle.build_e0_plan(CUBE, CFG)[3].side_cmds["left"]
    yaw = CUBE.yaw_rad
    # the site x axis in world: apply the quat to (1, 0, 0)
    from callosum.experiments.bicube import logic

    x_axis = logic.quat_rotate(np.asarray(grasp.quat), np.array([1.0, 0.0, 0.0]))
    expected = -logic.quat_rotate(logic.quat_about_axis("z", yaw), np.array([1.0, 0.0, 0.0]))
    assert x_axis == pytest.approx(expected, abs=1e-9)
    assert grasp_quat_world(
        "left", yaw, CFG.grasp_tilt_rad, CFG.azimuth_rad("left")
    ) == pytest.approx(np.asarray(grasp.quat), abs=1e-12)


def test_receiver_jaws_span_the_adjacent_faces() -> None:
    """The +x receiver's jaw axis is the yawed world y (grips pY and nY)."""
    plan = oracle.build_e0_plan(CUBE, CFG)
    by_name = {p.name: p for p in plan}
    grasp = by_name["E3_receiver_approach"].side_cmds["right"]
    yaw = CUBE.yaw_rad
    from callosum.experiments.bicube import logic

    x_axis = logic.quat_rotate(np.asarray(grasp.quat), np.array([1.0, 0.0, 0.0]))
    expected = -logic.quat_rotate(logic.quat_about_axis("z", yaw), np.array([0.0, 1.0, 0.0]))
    assert x_axis == pytest.approx(expected, abs=1e-9)


def test_plan_is_deterministic() -> None:
    p1 = oracle.build_e0_plan(CUBE, CFG)
    p2 = oracle.build_e0_plan(CUBE, CFG)
    for a, b in zip(p1, p2):
        assert a == b


def test_plan_duration_budget() -> None:
    """The full episode stays well under the ~40 s local sim budget."""
    dur = oracle.plan_duration_s(oracle.build_e0_plan(CUBE, CFG))
    assert 8.0 < dur < 32.0


def _mk(**kw):
    from callosum.experiments.bicube.scene_config import Scene2Config

    return Scene2Config(**kw)


def test_final_success_predicate() -> None:
    cfg = _mk()
    center = np.array([0.001, -0.001, cfg.table_top_z + PITCH + cfg.lift_height])
    common = {
        "pads_touching_cube": 2,
        "cube_center": center,
        "grasp_center_z": float(center[2]),
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
        "weld_drift_mm": 0.05,
        "cfg": cfg,
    }
    ok, violations = oracle.final_success(**common)
    assert ok and violations == []

    cases = [
        ({"pads_touching_cube": 1}, "receiver_grip_contacts=1"),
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
        ok, violations = oracle.final_success(**{**common, **override})
        assert not ok
        assert any(v.startswith(fragment.split("=")[0]) for v in violations), (
            fragment,
            violations,
        )


def test_sides_contract() -> None:
    """The holder is the left arm and the receiver the right one in E0."""
    plan = oracle.build_e0_plan(CUBE, CFG)
    by_name = {p.name: p for p in plan}
    assert set(by_name["A3_holder_approach"].side_cmds) == {"left", "right"}
    # the receiver's first motion target is its home pose
    home = oracle.home_target("right", CUBE.center[2] + CFG.home_lift_z, CFG)
    assert by_name["E0_receiver_rotate"].side_cmds["right"].pos == home.pos
