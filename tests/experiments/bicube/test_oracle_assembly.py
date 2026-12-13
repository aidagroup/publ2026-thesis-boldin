"""Pure tests of the assembly oracle: E1 plan reuse, move plans and the success gate.

The assembly oracle chains the verified E1 primitive: the pick/lift phases are the
E1 A1-A4 phases (same targets, checks and durations), and every move is the E1
side-layer turn applied to the presented layer (the roll target is the grasp
pose rotated about the E1 wrist-roll axis, with the presentation's sign). The
plans are pure data, so these tests need neither mujoco nor a simulator.
"""

import math

import numpy as np
import pytest

from callosum.experiments.bicube import cube_logic, cube_solver, logic, oracle_e1
from callosum.experiments.bicube import oracle_assembly as oa
from callosum.experiments.bicube.assembly_config import AssemblyConfig
from callosum.experiments.bicube.scene_config import SIDES

CFG = AssemblyConfig()
CFG_D = AssemblyConfig(presented_layer="D")
POSE = oracle_e1.CubeLay((0.003, -0.002, CFG.table_cube_center_z), 0.02, CFG.cube_lay_tilt_rad)


def _relative_rotation(q_from, q_to):
    """World rotation angle (deg) and axis taking ``q_from`` to ``q_to``."""
    conjugate = np.array([q_from[0], -q_from[1], -q_from[2], -q_from[3]])
    delta = logic.quat_multiply(q_to, conjugate)
    if delta[0] < 0.0:
        delta = -delta
    angle = math.degrees(2.0 * math.acos(float(np.clip(delta[0], -1.0, 1.0))))
    axis = delta[1:]
    norm = float(np.linalg.norm(axis))
    return angle, axis / norm if norm > 1e-9 else axis


# -- E1 target reuse -----------------------------------------------------------


def test_home_targets_match_the_e1_home_layout() -> None:
    ours = oa.home_targets(CFG)
    e1 = oracle_e1.home_targets(CFG)
    assert set(ours) == set(e1) == set(SIDES)
    for side in SIDES:
        assert ours[side] == e1[side]


def test_holder_grasp_matches_the_e1_grasp() -> None:
    assert oa.holder_grasp(POSE, CFG) == oracle_e1.holder_grasp(POSE, CFG)
    assert oa.holder_grasp(POSE, CFG, lifted=True) == oracle_e1.holder_grasp(POSE, CFG, lifted=True)
    lifted = oa.holder_grasp(POSE, CFG, lifted=True)
    assert lifted.pos[2] == pytest.approx(CFG.work_height)


def test_turner_grasp_matches_the_e1_rotator_grasp() -> None:
    presentation = oa.presentation_pose(CFG)
    assert oa.turner_grasp(presentation, CFG) == oracle_e1.rotator_grasp(presentation, CFG)
    # both presentations grasp the same band: the nZ layer is presented at +y too
    assert oa.turner_grasp(oa.presentation_pose(CFG_D), CFG_D) == oa.turner_grasp(presentation, CFG)


def test_turner_grasp_sits_on_the_presented_layer() -> None:
    """The TCP is `grasp_offset_y` from the layer centre towards the turner (+y)."""
    presentation = oa.presentation_pose(CFG)
    target = oa.turner_grasp(presentation, CFG)
    layer_centre = oracle_e1.layer_center(presentation, CFG)
    offset = np.asarray(target.pos) - layer_centre
    assert offset[1] == pytest.approx(CFG.grasp_offset_y)
    assert offset[0] == pytest.approx(0.0, abs=1e-9)
    assert offset[2] == pytest.approx(0.0, abs=1e-9)
    # ... and the layer itself is on the turner's side of the cube centre
    assert layer_centre[1] > presentation.center[1]
    # the D presentation also presents its layer at +y
    layer_d = oracle_e1.layer_center(oa.presentation_pose(CFG_D), CFG_D)
    assert layer_d[1] > oa.presentation_pose(CFG_D).center[1]


# -- pick / turn / end plans ---------------------------------------------------


def test_pick_from_table_plan_reuses_the_e1_phases() -> None:
    ours = oa.pick_from_table_plan(POSE, CFG)
    e1 = oracle_e1.build_e1_plan(POSE, CFG)[:4]
    assert [phase.name for phase in ours] == [phase.name for phase in e1]
    assert [phase.duration_s for phase in ours] == [phase.duration_s for phase in e1]
    assert [phase.check for phase in ours] == [
        None,
        oracle_e1.CHECK_HOLDER_GRIP,
        None,
        oracle_e1.CHECK_HOLDER_LIFTED,
    ]
    for ours_phase, e1_phase in zip(ours, e1, strict=True):
        assert isinstance(ours_phase, oa.AssemblyPhase)
        assert ours_phase.move is None
        assert set(ours_phase.side_cmds) == set(SIDES)
        for side in SIDES:
            assert ours_phase.side_cmds[side] == e1_phase.side_cmds[side]
    # the holder descends to the jittered table grasp and ends at the presentation
    assert ours[0].side_cmds[CFG.holder_side].pos[2] == pytest.approx(POSE.center[2], abs=1e-3)
    assert ours[-1].side_cmds[CFG.holder_side].pos[2] == pytest.approx(CFG.work_height)


def test_turn_plan_structure_and_labels() -> None:
    plan = oa.turn_plan(CFG, cube_logic.Move.U, index=1)
    assert len(plan) == 6
    assert [phase.name for phase in plan] == [
        "M1_turner_approach",
        "M1_turner_squeeze",
        "M1_unlock_settle",
        "M1_roll",
        "M1_roll_hold",
        "M1_turner_release",
    ]
    assert [phase.check for phase in plan] == [
        None,
        oa.CHECK_TURNER_GRIP,
        None,
        None,
        oa.CHECK_MOVE_TURNED,
        oa.CHECK_TURNER_RELEASED,
    ]
    assert all(phase.move is cube_logic.Move.U for phase in plan)
    # the holder keeps holding the lifted cube in every phase
    holder_targets = [phase.side_cmds[CFG.holder_side] for phase in plan]
    assert all(target == holder_targets[0] for target in holder_targets)
    assert holder_targets[0].gripper_q == pytest.approx(oa.holder_close_q(CFG))
    # the turner approaches open, squeezes, rolls with the jaws closed, and
    # releases at the rolled pose (it deliberately does not retreat or unwind:
    # open pads drag the cube when they move near it)
    turner = [phase.side_cmds[CFG.turner_side] for phase in plan]
    assert turner[0].gripper_q == pytest.approx(CFG.gripper_open_q)
    assert turner[1].gripper_q == pytest.approx(oa.turner_close_q(CFG))
    assert turner[3].gripper_q == pytest.approx(oa.turner_close_q(CFG))
    assert turner[5].gripper_q == pytest.approx(CFG.gripper_open_q)
    assert turner[5].pos == turner[4].pos
    assert turner[5].quat == turner[4].quat
    # the approach is a pure descend (same orientation as the grasp)
    angle, _axis = _relative_rotation(turner[0].quat, turner[1].quat)
    assert angle == pytest.approx(0.0, abs=1e-6)


def test_later_move_regrips_at_the_rolled_pose() -> None:
    """A second move starts where the first one left the turner (no open motion)."""
    plan = oa.turn_plan(
        CFG,
        cube_logic.Move.U_PRIME,
        index=2,
        wrist_roll_before_deg=-90.0,
        approach_from_home=False,
    )
    assert [phase.name for phase in plan] == [
        "M2_turner_squeeze",
        "M2_unlock_settle",
        "M2_roll",
        "M2_roll_hold",
        "M2_turner_release",
    ]
    assert [phase.check for phase in plan] == [
        oa.CHECK_TURNER_GRIP,
        None,
        None,
        oa.CHECK_MOVE_TURNED,
        oa.CHECK_TURNER_RELEASED,
    ]
    turner = [phase.side_cmds[CFG.turner_side] for phase in plan]
    gaze_closed = oracle_e1.with_gripper(
        oa.turner_grasp(oa.presentation_pose(CFG), CFG), oa.turner_close_q(CFG)
    )
    rolled_before = oa.roll_target_deg(gaze_closed, CFG, -90.0)
    # the squeeze closes the jaws at the pose the previous move left the turner
    assert turner[0].pos == rolled_before.pos
    assert turner[0].quat == rolled_before.quat
    assert turner[0].gripper_q == pytest.approx(oa.turner_close_q(CFG))
    # ... and the roll continues to the accumulated -180 deg
    assert turner[2] == oracle_e1.with_gripper(
        oa.roll_target_deg(gaze_closed, CFG, -180.0), oa.turner_close_q(CFG)
    )


def test_turn_plan_roll_geometry_uses_the_e1_wrist_axis() -> None:
    presentation = oa.presentation_pose(CFG)
    grasp = oa.turner_grasp(presentation, CFG)
    closed = oracle_e1.with_gripper(grasp, oa.turner_close_q(CFG))
    plan = oa.turn_plan(CFG, cube_logic.Move.U)
    rolled = plan[3].side_cmds[CFG.turner_side]
    # the U presentation is the verified E1 geometry: +90 about the wrist axis
    assert rolled == oracle_e1.roll_target(closed, CFG)
    angle, axis = _relative_rotation(np.asarray(closed.quat), np.asarray(rolled.quat))
    assert angle == pytest.approx(90.0, abs=1e-6)
    wrist_axis = logic.quat_rotate(np.asarray(closed.quat), np.asarray(CFG.wrist_roll_axis_site))
    assert float(np.dot(axis, wrist_axis)) == pytest.approx(1.0, abs=1e-6)
    # the primed move rolls the other way about the same axis
    plan_prime = oa.turn_plan(CFG, cube_logic.Move.U_PRIME)
    rolled_prime = plan_prime[3].side_cmds[CFG.turner_side]
    angle, axis = _relative_rotation(np.asarray(closed.quat), np.asarray(rolled_prime.quat))
    assert angle == pytest.approx(90.0, abs=1e-6)
    assert float(np.dot(axis, wrist_axis)) == pytest.approx(-1.0, abs=1e-6)
    # ... exactly as the E1 roll target with a -90 roll
    assert rolled_prime == oracle_e1.roll_target(closed, cfg_with_roll(CFG, -90.0))


def cfg_with_roll(cfg: AssemblyConfig, angle_deg: float) -> AssemblyConfig:
    """A copy of ``cfg`` whose E1 roll angle is ``angle_deg`` (test helper)."""
    from dataclasses import replace

    return replace(cfg, roll_deg=angle_deg, roll_sign=1.0)


def test_d_presentation_flips_the_roll_sign() -> None:
    grasp = oa.turner_grasp(oa.presentation_pose(CFG_D), CFG_D)
    closed = oracle_e1.with_gripper(grasp, oa.turner_close_q(CFG_D))
    plan = oa.turn_plan(CFG_D, cube_logic.Move.D)
    rolled = plan[3].side_cmds[CFG_D.turner_side]
    angle, axis = _relative_rotation(np.asarray(closed.quat), np.asarray(rolled.quat))
    assert angle == pytest.approx(90.0, abs=1e-6)
    wrist_axis = logic.quat_rotate(np.asarray(closed.quat), np.asarray(CFG_D.wrist_roll_axis_site))
    # the D presentation rolls the opposite way about the same wrist axis
    assert float(np.dot(axis, wrist_axis)) == pytest.approx(-1.0, abs=1e-6)
    # the same `Move.D` on the U presentation is rejected (wrong layer)
    with pytest.raises(ValueError, match="presents the 'U' layer"):
        oa.turn_plan(CFG, cube_logic.Move.D)


def test_turn_plan_rejects_a_turner_on_the_wrong_side() -> None:
    swapped = AssemblyConfig(holder_side="right", turner_side="left")
    with pytest.raises(ValueError, match="turner on the cube's"):
        oa.turn_plan(swapped, cube_logic.Move.U)


def test_concatenate_and_build_plan() -> None:
    moves = [cube_logic.Move.U_PRIME, cube_logic.Move.U_PRIME]
    plan = oa.build_assembly_plan(POSE, CFG, moves)
    # pick (4) + first move (approach + 5) + one re-grasp move (5) + settle (1)
    assert len(plan) == 4 + 6 + 5 * (len(moves) - 1) + 1
    assert plan[-1].name == "Z_end_settle"
    assert oa.plan_moves(plan) == tuple(moves)
    # every phase addresses both configured arms
    for phase in plan:
        assert set(phase.side_cmds) == set(SIDES)
    # the duration is the sum of the configured phases
    per_move = (
        CFG.dur_turner_squeeze_s
        + CFG.dur_move_unlock_s
        + CFG.dur_move_roll_s
        + CFG.dur_move_hold_s
        + CFG.dur_turner_release_s
    )
    expected = (
        CFG.dur_reach_s
        + CFG.dur_squeeze_s
        + CFG.dur_grip_hold_s
        + CFG.dur_lift_s
        + CFG.dur_turner_approach_s
        + len(moves) * per_move
        + CFG.dur_assembly_end_s
    )
    assert oa.plan_duration_s(plan) == pytest.approx(expected)
    # the third (single) move is not rewritten by the wrist-range rule
    single = oa.build_assembly_plan(POSE, CFG, [cube_logic.Move.U])
    assert oa.plan_duration_s(single) == pytest.approx(
        CFG.dur_reach_s
        + CFG.dur_squeeze_s
        + CFG.dur_grip_hold_s
        + CFG.dur_lift_s
        + CFG.dur_turner_approach_s
        + per_move
        + CFG.dur_assembly_end_s
    )
    # concatenation keeps the order
    first = oa.pick_from_table_plan(POSE, CFG)
    second = oa.turn_plan(CFG, cube_logic.Move.U, index=1)
    assert oa.concatenate_plans([first, second]) == first + second
    assert oa.concatenate_plans([]) == []


def test_empty_move_list_is_pick_and_settle() -> None:
    plan = oa.build_assembly_plan(POSE, CFG, [])
    assert [phase.name for phase in plan] == [
        "A1_holder_descend",
        "A2_holder_squeeze",
        "A3_holder_grip_hold",
        "A4_holder_lift",
        "Z_end_settle",
    ]
    assert oa.plan_moves(plan) == ()


def test_end_settle_keeps_the_holder_closed() -> None:
    turner_final = oa.turner_final_target(CFG, 90.0)
    plan = oa.end_settle_plan(CFG, turner_final)
    assert len(plan) == 1
    phase = plan[0]
    assert phase.check is None
    assert phase.side_cmds[CFG.holder_side].gripper_q == pytest.approx(oa.holder_close_q(CFG))
    assert phase.side_cmds[CFG.turner_side] == turner_final
    assert turner_final.gripper_q == pytest.approx(CFG.gripper_open_q)
    # the final pose matches the last release target of the plan (no motion in
    # the settle phase: the pass-1 boundary solver can skip it)
    single_plan = oa.build_assembly_plan(POSE, CFG, [cube_logic.Move.U])
    release = single_plan[-2]
    assert release.name == "M1_turner_release"
    assert release.side_cmds[CFG.turner_side] == turner_final


# -- executable move list -----------------------------------------------------


def test_executable_moves_keep_two_chains_off_the_wrist_stop() -> None:
    """A two-move block is re-expressed as its primed pair (X^2 == X'^2)."""
    state = cube_logic.apply_moves(cube_logic.SOLVED, [cube_logic.Move.U] * 2)
    moves = [cube_logic.Move.U, cube_logic.Move.U]
    rewritten = oa.executable_moves(CFG, moves)
    assert rewritten == (cube_logic.Move.U_PRIME, cube_logic.Move.U_PRIME)
    assert cube_logic.apply_moves(state, rewritten) == cube_logic.apply_moves(state, moves)
    # the rewritten chain rolls the wrist to -180 deg (inside the usable window)
    assert sum(oa.roll_angle_deg(CFG, move) for move in rewritten) == pytest.approx(-180.0)
    # single moves are used as given (either direction is reachable)
    assert oa.executable_moves(CFG, [cube_logic.Move.U]) == (cube_logic.Move.U,)
    assert oa.executable_moves(CFG, [cube_logic.Move.U_PRIME]) == (cube_logic.Move.U_PRIME,)
    assert oa.executable_moves(CFG, []) == ()
    # the D presentation naturally rolls negatively for its D moves
    d_chain = [cube_logic.Move.D, cube_logic.Move.D]
    assert oa.executable_moves(CFG_D, d_chain) == tuple(d_chain)
    assert oa.executable_moves(CFG_D, [cube_logic.Move.D_PRIME] * 2) == tuple(
        [cube_logic.Move.D] * 2
    )


def test_executable_moves_reject_unreachable_chains() -> None:
    with pytest.raises(ValueError, match="wrist"):
        oa.executable_moves(CFG, [cube_logic.Move.U] * 3)
    with pytest.raises(ValueError, match="presents the 'U' layer"):
        oa.executable_moves(CFG, [cube_logic.Move.D])


# -- scramble / solver integration --------------------------------------------


def test_random_scramble_solves_with_presented_layer_moves() -> None:
    for seed in range(24):
        rng = np.random.default_rng(seed)
        moves = oa.random_scramble(CFG, rng)
        state = oa.scramble_moves(CFG, moves)
        solution = cube_solver.solve_moves(state)
        assert cube_logic.is_solved(cube_logic.apply_moves(state, solution))
        assert all(oa.move_layer(move) == CFG.presented_layer for move in solution)
        # the presented-layer subgroup is Z4: the solution is at most two moves
        assert len(solution) <= 2


def test_d_presentation_scrambles_the_other_layer() -> None:
    for seed in range(8):
        moves = oa.random_scramble(CFG_D, np.random.default_rng(seed))
        assert moves and all(oa.move_layer(move) == "D" for move in moves)
        state = oa.scramble_moves(CFG_D, moves)
        solution = cube_solver.solve_moves(state)
        assert all(oa.move_layer(move) == "D" for move in solution)
        assert cube_logic.is_solved(cube_logic.apply_moves(state, solution))


# -- success predicate ---------------------------------------------------------


def _success_kwargs(**overrides):
    kwargs = {
        "solved": True,
        "state_matches_plan": True,
        "state_error": None,
        "weld_dev_mm": 0.1,
        "holder_pads_touching_cube": 2,
        "turner_pads_touching_cube": 0,
        "move_errors_deg": (0.02, 0.1),
        "cube_center": np.array([0.0, 0.0, CFG.work_height]),
        "cube_rotation_deg": 5.0,
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
    }
    kwargs.update(overrides)
    return kwargs


def test_final_success_accepts_a_clean_solve() -> None:
    ok, violations = oa.final_success(cfg=CFG, **_success_kwargs())
    assert ok, violations
    assert violations == []


@pytest.mark.parametrize(
    ("overrides", "label"),
    [
        ({"solved": False}, "not_solved"),
        ({"state_matches_plan": False}, "state_mismatch"),
        ({"move_errors_deg": (0.02, 2.0)}, "move2_angle_err"),
        ({"weld_dev_mm": 5.0}, "weld_dev_mm"),
        ({"holder_pads_touching_cube": 1}, "holder_pads"),
        ({"turner_pads_touching_cube": 2}, "turner_still_touching"),
        ({"cube_center": np.array([0.1, 0.0, CFG.work_height])}, "xy_off"),
        ({"cube_center": np.array([0.0, 0.0, CFG.work_height + 0.05])}, "z_off"),
        ({"cube_rotation_deg": 40.0}, "cube_rotation"),
        ({"cubelet_speed": 1.0}, "speed"),
        ({"cubelet_wspeed": 5.0}, "wspeed"),
        ({"finite": False}, "nonfinite"),
        ({"torques_saturated": True}, "torque_saturated"),
        ({"forbidden_contacts": True}, "forbidden_contact"),
    ],
)
def test_final_success_violations(overrides: dict, label: str) -> None:
    ok, violations = oa.final_success(cfg=CFG, **_success_kwargs(**overrides))
    assert not ok
    assert any(label in violation for violation in violations), violations


def test_check_roles_accepts_the_default_assignment() -> None:
    oa.check_roles(CFG)
    oa.check_roles(CFG_D)  # the presentation does not change the roles
