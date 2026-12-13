"""Pure tests of the full-solve oracle: presentations, plans, rewrites and the gate.

The full executor's oracle is pure data: a `Presentation` is a lattice cube
orientation that maps the turned layer's outward axis onto world ``+y``, a move's
wrist-roll sign follows from the presentation sign, and the episode plan chains
the reused E1/assembly targets with the per-move turn blocks and the kinematic
re-presentation placeholder phases. These tests need neither mujoco nor a
simulator.
"""

import math
from itertools import pairwise

import numpy as np
import pytest

from callosum.experiments.bicube import (
    cube_logic,
    cube_solver_full,
    logic,
    oracle,
    oracle_assembly,
    oracle_e1,
)
from callosum.experiments.bicube import oracle_assembly_full as oaf
from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig

CFG = AssemblyFullConfig()
POSE = oracle_e1.CubeLay((0.003, -0.002, CFG.table_cube_center_z), 0.02, CFG.cube_lay_tilt_rad)
MOVE_TABLE = tuple(cube_logic.Move)


# -- helpers -------------------------------------------------------------------


def _rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix (cube -> world) of a (w, x, y, z) quaternion."""
    basis = np.eye(3)
    return np.column_stack([logic.quat_rotate(quat, basis[:, i]) for i in range(3)])


def _relative_rotation(q_from: np.ndarray, q_to: np.ndarray) -> tuple[float, np.ndarray]:
    """World rotation angle (deg) and axis taking ``q_from`` to ``q_to``."""
    conjugate = np.array([q_from[0], -q_from[1], -q_from[2], -q_from[3]])
    delta = logic.quat_multiply(np.asarray(q_to, dtype=float), conjugate)
    if delta[0] < 0.0:
        delta = -delta
    angle = math.degrees(2.0 * math.acos(float(np.clip(delta[0], -1.0, 1.0))))
    axis = delta[1:]
    norm = float(np.linalg.norm(axis))
    return angle, axis / norm if norm > 1e-9 else axis


def _solved_scramble_solution(seed: int) -> tuple[tuple[cube_logic.Move, ...], list]:
    """A seeded random full-group scramble and its optimal solution."""
    rng = np.random.default_rng(seed)
    scramble = oaf.random_scramble(CFG, rng)
    state = cube_logic.apply_moves(cube_logic.SOLVED, scramble)
    return scramble, cube_solver_full.solve_moves(state)


def _target_close(left: oracle.ArmTarget, right: oracle.ArmTarget) -> bool:
    """True when two arm targets are the same pose/opening up to float rounding."""
    return (
        left.pos == pytest.approx(right.pos, abs=1e-12)
        and left.quat == pytest.approx(right.quat, abs=1e-12)
        and left.gripper_q == pytest.approx(right.gripper_q, abs=1e-12)
    )


def _clean_final_success_kwargs() -> dict:
    """A clean full-solve measurement dict for the success-gate tests."""
    return {
        "solved": True,
        "state_matches_plan": True,
        "state_error": None,
        "optimal_length": 8,
        "quarter_turns": 8,
        "move_errors_deg": (0.2, 0.4, 0.1),
        "weld_dev_mm": 0.25,
        "holder_pads_touching_cube": 2,
        "turner_pads_touching_cube": 0,
        "cube_center": np.array([0.0, 0.0, CFG.work_height]),
        "cube_rotation_deg": 4.0,
        "cubelet_speed": 0.001,
        "cubelet_wspeed": 0.01,
        "finite": True,
        "torques_saturated": False,
        "forbidden_contacts": False,
        "presentation_drifts_mm": (0.4, 0.7),
        "presentation_rots_deg": (1.5, 2.0),
        "min_cube_z": CFG.work_height - 0.001,
        "cfg": CFG,
    }


# -- presentations -------------------------------------------------------------


def test_presentation_quats_map_the_layer_axis_to_the_turner() -> None:
    for presentation in oaf.ALL_PRESENTATIONS:
        quat = oaf.presentation_quat(presentation)
        assert float(np.linalg.norm(quat)) == pytest.approx(1.0)
        axis_vector = np.zeros(3)
        axis_vector[presentation.axis] = 1.0
        world = logic.quat_rotate(quat, axis_vector)
        assert world == pytest.approx(np.array([0.0, presentation.sign, 0.0]), abs=1e-12)
        # every presentation is a cube-lattice rotation: the cube's own axes stay
        # world axes (so the cube still rests on a face and the pads press faces)
        matrix = _rotation_matrix(quat)
        assert np.all(np.abs(matrix) <= 1.0 + 1e-12)
        columns = np.abs(matrix).sum(axis=0)
        rows = np.abs(matrix).sum(axis=1)
        assert columns == pytest.approx(np.ones(3)) and rows == pytest.approx(np.ones(3))
        assert float(np.linalg.det(matrix)) == pytest.approx(1.0)


def test_presentation_quats_are_distinct_and_pin_the_committed_ones() -> None:
    mats = np.stack([_rotation_matrix(oaf.presentation_quat(p)) for p in oaf.ALL_PRESENTATIONS])
    for i in range(len(mats)):
        for j in range(i + 1, len(mats)):
            assert not np.allclose(mats[i], mats[j])
    # the z presentations are the committed E1 lay poses (U = R_x(-90), D = R_x(+90))
    z_plus = oaf.Presentation(2, 1)
    z_minus = oaf.Presentation(2, -1)
    assert oaf.presentation_quat(z_plus) == pytest.approx(
        oracle_e1.cube_quat(oracle_e1.CubeLay((0.0, 0.0, 0.0), 0.0, -math.pi / 2.0))
    )
    assert oaf.presentation_quat(z_minus) == pytest.approx(
        oracle_e1.cube_quat(oracle_e1.CubeLay((0.0, 0.0, 0.0), 0.0, math.pi / 2.0))
    )
    # the y+ presentation is the upright cube, x+ a pure yaw
    assert oaf.presentation_quat(oaf.Presentation(1, 1)) == pytest.approx(
        np.array([1.0, 0.0, 0.0, 0.0])
    )
    assert oaf.presentation_quat(oaf.Presentation(0, 1)) == pytest.approx(
        logic.quat_about_axis("z", math.pi / 2.0)
    )


def test_presentation_names_and_validation() -> None:
    assert [p.name for p in oaf.ALL_PRESENTATIONS] == [
        "x+",
        "x-",
        "y+",
        "y-",
        "z+",
        "z-",
    ]
    assert oaf.presentation_of_move(cube_logic.Move.R) == oaf.Presentation(0, 1)
    assert oaf.presentation_of_move(cube_logic.Move.L_PRIME) == oaf.Presentation(0, -1)
    assert oaf.presentation_of_move(cube_logic.Move.F) == oaf.Presentation(1, 1)
    assert oaf.presentation_of_move(cube_logic.Move.B) == oaf.Presentation(1, -1)
    assert oaf.presentation_of_move(cube_logic.Move.U) == oaf.Presentation(2, 1)
    assert oaf.presentation_of_move(cube_logic.Move.D_PRIME) == oaf.Presentation(2, -1)
    with pytest.raises(ValueError, match="axis"):
        oaf.Presentation(3, 1)
    with pytest.raises(ValueError, match="sign"):
        oaf.Presentation(0, 0)


def test_presentation_cubelets_are_the_turned_layer() -> None:
    for presentation in oaf.ALL_PRESENTATIONS:
        cubelets = oaf.presentation_cubelets(presentation)
        assert len(cubelets) == 4
        assert all(
            logic.cubelet_signs(name)[presentation.axis] == presentation.sign for name in cubelets
        )
        assert set(cubelets) == set(
            logic.layer_cubelets(
                logic.nominal_positions(cube_logic.CUBE_PITCH_M),
                presentation.axis_letter,
                presentation.sign,
            )
        )
    # the two sides of one axis partition the cube
    for axis in (0, 1, 2):
        plus = set(oaf.presentation_cubelets(oaf.Presentation(axis, 1)))
        minus = set(oaf.presentation_cubelets(oaf.Presentation(axis, -1)))
        assert plus | minus == set(logic.cubelet_names())
        assert not plus & minus
    # the z+ layer is the committed E1 layer
    assert oaf.presentation_cubelets(oaf.Presentation(2, 1)) == tuple(
        oracle_e1.E1Config().layer_cubelets
    )


def test_presented_bodies_follow_the_scrambled_slots() -> None:
    """On a full-group scramble the layer's bodies are a mixture of home cubies."""
    for seed in range(3):
        scramble, _solution = _solved_scramble_solution(seed)
        state = cube_logic.apply_moves(cube_logic.SOLVED, scramble)
        poses = cube_logic.cubie_poses(state)
        home_positions = {
            name: np.asarray(pos)
            for name, pos in logic.nominal_positions(cube_logic.CUBE_PITCH_M).items()
        }
        del home_positions
        for presentation in oaf.ALL_PRESENTATIONS:
            slots = oaf.presentation_cubelets(presentation)
            bodies = oaf.presented_bodies(state, presentation)
            assert len(bodies) == 4 and len(set(bodies)) == 4
            # each body occupies exactly one of the layer slots...
            for slot, body in zip(slots, bodies, strict=True):
                assert state.perm[cube_logic.CUBIE_INDEX[slot]] == cube_logic.CUBIE_INDEX[body]
            # ... so its cube-frame position is in the presented layer half
            for body in bodies:
                position = np.asarray(poses[body][0], dtype=float)
                assert math.copysign(1.0, position[presentation.axis]) == presentation.sign
            # the other four bodies are in the opposite half
            others = set(logic.cubelet_names()) - set(bodies)
            assert len(others) == 4
            for body in others:
                position = np.asarray(poses[body][0], dtype=float)
                assert math.copysign(1.0, position[presentation.axis]) == -presentation.sign
    # on the solved cube the layer bodies are the home layer cubelets
    for presentation in oaf.ALL_PRESENTATIONS:
        assert oaf.presented_bodies(cube_logic.SOLVED, presentation) == (
            oaf.presentation_cubelets(presentation)
        )


# -- move algebra --------------------------------------------------------------


def test_move_direction_and_tokens() -> None:
    for move in MOVE_TABLE:
        expected = -1 if move.value.endswith("'") else 1
        assert oaf.move_direction(move) == expected
        assert oaf.move_token(move) == move.value
        # strings are accepted too (the cube_logic.Move coercion)
        assert oaf.move_direction(move.value) == expected
    assert oaf.move_tokens((cube_logic.Move.R, cube_logic.Move.U_PRIME)) == ("R", "U'")


def test_roll_and_hinge_angles_follow_the_presentation_sign() -> None:
    """``roll = presentation_sign * move_direction * 90``; hinge is direction*90."""
    expected_roll = {
        "U": 90.0,
        "U'": -90.0,
        "D": -90.0,
        "D'": 90.0,
        "R": 90.0,
        "R'": -90.0,
        "L": -90.0,
        "L'": 90.0,
        "F": 90.0,
        "F'": -90.0,
        "B": -90.0,
        "B'": 90.0,
    }
    for move in MOVE_TABLE:
        assert oaf.roll_angle_deg(move) == expected_roll[move.value]
        assert oaf.expected_hinge_deg(move) == (90.0 if oaf.move_direction(move) > 0 else -90.0)
    # the committed E1/assembly signs are reproduced for the z presentations
    assert oaf.roll_angle_deg(cube_logic.Move.U) == 90.0  # E1 roll_sign=+1 for U
    assert oaf.roll_angle_deg(cube_logic.Move.D) == -90.0  # assembly D flips the roll


def test_move_turn_tolerance() -> None:
    move = cube_logic.Move.R
    assert oaf.move_turn_ok(89.5, move, CFG)
    assert oaf.move_turn_ok(90.9, move, CFG)
    assert not oaf.move_turn_ok(88.0, move, CFG)
    assert oaf.move_turn_ok(-89.0, cube_logic.Move.R_PRIME, CFG)
    assert not oaf.move_turn_ok(89.0, cube_logic.Move.R_PRIME, CFG)


def test_presentation_groups_and_changes() -> None:
    moves = cube_logic.parse_moves("R R' L F F' B' B' U D D'")
    groups = oaf.presentation_groups(moves)
    assert [presentation.name for presentation, _ in groups] == ["x+", "x-", "y+", "y-", "z+", "z-"]
    assert [len(group) for _, group in groups] == [2, 1, 2, 2, 1, 2]
    assert oaf.presentation_changes(moves) == len(groups) - 1
    assert oaf.presentation_changes(()) == 0
    assert oaf.presentation_changes((cube_logic.Move.R,)) == 0


# -- executable move rewrite ---------------------------------------------------


@pytest.mark.parametrize(
    ("moves", "expected"),
    [
        # positive presentation: +90 rolls would hit the +90 wrist stop -> primes
        ("R R", "R' R'"),
        ("U U", "U' U'"),
        # negative presentation: the roll sign is already negative -> keep
        ("L L", "L L"),
        ("D' D'", "D D"),
        # negative presentation: primed moves roll positive -> rewrite to unprimed
        ("L' L'", "L L"),
        ("B' B'", "B B"),
        # single moves are never rewritten
        ("R", "R"),
        ("R'", "R'"),
        ("L", "L"),
        ("L'", "L'"),
        # different presentations split the groups
        ("R L", "R L"),
    ],
)
def test_executable_moves_rewrite_two_move_runs(moves: str, expected: str) -> None:
    got = oaf.executable_moves(CFG, cube_logic.parse_moves(moves))
    assert tuple(move.value for move in got) == tuple(expected.split())


def test_executable_moves_are_state_preserving_and_solve_the_scramble() -> None:
    for seed in range(4):
        scramble, solution = _solved_scramble_solution(seed)
        state = cube_logic.apply_moves(cube_logic.SOLVED, scramble)
        executable = oaf.executable_moves(CFG, solution)
        # the rewrite is a group identity, so it acts identically on every state
        rng = np.random.default_rng(seed)
        probe = cube_logic.apply_moves(cube_logic.SOLVED, oaf.random_scramble(CFG, rng))
        assert cube_logic.apply_moves(probe, executable) == cube_logic.apply_moves(probe, solution)
        # it solves the scramble and keeps the optimal length
        assert cube_logic.is_solved(cube_logic.apply_moves(state, executable))
        assert len(executable) == len(solution) == len(cube_solver_full.solve_moves(state))
        # every presentation group stays inside the usable wrist window
        for _presentation, group in oaf.presentation_groups(executable):
            assert len(group) <= 2
            roll = sum(oaf.roll_angle_deg(move) for move in group)
            assert -240.0 <= roll <= 90.0


def test_executable_moves_rejects_non_optimal_runs() -> None:
    with pytest.raises(ValueError, match="3-move run"):
        oaf.executable_moves(CFG, cube_logic.parse_moves("R R R"))
    with pytest.raises(ValueError, match="two identical"):
        oaf.executable_moves(CFG, cube_logic.parse_moves("R R'"))
    with pytest.raises(ValueError, match="two identical"):
        oaf.executable_moves(CFG, cube_logic.parse_moves("U' U"))


def test_executable_moves_accepts_the_optimal_solutions_of_many_scrambles() -> None:
    for seed in range(6):
        _, solution = _solved_scramble_solution(100 + seed)
        executable = oaf.executable_moves(CFG, solution)  # no raise
        assert len(executable) == len(solution)


# -- plan builders -------------------------------------------------------------


def test_pick_plan_reuses_the_e1_phases() -> None:
    ours = oaf.pick_from_table_plan(POSE, CFG)
    e1 = oracle_assembly.pick_from_table_plan(POSE, CFG)
    assert [phase.name for phase in ours] == [phase.name for phase in e1]
    assert [phase.check for phase in ours] == [phase.check for phase in e1]
    assert [phase.duration_s for phase in ours] == [phase.duration_s for phase in e1]
    for our_phase, e1_phase in zip(ours, e1, strict=True):
        assert our_phase.side_cmds == e1_phase.side_cmds
    assert ours[3].check == oaf.CHECK_HOLDER_LIFTED


def test_presentation_change_plan_structure_and_targets() -> None:
    presentation = oaf.Presentation(0, -1)
    roll_before = -180.0
    phases = oaf.presentation_change_plan(CFG, presentation, wrist_roll_before_deg=roll_before)
    assert [phase.name for phase in phases] == [
        "C_holder_pull",
        "C_turner_lift",
        "C_turner_home",
        "C_holder_return",
    ]
    assert [phase.check for phase in phases] == [
        None,
        None,
        oaf.CHECK_PRESENTATION_CLEAR,
        oaf.CHECK_REPRESENTED,
    ]
    assert phases[3].presentation == presentation
    holder = oaf.holder_hold_target(CFG)
    # the holder pulls the cube away from the turner along -y, then brings it back
    pulled = phases[0].side_cmds[CFG.holder_side]
    assert pulled.pos == pytest.approx(
        (holder.pos[0], holder.pos[1] - CFG.holder_pull_y, holder.pos[2])
    )
    assert pulled.quat == holder.quat
    assert phases[1].side_cmds[CFG.holder_side] == pulled
    assert phases[2].side_cmds[CFG.holder_side] == pulled
    assert phases[3].side_cmds[CFG.holder_side] == holder
    # the turner holds still at its rolled open grasp, then retreats home
    closed = oaf.turner_layer_closed(CFG)
    rolled_open = oaf.with_gripper(
        oaf.roll_target_deg(closed, CFG, roll_before), CFG.gripper_open_q
    )
    assert _target_close(phases[0].side_cmds[CFG.turner_side], rolled_open)
    lifted = oaf.translated(rolled_open, (0.0, 0.0, CFG.turner_lift_z))
    assert _target_close(phases[1].side_cmds[CFG.turner_side], lifted)
    turner_home = oaf.home_targets(CFG)[CFG.turner_side]
    assert _target_close(phases[2].side_cmds[CFG.turner_side], turner_home)
    assert _target_close(phases[3].side_cmds[CFG.turner_side], turner_home)


def test_turn_plan_full_structure_and_roll_geometry() -> None:
    move = cube_logic.Move.F_PRIME  # y- presentation, direction -1 -> roll +90
    phases = oaf.turn_plan_full(CFG, move, 3, wrist_roll_before_deg=0.0, approach_from_home=True)
    assert [phase.name for phase in phases] == [
        "G_approach_M3",
        "M3_turner_squeeze",
        "M3_unlock_settle",
        "M3_roll",
        "M3_roll_hold",
        "M3_turner_release",
    ]
    assert [phase.check for phase in phases] == [
        None,
        oaf.CHECK_TURNER_GRIP,
        None,
        None,
        oaf.CHECK_MOVE_TURNED,
        oaf.CHECK_TURNER_RELEASED,
    ]
    assert all(phase.move == move for phase in phases)
    holder = oaf.holder_hold_target(CFG)
    assert all(phase.side_cmds[CFG.holder_side] == holder for phase in phases)
    # the roll target is the closed layer grasp rotated about the E1 wrist-roll axis
    closed = oaf.turner_layer_closed(CFG)
    squeeze = phases[1].side_cmds[CFG.turner_side]
    rolled = phases[3].side_cmds[CFG.turner_side]
    assert _target_close(squeeze, closed)
    expected = oaf.roll_target_deg(closed, CFG, oaf.roll_angle_deg(move))
    assert _target_close(rolled, expected)
    angle, axis = _relative_rotation(np.asarray(squeeze.quat), np.asarray(rolled.quat))
    assert angle == pytest.approx(abs(oaf.roll_angle_deg(move)))
    wrist_axis_world = logic.quat_rotate(
        np.asarray(closed.quat, dtype=float), np.asarray(CFG.wrist_roll_axis_site, dtype=float)
    )
    assert abs(float(np.dot(axis, wrist_axis_world))) == pytest.approx(1.0, abs=1e-6)


def test_later_moves_regrip_at_the_rolled_pose() -> None:
    move = cube_logic.Move.R
    roll_before = -90.0
    phases = oaf.turn_plan_full(
        CFG, move, 2, wrist_roll_before_deg=roll_before, approach_from_home=False
    )
    assert phases[0].name == "M2_turner_squeeze"  # no second approach
    closed = oaf.turner_layer_closed(CFG)
    squeeze = phases[0].side_cmds[CFG.turner_side]
    assert squeeze == oaf.with_gripper(
        oaf.roll_target_deg(closed, CFG, roll_before), oracle_assembly.turner_close_q(CFG)
    )
    rolled = phases[2].side_cmds[CFG.turner_side]
    assert rolled == oaf.with_gripper(
        oaf.roll_target_deg(closed, CFG, roll_before + oaf.roll_angle_deg(move)),
        oracle_assembly.turner_close_q(CFG),
    )
    assert phases[-1].side_cmds[CFG.turner_side].gripper_q == pytest.approx(CFG.gripper_open_q)


def test_build_full_plan_structure_and_move_labels() -> None:
    scramble, solution = _solved_scramble_solution(2)
    executable = oaf.executable_moves(CFG, solution)
    groups = oaf.presentation_groups(executable)
    plan = oaf.build_full_plan(POSE, CFG, solution)
    assert oaf.plan_moves(plan) == executable
    assert (
        len(oaf.plan_moves(plan))
        == len(solution)
        == len(cube_solver_full.solve_moves(cube_logic.apply_moves(cube_logic.SOLVED, scramble)))
    )
    # 4 pick phases + one approach and 5 phases per move for every group + the
    # four presentation-change phases for every group after the first + the end settle
    expected_phases = 4 + len(groups) + 4 * (len(groups) - 1) + 5 * len(executable) + 1
    assert len(plan) == expected_phases
    assert plan[0].name == "A1_holder_descend"
    assert plan[-1].name == "Z_end_settle"
    # the turn labels run 1..N in execution order on the squeeze phases
    squeeze = [phase for phase in plan if phase.name.endswith("_turner_squeeze")]
    assert [phase.move for phase in squeeze] == list(executable)
    # every later group is preceded by exactly one re-presentation check
    represented = [phase for phase in plan if phase.check == oaf.CHECK_REPRESENTED]
    assert [phase.presentation for phase in represented] == [
        presentation for presentation, _ in groups
    ][1:]
    # the holder holds the canonical pose during the turn blocks and only leaves
    # it for the pull/return of a presentation change
    holder = oaf.holder_hold_target(CFG)
    pulled = oaf.translated(holder, (0.0, -CFG.holder_pull_y, 0.0))
    lift_index = next(index for index, phase in enumerate(plan) if phase.name == "A4_holder_lift")
    for phase in plan[lift_index + 1 :]:
        target = phase.side_cmds[CFG.holder_side]
        assert _target_close(target, holder) or _target_close(target, pulled)
        if phase.name.startswith("M"):
            assert _target_close(target, holder)
    # plan durations are positive and the turn blocks dominate a long solve
    assert oaf.plan_duration_s(plan) > 0.0
    assert all(phase.duration_s > 0.0 for phase in plan)


def test_wrist_roll_resets_at_each_presentation_group() -> None:
    """Every group starts unrolled (the turner went home during the change)."""
    _scramble, solution = _solved_scramble_solution(5)
    executable = oaf.executable_moves(CFG, solution)
    groups = oaf.presentation_groups(executable)
    assert len(groups) > 2
    plan = oaf.build_full_plan(POSE, CFG, solution)
    closed = oaf.turner_layer_closed(CFG)
    squeeze = [phase for phase in plan if phase.name.endswith("_turner_squeeze")]
    rolled = [phase for phase in plan if phase.name.endswith("_roll")]
    assert len(squeeze) == len(rolled) == len(executable)
    position = 0
    expected_rolls: list[oracle.ArmTarget] = []
    closed_gripper = oracle_assembly.turner_close_q(CFG)
    for _presentation, group in groups:
        for index, _move in enumerate(group):
            target = squeeze[position].side_cmds[CFG.turner_side]
            if index == 0:  # the group's first move re-grips the unrolled grasp
                assert _target_close(target, oaf.with_gripper(closed, closed_gripper))
            position += 1
        roll = 0.0
        for move in group:
            roll += oaf.roll_angle_deg(move)
            expected_rolls.append(
                oaf.with_gripper(oaf.roll_target_deg(closed, CFG, roll), closed_gripper)
            )
    for phase, expected in zip(rolled, expected_rolls, strict=True):
        assert _target_close(phase.side_cmds[CFG.turner_side], expected)


def test_plan_presentations_match_the_groups() -> None:
    for seed in range(3):
        _, solution = _solved_scramble_solution(20 + seed)
        executable = oaf.executable_moves(CFG, solution)
        plan = oaf.build_full_plan(POSE, CFG, solution)
        assert oaf.plan_presentations(plan) == tuple(
            presentation for presentation, _ in oaf.presentation_groups(executable)
        )


def test_empty_move_list_is_pick_and_settle() -> None:
    plan = oaf.build_full_plan(POSE, CFG, ())
    assert oaf.plan_moves(plan) == ()
    assert [phase.name for phase in plan] == [
        "A1_holder_descend",
        "A2_holder_squeeze",
        "A3_holder_grip_hold",
        "A4_holder_lift",
        "Z_end_settle",
    ]
    assert oaf.plan_presentations(plan) == ()


# -- scramble ------------------------------------------------------------------


def test_random_scramble_is_seeded_full_group() -> None:
    for seed in range(6):
        first = oaf.random_scramble(CFG, np.random.default_rng(seed))
        second = oaf.random_scramble(CFG, np.random.default_rng(seed))
        assert first == second
        assert CFG.scramble_min_moves <= len(first) <= CFG.scramble_max_moves
        for previous, move in pairwise(first):
            assert move != cube_logic.inverse_move(previous)
        state = oaf.scramble_state(first)
        assert state == cube_logic.apply_moves(cube_logic.SOLVED, first)
        assert not cube_logic.is_solved(state)


def test_scramble_uses_both_sides_of_every_axis() -> None:
    """12-16 random moves exercise the whole move language (and thus presentations)."""
    seen_moves: set[str] = set()
    seen_presentations: set[str] = set()
    for seed in range(20):
        scramble = oaf.random_scramble(CFG, np.random.default_rng(seed))
        seen_moves.update(move.value for move in scramble)
        seen_presentations.update(oaf.presentation_of_move(move).name for move in scramble)
    assert seen_moves == {move.value for move in MOVE_TABLE}
    assert seen_presentations == {presentation.name for presentation in oaf.ALL_PRESENTATIONS}


# -- success predicate ---------------------------------------------------------


def test_final_success_accepts_a_clean_solve() -> None:
    ok, violations = oaf.final_success(**_clean_final_success_kwargs())
    assert ok and not violations


@pytest.mark.parametrize(
    ("overrides", "label"),
    [
        ({"solved": False}, "not_solved"),
        ({"quarter_turns": 7}, "quarter_turns"),
        ({"move_errors_deg": (0.2, 2.0)}, "move2_angle_err"),
        ({"weld_dev_mm": 3.0}, "weld_dev_mm"),
        ({"holder_pads_touching_cube": 1}, "holder_pads"),
        ({"turner_pads_touching_cube": 1}, "turner_still_touching"),
        ({"cube_center": np.array([0.05, 0.0, CFG.work_height])}, "xy_off"),
        ({"cube_center": np.array([0.0, 0.0, CFG.work_height + 0.02])}, "z_off"),
        ({"cube_rotation_deg": 30.0}, "cube_rotation"),
        ({"min_cube_z": 0.1}, "cube_low"),
        ({"presentation_drifts_mm": (0.1, 6.0)}, "presentation2_drift_mm"),
        ({"presentation_rots_deg": (0.1, 20.0)}, "presentation2_rot_deg"),
        ({"cubelet_speed": 1.0}, "speed"),
        ({"cubelet_wspeed": 1.0}, "wspeed"),
        ({"finite": False}, "nonfinite"),
        ({"torques_saturated": True}, "torque_saturated"),
        ({"forbidden_contacts": True}, "forbidden_contact"),
        ({"state_error": "mid-turn"}, "state_error"),
    ],
)
def test_final_success_violations(overrides: dict, label: str) -> None:
    kwargs = _clean_final_success_kwargs()
    kwargs.update(overrides)
    ok, violations = oaf.final_success(**kwargs)
    assert not ok
    assert any(label in violation for violation in violations), violations
