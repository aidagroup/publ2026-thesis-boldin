"""Tests of the full 12-move 2x2 solver (pure code, no simulator)."""

from __future__ import annotations

import random

import pytest

from callosum.experiments.bicube import cube_logic as cl
from callosum.experiments.bicube import cube_solver
from callosum.experiments.bicube import cube_solver_full as sf


def test_coordinate_round_trips() -> None:
    for rank in (0, 1, 7, 40319, 12345):
        assert sf.perm_rank(sf.perm_from_rank(rank)) == rank
    for index in (0, 1, 2, 2186, 1000):
        ori = sf.ori_from_coord(index)
        assert sum(ori) % 3 == 0
        assert sf.ori_coord(cl.State(tuple(range(8)), ori)) == index


def test_heuristic_zero_on_solved() -> None:
    assert sf.heuristic(cl.SOLVED) == 0
    assert sf.solve_moves(cl.SOLVED) == []


def test_move_axis_and_robot_cost() -> None:
    assert cl.move_axis("U") == 2
    assert cl.move_axis("R") == 0
    assert cl.move_axis("F") == 1
    moves = cl.parse_moves("U U' D R R' F")
    assert sf.robot_cost(moves) == (6, 2)
    assert sf.robot_cost(cl.parse_moves("U D U' D'")) == (4, 0)
    assert sf.robot_cost(()) == (0, 0)


@pytest.mark.parametrize("sequence", ["U", "R", "F", "L", "B", "D", "U R", "R U R' U'", "F U' B"])
def test_single_and_short_scrambles_are_solved_optimally(sequence: str) -> None:
    state = cl.apply_moves(cl.SOLVED, sequence)
    moves = sf.solve_moves(state)
    assert cl.is_solved(cl.apply_moves(state, moves))
    assert len(moves) == sf.heuristic(state)
    if moves:
        with pytest.raises(sf.SolveLimitError):
            sf.solve_moves(state, max_moves=len(moves) - 1)


def test_optimality_against_proven_shorter_bound() -> None:
    state = cl.apply_moves(cl.SOLVED, "U R U' R' F")
    moves = sf.solve_moves(state)
    assert cl.is_solved(cl.apply_moves(state, moves))
    assert len(moves) == sf.heuristic(state)
    with pytest.raises(sf.SolveLimitError):
        sf.solve_moves(state, max_moves=len(moves) - 1)


def test_full_solver_not_longer_than_ud_subgroup() -> None:
    for u in range(4):
        for d in range(4):
            state = cl.SOLVED
            for _ in range(u):
                state = cl.apply(state, cl.Move.U)
            for _ in range(d):
                state = cl.apply(state, cl.Move.D)
            subgroup_moves = cube_solver.solve_moves(state)
            assert len(sf.solve_moves(state)) <= len(subgroup_moves)


def test_random_scrambles_solved_within_bound() -> None:
    import random

    rng = random.Random(20261214)
    moves = list(cl.Move)
    for _ in range(40):
        scramble = [rng.choice(moves) for _ in range(12)]
        state = cl.apply_moves(cl.SOLVED, scramble)
        solution = sf.solve_moves(state)
        assert cl.is_solved(cl.apply_moves(state, solution))
        assert len(solution) <= 11  # God's number of the 2x2 in the quarter-turn metric
        assert len(solution) >= sf.heuristic(state)
        assert sf.is_solvable(state)


def test_robot_cost_solution_is_optimal_and_cheaper() -> None:
    rng = random.Random(7)
    moves = list(cl.Move)
    for _ in range(10):
        state = cl.apply_moves(cl.SOLVED, [rng.choice(moves) for _ in range(12)])
        plain = sf.solve_moves(state)
        cost_moves, cost = sf.solve_with_robot_cost(state)
        assert cl.is_solved(cl.apply_moves(state, cost_moves))
        assert len(cost_moves) == len(plain)
        assert cost == sf.robot_cost(cost_moves)
        assert cost[1] <= sf.robot_cost(plain)[1]


def test_ud_group_state_from_cubie_poses_is_solvable() -> None:
    # a state read back from the pose API round-trips into the solver domain
    state = cl.apply_moves(cl.SOLVED, "U R U' R'")
    poses = cl.cubie_poses(state, centre=(0.0, 0.0, 0.0), frame_rot=(1.0, 0.0, 0.0, 0.0))
    recovered = cl.state_from_cubie_poses(
        poses, centre=(0.0, 0.0, 0.0), frame_rot=(1.0, 0.0, 0.0, 0.0)
    )
    assert recovered == state
    solution = sf.solve_moves(recovered)
    assert cl.is_solved(cl.apply_moves(recovered, solution))
