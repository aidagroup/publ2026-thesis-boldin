"""Full 2x2 solver: optimal IDA* search plus a robot-motion cost.

The solver works on the full 12-quarter-turn move set of
:mod:`callosum.experiments.bicube.cube_logic` (U, U', D, D', R, R', L, L',
F, F', B, B') and returns an **optimal** solution in the quarter-turn metric.

Heuristics (both admissible, so the IDA* result is optimal)
-----------------------------------------------------------
``_ori_dist``  -- half-turn/quarter-turn BFS over the 3^7 corner-orientation
                  coordinate (2187 states) from the solved orientation. The
                  orientation coordinate is closed under moves because with the
                  standard +120 degree twist convention a face turn changes a
                  corner's orientation by a slot-dependent amount independent of
                  the cubie.
``_perm_dist`` -- BFS over the 8! corner permutation coordinate (40320 states)
                  with all twelve moves, again from the identity permutation.

The IDA* heuristic is ``max(ori_dist, perm_dist)``; both are lower bounds on the
true distance (any solution must solve the orientations and the permutation), so
the first solution found at a given bound is optimal. Same-axis moves commute
and immediate inverse pairs cancel, so the search is pruned with a canonical
same-axis order and a no-immediate-inverse rule; neither prunes any optimal
solution class.

Robot cost
----------
The assembly executor turns a layer with the wrist-roll primitive and needs the
cube presented so that the layer's face axis points at the turner: all moves on
one cube axis can run on a single presentation, and every axis switch costs one
extra re-presentation. :func:`robot_cost` therefore reports the quarter-turn
count and the number of presentation changes (axis runs minus one);
:func:`solve_with_robot_cost` keeps the optimal length and, among all optimal
solutions, picks the one with the fewest presentation changes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from itertools import pairwise

from callosum.experiments.bicube import cube_logic as cl

ALL_MOVES: tuple[cl.Move, ...] = tuple(cl.Move)
DEFAULT_MAX_MOVES: int = 16

ORI_COUNT: int = 3**7  # orientation coordinate (last corner is implied)
PERM_COUNT: int = 40320  # 8!

# Moves that keep corner orientations solved (quarter turns of the z layers and
# the half turns of the other two axes): phase-2 move set of the classic
# two-phase method.
PHASE2_MOVES: tuple[tuple[cl.Move, ...], ...] = (
    (cl.Move.U,),
    (cl.Move.U_PRIME,),
    (cl.Move.D,),
    (cl.Move.D_PRIME,),
    (cl.Move.R, cl.Move.R),
    (cl.Move.L, cl.Move.L),
    (cl.Move.F, cl.Move.F),
    (cl.Move.B, cl.Move.B),
)


class SolveError(ValueError):
    """Base error of the full solver."""


class SolveLimitError(SolveError):
    """No solution was found within the requested quarter-turn limit."""


def ori_coord(state: cl.State) -> int:
    """Pack the seven independent corner orientations into ``0 .. 3**7 - 1``."""
    index = 0
    for slot in range(7):
        index = index * 3 + state.ori[slot]
    return index


def ori_from_coord(index: int) -> tuple[int, ...]:
    """Unpack an orientation coordinate into the eight corner orientations."""
    ori = [0] * 8
    total = 0
    for slot in range(6, -1, -1):
        ori[slot] = index % 3
        total += ori[slot]
        index //= 3
    ori[7] = (-total) % 3
    return tuple(ori)


def perm_rank(perm: Sequence[int]) -> int:
    """Lehmer rank of a permutation of ``0 .. 7`` (``0 .. 8! - 1``)."""
    rank = 0
    for position, value in enumerate(perm):
        smaller = sum(1 for other in perm[position + 1 :] if other < value)
        rank = rank * (8 - position) + smaller
    return rank


def perm_from_rank(rank: int) -> tuple[int, ...]:
    """Inverse of :func:`perm_rank`."""
    digits = [0] * 8
    remaining = list(range(8))
    for position in range(8):
        block = 1
        for k in range(2, 8 - position):
            block *= k
        index, rank = divmod(rank, block)
        digits[position] = remaining.pop(index)
    return tuple(digits)


def _build_ori_delta() -> dict[cl.Move, tuple[int, ...]]:
    """Per-slot orientation delta of every move (cubie-independent by construction)."""
    deltas: dict[cl.Move, tuple[int, ...]] = {}
    for move in ALL_MOVES:
        table = cl._MOVE_TABLE[move]
        per_slot: list[int] = []
        for slot in range(8):
            values = {table.orientation_delta[slot][cubie] for cubie in range(8)}
            if len(values) != 1:
                raise AssertionError(f"orientation delta of {move} depends on the cubie: {values}")
            per_slot.append(values.pop())
        deltas[move] = tuple(per_slot)
    return deltas


_ORI_DELTA: dict[cl.Move, tuple[int, ...]] = _build_ori_delta()


def _step_ori(ori: tuple[int, ...], move: cl.Move) -> tuple[int, ...]:
    """Apply one move to an orientation tuple (slot-based transition)."""
    table = cl._MOVE_TABLE[move]
    delta = _ORI_DELTA[move]
    result = [0] * 8
    for slot in range(8):
        target = table.slot_perm[slot]
        result[target] = (ori[slot] + delta[slot]) % 3
    return tuple(result)


def _step_perm(perm: Sequence[int], move: cl.Move) -> tuple[int, ...]:
    """Apply one move to a permutation tuple."""
    table = cl._MOVE_TABLE[move]
    result = [0] * 8
    for slot in range(8):
        result[table.slot_perm[slot]] = perm[slot]
    return tuple(result)


def _build_tables() -> tuple[list[int], list[int]]:
    """BFS distances: orientation coordinate (all moves) and permutation (all moves)."""
    ori_next = {
        move: [_step_ori(ori_from_coord(index), move) for index in range(ORI_COUNT)]
        for move in ALL_MOVES
    }
    ori_dist = [-1] * ORI_COUNT
    start = ori_coord(cl.SOLVED)
    ori_dist[start] = 0
    queue: deque[int] = deque([start])
    while queue:
        index = queue.popleft()
        distance = ori_dist[index]
        for move in ALL_MOVES:
            nxt = ori_coord(cl.State(tuple(range(8)), ori_next[move][index]))
            if ori_dist[nxt] < 0:
                ori_dist[nxt] = distance + 1
                queue.append(nxt)
    perm_next = {
        move: [_step_perm(perm_from_rank(rank), move) for rank in range(PERM_COUNT)]
        for move in ALL_MOVES
    }
    perm_dist = [-1] * PERM_COUNT
    perm_dist[0] = 0
    queue = deque([0])
    while queue:
        rank = queue.popleft()
        distance = perm_dist[rank]
        for move in ALL_MOVES:
            nxt = perm_rank(perm_next[move][rank])
            if perm_dist[nxt] < 0:
                perm_dist[nxt] = distance + 1
                queue.append(nxt)
    return ori_dist, perm_dist


_ORI_DIST, _PERM_DIST = _build_tables()


def heuristic(state: cl.State) -> int:
    """Admissible lower bound on the number of quarter turns to solve ``state``."""
    ori = _ORI_DIST[ori_coord(state)]
    perm = _PERM_DIST[perm_rank(state.perm)]
    if ori < 0 or perm < 0:
        raise SolveError("state is not reachable from the solved cube")
    return max(ori, perm)


def solution_length(moves: Sequence[cl.Move]) -> int:
    """Quarter-turn length of a move list."""
    return len(moves)


def robot_cost(moves: Sequence[cl.Move]) -> tuple[int, int]:
    """``(quarter_turns, presentation_changes)`` of a move list.

    All moves on one cube axis run on one cube presentation (the executor turns
    both layers of the axis with the same hinge); an axis switch needs one
    re-presentation, so the change count is the number of axis runs minus one.
    """
    if not moves:
        return 0, 0
    runs = 1
    for previous, move in pairwise(moves):
        if cl.move_axis(previous) != cl.move_axis(move):
            runs += 1
    return len(moves), runs - 1


def _ordered(previous: cl.Move | None, move: cl.Move) -> bool:
    """Dedupe commuting moves: layers of one axis commute in one canonical order.

    Moves on the *same layer* do not commute with each other (``U U`` is a half
    turn), so those are always allowed; moves on different layers of the same
    axis commute and only the canonical layer order is explored.
    """
    if previous is None:
        return True
    if cl.move_axis(previous) != cl.move_axis(move):
        return True
    if cl.move_layer_sign(previous) == cl.move_layer_sign(move):
        return True
    return _LAYER_ORDER[move] > _LAYER_ORDER[previous]


_LAYER_ORDER: dict[cl.Move, int] = {
    move: index
    for index, move in enumerate(
        (
            cl.Move.R,
            cl.Move.R_PRIME,
            cl.Move.L,
            cl.Move.L_PRIME,
            cl.Move.F,
            cl.Move.F_PRIME,
            cl.Move.B,
            cl.Move.B_PRIME,
            cl.Move.U,
            cl.Move.U_PRIME,
            cl.Move.D,
            cl.Move.D_PRIME,
        )
    )
}


def _search(
    state: cl.State,
    path: list[cl.Move],
    bound: int,
    previous: cl.Move | None,
    want_cost: bool,
    best: list[tuple[int, list[cl.Move]]],
    node_limit: int,
    nodes: list[int],
) -> bool:
    """Depth-limited DFS; returns True when a solution was found (``want_cost`` False)."""
    nodes[0] += 1
    if nodes[0] > node_limit:
        raise SolveLimitError(f"search exceeded {node_limit} nodes")
    remaining = bound - len(path)
    if heuristic(state) > remaining:
        return False
    if cl.is_solved(state):
        if want_cost:
            quarters, changes = robot_cost(path)
            cost = quarters + 10 * changes
            best.append((cost, list(path)))
            return False  # keep searching for a cheaper optimal solution
        return True
    if remaining == 0:
        return False
    for move in ALL_MOVES:
        if previous is not None and move == cl.inverse_move(previous):
            continue
        if not _ordered(previous, move):
            continue
        path.append(move)
        found = _search(
            cl.apply(state, move), path, bound, move, want_cost, best, node_limit, nodes
        )
        if found:
            return True
        path.pop()
    return False


def solve_moves(state: cl.State, max_moves: int = DEFAULT_MAX_MOVES) -> list[cl.Move]:
    """Optimal quarter-turn solution of ``state`` (raises when not solvable in limit)."""
    if cl.is_solved(state):
        return []
    if heuristic(state) < 0:
        raise SolveError("state is not reachable from the solved cube")
    for bound in range(heuristic(state), max_moves + 1):
        nodes = [0]
        path: list[cl.Move] = []
        if _search(state, path, bound, None, False, [], 50_000_000, nodes):
            return list(path)
    raise SolveLimitError(f"no solution within {max_moves} quarter turns")


def solve_with_robot_cost(
    state: cl.State, max_moves: int = DEFAULT_MAX_MOVES, node_limit: int = 2_000_000
) -> tuple[list[cl.Move], tuple[int, int]]:
    """Optimal-length solution with the fewest presentation changes.

    Returns ``(moves, (quarter_turns, presentation_changes))``. The length is the
    optimal quarter-turn distance; among all optimal solutions the search keeps
    the one minimising ``quarter_turns + 10 * presentation_changes`` so moves on
    the same axis stay together.
    """
    if cl.is_solved(state):
        return [], (0, 0)
    length = len(solve_moves(state, max_moves=max_moves))
    best: list[tuple[int, list[cl.Move]]] = []
    nodes = [0]
    try:
        _search(state, [], length, None, True, best, node_limit, nodes)
    except SolveLimitError:
        pass
    if not best:
        moves = solve_moves(state, max_moves=max_moves)
        return moves, robot_cost(moves)
    _, moves = min(best, key=lambda item: (item[0], len(item[1])))
    return moves, robot_cost(moves)


def solve_to_solved(state: cl.State, max_moves: int = DEFAULT_MAX_MOVES) -> cl.State:
    """Apply the solver's solution and return the resulting state (must be solved)."""
    return cl.apply_moves(state, solve_moves(state, max_moves=max_moves))


def is_solvable(state: cl.State) -> bool:
    """Whether ``state`` is reachable from the solved cube."""
    return _ORI_DIST[ori_coord(state)] >= 0 and _PERM_DIST[perm_rank(state.perm)] >= 0


__all__ = [
    "ALL_MOVES",
    "DEFAULT_MAX_MOVES",
    "ORI_COUNT",
    "PERM_COUNT",
    "PHASE2_MOVES",
    "SolveError",
    "SolveLimitError",
    "heuristic",
    "is_solvable",
    "ori_coord",
    "ori_from_coord",
    "perm_from_rank",
    "perm_rank",
    "robot_cost",
    "solution_length",
    "solve_moves",
    "solve_to_solved",
    "solve_with_robot_cost",
]
