"""Pure tests of the bicube combinatorial model (no mujoco).

The model under test is `callosum.experiments.bicube.cube_logic`: the eight
corner cubies of `assets/cube2_separate.xml`, the full 12-move face algebra
(U, U', D, D', R, R', L, L', F, F', B, B'; the U/D subgroup is the physically
available z layers) with exact corner orientations,
and the pose <-> state bridge used by the assembly executor.  The tests pin the
home layout, the move tables (including the physical rigid-layer rotation they
must reproduce), the orientation convention, and the tolerance behaviour of the
pose extraction.
"""

import math
import random

import numpy as np
import pytest

from callosum.experiments.bicube import cube_logic, logic
from callosum.experiments.bicube.cube_logic import (
    CUBIE_NAMES,
    HOME_POSITIONS_M,
    SLOT_NAMES,
    SOLVED,
    Move,
    State,
    apply,
    apply_moves,
    cubie_poses,
    inverse_move,
    is_solved,
    parse_moves,
    scramble,
    state_from_cubie_poses,
)

ALL_MOVES: tuple[Move, ...] = tuple(Move)
# The U/D subgroup (the physically available z layers) for the subgroup-only tests.
UD_MOVES: tuple[Move, ...] = (Move.U, Move.U_PRIME, Move.D, Move.D_PRIME)
HALF_PI = 0.5 * math.pi
QZ_PLUS_90 = logic.quat_about_axis("z", HALF_PI)
QZ_MINUS_90 = np.array([QZ_PLUS_90[0], -QZ_PLUS_90[1], -QZ_PLUS_90[2], -QZ_PLUS_90[3]])
MOVE_QUAT = {
    Move.U: QZ_PLUS_90,
    Move.U_PRIME: QZ_MINUS_90,
    Move.D: QZ_PLUS_90,
    Move.D_PRIME: QZ_MINUS_90,
}
MOVE_LAYER_SIGN = {Move.U: 1, Move.U_PRIME: 1, Move.D: -1, Move.D_PRIME: -1}
CENTRE = np.array([0.1, -0.2, 0.3])


# -- helpers ----------------------------------------------------------------


def _conjugate(quaternion: np.ndarray) -> np.ndarray:
    return np.array([quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]])


def _random_quaternion(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.normal(size=4)
    return quaternion / np.linalg.norm(quaternion)


def _random_state(rng: random.Random) -> State:
    """A fully random combinatorial state (mostly physically unreachable by U/D)."""
    perm = list(range(cube_logic.NUM_CUBIES))
    rng.shuffle(perm)
    return State(perm=tuple(perm), ori=tuple(rng.randrange(3) for _ in perm))


def _orbit_states() -> list[State]:
    """All states reachable from solved with the U/D moves (16 states)."""
    states = {SOLVED}
    frontier = [SOLVED]
    while frontier:
        following = []
        for state in frontier:
            for move in UD_MOVES:
                successor = apply(state, move)
                if successor not in states:
                    states.add(successor)
                    following.append(successor)
        frontier = following
    return list(states)


def _permutation_parity(perm: tuple[int, ...]) -> int:
    inversions = sum(
        perm[left] > perm[right]
        for left in range(len(perm))
        for right in range(left + 1, len(perm))
    )
    return inversions % 2


def _state_with(cubie: int, slot: int, orientation: int) -> State:
    """A state that puts ``cubie`` in ``slot`` with ``orientation``, others in order."""
    perm: list[int | None] = [None] * cube_logic.NUM_CUBIES
    perm[slot] = cubie
    remaining_slots = [index for index in range(cube_logic.NUM_CUBIES) if index != slot]
    remaining_cubies = [index for index in range(cube_logic.NUM_CUBIES) if index != cubie]
    for target, other in zip(remaining_slots, remaining_cubies, strict=True):
        perm[target] = other
    ori = [0] * cube_logic.NUM_CUBIES
    ori[slot] = orientation
    return State(perm=tuple(perm), ori=tuple(ori))


def _rotate_layer_poses(
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    centre: np.ndarray,
    frame_quat: np.ndarray,
    move_quat: np.ndarray,
    layer_sign: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Rigidly rotate the cube-frame z layer of a set of world poses."""
    frame_inverse = _conjugate(frame_quat)
    moved: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (position, quaternion) in poses.items():
        local_position = logic.quat_rotate(frame_inverse, position - centre)
        local_quaternion = logic.quat_multiply(frame_inverse, quaternion)
        if local_position[2] * layer_sign > 0.0:
            local_position = logic.quat_rotate(move_quat, local_position)
            local_quaternion = logic.quat_multiply(move_quat, local_quaternion)
        moved[name] = (
            centre + logic.quat_rotate(frame_quat, local_position),
            logic.quat_multiply(frame_quat, local_quaternion),
        )
    return moved


# -- names, layout and state validation -------------------------------------


def test_names_and_home_layout() -> None:
    """The eight cubie/slot names and home positions match the MJCF asset."""
    assert CUBIE_NAMES == logic.cubelet_names()
    assert SLOT_NAMES == CUBIE_NAMES
    assert len(set(CUBIE_NAMES)) == 8
    pitch = cube_logic.CUBE_PITCH_M
    for slot, name in enumerate(CUBIE_NAMES):
        signs = logic.cubelet_signs(name)
        assert cube_logic.CUBIE_SIGNS[slot] == signs
        assert cube_logic.SLOT_SIGNS[slot] == signs
        assert cube_logic.CUBIE_INDEX[name] == slot
        expected = [0.5 * pitch * sign for sign in signs]
        assert np.allclose(HOME_POSITIONS_M[slot], expected)
        assert np.allclose(np.abs(HOME_POSITIONS_M[slot]), 0.5 * pitch)
    assert SOLVED.perm == tuple(range(8))
    assert SOLVED.ori == (0,) * 8
    assert is_solved(SOLVED)
    assert not is_solved(apply(SOLVED, Move.U))
    assert not is_solved(apply(SOLVED, Move.D))


def test_state_validation_and_hashing() -> None:
    """Malformed states are rejected; valid states are hashable values."""
    with pytest.raises(ValueError):
        State(perm=(0,) * 8, ori=(0,) * 8)  # duplicate cubie
    with pytest.raises(ValueError):
        State(perm=tuple(range(7)), ori=(0,) * 7)  # wrong length
    with pytest.raises(ValueError):
        State(perm=tuple(range(8)), ori=(0, 0, 0))  # wrong ori length
    with pytest.raises(ValueError):
        State(perm=tuple(range(8)), ori=(0, 0, 3, 0, 0, 0, 0, 0))  # bad orientation
    state = State(perm=list(range(8)), ori=[2] * 8)  # lists are normalised to tuples
    assert state.perm == tuple(range(8))
    assert state.ori == (2,) * 8
    assert {state, State(perm=tuple(range(8)), ori=(2,) * 8)} == {state}
    assert hash(state) == hash(State(perm=tuple(range(8)), ori=(2,) * 8))


# -- move algebra -----------------------------------------------------------


def test_quarter_turns_are_identity_four_times() -> None:
    """U^4 = D^4 = identity and a move followed by its inverse is the identity."""
    rng = random.Random(0)
    states = [SOLVED, apply_moves(SOLVED, "U D"), apply(SOLVED, Move.D_PRIME)]
    states += [_random_state(rng) for _ in range(5)]
    for state in states:
        for move in ALL_MOVES:
            assert apply_moves(state, [move] * 4) == state
            assert apply(apply(state, move), inverse_move(move)) == state
            assert inverse_move(inverse_move(move)) == move


def test_u_and_d_layer_permutations() -> None:
    """U cycles the +z slots by (x, y) -> (-y, x); D does the same in the -z layer."""
    u_state = apply(SOLVED, Move.U)
    u_cycle = ["nX_nY_pZ", "nY_pX_pZ", "pX_pY_pZ", "nX_pY_pZ"]
    for position, name in enumerate(u_cycle):
        target = u_cycle[(position + 1) % len(u_cycle)]
        assert u_state.perm[cube_logic.CUBIE_INDEX[target]] == cube_logic.CUBIE_INDEX[name]
    assert all(u_state.ori[slot] == 0 for slot in range(8))
    for name in ("nX_nY_nZ", "nX_nZ_pY", "nY_nZ_pX", "nZ_pX_pY"):
        slot = cube_logic.CUBIE_INDEX[name]
        assert u_state.perm[slot] == slot

    d_state = apply(SOLVED, Move.D)
    d_cycle = ["nX_nY_nZ", "nY_nZ_pX", "nZ_pX_pY", "nX_nZ_pY"]
    for position, name in enumerate(d_cycle):
        target = d_cycle[(position + 1) % len(d_cycle)]
        assert d_state.perm[cube_logic.CUBIE_INDEX[target]] == cube_logic.CUBIE_INDEX[name]
    assert all(d_state.ori[slot] == 0 for slot in range(8))
    for name in ("nX_nY_pZ", "nX_pY_pZ", "nY_pX_pZ", "pX_pY_pZ"):
        slot = cube_logic.CUBIE_INDEX[name]
        assert d_state.perm[slot] == slot

    # U' and D' invert the slot motion.
    assert apply(u_state, Move.U_PRIME) == SOLVED
    assert apply(d_state, Move.D_PRIME) == SOLVED


def test_moves_commute() -> None:
    """The two layers are disjoint, so U and D commute (the group is abelian)."""
    rng = random.Random(1)
    states = _orbit_states() + [_random_state(rng) for _ in range(5)]
    for state in states:
        assert apply(apply(state, Move.U), Move.D) == apply(apply(state, Move.D), Move.U)
        assert apply(apply(state, Move.U), Move.D_PRIME) == apply(
            apply(state, Move.D_PRIME), Move.U
        )


def test_reachable_group_is_16_states_without_twists() -> None:
    """The U/D subgroup has 16 elements and never twists a corner."""
    states = _orbit_states()
    assert len(states) == 16
    assert len(set(states)) == 16
    for state in states:
        assert state.ori == (0,) * 8
        for move in UD_MOVES:
            assert apply(state, move) in set(states)
    # The 16 states are exactly U^a D^b with a, b in 0..3.
    words = [apply_moves(SOLVED, [Move.U] * a + [Move.D] * b) for a in range(4) for b in range(4)]
    assert set(words) == set(states)


def test_permutation_parity_invariant() -> None:
    """Every quarter turn is an odd 4-cycle, so the parity is (a + b) mod 2."""
    for move in ALL_MOVES:
        assert _permutation_parity(apply(SOLVED, move).perm) == 1
    for a in range(4):
        for b in range(4):
            state = apply_moves(SOLVED, [Move.U] * a + [Move.D] * b)
            assert _permutation_parity(state.perm) == (a + b) % 2


def test_orientations_are_carried_not_twisted() -> None:
    """U/D move cubies between slots without changing their corner orientation."""
    rng = random.Random(2)
    for _ in range(20):
        state = _random_state(rng)
        for move in UD_MOVES:
            moved = apply(state, move)
            for slot in range(8):
                cubie = state.perm[slot]
                assert moved.ori[moved.perm.index(cubie)] == state.ori[slot]


def test_parse_moves_and_scramble() -> None:
    """Move parsing accepts strings, token iterables, and commas."""
    assert parse_moves("U U' D") == (Move.U, Move.U_PRIME, Move.D)
    assert parse_moves(" U,U' , D' ") == (Move.U, Move.U_PRIME, Move.D_PRIME)
    assert parse_moves([Move.U, "D'"]) == (Move.U, Move.D_PRIME)
    assert parse_moves("") == ()
    with pytest.raises(ValueError, match="unknown move"):
        parse_moves("U2")
    with pytest.raises(ValueError, match="unknown move"):
        apply(SOLVED, "X")

    assert scramble(SOLVED, "U U' D") == apply(SOLVED, Move.D)
    assert apply_moves(SOLVED, [Move.U, Move.U]) == apply(apply(SOLVED, Move.U), Move.U)
    moves = parse_moves("U D U' D'")
    scrambled = scramble(SOLVED, moves)
    restored = apply_moves(scrambled, [inverse_move(move) for move in reversed(moves)])
    assert restored == SOLVED


# -- poses: layout and round-trip -------------------------------------------


def test_home_cubie_poses() -> None:
    """The solved cube's poses are its home layout (in the cube frame)."""
    poses = cubie_poses(SOLVED)
    assert set(poses) == set(CUBIE_NAMES)
    for name, (position, quaternion) in poses.items():
        assert position.shape == (3,)
        assert quaternion.shape == (4,)
        assert np.allclose(
            position, 0.5 * cube_logic.CUBE_PITCH_M * np.asarray(logic.cubelet_signs(name))
        )
        assert np.allclose(quaternion, logic.quat_identity())
    # A rotated cube frame rotates every cubie pose with it.
    frame = _random_quaternion(np.random.default_rng(0))
    rotated = cubie_poses(SOLVED, CENTRE, frame)
    for name, (position, quaternion) in rotated.items():
        home = 0.5 * cube_logic.CUBE_PITCH_M * np.asarray(logic.cubelet_signs(name))
        assert np.allclose(position, CENTRE + logic.quat_rotate(frame, home))
        dot = abs(float(np.dot(quaternion, frame)))
        assert np.isclose(dot, 1.0)
    # The asset's nominal layout (identity quats at the nominal positions) is solved.
    nominal = logic.nominal_positions(cube_logic.CUBE_PITCH_M)
    asset_poses = {name: (nominal[name], logic.quat_identity()) for name in CUBIE_NAMES}
    assert state_from_cubie_poses(asset_poses) == SOLVED


def test_pose_roundtrip_for_reachable_states() -> None:
    """cubie_poses -> state_from_cubie_poses recovers every reachable state."""
    rng = np.random.default_rng(1234)
    states = _orbit_states()
    for _ in range(8):
        frame = _random_quaternion(rng)
        for state in states:
            poses = cubie_poses(state, CENTRE, frame)
            assert state_from_cubie_poses(poses, CENTRE, frame) == state


def test_pose_roundtrip_for_arbitrary_states() -> None:
    """Twisted/foreign-slot states round-trip as well (orientation bookkeeping)."""
    rng = random.Random(3)
    quat_rng = np.random.default_rng(3)
    for _ in range(20):
        state = _random_state(rng)
        frame = _random_quaternion(quat_rng)
        poses = cubie_poses(state, CENTRE, frame)
        assert state_from_cubie_poses(poses, CENTRE, frame) == state


def test_pose_roundtrip_accepts_matrix_frame() -> None:
    """The cube frame may be passed as a 3x3 matrix instead of a quaternion."""
    frame_matrix = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    frame_quat = QZ_PLUS_90
    state = apply_moves(SOLVED, "U D'")
    poses_matrix = cubie_poses(state, CENTRE, frame_matrix)
    poses_quat = cubie_poses(state, CENTRE, frame_quat)
    for name in CUBIE_NAMES:
        position_matrix, quaternion_matrix = poses_matrix[name]
        position_quat, quaternion_quat = poses_quat[name]
        assert np.allclose(position_matrix, position_quat)
        assert np.isclose(abs(float(np.dot(quaternion_matrix, quaternion_quat))), 1.0)
    assert state_from_cubie_poses(poses_matrix, CENTRE, frame_matrix) == state
    assert state_from_cubie_poses(poses_quat, CENTRE, frame_quat) == state
    # Plain float tuples (not numpy arrays) work as well.
    as_tuples = {
        name: (tuple(float(value) for value in position), tuple(float(value) for value in quat))
        for name, (position, quat) in poses_quat.items()
    }
    assert state_from_cubie_poses(as_tuples, CENTRE, frame_quat) == state


def test_pose_roundtrip_tolerates_small_errors() -> None:
    """Sub-millimetre position noise and ~0.5 degree orientation noise are absorbed."""
    quat_rng = np.random.default_rng(7)
    state_rng = random.Random(7)
    for _ in range(8):
        state = _random_state(state_rng)
        frame = _random_quaternion(quat_rng)
        poses = cubie_poses(state, CENTRE, frame)
        noisy = {}
        for name, (position, quaternion) in poses.items():
            axis = quat_rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = math.radians(float(quat_rng.uniform(-0.5, 0.5)))
            error = np.concatenate([[math.cos(0.5 * angle)], math.sin(0.5 * angle) * axis])
            noisy[name] = (
                position + quat_rng.normal(scale=2e-4, size=3),
                logic.quat_multiply(error, quaternion),
            )
        assert state_from_cubie_poses(noisy, CENTRE, frame) == state


def test_pose_extraction_rejects_invalid_poses() -> None:
    """Mid-turn, misoriented, missing or duplicated cubie poses raise ValueError."""
    frame = _random_quaternion(np.random.default_rng(11))
    poses = cubie_poses(SOLVED, CENTRE, frame)

    # A 45-degree mid-turn of the +z layer leaves cubies off the corner lattice.
    frame_inverse = _conjugate(frame)
    mid_turn = {}
    quarter = logic.quat_about_axis("z", math.radians(45.0))
    for name, (position, quaternion) in poses.items():
        local_position = logic.quat_rotate(frame_inverse, position - CENTRE)
        local_quaternion = logic.quat_multiply(frame_inverse, quaternion)
        if local_position[2] > 0.0:
            local_position = logic.quat_rotate(quarter, local_position)
            local_quaternion = logic.quat_multiply(quarter, local_quaternion)
        mid_turn[name] = (
            CENTRE + logic.quat_rotate(frame, local_position),
            logic.quat_multiply(frame, local_quaternion),
        )
    with pytest.raises(ValueError, match="mid-turn|came loose"):
        state_from_cubie_poses(mid_turn, CENTRE, frame)

    # One cubie twisted in place by 45 degrees inside the cube frame.
    twisted = dict(poses)
    name = CUBIE_NAMES[0]
    position, quaternion = twisted[name]
    local_quaternion = logic.quat_multiply(frame_inverse, quaternion)
    local_quaternion = logic.quat_multiply(
        logic.quat_about_axis("x", math.radians(45.0)), local_quaternion
    )
    twisted[name] = (position, logic.quat_multiply(frame, local_quaternion))
    with pytest.raises(ValueError):
        state_from_cubie_poses(twisted, CENTRE, frame)

    missing = dict(poses)
    removed = missing.pop(CUBIE_NAMES[0])
    with pytest.raises(ValueError, match="missing"):
        state_from_cubie_poses(missing, CENTRE, frame)
    extra = dict(poses)
    extra["cube_root"] = removed
    with pytest.raises(ValueError, match="unknown"):
        state_from_cubie_poses(extra, CENTRE, frame)

    duplicated = dict(poses)
    duplicated[CUBIE_NAMES[7]] = duplicated[CUBIE_NAMES[0]]
    with pytest.raises(ValueError, match="already occupied"):
        state_from_cubie_poses(duplicated, CENTRE, frame)


# -- poses: physical consistency and the orientation convention --------------


def test_move_matches_rigid_layer_rotation() -> None:
    """A move is exactly the rigid 90-degree rotation of one z layer of poses."""
    rng = np.random.default_rng(21)
    state_rng = random.Random(21)
    states = _orbit_states()[:6] + [_random_state(state_rng) for _ in range(4)]
    for _ in range(3):
        frame = _random_quaternion(rng)
        for state in states:
            poses = cubie_poses(state, CENTRE, frame)
            for move in UD_MOVES:
                moved = _rotate_layer_poses(
                    poses, CENTRE, frame, MOVE_QUAT[move], MOVE_LAYER_SIGN[move]
                )
                assert state_from_cubie_poses(moved, CENTRE, frame) == apply(state, move)


def test_orientation_zero_puts_the_ud_sticker_on_the_ud_face() -> None:
    """Orientation 0 <=> U/D sticker faces the slot's U/D face; 1/2 are twists."""
    for cubie in range(8):
        for slot in range(8):
            for orientation in range(3):
                state = _state_with(cubie, slot, orientation)
                poses = cubie_poses(state)
                quaternion = poses[CUBIE_NAMES[cubie]][1]
                body_vertical = np.array([0.0, 0.0, float(cube_logic.CUBIE_SIGNS[cubie][2])])
                world_direction = logic.quat_rotate(quaternion, body_vertical)
                slot_vertical = float(cube_logic.SLOT_SIGNS[slot][2])
                if orientation == 0:
                    assert np.allclose(world_direction, [0.0, 0.0, slot_vertical])
                else:
                    assert abs(float(world_direction[2])) < 1e-9
                    assert np.isclose(float(np.linalg.norm(world_direction)), 1.0)
