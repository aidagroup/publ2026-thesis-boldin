"""Pure combinatorial model of the 2x2 bicube and its physically available U/D moves.

The physical object (``assets/cube2_separate.xml``) is a 2x2 cube made of eight
named corner cubies (``nX_nY_nZ`` ... ``pX_pY_pZ``; ``n``/``p`` is the sign of
the cube-frame axis) plus one layer mechanism: the ``layer_frame`` body is
welded to a four-cubie layer and the ``layer_hinge`` joint turns that layer
about the cube-frame z axis.  The moves the assembly scenario can therefore
command are quarter turns of the two z layers: ``U``/``U'`` turn the +z layer
and ``D``/``D'`` turn the -z layer, all about +z, primed moves being the
inverses.

The puzzle is modelled purely combinatorially (no sticker colours, no
simulator): a :class:`State` stores which cubie occupies each corner slot and
that cubie's corner orientation (0, 1 or 2).  Slots and cubies share the same
eight corner labels, a cubie's home slot is the slot with its own name, and the
solved state has every cubie home with orientation 0.

Orientation convention (Kociemba-like, expressed geometrically): orientation 0
means the cubie's U/D sticker -- the body face that pointed up for a +z cubie
and down for a -z cubie at home -- faces the slot's U/D face; orientations 1
and 2 are the two remaining 120-degree twists about the corner diagonal.  Every
(cubie, slot) pair gets a canonical body frame :func:`_canonical_basis` and
:func:`_twist` is the 120-degree rotation that cycles the cubie's three home
faces, so a cubie in ``slot`` with orientation ``o`` has the body-to-cube
rotation ``_canonical_basis(cubie, slot) @ _twist(cubie) ** o``.

The move algebra is derived exactly from the rigid layer rotation with integer
3x3 signed-permutation matrices instead of hand-written tables: a move rotates
moved cubies' positions and body frames by the same 90-degree rotation about z.
With the convention above both U and D only permute cubies and leave every
corner orientation unchanged (the standard corner-orientation convention: a
layer quarter turn never twists corners).  The derived table is nevertheless
orientation-carrying, so arbitrary states -- including twisted ones that these
moves cannot reach -- are transformed consistently.

The pose helpers bridge to the MuJoCo asset.  :func:`cubie_poses` returns the
world poses (position + MuJoCo ``wxyz`` quaternion) of the eight free-floating
cubie bodies for a state and :func:`state_from_cubie_poses` inverts it by
snapping simulated poses to the nearest corner slot and to the nearest of the
24 cube-lattice rotations (this is what the assembly executor uses to read the
physical cube back).  This module imports neither mujoco nor any other
simulator; numpy is used for the quaternion pose API only.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig

# Geometry of the MJCF asset: adjacent cubelet centres are `pitch` apart, so a
# corner slot centre sits at +/-pitch/2 on every cube-frame axis.
CUBE_PITCH_M: float = BiCubeConfig().pitch
CUBIE_OFFSET_M: float = 0.5 * CUBE_PITCH_M

# Cubie names in `logic.cubelet_names()` order (sorted, identical to the body
# order of the generated MJCF).  Slots are the eight corner positions and use
# the same labels as the cubie that is home there.
CUBIE_NAMES: tuple[str, ...] = logic.cubelet_names()
SLOT_NAMES: tuple[str, ...] = CUBIE_NAMES
CUBIE_INDEX: dict[str, int] = {name: index for index, name in enumerate(CUBIE_NAMES)}
NUM_CUBIES: int = len(CUBIE_NAMES)

CUBIE_SIGNS: tuple[tuple[int, int, int], ...] = tuple(
    logic.cubelet_signs(name) for name in CUBIE_NAMES
)
SLOT_SIGNS: tuple[tuple[int, int, int], ...] = CUBIE_SIGNS

# Home position of each slot in the cube frame, e.g. (-pitch/2, -pitch/2, -pitch/2).
HOME_POSITIONS_M: tuple[tuple[float, float, float], ...] = tuple(
    tuple(CUBIE_OFFSET_M * sign for sign in signs) for signs in SLOT_SIGNS
)

# Tolerance of the pose->state extraction.  The simulated cubies are welded to
# the cube root, so their deviations are sub-millimetre and a couple of
# degrees; these bounds are loose enough for that, strict enough to reject a
# cube that is mid-turn (a layer half way through a quarter turn puts cubies
# ~15 mm away from the nearest corner) or a cubie off the cube lattice.
_SLOT_POSITION_TOL_M: float = 0.25 * CUBE_PITCH_M
_ROTATION_SNAP_TOL: float = 0.1

# Exact integer 3x3 rotation matrices: rows are images of the basis vectors.
_Matrix3 = tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
_IDENTITY: _Matrix3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
# Rotation about +z by +90 degrees: (x, y, z) -> (-y, x, z).
_ROTATE_Z_PLUS_90: _Matrix3 = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
_SIGN_TO_INDEX: dict[tuple[int, int, int], int] = {
    signs: index for index, signs in enumerate(SLOT_SIGNS)
}


def _matmul(left: _Matrix3, right: _Matrix3) -> _Matrix3:
    """Product of two 3x3 integer matrices."""
    return tuple(
        tuple(sum(left[row][k] * right[k][column] for k in range(3)) for column in range(3))
        for row in range(3)
    )


def _transpose(matrix: _Matrix3) -> _Matrix3:
    """Transpose (= inverse for a rotation) of a 3x3 integer matrix."""
    return tuple(tuple(matrix[column][row] for column in range(3)) for row in range(3))


def _det3(matrix: _Matrix3) -> int:
    """Determinant of a 3x3 integer matrix."""
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def _map_signs(matrix: _Matrix3, signs: tuple[int, int, int]) -> tuple[int, int, int]:
    """Apply an integer rotation matrix to a sign triple."""
    return tuple(
        sum(matrix[row][column] * signs[column] for column in range(3)) for row in range(3)
    )


def _twist(signs: tuple[int, int, int]) -> _Matrix3:
    """120-degree rotation about the corner's outward diagonal.

    The standard (Kociemba-like) corner-orientation convention uses the *same*
    right-handed +120 degree turn about every corner's outward diagonal
    ``(hx, hy, hz)``; then a face quarter turn changes a corner's orientation by
    a slot-dependent amount that does not depend on the cubie, which keeps the
    orientation coordinate closed under moves (the full solver relies on it).
    """
    hx, hy, hz = signs
    cross = ((0, -hz, hy), (hz, 0, -hx), (-hy, hx, 0))
    axis_outer = tuple((hx, hy, hz)[i] * (hx, hy, hz)[j] for i in range(3) for j in range(3))
    return tuple(
        tuple((-(1 if i == j else 0) + cross[i][j] + axis_outer[3 * i + j]) // 2 for j in range(3))
        for i in range(3)
    )


def _canonical_basis(home: tuple[int, int, int], slot: tuple[int, int, int]) -> _Matrix3:
    """Canonical body-to-cube rotation of a cubie with home corner ``home`` in ``slot``.

    It maps the cubie's three outward body faces onto the slot's three outward
    faces and sends the U/D sticker face (the body ``z`` face, sign ``home[2]``)
    to the slot's U/D face, which is what makes orientation 0 mean "U/D sticker
    on U/D face".  Of the two orientation-preserving face assignments this picks
    the one that keeps the x/y face order; when that assignment would be a
    reflection (``det = -1``) it swaps the two horizontal faces instead.
    """
    hx, hy, hz = home
    sx, sy, sz = slot
    if hx * hy * hz * sx * sy * sz == 1:
        return ((hx * sx, 0, 0), (0, hy * sy, 0), (0, 0, hz * sz))
    return ((0, hy * sx, 0), (hx * sy, 0, 0), (0, 0, hz * sz))


def _cubie_rotation(cubie: int, slot: int, orientation: int) -> _Matrix3:
    """Body-to-cube rotation of ``cubie`` in ``slot`` with corner ``orientation``."""
    rotation = _canonical_basis(CUBIE_SIGNS[cubie], SLOT_SIGNS[slot])
    twist = _twist(CUBIE_SIGNS[cubie])
    for _ in range(orientation):
        rotation = _matmul(rotation, twist)
    return rotation


class Move(enum.StrEnum):
    """A quarter turn of one face layer of the 2x2 cube (the full 12-move set).

    Face letters name the layer and the primed moves are the inverses; every
    layer quarter turn is +90 degrees about the *positive* cube-frame axis of
    its face, so ``U``/``D`` turn the +z/-z layers about +z (the asset's
    ``layer_hinge`` convention), ``R``/``L`` the +x/-x layers about +x and
    ``F``/``B`` the +y/-y layers about +y. The physical assembly executor turns
    the layers with the wrist-roll primitive, changing the cube presentation
    between axes when a move needs a different face.
    """

    U = "U"
    U_PRIME = "U'"
    D = "D"
    D_PRIME = "D'"
    R = "R"
    R_PRIME = "R'"
    L = "L"
    L_PRIME = "L'"
    F = "F"
    F_PRIME = "F'"
    B = "B"
    B_PRIME = "B'"


_ROTATE_X_PLUS_90: _Matrix3 = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
_ROTATE_Y_PLUS_90: _Matrix3 = ((0, 0, 1), (0, 1, 0), (-1, 0, 0))

# (rotation about the positive face axis, face axis index, layer sign)
_MOVE_SPEC: dict[Move, tuple[_Matrix3, int, int]] = {
    Move.U: (_ROTATE_Z_PLUS_90, 2, 1),
    Move.U_PRIME: (_transpose(_ROTATE_Z_PLUS_90), 2, 1),
    Move.D: (_ROTATE_Z_PLUS_90, 2, -1),
    Move.D_PRIME: (_transpose(_ROTATE_Z_PLUS_90), 2, -1),
    Move.R: (_ROTATE_X_PLUS_90, 0, 1),
    Move.R_PRIME: (_transpose(_ROTATE_X_PLUS_90), 0, 1),
    Move.L: (_ROTATE_X_PLUS_90, 0, -1),
    Move.L_PRIME: (_transpose(_ROTATE_X_PLUS_90), 0, -1),
    Move.F: (_ROTATE_Y_PLUS_90, 1, 1),
    Move.F_PRIME: (_transpose(_ROTATE_Y_PLUS_90), 1, 1),
    Move.B: (_ROTATE_Y_PLUS_90, 1, -1),
    Move.B_PRIME: (_transpose(_ROTATE_Y_PLUS_90), 1, -1),
}
_INVERSE_MOVE: dict[Move, Move] = {
    Move.U: Move.U_PRIME,
    Move.U_PRIME: Move.U,
    Move.D: Move.D_PRIME,
    Move.D_PRIME: Move.D,
    Move.R: Move.R_PRIME,
    Move.R_PRIME: Move.R,
    Move.L: Move.L_PRIME,
    Move.L_PRIME: Move.L,
    Move.F: Move.F_PRIME,
    Move.F_PRIME: Move.F,
    Move.B: Move.B_PRIME,
    Move.B_PRIME: Move.B,
}


def move_axis(move: Move | str) -> int:
    """Cube-frame axis index (0=x, 1=y, 2=z) of the layer a move turns."""
    return _MOVE_SPEC[_coerce_move(move)][1]


def move_layer_sign(move: Move | str) -> int:
    """Sign of the layer a move turns along :func:`move_axis`."""
    return _MOVE_SPEC[_coerce_move(move)][2]


@dataclass(frozen=True)
class State:
    """Combinatorial state of the 2x2 cube.

    Attributes:
        perm: ``perm[slot]`` is the index of the cubie occupying ``slot``
            (indices into :data:`SLOT_NAMES` / :data:`CUBIE_NAMES`), so the
            tuple is a permutation of ``range(8)``.
        ori: ``ori[slot]`` is the corner orientation (0, 1 or 2) of the cubie
            occupying ``slot``; 0 means its U/D sticker faces the slot's U/D
            face.
    """

    perm: tuple[int, ...]
    ori: tuple[int, ...]

    def __post_init__(self) -> None:
        # Normalise list inputs so instances stay hashable (the solver uses them as keys).
        object.__setattr__(self, "perm", tuple(self.perm))
        object.__setattr__(self, "ori", tuple(self.ori))
        if len(self.perm) != NUM_CUBIES:
            raise ValueError(f"perm must have {NUM_CUBIES} entries, got {len(self.perm)}")
        if sorted(self.perm) != list(range(NUM_CUBIES)):
            raise ValueError(f"perm must be a permutation of 0..{NUM_CUBIES - 1}, got {self.perm}")
        if len(self.ori) != NUM_CUBIES:
            raise ValueError(f"ori must have {NUM_CUBIES} entries, got {len(self.ori)}")
        if any(orientation not in (0, 1, 2) for orientation in self.ori):
            raise ValueError(f"ori entries must be 0, 1 or 2, got {self.ori}")


# Solved state: cubie i in slot i with orientation 0.
SOLVED: State = State(perm=tuple(range(NUM_CUBIES)), ori=(0,) * NUM_CUBIES)


class _MoveTable(NamedTuple):
    """Precomputed exact effect of one move on the combinatorial state."""

    # slot_perm[slot] = index of the slot the content of `slot` moves to.
    slot_perm: tuple[int, ...]
    # orientation_delta[slot][cubie] = added corner orientation (mod 3).
    orientation_delta: tuple[tuple[int, ...], ...]


def _build_move_table(move: Move) -> _MoveTable:
    """Derive the exact slot permutation and orientation deltas of one move.

    A move rotates every cubie centre in the layer and every moved cubie's body
    frame by ``_MOVE_ROTATION[move]``.  The orientation delta is the power of the
    cubie's twist that remains after conjugating the rigid rotation with the
    canonical bases of the old and new slots.
    """
    rotation, axis, layer = _MOVE_SPEC[move]
    slot_perm = list(range(NUM_CUBIES))
    deltas = [[0] * NUM_CUBIES for _ in range(NUM_CUBIES)]
    for slot in range(NUM_CUBIES):
        slot_signs = SLOT_SIGNS[slot]
        if slot_signs[axis] != layer:
            continue
        target_signs = _map_signs(rotation, slot_signs)
        target = _SIGN_TO_INDEX[target_signs]
        slot_perm[slot] = target
        for cubie in range(NUM_CUBIES):
            basis = _canonical_basis(CUBIE_SIGNS[cubie], slot_signs)
            basis_next = _canonical_basis(CUBIE_SIGNS[cubie], target_signs)
            residual = _matmul(_matmul(_transpose(basis_next), rotation), basis)
            twist = _twist(CUBIE_SIGNS[cubie])
            if residual == _IDENTITY:
                delta = 0
            elif residual == twist:
                delta = 1
            else:
                twisted = _matmul(twist, twist)
                if residual != twisted:
                    raise AssertionError(
                        f"move {move!r} produces a non-120-degree corner twist for "
                        f"{CUBIE_NAMES[cubie]} at {SLOT_NAMES[slot]}: {residual}"
                    )
                delta = 2
            deltas[slot][cubie] = delta
    return _MoveTable(tuple(slot_perm), tuple(tuple(row) for row in deltas))


_MOVE_TABLE: dict[Move, _MoveTable] = {move: _build_move_table(move) for move in Move}


def _coerce_move(move: Move | str) -> Move:
    """Accept a :class:`Move` or its string value (``"U"``, ``"U'"`` ...)."""
    if isinstance(move, Move):
        return move
    try:
        return Move(move)
    except ValueError as error:
        allowed = ", ".join(move.value for move in Move)
        raise ValueError(f"unknown move {move!r}; allowed moves: {allowed}") from error


def inverse_move(move: Move | str) -> Move:
    """Inverse of a move (``U`` <-> ``U'``, ``D`` <-> ``D'``)."""
    return _INVERSE_MOVE[_coerce_move(move)]


def parse_moves(tokens: str | Iterable[str]) -> tuple[Move, ...]:
    """Parse whitespace/comma separated move tokens into :class:`Move` values.

    Accepts a string such as ``"U U' D"`` (commas are ignored) or any iterable
    of :class:`Move`/string tokens.  Raises ``ValueError`` on an unknown token.
    """
    if isinstance(tokens, str):
        raw_tokens = tokens.replace(",", " ").split()
    else:
        raw_tokens = [str(token) for token in tokens]
    return tuple(_coerce_move(token) for token in raw_tokens)


def is_solved(state: State) -> bool:
    """True when every cubie is in its home slot with orientation 0."""
    return state == SOLVED


def apply(state: State, move: Move | str) -> State:
    """Apply one quarter turn to ``state`` and return the new state."""
    table = _MOVE_TABLE[_coerce_move(move)]
    perm = [0] * NUM_CUBIES
    ori = [0] * NUM_CUBIES
    for slot in range(NUM_CUBIES):
        cubie = state.perm[slot]
        target = table.slot_perm[slot]
        perm[target] = cubie
        ori[target] = (state.ori[slot] + table.orientation_delta[slot][cubie]) % 3
    return State(perm=tuple(perm), ori=tuple(ori))


def apply_moves(state: State, moves: Iterable[Move | str] | str) -> State:
    """Apply a sequence of moves left to right.

    ``moves`` is an iterable of :class:`Move`/string tokens or a single string
    of whitespace/comma separated tokens (parsed by :func:`parse_moves`).
    """
    if isinstance(moves, str):
        moves = parse_moves(moves)
    for move in moves:
        state = apply(state, move)
    return state


def scramble(state: State, moves: Iterable[Move | str] | str) -> State:
    """Apply a scramble sequence (alias of :func:`apply_moves`)."""
    return apply_moves(state, moves)


def _normalize_quaternion(quaternion: Sequence[float]) -> np.ndarray:
    """Return ``quaternion`` (w, x, y, z) as a unit float64 numpy array."""
    array = np.asarray(quaternion, dtype=float)
    if array.shape != (4,):
        raise ValueError(f"quaternion must have 4 entries (w, x, y, z), got shape {array.shape}")
    norm = float(np.linalg.norm(array))
    if norm < 1e-9:
        raise ValueError(f"quaternion has zero norm: {tuple(array)}")
    return array / norm


def _quat_conjugate(quaternion: np.ndarray) -> np.ndarray:
    """Conjugate (= inverse for a unit quaternion) in (w, x, y, z) convention."""
    return np.array([quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]])


def _quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix (body -> world) of a unit (w, x, y, z) quaternion."""
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    """Unit (w, x, y, z) quaternion of a 3x3 rotation matrix (body -> world)."""
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        quat = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        quat = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    return quat / np.linalg.norm(quat)


def _frame_quaternion(frame_rot: Sequence[float] | Sequence[Sequence[float]] | None) -> np.ndarray:
    """Unit (w, x, y, z) quaternion of the cube-frame-to-world rotation.

    ``frame_rot`` is either ``None`` (identity), a MuJoCo-style (w, x, y, z)
    quaternion, or a 3x3 rotation matrix.
    """
    if frame_rot is None:
        return logic.quat_identity()
    array = np.asarray(frame_rot, dtype=float)
    if array.shape == (4,):
        return _normalize_quaternion(array)
    if array.shape == (3, 3):
        return _matrix_to_quat(array)
    raise ValueError(
        "frame_rot must be a (w, x, y, z) quaternion or a 3x3 rotation matrix, "
        f"got shape {array.shape}"
    )


def _as_vector3(value: Sequence[float], what: str) -> np.ndarray:
    """Return a 3-vector as a float64 numpy array."""
    array = np.asarray(value, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{what} must have 3 entries, got shape {array.shape}")
    return array


def _snap_rotation(rotation: np.ndarray, subject: str) -> _Matrix3:
    """Snap a float rotation matrix to the nearest of the 24 cube rotations.

    Raises ``ValueError`` when the matrix is not a proper rotation, when its
    dominant axis assignment is not a permutation (not close to the cube
    lattice at all) or when the residual exceeds ``_ROTATION_SNAP_TOL``.
    """
    snapped = [[0, 0, 0] for _ in range(3)]
    used_columns: set[int] = set()
    for row in range(3):
        column = int(np.argmax(np.abs(rotation[row])))
        if column in used_columns:
            raise ValueError(f"{subject}: orientation is not a cube-lattice rotation")
        used_columns.add(column)
        snapped[row][column] = 1 if rotation[row, column] > 0.0 else -1
    matrix: _Matrix3 = tuple(tuple(int(value) for value in row) for row in snapped)  # type: ignore[assignment]
    if _det3(matrix) != 1:
        raise ValueError(f"{subject}: orientation is not a proper rotation")
    residual = float(np.max(np.abs(rotation - np.asarray(matrix, dtype=float))))
    if residual > _ROTATION_SNAP_TOL:
        raise ValueError(
            f"{subject}: orientation is {residual:.3f} away from the nearest cube-lattice "
            "rotation; the cube is probably mid-turn or a cubie came loose"
        )
    return matrix


def _orientation_from_rotation(cubie: int, slot: int, rotation: _Matrix3) -> int:
    """Corner orientation (0, 1, 2) encoded by a body-to-cube rotation."""
    basis = _canonical_basis(CUBIE_SIGNS[cubie], SLOT_SIGNS[slot])
    residual = _matmul(_transpose(basis), rotation)
    twist = _twist(CUBIE_SIGNS[cubie])
    if residual == _IDENTITY:
        return 0
    if residual == twist:
        return 1
    if residual == _matmul(twist, twist):
        return 2
    raise ValueError(
        f"{CUBIE_NAMES[cubie]}: orientation does not map the cubie's faces onto the face "
        f"directions of slot {SLOT_NAMES[slot]}; the pose is not a corner placement"
    )


def cubie_poses(
    state: State,
    centre: Sequence[float] | None = None,
    frame_rot: Sequence[float] | Sequence[Sequence[float]] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World poses of the eight cubie bodies for a combinatorial ``state``.

    This is the inverse of :func:`state_from_cubie_poses` and the helper the
    assembly executor uses to move the simulated cube to a commanded state.

    Args:
        state: combinatorial cube state.
        centre: cube centre in world coordinates (default: origin).
        frame_rot: cube-frame-to-world rotation, either a MuJoCo (w, x, y, z)
            quaternion or a 3x3 matrix (default: identity).

    Returns:
        Dictionary keyed by cubie name (the MJCF body name) mapping to
        ``(position, quaternion)``: a length-3 float64 position and a length-4
        MuJoCo ``(w, x, y, z)`` quaternion, both in world coordinates.
    """
    cube_centre = np.zeros(3) if centre is None else _as_vector3(centre, "centre")
    frame = _frame_quaternion(frame_rot)
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for slot in range(NUM_CUBIES):
        cubie = state.perm[slot]
        rotation = np.asarray(_cubie_rotation(cubie, slot, state.ori[slot]), dtype=float)
        position = cube_centre + logic.quat_rotate(frame, np.asarray(HOME_POSITIONS_M[slot]))
        quaternion = logic.quat_multiply(frame, _matrix_to_quat(rotation))
        poses[CUBIE_NAMES[cubie]] = (position, quaternion)
    return poses


def state_from_cubie_poses(
    poses: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    centre: Sequence[float] | None = None,
    frame_rot: Sequence[float] | Sequence[Sequence[float]] | None = None,
) -> State:
    """Extract the combinatorial state from simulated cubie world poses.

    Each cubie's pose is transformed into the cube frame (``frame_rot`` and
    ``centre`` define the cube root body), the corner slot is the nearest home
    corner, and the orientation is read off the snapped body rotation.  This is
    the inverse of :func:`cubie_poses`.

    Args:
        poses: mapping cubie name -> ``(position, quaternion)`` with a length-3
            world position and a length-4 MuJoCo ``(w, x, y, z)`` quaternion.
        centre: cube centre in world coordinates (default: origin).
        frame_rot: cube-frame-to-world rotation, either a MuJoCo (w, x, y, z)
            quaternion or a 3x3 matrix (default: identity).

    Returns:
        The extracted combinatorial state.

    Raises:
        ValueError: if the eight cubie names are not present exactly once, a
            cubie is far from every corner (e.g. the cube is mid-turn), two
            cubies claim the same slot, or a cubie's orientation is not one of
            the three corner twists.
    """
    cube_centre = np.zeros(3) if centre is None else _as_vector3(centre, "centre")
    frame = _frame_quaternion(frame_rot)
    frame_inverse = _quat_conjugate(frame)

    unknown = sorted(set(poses) - set(CUBIE_NAMES))
    missing = sorted(set(CUBIE_NAMES) - set(poses))
    if unknown or missing:
        raise ValueError(
            f"poses must contain exactly the cubie bodies: unknown={unknown}, missing={missing}"
        )

    perm: list[int | None] = [None] * NUM_CUBIES
    ori = [0] * NUM_CUBIES
    for cubie, name in enumerate(CUBIE_NAMES):
        try:
            position_world, quaternion_world = poses[name]
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}: pose must be a (position, quaternion) pair") from error
        position_world = _as_vector3(position_world, f"{name} position")
        quaternion_world = _normalize_quaternion(quaternion_world)
        position_local = logic.quat_rotate(frame_inverse, position_world - cube_centre)
        slot = min(
            range(NUM_CUBIES),
            key=lambda index: float(
                np.linalg.norm(position_local - np.asarray(HOME_POSITIONS_M[index]))
            ),
        )
        distance = float(np.linalg.norm(position_local - np.asarray(HOME_POSITIONS_M[slot])))
        if distance > _SLOT_POSITION_TOL_M:
            raise ValueError(
                f"{name}: position is {1000.0 * distance:.1f} mm from the nearest corner "
                f"({SLOT_NAMES[slot]}); the cube is probably mid-turn or a cubie came loose"
            )
        if perm[slot] is not None:
            raise ValueError(
                f"{name}: slot {SLOT_NAMES[slot]} is already occupied by {CUBIE_NAMES[perm[slot]]}"
            )
        quaternion_local = logic.quat_multiply(frame_inverse, quaternion_world)
        rotation = _snap_rotation(_quat_to_matrix(quaternion_local), subject=name)
        perm[slot] = cubie
        ori[slot] = _orientation_from_rotation(cubie, slot, rotation)
    return State(perm=tuple(perm), ori=tuple(ori))
