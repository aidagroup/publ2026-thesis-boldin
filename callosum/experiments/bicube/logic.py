"""Pure logic for the bicube: cubelet grouping, turn bookkeeping, success gates.

Nothing in this module may import the simulator (mujoco): it must stay runnable
in CI, which installs only the dev extra.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube.config import BiCubeConfig

# Face directions and the upstream colour scheme (see callosum/assets/rubik2/README.md).
DIR2COLOR: dict[str, str] = {
    "pX": "red",
    "nX": "orange",
    "pY": "blue",
    "nY": "green",
    "pZ": "white",
    "nZ": "yellow",
}

AXES: tuple[str, str, str] = ("x", "y", "z")

# Canonical MJCF names, shared by the generator (build_cube2.py) and the env
# (env.py): a rename on either side would silently break the name lookups.
ROOT_BODY = "cube_root"
LAYER_FRAME = "layer_frame"
LAYER_HINGE = "layer_hinge"
LAYER_SERVO = "layer_servo"


def geom_name(cubelet: str) -> str:
    """Name of the cubelet's mesh geom."""
    return f"{cubelet}_geom"


def root_weld_name(cubelet: str) -> str:
    """Name of the equality welding a cubelet to the cube root."""
    return f"root_weld_{cubelet}"


def layer_weld_name(cubelet: str) -> str:
    """Name of the equality welding a cubelet to the layer frame."""
    return f"layer_weld_{cubelet}"


def cubelet_names() -> tuple[str, ...]:
    """Names of the 8 corner cubelets, e.g. ``nY_pX_pZ`` (directions sorted)."""
    names = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                names.append(cubelet_name(sx, sy, sz))
    return tuple(sorted(names))


def cubelet_name(sx: int, sy: int, sz: int) -> str:
    """Name of the cubelet at signs ``(sx, sy, sz)`` on (x, y, z)."""
    dirs = sorted(("pX" if sx > 0 else "nX", "pY" if sy > 0 else "nY", "pZ" if sz > 0 else "nZ"))
    return "_".join(dirs)


def cubelet_signs(name: str) -> tuple[int, int, int]:
    """Signs ``(sx, sy, sz)`` of a cubelet name (inverse of :func:`cubelet_name`)."""
    out = [0, 0, 0]
    for part in name.split("_"):
        axis = "xyz".index(part[1].lower())
        out[axis] = 1 if part[0] == "p" else -1
    return out[0], out[1], out[2]


def nominal_positions(pitch: float) -> dict[str, np.ndarray]:
    """Cubelet centre positions in the cube frame at the nominal configuration."""
    half = 0.5 * pitch
    return {name: half * np.asarray(cubelet_signs(name), dtype=float) for name in cubelet_names()}


def layer_cubelets(positions: dict[str, np.ndarray], axis: str, sign: int) -> list[str]:
    """Cubelets forming the layer that rotates about ``axis`` with the given sign.

    ``positions`` are cubelet centres in the frame the turn is expressed in (the
    cube/root frame); the layer is the four cubelets whose coordinate along
    ``axis`` has the requested sign.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or 1, got {sign!r}")
    idx = AXES.index(axis)
    return sorted(n for n, p in positions.items() if np.sign(p[idx]) == sign)


def quat_identity() -> np.ndarray:
    """Identity quaternion in MuJoCo (w, x, y, z) convention."""
    return np.array([1.0, 0.0, 0.0, 0.0])


def quat_about_axis(axis: str, angle_rad: float) -> np.ndarray:
    """Quaternion for a rotation about the given world axis (w, x, y, z)."""
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    v = np.zeros(3)
    v[AXES.index(axis)] = 1.0
    half = 0.5 * normalize_angle(angle_rad)
    return np.concatenate([[np.cos(half)], np.sin(half) * v])


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector ``v`` by quaternion ``q`` (w, x, y, z)."""
    t = 2.0 * np.cross(q[1:], v)
    return v + q[0] * t + np.cross(q[1:], t)


def rotate_positions(positions: dict[str, np.ndarray], quat: np.ndarray) -> dict[str, np.ndarray]:
    """Rotate every position vector by ``quat``."""
    return {name: quat_rotate(quat, p) for name, p in positions.items()}


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Angular distance between two quaternions (w, x, y, z), in degrees."""
    dot = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle to ``[0, 2*pi)``."""
    two_pi = 2.0 * np.pi
    return float(np.mod(angle_rad, two_pi))


def angle_error_deg(angle_rad: float, target_rad: float) -> float:
    """Absolute angle error in degrees, wrapped to ``[0, pi]``."""
    diff = normalize_angle(angle_rad - target_rad)
    if diff > np.pi:
        diff = 2.0 * np.pi - diff
    return float(np.degrees(diff))


@dataclass(frozen=True)
class TurnResult:
    """Per-turn metrics of a scripted 90-degree layer turn."""

    index: int
    direction: int  # +1 or -1: sign of the commanded layer motion
    drift_mm: float  # max cubelet deviation from the expected pose (root frame)
    angle_err_deg: float  # |layer angle - target| at measurement time
    finite: bool  # state stayed finite
    servo_steps: int  # steps the main servo phase took
    servo_reached: bool  # the servo settled within tolerance
    orient_err_deg: float = 0.0  # max cubelet orientation error vs the expected quat

    def ok(self, cfg: BiCubeConfig) -> bool:
        """G1 success predicate: finite, settled, drift under tolerance, angle on target."""
        return (
            self.finite
            and self.servo_reached
            and self.drift_mm < cfg.drift_tol_mm
            and self.angle_err_deg <= cfg.angle_tol_deg
            and self.orient_err_deg <= cfg.orient_tol_deg
        )

    def failed(self, cfg: BiCubeConfig) -> bool:
        """Hard-failure predicate: non-finite state or the mechanism fell apart."""
        return (not self.finite) or self.drift_mm > cfg.fail_drift_mm
