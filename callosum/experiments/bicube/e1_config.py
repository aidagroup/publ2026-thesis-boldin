"""E1 configuration: the unified table scene and the side-layer-turn primitive.

E1 is the first skill-level primitive on the unified scene. The base scene has
**no riser**: the cube lies directly on the tabletop with its +z layer (the pZ
layer) facing the rotator, the holder (left arm) picks the cube up from the
table and lifts it to the working height, and the rotator (right arm, horizontal
hand) grips the presented layer and rolls its wrist by 90 deg. The episode ends
with the holder still holding the turned cube.

`E1Config` is a `Scene2Config` subclass that only overrides fields, so:

- `build_scene_xml(Scene2Config())` still produces the committed E0 asset
  byte-for-byte (the E0 scene keeps its stand and `arm_dist=0.28`);
- building the scene from `E1Config()` drops the stand (`stand_enabled=False`)
  and moves the arm bases to `arm_dist=0.30`.

The E1 values were measured on the pod. The verified prototype
(`/tmp/demo_e1b.py`, see PLAN.md Step 3) reported layer hinge 88.6 deg,
cubelet deviation 0.17 mm and the cube staying in the holder at 0.167 m; the
formal implementation below reaches the layer's 90 deg stop on all 256 gate
episodes (`run_e1_gate.py`, 2026-12-13): layer hinge 89.98-90.00 deg, cubelet
deviation 0.21 mm, cube at 167.1-167.4 mm, the rotator pads off the cube at the
end and the holder still holding it.
"""

from __future__ import annotations

import argparse
import contextlib
import math
from collections.abc import Iterator
from dataclasses import dataclass

from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.scene_config import Scene2Config


@dataclass(frozen=True)
class E1Config(Scene2Config):
    """Tunables of the unified table scene and the E1 side-layer-turn oracle."""

    # -- scene overrides vs the committed E0 asset ----------------------------
    stand_enabled: bool = False  # the cube lies on the tabletop (no riser)
    arm_dist: float = 0.30  # arm bases further out: the gripper descends to the table
    holder_close_depth: float = 0.006  # commanded jaw closure of the holder grip
    rotator_close_depth: float = 0.0035  # ... and of the layer grip

    # -- cube presentation ----------------------------------------------------
    # Lay tilt: rotation of the cube about world x. -90 deg maps the cube +z axis
    # (the layer that gets turned) onto world +y, i.e. towards the rotator base
    # at azimuth 90 deg. The cube side is 2*pitch, so a cube lying on one face
    # has its centre `pitch` above the tabletop (`table_cube_center_z`).
    cube_lay_tilt_rad: float = -math.pi / 2.0
    # The layer that gets turned, in cube coordinates (a future "top layer"
    # primitive only has to change the lay tilt / these two fields).
    layer_axis: str = "z"
    layer_sign: int = 1
    # Horizontal rotator hand: with tilt 0 the hand direction (and thus the
    # wrist-roll axis) is parallel to the presented layer axis, so rolling the
    # wrist turns the layer about its own hinge instead of shearing it.
    rotator_tilt_rad: float = 0.0
    # URDF axis of the wrist-roll joint (`link4_to_link5`), expressed in the link5
    # frame, which is also the EE site frame (the site quat is identity). The
    # E1 roll target is the grasp pose rotated about this axis by `roll_deg`.
    # `tests/experiments/bicube/test_oracle_e1.py` checks it against the URDF.
    wrist_roll_axis_site: tuple[float, float, float] = (-1e-06, 0.999961, 0.008803)
    # Sign of the roll about that world axis: +1 turns the layer hinge from its
    # 0 stop towards +90 deg (verified on the pod).
    roll_sign: float = 1.0

    # -- E1 oracle targets (metres) -------------------------------------------
    # Cube centre height after the holder's lift: the E0 shoulder height, so the
    # E1 primitives reuse the E0 grasp poses at the working height (measured
    # 0.1675 m in the prototype, i.e. the servo sags ~1 mm below the target).
    work_height: float = 0.1685
    # Canonical xy the holder presents the cube at (the reset jitter is lifted
    # away, see `oracle_e1.presentation_pose`); +y moves the cube towards the
    # rotator, which trades holder reach for rotator reach.
    presentation_xy: tuple[float, float] = (0.0, 0.0)
    # Home poses: the grasp pose raised vertically (no wrist rotation on the
    # approach). 0.14 m keeps the open pads clear of the tabletop and of the
    # other hand while the holder descends to the low table grasp.
    holder_home_lift_z: float = 0.14
    rotator_home_lift_z: float = 0.14

    # -- E1 phase durations (s); ticks are these / control_dt ------------------
    dur_reach_s: float = 0.7  # holder home -> table grasp
    dur_squeeze_s: float = 0.25  # jaws close (also the rotator's layer grip)
    dur_grip_hold_s: float = 0.2  # let the squeeze settle before lifting
    dur_lift_s: float = 0.8  # holder table grasp -> working height
    dur_approach_s: float = 0.6  # rotator home -> layer grasp
    dur_unlock_s: float = 0.1  # settle after the layer welds are switched
    dur_roll_s: float = 1.5  # wrist roll of `roll_deg`
    dur_roll_hold_s: float = 0.2  # let the layer settle at its 90 deg stop
    dur_release_s: float = 0.25  # rotator opens (and holds: an open retreat drags the layer)
    dur_end_s: float = 0.7  # final settle with the holder still holding the cube

    # -- E1 success gates (runtime) -------------------------------------------
    roll_deg: float = 90.0  # layer hinge angle the episode must reach
    layer_turn_tol_deg: float = 1.0  # |hinge - roll_deg| allowed at the end
    cubelet_dev_tol_mm: float = 1.0  # cubelet deviation from the welded nominal pose

    @property
    def layer_cubelets(self) -> tuple[str, ...]:
        """Names of the four cubelets of the layer that gets turned."""
        from callosum.experiments.bicube import logic
        from callosum.experiments.bicube.config import BiCubeConfig

        return tuple(
            logic.layer_cubelets(
                logic.nominal_positions(BiCubeConfig().pitch), self.layer_axis, self.layer_sign
            )
        )


# The E1 base configuration (the scene is rebuilt from it on every run: E1 has
# no committed asset, so a config override can never silently mix with one).
E1_CFG = E1Config()


def e1_config(**overrides: object) -> E1Config:
    """E1 configuration, optionally with dataclass field overrides."""
    return E1Config(**overrides) if overrides else E1_CFG


@contextlib.contextmanager
def episode_env(cfg: E1Config | None = None, tag: str = "e1") -> Iterator[object]:
    """Yield an `E1CubeEnv` for ``cfg`` on a disposable stand-less scene MJCF."""
    from callosum.experiments.bicube.env_e1 import E1CubeEnv

    cfg = E1_CFG if cfg is None else cfg
    with temp_scene(cfg, tag) as xml_path:
        yield E1CubeEnv(cfg=cfg, xml_path=xml_path)


# (CLI flag suffix, E1Config field, unit scale, type, help).
_E1_OVERRIDES: tuple[tuple[str, str, float, type, str], ...] = (
    ("arm-dist", "arm_dist", 1.0, float, "arm base distance from the cube centre (m)"),
    ("work-height-mm", "work_height", 0.001, float, "cube centre after the holder lift (mm)"),
    (
        "holder-home-lift-mm",
        "holder_home_lift_z",
        0.001,
        float,
        "holder home height above its table grasp (mm)",
    ),
    (
        "rotator-home-lift-mm",
        "rotator_home_lift_z",
        0.001,
        float,
        "rotator home height above its layer grasp (mm)",
    ),
    (
        "holder-close-depth-mm",
        "holder_close_depth",
        0.001,
        float,
        "holder commanded jaw closure past the cube faces (mm)",
    ),
    (
        "rotator-close-depth-mm",
        "rotator_close_depth",
        0.001,
        float,
        "rotator commanded jaw closure past the layer faces (mm)",
    ),
    ("roll-deg", "roll_deg", 1.0, float, "layer turn angle (deg)"),
    ("xy-jitter-mm", "cube_jitter_xy", 0.001, float, "cube reset xy jitter (mm)"),
    ("yaw-jitter-deg", "cube_jitter_yaw_deg", 1.0, float, "cube reset yaw jitter (deg)"),
    ("roll-s", "dur_roll_s", 1.0, float, "wrist-roll phase duration (s)"),
    ("settle-s", "dur_end_s", 1.0, float, "final settle phase duration (s)"),
)


def add_e1_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the shared E1 CLI overrides (defaults keep the E1 gate configuration)."""
    for flag, _field, _scale, kind, help_text in _E1_OVERRIDES:
        parser.add_argument(f"--{flag}", type=kind, default=None, help=help_text)


def cfg_from_e1_args(args: argparse.Namespace) -> E1Config:
    """Build the `E1Config` from parsed CLI overrides (``None`` = default)."""
    overrides: dict[str, object] = {}
    for flag, field, scale, _kind, _help in _E1_OVERRIDES:
        value = getattr(args, flag.replace("-", "_"), None)
        if value is None:
            continue
        overrides[field] = value if scale == 1.0 else value * scale
    return e1_config(**overrides)
