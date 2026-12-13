"""E0-table configuration: the E0 handover primitive on the unified table scene.

The user decision for step 3 is **one scene for every primitive**: the cube lies
on the tabletop, the arms are bolted to the table, and each primitive (layer
turn, handover, later assembly) is layered on top of that same scene. `E1Config`
established the unified scene (`stand_enabled=False`, `arm_dist=0.30`, the same
MJCF as the E0 stand scene minus the riser); `E0TableConfig` reuses it unchanged
and only adds the E0 handover tunables, so the E0-table scene is bit-for-bit the
E1 scene (pinned by `tests/experiments/bicube/test_scene_e0_table_xml.py`).

The primitive (`oracle_e0_table`): the holder (left) picks the cube off the
tabletop, lifts it to the E1 working height (the old E0 stand height, so the
dual-grip geometry is the E0-verified one), the receiver (right) grips it in the
air, both hands hold it, the holder releases and retreats, and the episode ends
with the receiver holding the cube at the working height - there is **no
lowering phase** (the cube is not put back on the table).

The lift span is derived from the scene, not baked into the phase machine:
``table_lift_height = work_height - table_cube_center_z`` (0.090 m at the
defaults: the cube moves from 78.5 mm to 168.5 mm). The `lift_height` field
carries the same number at the defaults for config/JSON readability, while the
oracle and the env always derive the span from `work_height` so that a
`--work-height-mm` override stays consistent.

Like `E1Config`, this config has no committed MJCF: every run rebuilds the scene
into a disposable `assets/scene2_*.xml`, so a config override can never silently
mix with a stale asset (see `e0_config.temp_scene`).

Verified on the pod 2026-12-13 (`run_e0_table_gate.py`, 4 batches x 64 seeds):
256/256 episodes (rate 1.0000), `joint_hold_ticks` 93-94 (gate >= 20), cube at
168.3-168.9 mm with xy <= 5.2 mm off the canonical presentation, cube rotation
drift 1.49-5.41 deg (gate < 10), receiver grip always 2 pads, final pads
holder/receiver 0/2 in every episode, weld drift <= 0.14 mm.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.e1_config import E1Config


@dataclass(frozen=True)
class E0TableConfig(E1Config):
    """Tunables of the E0 handover primitive on the unified table scene."""

    # -- the unified scene ----------------------------------------------------
    # `stand_enabled=False` and `arm_dist=0.30` are inherited from `E1Config` and
    # deliberately not overridden: the E0-table and E1 primitives share one scene.
    # The cube rests upright on the tabletop; the E1 lay tilt (-90 deg) only
    # exists to present the +z layer to the rotator, which E0 does not need.
    cube_lay_tilt_rad: float = 0.0

    # -- E0-table targets -----------------------------------------------------
    # The holder lifts the cube to `work_height` (the E1/E0 shoulder height). The
    # span `work_height - table_cube_center_z` is 0.090 m at the defaults; the
    # oracle/env derive it at runtime (`table_lift_height`), see the module
    # docstring.
    lift_height: float = 0.090
    # The second hand (receiver, right) closes on the cube the holder has already
    # stiffened: the E0 gate configuration validated a 9 mm commanded closure for
    # that hand (the holder itself keeps E1's shallower 6 mm table-pick grip).
    receiver_close_depth: float = 0.009
    # Home heights above the first grasp of each hand. Both are pure vertical
    # offsets with the grasp orientation, so neither wrist rotates on approach.
    # The receiver home is the E0 value (0.09 m above the airborne grasp, i.e.
    # z=0.2585 m). E1's 0.14 m rotator home (z=0.3085 m) is NOT reachable for the
    # E0 45-deg-tilted receiver hand on the unified scene: the static IK probe on
    # the pod measured 238.9 mm / 141.1 deg residual at 0.14 m, 3.7 mm / 6.7 deg
    # at 0.12 m and 0.8 mm / 0.7 deg at 0.09 m (the E1 rotator uses a horizontal
    # hand, which solves the same height).
    receiver_home_lift_z: float = 0.09

    # -- E0-table phase durations (s); ticks are these / control_dt -----------
    # Inherited and unchanged: dur_reach_s=0.7 (A1), dur_lift_s=0.8 (A3),
    # dur_approach_s=0.6 (B1), dur_end_s=0.7 (D).
    dur_squeeze_s: float = 0.4  # the squeeze settles before the lift (E1 used 0.25)
    dur_joint_hold_s: float = 0.6  # both hands hold the cube together
    dur_release_s: float = 0.8  # holder opens while the receiver holds (E0 value)
    dur_retreat_s: float = 0.8  # single vertical retreat phase (home is 0.14 m up)

    # -- E0-table success gate ------------------------------------------------
    # The cube must not rotate while it is picked, lifted and handed over; 10 deg
    # is a generous bound over the E0-verified behaviour (the old E0 gate had no
    # explicit rotation gate). The 256 gate episodes measured 1.49-5.41 deg.
    cube_rotation_tol_deg: float = 10.0

    @property
    def table_lift_height(self) -> float:
        """The holder's lift span: `work_height - table_cube_center_z` (m)."""
        return float(self.work_height) - float(self.table_cube_center_z)


# The E0-table base configuration (the scene is rebuilt from it on every run).
E0_TABLE_CFG = E0TableConfig()


def e0_table_config(**overrides: object) -> E0TableConfig:
    """E0-table configuration, optionally with dataclass field overrides."""
    return E0TableConfig(**overrides) if overrides else E0_TABLE_CFG


@contextlib.contextmanager
def episode_env(cfg: E0TableConfig | None = None, tag: str = "e0table") -> Iterator[object]:
    """Yield an `E0TableCubeEnv` for ``cfg`` on a disposable unified-scene MJCF."""
    from callosum.experiments.bicube.env_e0_table import E0TableCubeEnv

    cfg = E0_TABLE_CFG if cfg is None else cfg
    with temp_scene(cfg, tag) as xml_path:
        yield E0TableCubeEnv(cfg=cfg, xml_path=xml_path)


# (CLI flag suffix, E0TableConfig field, unit scale, type, help).
_E0_TABLE_OVERRIDES: tuple[tuple[str, str, float, type, str], ...] = (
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
        "receiver-home-lift-mm",
        "receiver_home_lift_z",
        0.001,
        float,
        "receiver home height above its airborne grasp (mm)",
    ),
    (
        "holder-close-depth-mm",
        "holder_close_depth",
        0.001,
        float,
        "holder commanded jaw closure past the cube faces (mm)",
    ),
    (
        "receiver-close-depth-mm",
        "receiver_close_depth",
        0.001,
        float,
        "receiver commanded jaw closure past the cube faces (mm)",
    ),
    ("squeeze-s", "dur_squeeze_s", 1.0, float, "jaw-squeeze phase duration (s)"),
    ("lift-s", "dur_lift_s", 1.0, float, "holder lift phase duration (s)"),
    ("approach-s", "dur_approach_s", 1.0, float, "receiver descent phase duration (s)"),
    ("joint-hold-s", "dur_joint_hold_s", 1.0, float, "two-hand hold phase duration (s)"),
    ("release-s", "dur_release_s", 1.0, float, "holder release phase duration (s)"),
    ("retreat-s", "dur_retreat_s", 1.0, float, "holder retreat phase duration (s)"),
    ("settle-s", "dur_end_s", 1.0, float, "final settle phase duration (s)"),
    ("xy-jitter-mm", "cube_jitter_xy", 0.001, float, "cube reset xy jitter (mm)"),
    ("yaw-jitter-deg", "cube_jitter_yaw_deg", 1.0, float, "cube reset yaw jitter (deg)"),
    (
        "joint-hold-ticks",
        "joint_hold_min_ticks",
        1.0,
        int,
        "minimum simultaneous-hold ticks for the E0-table gate",
    ),
)


def add_e0_table_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the shared E0-table CLI overrides (defaults keep the gate configuration)."""
    for flag, _field, _scale, kind, help_text in _E0_TABLE_OVERRIDES:
        parser.add_argument(f"--{flag}", type=kind, default=None, help=help_text)


def cfg_from_e0_table_args(args: argparse.Namespace) -> E0TableConfig:
    """Build the `E0TableConfig` from parsed CLI overrides (``None`` = default)."""
    overrides: dict[str, object] = {}
    for flag, field, scale, _kind, _help in _E0_TABLE_OVERRIDES:
        value = getattr(args, flag.replace("-", "_"), None)
        if value is None:
            continue
        overrides[field] = value if scale == 1.0 else value * scale
    return e0_table_config(**overrides)
