"""Shared E0 v3 configuration, CLI overrides and disposable scene rebuilds.

Every E0 script (`smoke_e0`, `diag_e0`, `probe_reach2`, `run_e0_gate`,
`render_e0_demo`) starts from the same gate-physics defaults: `E0_CFG` is
exactly `Scene2Config()`, i.e. the configuration the committed
`assets/scene2.xml` was baked from (see `assets/README.md`).

Runtime-only fields (phase durations, target offsets) can be overridden without
touching the scene; any override is nevertheless rebuilt into a disposable MJCF
by `temp_scene` so that a run can never silently mix an overridden config with
the committed asset. The rebuild is written NEXT TO the committed asset (the
MJCF resolves meshes through the relative `compiler meshdir`/`texturedir`, so
the file only compiles from that directory) under a unique `scene2_*.xml` name
that `.gitignore` excludes, and is deleted when the context manager exits.
"""

from __future__ import annotations

import argparse
import contextlib
import pathlib
import uuid
from collections.abc import Iterator

from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import build_scene_xml, default_scene_path

# The gate-physics E0 v3 configuration: the committed scene is baked from it.
E0_CFG = Scene2Config()


def e0_config(**overrides: object) -> Scene2Config:
    """E0 v3 configuration, optionally with dataclass field overrides."""
    return Scene2Config(**overrides) if overrides else E0_CFG


def urdf_path() -> pathlib.Path:
    """The vendored SO-101 + Robonine URDF the scene is assembled from."""
    from callosum.experiments.bicube.scene_xml import default_urdf_path

    return default_urdf_path()


def build_scene_xml_text(cfg: Scene2Config) -> str:
    """Assemble the full scene MJCF text for ``cfg`` (same pipeline as the build script).

    The URDF is imported with `mujoco.MjSpec` (it emits the gripper mimic as a
    joint equality) and then passed through
    `scene_xml.build_scene_xml` together with the URDF path, which re-attaches
    the URDF `<visual>` meshes that `MjSpec` 4.0.1 drops.
    """
    import mujoco  # lazy: importing the env modules stays mujoco-free on CI

    urdf = urdf_path()
    spec = mujoco.MjSpec.from_file(str(urdf))
    return build_scene_xml(cfg, spec.to_xml(), urdf_path=urdf)


@contextlib.contextmanager
def temp_scene(cfg: Scene2Config, tag: str = "tmp") -> Iterator[pathlib.Path]:
    """Yield a unique disposable scene MJCF compiled from ``cfg``; always delete it.

    The file must live in the committed asset's directory: the MJCF references
    meshes/textures through relative paths. The name matches the git-ignored
    `scene2_*.xml` pattern so a crashed run leaves no tracked file behind.
    """
    path = default_scene_path().with_name(f"scene2_{tag}_{uuid.uuid4().hex[:8]}.xml")
    path.write_text(build_scene_xml_text(cfg))
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


@contextlib.contextmanager
def scene_xml_for(cfg: Scene2Config, tag: str = "tmp") -> Iterator[pathlib.Path | None]:
    """Yield the scene path to compile ``cfg`` from (``None`` = the committed asset)."""
    if cfg == E0_CFG:
        yield None  # defaults were baked by build_scene2.py: use the committed asset
    else:
        with temp_scene(cfg, tag) as path:
            yield path


@contextlib.contextmanager
def episode_env(cfg: Scene2Config | None = None, tag: str = "e0"):
    """Yield a `TwoArmCubeEnv` for ``cfg`` (rebuilding the MJCF when overridden)."""
    from callosum.experiments.bicube.env2 import TwoArmCubeEnv

    cfg = E0_CFG if cfg is None else cfg
    with scene_xml_for(cfg, tag) as xml_path:
        yield TwoArmCubeEnv(cfg=cfg, xml_path=xml_path)


# (CLI flag suffix, Scene2Config field, millimetre/other scale, type, help).
_OVERRIDES: tuple[tuple[str, str, float, type, str], ...] = (
    ("arm-dist", "arm_dist", 1.0, float, "arm base distance from the cube centre (m)"),
    (
        "stand-height-mm",
        "stand_height",
        0.001,
        float,
        "cube stand height (mm; the cube centre sits stand_top_z + pitch)",
    ),
    (
        "grasp-offset-mm",
        "grasp_offset_y",
        0.001,
        float,
        "TCP offset from the cube centre along the approach direction (mm)",
    ),
    (
        "grasp-z-offset-mm",
        "grasp_z_offset",
        0.001,
        float,
        "vertical grasp-band offset on the cube faces (mm)",
    ),
    ("home-lift-mm", "home_lift_z", 0.001, float, "home height above the grasp pose (mm)"),
    ("lift-mm", "lift_height", 0.001, float, "receiver lift height (mm)"),
    (
        "close-clearance-mm",
        "close_q_clearance",
        0.001,
        float,
        "finger-clearance gap of the closing law (mm; deeper = stronger squeeze)",
    ),
    (
        "receiver-gripper-force",
        "receiver_gripper_forcerange",
        1.0,
        float,
        "receiver gripper force limit (N, symmetric; baked into the scene MJCF)",
    ),
    ("pad-friction", "finger_friction", 1.0, float, "slide friction of pads/fingers vs the cube"),
    ("gripper-kp", "gripper_kp", 1.0, float, "gripper servo stiffness (N/m)"),
    ("arm-kp", "arm_kp", 1.0, float, "arm servo stiffness (N*m/rad)"),
    ("yaw-jitter-deg", "cube_jitter_yaw_deg", 1.0, float, "cube reset yaw jitter (deg)"),
    ("xy-jitter-mm", "cube_jitter_xy", 0.001, float, "cube reset xy jitter (mm)"),
    ("settle-s", "dur_settle", 1.0, float, "final settle phase duration (s)"),
    (
        "joint-hold-ticks",
        "joint_hold_min_ticks",
        1.0,
        int,
        "minimum simultaneous-hold ticks for the E0 gate",
    ),
    ("descend-segments", "descend_segments", 1.0, int, "vertical descend/retreat segments"),
    ("lift-segments", "lift_segments", 1.0, int, "receiver lift segments"),
)


def add_scene_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the shared E0 CLI overrides (defaults keep the gate configuration)."""
    for flag, _field, _scale, kind, help_text in _OVERRIDES:
        parser.add_argument(f"--{flag}", type=kind, default=None, help=help_text)


def cfg_from_args(args: argparse.Namespace) -> Scene2Config:
    """Build the `Scene2Config` from parsed CLI overrides (``None`` = default)."""
    overrides: dict[str, object] = {}
    for flag, field, scale, _kind, _help in _OVERRIDES:
        value = getattr(args, flag.replace("-", "_"), None)
        if value is None:
            continue
        if field == "receiver_gripper_forcerange":  # scalar N -> symmetric range
            value = (-abs(float(value)), abs(float(value)))
        overrides[field] = value if scale == 1.0 else value * scale
    return e0_config(**overrides)
