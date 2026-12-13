"""Configuration of the full 2x2 solve executor (all 12 face moves, three axes).

PLAN.md Step 3.10: for a random full-group scramble (12-16 moves) the solver
`cube_solver_full.solve_moves` returns an optimal quarter-turn solution, and the
robot executes **every** move on the unified table scene: the holder (left) picks
the cube off the tabletop once, lifts it to the E1 working height and keeps it,
and the turner (right) turns each move's layer with the verified E1 wrist-roll
primitive. A move on cube axis ``a`` turns the layer on side ``s`` of that axis
about the cube ``+a`` direction; it can only be executed when that layer faces
the turner, i.e. when the cube is *presented* with ``cube a`` pointing at the
turner (world ``+y``). A change of presentation is physically impossible for the
5-DOF arms (PLAN.md Step 3.5/3.7 probes: no whole-cube reorientation primitive),
so it is a **kinematic placeholder** implemented in `env_assembly_full` (see its
module docstring); this configuration sizes that placeholder and the per-move
turn phases.

`AssemblyFullConfig` is an `AssemblyConfig` subclass that switches the scene to
the full three-axis cube mechanism (`scene_config.LAYER_AXES_FULL`,
`assets/cube2_separate_3axis.xml`) and adds:

- the full-group scramble length (12-16 quarter turns over all 12 face moves);
- the presentation-change placeholder durations (turner backoff, turner retreat
  to its home; the re-placement itself is a kinematic step in the env latch);
- the additional physics gates: the per-presentation drift of the cube measured
  before it is re-placed (the open-pad retreat must not drag it), the tighter
  cubelet weld deviation of the full chain and the presentation-change count.

The inherited E1/assembly fields keep their verified values; in particular the
E1 front-layer naming (`layer_axis="z"`, `layer_sign=1`, `cube_lay_tilt_rad`)
stays fixed because the reused pure helpers (`oracle_assembly.turner_grasp`,
`oracle_assembly.home_targets`) use it to locate the *canonical* front-layer
grasp band - that band is presentation-independent (every presentation puts the
turned layer at world ``+y``). The per-move presentation itself lives in
`oracle_assembly_full.Presentation`, not in these inherited fields.

Like the E1/assembly configs this one has no committed MJCF: every run rebuilds
the full-axis unified scene into a disposable `assets/scene2_*.xml`.

mujoco is imported lazily (through `e0_config.temp_scene` / the env), so the
pure config/oracle tests stay importable in CI, which installs only dev extras.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass

from callosum.experiments.bicube.assembly_config import (
    AssemblyConfig,
    add_assembly_overrides,
    cfg_from_assembly_args,
)
from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.scene_config import LAYER_AXES_FULL, SIDES, Scene2Config


@dataclass(frozen=True)
class AssemblyFullConfig(AssemblyConfig):
    """Tunables of the full-solve executor (12-move move language, 3 axes)."""

    # -- cube mechanism -------------------------------------------------------
    # The full 3-axis asset: one layer frame/hinge/servo (and one switchable
    # weld set) per cube axis, so R/L, F/B and U/D can all be executed.
    layer_axes: tuple[str, ...] = LAYER_AXES_FULL
    # Move-count cap handed to `cube_solver_full.solve_moves`; the 2x2 diameter is
    # 11 quarter turns (God's number), so 16 never limits a random full-group solve.
    max_solve_moves: int = 16

    # -- scramble -------------------------------------------------------------
    # The random full-group scramble length is drawn uniformly from
    # [scramble_min_moves, scramble_max_moves] quarter turns of the 12-move set.
    # The optimal solutions of 2x2 scrambles at this length are 4-11 moves
    # (God's number is 11), i.e. several presentation groups per episode.
    scramble_min_moves: int = 12
    scramble_max_moves: int = 16

    # -- presentation-change placeholder (kinematic; see env_assembly_full) ---
    # At the end of a presentation group the turner's open pads are parked around
    # the turned layer. The turner cannot back off along its own approach axis
    # (the arm is at a joint limit there; the IK residual is 10-30 mm), and any
    # open-pad path through the cube's height band sweeps it (the E1/assembly
    # lesson), so the *holder* pulls the cube away from the turner along -y by
    # this much, the turner lifts straight up and only then goes home and
    # unwinds, and the holder brings the cube back to its work pose. The holder's
    # IK tracks the pull with ~1 mm residual (measured on the pod).
    holder_pull_y: float = 0.035
    dur_holder_pull_s: float = 0.4  # canonical hold -> pulled-away hold
    dur_holder_return_s: float = 0.4  # pulled-away hold -> canonical hold
    # The turner's open pads sit around the turned layer at z = TCP +- 37 mm; a
    # direct unrolling trip to the home would sweep them through the cube's height
    # band (measured: the open pads kicked the cube +4 mm up / 6 deg on the second
    # presentation change). It therefore translates straight up with its rolled
    # orientation first, and only unwinds at a height where the lower pad is above
    # the cube's top face (needs > 65 mm; 80 mm gives clearance).
    turner_lift_z: float = 0.08
    dur_turner_lift_s: float = 0.35  # rolled open grasp -> rolled pose 80 mm up
    dur_turner_retreat_s: float = 0.5  # lifted rolled pose -> turner home (unrolled)
    # Physics steps that settle the kinematic re-placement before the plan
    # continues (also used for the initial on-table presentation).
    presentation_settle_steps: int = 40

    # -- full-solve physics gates --------------------------------------------
    # The cube's drift during the pull + turner-retreat of a presentation change
    # (position and whole-cube orientation vs the release pose translated by the
    # commanded pull): the open pads must not drag the cube away from the grip.
    presentation_drift_tol_mm: float = 5.0
    presentation_rot_tol_deg: float = 10.0
    # Full-chain cube integrity: every cubie sits on its active weld target
    # (PLAN.md Step 3.10 physics care: weld drift < 1 mm; the assembly 3-move
    # chain measured 0.20-0.23 mm).
    cubelet_weld_dev_tol_mm: float = 1.0

    def __post_init__(self) -> None:
        """Validate the full-mode fields and pin the inherited E1 conventions.

        `AssemblyConfig.__post_init__` is intentionally not called: it validates
        the single-presentation U/D move language (``presented_layer``,
        ``allowed_layers``, ``scramble_length <= 3``), which the full executor
        replaces with per-move presentations and a 12-16 move scramble. The
        inherited E1 front-layer fields are pinned here instead (the reused pure
        helpers need the canonical ``+z`` front-layer convention).
        """
        if tuple(self.layer_axes) != LAYER_AXES_FULL:
            raise ValueError(
                f"the full-solve executor needs the three-axis cube asset "
                f"layer_axes={LAYER_AXES_FULL}, got {tuple(self.layer_axes)!r}"
            )
        Scene2Config.__post_init__(self)  # re-validates the layer-axis selection
        for side in (self.holder_side, self.turner_side):
            if side not in SIDES:
                raise ValueError(f"holder_side/turner_side must be one of {SIDES}, got {side!r}")
        if self.holder_side == self.turner_side:
            raise ValueError(
                f"the holder and the turner must be different arms, both are {self.holder_side!r}"
            )
        # The verified wrist-roll turn geometry needs the fixed E1 roles: the
        # left holder presents the cube and the right arm (azimuth 90 deg) is the
        # only one whose horizontal hand can grip the front layer band.
        if (self.holder_side, self.turner_side) != ("left", "right"):
            raise ValueError(
                "the full-solve executor needs the fixed E1 roles (holder='left', "
                f"turner='right'), got holder={self.holder_side!r}, "
                f"turner={self.turner_side!r}"
            )
        if self.scramble_min_moves < 1:
            raise ValueError(f"scramble_min_moves must be positive, got {self.scramble_min_moves}")
        if self.scramble_max_moves < self.scramble_min_moves:
            raise ValueError(
                f"scramble_max_moves ({self.scramble_max_moves}) must be >= "
                f"scramble_min_moves ({self.scramble_min_moves})"
            )
        if self.max_solve_moves < 1:
            raise ValueError(f"max_solve_moves must be positive, got {self.max_solve_moves}")
        if self.turner_grip_min_pads < 0:
            raise ValueError(
                f"turner_grip_min_pads must be non-negative, got {self.turner_grip_min_pads}"
            )
        if self.holder_pull_y < 0.0:
            raise ValueError(f"holder_pull_y must be non-negative, got {self.holder_pull_y}")
        if self.turner_lift_z < 0.0:
            raise ValueError(f"turner_lift_z must be non-negative, got {self.turner_lift_z}")
        if self.presentation_settle_steps < 0:
            raise ValueError(
                f"presentation_settle_steps must be non-negative, got "
                f"{self.presentation_settle_steps}"
            )
        if self.presentation_drift_tol_mm < 0.0 or self.presentation_rot_tol_deg < 0.0:
            raise ValueError("the presentation drift tolerances must be non-negative")
        if self.cubelet_weld_dev_tol_mm <= 0.0:
            raise ValueError(
                f"cubelet_weld_dev_tol_mm must be positive, got {self.cubelet_weld_dev_tol_mm}"
            )
        # Canonical E1 front-layer convention of the reused pure helpers.
        object.__setattr__(self, "presented_layer", "U")
        object.__setattr__(self, "layer_axis", "z")
        object.__setattr__(self, "layer_sign", 1)
        object.__setattr__(self, "cube_lay_tilt_rad", -math.pi / 2.0)

    @property
    def scramble_length_range(self) -> tuple[int, int]:
        """Inclusive ``(min, max)`` number of scramble quarter turns."""
        return int(self.scramble_min_moves), int(self.scramble_max_moves)


# The full-solve base configuration (the scene is rebuilt from it on every run).
ASSEMBLY_FULL_CFG = AssemblyFullConfig()


def assembly_full_config(**overrides: object) -> AssemblyFullConfig:
    """Full-solve configuration, optionally with dataclass field overrides."""
    return AssemblyFullConfig(**overrides) if overrides else ASSEMBLY_FULL_CFG


@contextlib.contextmanager
def episode_env(
    cfg: AssemblyFullConfig | None = None, tag: str = "assembly_full"
) -> Iterator[object]:
    """Yield an `AssemblyFullEnv` for ``cfg`` on a disposable full-axis scene MJCF."""
    from callosum.experiments.bicube.env_assembly_full import AssemblyFullEnv

    cfg = ASSEMBLY_FULL_CFG if cfg is None else cfg
    with temp_scene(cfg, tag) as xml_path:
        yield AssemblyFullEnv(cfg=cfg, xml_path=xml_path)


# (CLI flag suffix, AssemblyFullConfig field, unit scale, type, help).
_FULL_OVERRIDES: tuple[tuple[str, str, float, type, str], ...] = (
    ("scramble-min-moves", "scramble_min_moves", 1.0, int, "minimum scramble quarter turns"),
    ("scramble-max-moves", "scramble_max_moves", 1.0, int, "maximum scramble quarter turns"),
    (
        "holder-pull-mm",
        "holder_pull_y",
        0.001,
        float,
        "holder pull of the cube away from the turner before a re-presentation (mm)",
    ),
    (
        "turner-retreat-s",
        "dur_turner_retreat_s",
        1.0,
        float,
        "turner backoff -> home phase duration (s)",
    ),
    (
        "presentation-drift-tol-mm",
        "presentation_drift_tol_mm",
        1.0,
        float,
        "cube drift before a re-presentation tolerance (mm)",
    ),
    (
        "presentation-rot-tol-deg",
        "presentation_rot_tol_deg",
        1.0,
        float,
        "whole-cube rotation before a re-presentation tolerance (deg)",
    ),
)


def add_full_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the full-solve CLI overrides (defaults keep the gate configuration)."""
    for flag, _field, _scale, kind, help_text in _FULL_OVERRIDES:
        parser.add_argument(f"--{flag}", type=kind, default=None, help=help_text)


def cfg_from_full_args(args: argparse.Namespace) -> AssemblyFullConfig:
    """Build the `AssemblyFullConfig` from parsed CLI overrides (``None`` = default).

    The shared E1 and assembly overrides are applied first (they produce an
    `AssemblyConfig`), then the full-solve ones on top.
    """
    base = cfg_from_assembly_args(args)
    # The assembly base config carries the z-only asset and the assembly weld
    # tolerance; the full executor keeps its own values unless the caller passed
    # the corresponding CLI flag explicitly.
    keep_full_defaults = {"layer_axes", "cubelet_weld_dev_tol_mm", "max_solve_moves"}
    overrides: dict[str, object] = {
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(AssemblyConfig)
        if field.name not in keep_full_defaults
    }
    weld_arg = getattr(args, "weld_dev_tol_mm", None)
    if weld_arg is not None:
        overrides["cubelet_weld_dev_tol_mm"] = float(weld_arg)
    for flag, field, scale, _kind, _help in _FULL_OVERRIDES:
        value = getattr(args, flag.replace("-", "_"), None)
        if value is None:
            continue
        overrides[field] = value if scale == 1.0 else value * scale
    return assembly_full_config(**overrides)


def add_full_cli_overrides(parser: argparse.ArgumentParser) -> None:
    """Add every CLI override the full-solve scripts accept (E1 + assembly + full)."""
    from callosum.experiments.bicube.e1_config import add_e1_overrides

    add_e1_overrides(parser)
    add_assembly_overrides(parser)
    add_full_overrides(parser)


__all__ = [
    "ASSEMBLY_FULL_CFG",
    "AssemblyFullConfig",
    "add_full_cli_overrides",
    "add_full_overrides",
    "assembly_full_config",
    "cfg_from_full_args",
    "episode_env",
]
