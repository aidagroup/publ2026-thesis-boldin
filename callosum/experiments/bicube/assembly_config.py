"""CoP assembly configuration: fixed-role multi-move layer turns on the unified scene.

The assembly scenario (PLAN.md Step 3.5, increment 2) is the E1 side-layer turn
chained into a sequence of moves: the holder (left) takes the cube off the
tabletop and lifts it to the E1 working height once, and the turner (right) then
executes every move of the solve plan on the same hold: for each move it grips
the presented layer band, the environment switches that layer's welds from the
cube root to the ``layer_frame`` (the hinge), the turner rolls its wrist by
``direction * 90`` degrees, the environment commits the turned layer back to the
root and resets the hinge, and the turner releases and keeps its rolled pose. A
later move re-grips the layer at that rolled pose (an open-pad retreat or unwind
near the cube sweeps the pads through the cube's corners and drags the cube, so
the turner never moves its open pads around the cube). The
combinatorial state after the scramble is read back from the actual cubie poses
(`cube_logic`), the move list comes from `cube_solver`, and the episode ends when
the cube is solved and still in the holder's hand.

`AssemblyConfig` is an `E1Config` subclass (same stand-less unified scene, same
working height, same per-hand closing depths) that adds:

- the **presented layer**: only one cube-frame z layer can face the turner at a
  time. Lay tilt ``-90`` deg maps the cube ``+z`` axis (the ``U``/``pZ`` layer)
  towards the turner; lay tilt ``+90`` deg maps the ``-z`` axis (the ``D``/``nZ``
  layer) there. `presented_layer` selects which, and `__post_init__` derives the
  matching lay tilt and E1 ``layer_sign`` so the two can never disagree. The
  cube geometry is symmetric under the flip and the holder's side grasp targets
  are identical for both tilts (the grasp is about the world x jaw axis, which
  the lay tilt leaves invariant), so both presentations reuse the verified E1
  pick/lift phases; only the turner's roll sign changes (see
  `oracle_assembly.roll_angle_deg`).
- the **move language**: the four quarter turns of the two z layers are the
  physically available moves (`allowed_layers = ("U", "D")`); a single episode
  can execute the moves of its presented layer only, because the turner can only
  grip the layer that faces it (a mixed-layer sequence would need the cube to be
  re-presented between moves, i.e. the role-swap/regrasp increment of PLAN.md).
- the assembly **tunables**: scramble length, per-move phase durations, the
  turner's home height and the assembly success tolerances.

Like `E1Config`, this config has no committed MJCF: every run rebuilds the
stand-less unified scene into a disposable `assets/scene2_*.xml`, so a config
override can never silently mix with a stale asset (see
`e0_config.temp_scene`). The assembly physics is verified on the pod (see the
module docstrings of `oracle_assembly`/`env_assembly` and the smoke/gate
scripts).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass

from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.e1_config import E1Config, cfg_from_e1_args
from callosum.experiments.bicube.scene_config import SIDES

# Which cube-frame z layer faces the turner for each presentation, and the lay
# tilt that presents it: a -90 deg tilt about world x maps the cube +z axis onto
# world +y (towards the turner at azimuth 90 deg), a +90 deg tilt maps -z there.
_LAYER_PRESENTATION: dict[str, tuple[float, int]] = {
    "U": (-math.pi / 2.0, 1),
    "D": (math.pi / 2.0, -1),
}


@dataclass(frozen=True)
class AssemblyConfig(E1Config):
    """Tunables of the fixed-role CoP assembly executor (multi-move layer turns)."""

    # -- roles ----------------------------------------------------------------
    # The fixed-role increment: the holder takes the cube off the table and keeps
    # it for the whole solve, the turner executes every move. The fields are
    # generic (the later role-swap increment reuses them); the verified
    # presentation needs the turner on the presented layer's side of the cube
    # (`oracle_assembly.check_roles`).
    holder_side: str = "left"
    turner_side: str = "right"

    # -- move language --------------------------------------------------------
    # The layer that faces the turner in this episode: "U" (pZ layer, lay tilt
    # -90 deg) or "D" (nZ layer, lay tilt +90 deg). Derived fields below: the lay
    # tilt and the E1 `layer_sign`, so the presentation cannot be inconsistent.
    presented_layer: str = "U"
    # The physically available move layers (z layers only; the second hinge about
    # y arrives with the re-grasp increment). A move whose layer is not the
    # presented one cannot be executed in this episode.
    allowed_layers: tuple[str, ...] = ("U", "D")
    # Maximum number of quarter turns of the random scramble (the presented
    # layer's subgroup is Z4, so 3 is the largest useful value).
    scramble_length: int = 3
    # Move-count cap handed to `cube_solver.solve_moves`.
    max_solve_moves: int = 8

    # -- assembly phase durations (s); ticks are these / control_dt -----------
    dur_turner_approach_s: float = 0.6  # turner home -> open layer grasp
    dur_turner_squeeze_s: float = 0.25  # jaws close on the presented layer
    dur_move_unlock_s: float = 0.1  # settle after the layer welds are switched
    dur_move_roll_s: float = 1.2  # wrist roll of `direction * 90` deg
    dur_move_hold_s: float = 0.2  # let the layer settle on its hinge stop
    dur_turner_release_s: float = 0.25  # turner opens and holds still
    # The turner deliberately does not retreat after a move (the E1 lesson: open
    # pads dragged the layer, and here they would catch the cube's corners). It
    # re-grips the layer at its current rolled orientation for the next move and
    # simply holds still, open, at the end of the episode.
    dur_assembly_end_s: float = 0.7  # final settle with the solved cube in the holder

    # -- assembly targets -----------------------------------------------------
    # The turner's home is its grasp pose raised by this much (the E1 rotator
    # home value, so the E1 IK home solve is reused unchanged); it is the
    # episode's initial boundary. After a move the turner stays at the rolled
    # pose and opens its jaws there: rotating or lifting the open pads near the
    # cube sweeps them through the cube's corners and drags it (measured on the
    # pod for both an open wrist unwind and an open vertical retreat), so the
    # next move re-grips the layer at the current rolled orientation instead.
    turner_home_lift_z: float = 0.14
    # Physics settle after the kinematic scramble is written into qpos.
    assembly_settle_steps: int = 60

    # -- assembly success gates ----------------------------------------------
    # Per-move gate: the layer hinge must rest within this of `direction * 90`
    # (the E1 gate used 1 deg on its single turn).
    move_turn_tol_deg: float = 1.0
    # Cube integrity: maximum deviation (mm) of a cubie from its active weld
    # target (the welded nominal pose; the E1 metric generalized to a cube whose
    # cubies are at scrambled, committed poses).
    cubelet_weld_dev_tol_mm: float = 1.5
    # The cube must not rotate away from the presentation while it is held
    # (measured vs the canonical presentation quaternion; E1 measured 4.3-8.1 deg
    # of whole-cube rotation during a single turn).
    cube_rotation_tol_deg: float = 15.0
    # Pads of the turner that must press the presented layer during its grip
    # check (the E1 single-pad press convention).
    turner_grip_min_pads: int = 1

    def __post_init__(self) -> None:
        """Validate the role/presentation fields and derive the E1 lay fields.

        `presented_layer` is the single source of truth for the presentation: the
        lay tilt and the E1 `layer_sign`/`layer_axis` are derived from it here, so
        a stale tilt can never be paired with the wrong layer.
        """
        if self.holder_side not in SIDES or self.turner_side not in SIDES:
            raise ValueError(
                f"holder_side/turner_side must be one of {SIDES}, got "
                f"{self.holder_side!r}/{self.turner_side!r}"
            )
        if self.holder_side == self.turner_side:
            raise ValueError(
                f"the holder and the turner must be different arms, both are {self.holder_side!r}"
            )
        if self.presented_layer not in _LAYER_PRESENTATION:
            raise ValueError(
                f"presented_layer must be one of {tuple(_LAYER_PRESENTATION)}, "
                f"got {self.presented_layer!r}"
            )
        if not self.allowed_layers:
            raise ValueError("allowed_layers must not be empty")
        unknown = sorted(set(self.allowed_layers) - set(_LAYER_PRESENTATION))
        if unknown:
            raise ValueError(f"unknown allowed_layers entries {unknown}; allowed: 'U', 'D'")
        if self.presented_layer not in self.allowed_layers:
            raise ValueError(
                f"presented_layer {self.presented_layer!r} is not in allowed_layers "
                f"{self.allowed_layers}"
            )
        if not 0 <= self.scramble_length <= 3:
            raise ValueError(
                f"scramble_length must be within 0..3 quarter turns of the presented "
                f"layer's Z4 subgroup, got {self.scramble_length}"
            )
        if self.max_solve_moves < 1:
            raise ValueError(f"max_solve_moves must be positive, got {self.max_solve_moves}")
        if self.turner_grip_min_pads < 0:
            raise ValueError(
                f"turner_grip_min_pads must be non-negative, got {self.turner_grip_min_pads}"
            )
        tilt, sign = _LAYER_PRESENTATION[self.presented_layer]
        object.__setattr__(self, "layer_axis", "z")
        object.__setattr__(self, "layer_sign", sign)
        object.__setattr__(self, "cube_lay_tilt_rad", tilt)

    # -- derived presentation helpers ----------------------------------------

    @property
    def presented_layer_cubelets(self) -> tuple[str, ...]:
        """Names of the four cubies of the presented (turnable) layer."""
        return self.layer_cubelets

    @property
    def anchor_cubelets(self) -> tuple[str, ...]:
        """Names of the four cubies welded to the cube root during a move."""
        presented = set(self.presented_layer_cubelets)
        from callosum.experiments.bicube import logic

        return tuple(name for name in logic.cubelet_names() if name not in presented)

    @property
    def roll_sign_for_presentation(self) -> float:
        """Sign mapping a move's direction to the turner's world wrist-roll angle.

        For the ``U`` presentation the cube ``+z`` axis (the hinge axis) points
        along the turner's wrist-roll axis (world ``+y``), so a ``direction * +90``
        roll gives the ``direction * 90`` hinge turn. For the ``D`` presentation
        the layer axis points along world ``-y``, so the same hinge turn needs the
        opposite wrist roll (see `oracle_assembly.roll_angle_deg`).
        """
        return 1.0 if self.presented_layer == "U" else -1.0


# The assembly base configuration (the scene is rebuilt from it on every run).
ASSEMBLY_CFG = AssemblyConfig()


def assembly_config(**overrides: object) -> AssemblyConfig:
    """Assembly configuration, optionally with dataclass field overrides."""
    return AssemblyConfig(**overrides) if overrides else ASSEMBLY_CFG


@contextlib.contextmanager
def episode_env(cfg: AssemblyConfig | None = None, tag: str = "assembly") -> Iterator[object]:
    """Yield an `AssemblyCubeEnv` for ``cfg`` on a disposable unified-scene MJCF."""
    from callosum.experiments.bicube.env_assembly import AssemblyCubeEnv

    cfg = ASSEMBLY_CFG if cfg is None else cfg
    with temp_scene(cfg, tag) as xml_path:
        yield AssemblyCubeEnv(cfg=cfg, xml_path=xml_path)


# (CLI flag suffix, AssemblyConfig field, unit scale, type, help).
_ASSEMBLY_OVERRIDES: tuple[tuple[str, str, float, type, str], ...] = (
    ("presented-layer", "presented_layer", 1.0, str, "layer presented to the turner ('U'/'D')"),
    (
        "scramble-length",
        "scramble_length",
        1.0,
        int,
        "maximum quarter turns of the random scramble (0..3)",
    ),
    ("holder-side", "holder_side", 1.0, str, "arm that holds the cube (left/right)"),
    ("turner-side", "turner_side", 1.0, str, "arm that turns the layers (left/right)"),
    (
        "turner-approach-s",
        "dur_turner_approach_s",
        1.0,
        float,
        "turner approach phase duration (s)",
    ),
    ("move-roll-s", "dur_move_roll_s", 1.0, float, "per-move wrist-roll phase duration (s)"),
    ("move-tol-deg", "move_turn_tol_deg", 1.0, float, "per-move layer-angle tolerance (deg)"),
    (
        "weld-dev-tol-mm",
        "cubelet_weld_dev_tol_mm",
        1.0,
        float,
        "cube integrity tolerance: cubie weld deviation (mm)",
    ),
    (
        "cube-rotation-tol-deg",
        "cube_rotation_tol_deg",
        1.0,
        float,
        "whole-cube rotation drift tolerance (deg)",
    ),
    (
        "scramble-settle-steps",
        "assembly_settle_steps",
        1.0,
        int,
        "physics steps that settle the kinematic scramble",
    ),
)


def add_assembly_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the assembly CLI overrides (defaults keep the smoke/gate configuration)."""
    for flag, _field, _scale, kind, help_text in _ASSEMBLY_OVERRIDES:
        parser.add_argument(f"--{flag}", type=kind, default=None, help=help_text)


def cfg_from_assembly_args(args: argparse.Namespace) -> AssemblyConfig:
    """Build the `AssemblyConfig` from parsed CLI overrides (``None`` = default).

    The shared E1 overrides are applied first (``add_e1_overrides``), then the
    assembly ones. `presented_layer` wins over any E1 lay-tilt override, because
    `__post_init__` derives the tilt from it.
    """
    base = cfg_from_e1_args(args)
    overrides: dict[str, object] = {
        field.name: getattr(base, field.name) for field in dataclasses.fields(E1Config)
    }
    for flag, field, scale, _kind, _help in _ASSEMBLY_OVERRIDES:
        value = getattr(args, flag.replace("-", "_"), None)
        if value is None:
            continue
        overrides[field] = value if scale == 1.0 else value * scale
    return assembly_config(**overrides)
