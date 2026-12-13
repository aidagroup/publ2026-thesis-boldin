"""Pure tests of the full-solve configuration (no simulation needed).

`AssemblyFullConfig` is the `AssemblyConfig` subclass of the full 12-move 2x2
solve executor: it switches the scene to the three-axis cube asset, adds the
12-16 move full-group scramble and the presentation-change placeholder tunables,
and pins the inherited E1 front-layer convention that the reused pure helpers
(`oracle_assembly.turner_grasp` / `home_targets`) rely on.
"""

import dataclasses
import math

import pytest

from callosum.experiments.bicube.assembly_config import AssemblyConfig
from callosum.experiments.bicube.assembly_full_config import (
    ASSEMBLY_FULL_CFG,
    AssemblyFullConfig,
    add_full_cli_overrides,
    assembly_full_config,
    cfg_from_full_args,
)
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.gate import config_fingerprint
from callosum.experiments.bicube.scene_config import (
    LAYER_AXES_FULL,
    LAYER_AXES_Z_ONLY,
    Scene2Config,
)


def test_defaults_use_the_full_three_axis_asset() -> None:
    cfg = AssemblyFullConfig()
    assert isinstance(cfg, AssemblyConfig)
    assert isinstance(cfg, E1Config)
    assert isinstance(cfg, Scene2Config)
    assert tuple(cfg.layer_axes) == LAYER_AXES_FULL == ("x", "y", "z")
    assert cfg.full_layer_axes
    # the E1 scene values that the reused primitives were verified with
    assert cfg.stand_enabled is False
    assert cfg.arm_dist == E1Config().arm_dist
    assert cfg.work_height == E1Config().work_height
    assert cfg.table_cube_center_z == E1Config().table_cube_center_z
    # the fixed E1 roles of the verified wrist-roll turn geometry
    assert (cfg.holder_side, cfg.turner_side) == ("left", "right")


def test_full_solve_fields() -> None:
    cfg = AssemblyFullConfig()
    assert cfg.scramble_length_range == (12, 16)
    assert cfg.scramble_min_moves == 12 and cfg.scramble_max_moves == 16
    assert cfg.max_solve_moves >= 11  # God's number of the 2x2 cube
    assert cfg.holder_pull_y > 0.0
    assert cfg.dur_holder_pull_s > 0.0 and cfg.dur_holder_return_s > 0.0
    assert cfg.turner_lift_z > 0.0 and cfg.dur_turner_lift_s > 0.0
    assert cfg.dur_turner_retreat_s > 0.0
    assert cfg.presentation_settle_steps > 0
    # PLAN.md Step 3.10 physics care: weld drift < 1 mm over the full chain
    assert cfg.cubelet_weld_dev_tol_mm == pytest.approx(1.0)
    assert cfg.move_turn_tol_deg == pytest.approx(1.0)
    assert cfg.presentation_drift_tol_mm > 0.0
    assert cfg.presentation_rot_tol_deg > 0.0
    assert cfg.turner_grip_min_pads >= 1
    # the per-move turn durations are the verified assembly ones
    assert cfg.dur_move_roll_s == AssemblyConfig().dur_move_roll_s
    assert cfg.dur_turner_squeeze_s == AssemblyConfig().dur_turner_squeeze_s


def test_inherited_e1_front_layer_convention_is_pinned() -> None:
    cfg = AssemblyFullConfig()
    assert cfg.presented_layer == "U"
    assert cfg.layer_axis == "z"
    assert cfg.layer_sign == 1
    assert cfg.cube_lay_tilt_rad == pytest.approx(-math.pi / 2.0)
    # the canonical presented layer is the +z layer (the E1 one)
    assert cfg.layer_cubelets == E1Config().layer_cubelets
    assert cfg.presented_layer_cubelets == cfg.layer_cubelets


def test_presented_layer_cannot_be_overridden() -> None:
    cfg = AssemblyFullConfig(presented_layer="D")
    # the full executor's presentations are per move; the inherited front-layer
    # convention stays canonical even if a caller passes an old flag
    assert cfg.presented_layer == "U"
    assert cfg.layer_axis == "z" and cfg.layer_sign == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"layer_axes": LAYER_AXES_Z_ONLY}, "layer_axes"),
        ({"holder_side": "right", "turner_side": "left"}, "fixed E1 roles"),
        ({"holder_side": "left", "turner_side": "left"}, "different arms"),
        ({"holder_side": "middle"}, "must be one of"),
        ({"scramble_min_moves": 0}, "scramble_min_moves"),
        ({"scramble_min_moves": 20, "scramble_max_moves": 16}, "scramble_max_moves"),
        ({"max_solve_moves": 0}, "max_solve_moves"),
        ({"turner_grip_min_pads": -1}, "turner_grip_min_pads"),
        ({"holder_pull_y": -0.01}, "holder_pull_y"),
        ({"turner_lift_z": -0.01}, "turner_lift_z"),
        ({"presentation_settle_steps": -1}, "presentation_settle_steps"),
        ({"presentation_drift_tol_mm": -1.0}, "drift tolerances"),
        ({"presentation_rot_tol_deg": -1.0}, "drift tolerances"),
        ({"cubelet_weld_dev_tol_mm": 0.0}, "cubelet_weld_dev_tol_mm"),
    ],
)
def test_invalid_fields_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AssemblyFullConfig(**overrides)


def test_config_is_frozen() -> None:
    cfg = AssemblyFullConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.work_height = 0.2  # type: ignore[misc]


def test_factory_and_base_config() -> None:
    assert assembly_full_config() is ASSEMBLY_FULL_CFG
    assert isinstance(ASSEMBLY_FULL_CFG, AssemblyFullConfig)
    custom = assembly_full_config(scramble_min_moves=3, scramble_max_moves=3)
    assert custom is not ASSEMBLY_FULL_CFG
    assert custom.scramble_length_range == (3, 3)


def test_fingerprint_distinguishes_the_full_config() -> None:
    """The scene rebuild guard: full mode must not reuse the z-only fingerprint."""
    full = config_fingerprint(AssemblyFullConfig())
    base = config_fingerprint(AssemblyConfig())
    e1 = config_fingerprint(E1Config())
    assert len({full, base, e1}) == 3


def test_cli_overrides() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_full_cli_overrides(parser)
    args = parser.parse_args(
        [
            "--scramble-min-moves",
            "14",
            "--scramble-max-moves",
            "14",
            "--holder-pull-mm",
            "40",
            "--turner-retreat-s",
            "0.6",
            "--presentation-drift-tol-mm",
            "4.0",
            "--presentation-rot-tol-deg",
            "12",
            "--move-roll-s",
            "1.4",
            "--work-height-mm",
            "170",
        ]
    )
    cfg = cfg_from_full_args(args)
    assert isinstance(cfg, AssemblyFullConfig)
    assert cfg.scramble_length_range == (14, 14)
    assert cfg.holder_pull_y == pytest.approx(0.040)
    assert cfg.dur_turner_retreat_s == pytest.approx(0.6)
    assert cfg.presentation_drift_tol_mm == pytest.approx(4.0)
    assert cfg.presentation_rot_tol_deg == pytest.approx(12.0)
    assert cfg.dur_move_roll_s == pytest.approx(1.4)
    assert cfg.work_height == pytest.approx(0.170)


def test_cli_defaults_keep_the_gate_configuration() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_full_cli_overrides(parser)
    cfg = cfg_from_full_args(parser.parse_args([]))
    assert cfg == AssemblyFullConfig()
