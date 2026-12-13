"""Pure tests of the CoP assembly configuration and its move-language helpers.

`AssemblyConfig` is an `E1Config` subclass: the unified stand-less scene and the
E1 pick/lift phases stay the same, while the presentation (`presented_layer`)
selects which cube-frame z layer faces the turner; the lay tilt and the E1
`layer_sign` are derived from it in `__post_init__`, so the two can never
disagree. The move algebra helpers map the solver's `Move` values onto the
commanded layer/direction, the wrist-roll sign of the presentation and the
expected hinge angle. Nothing here needs the simulator.
"""

import argparse

import numpy as np
import pytest

from callosum.experiments.bicube import cube_logic, oracle_assembly
from callosum.experiments.bicube.assembly_config import (
    ASSEMBLY_CFG,
    AssemblyConfig,
    add_assembly_overrides,
    assembly_config,
    cfg_from_assembly_args,
)
from callosum.experiments.bicube.e1_config import E1Config, add_e1_overrides


def test_defaults_keep_the_e1_scene() -> None:
    cfg = AssemblyConfig()
    # the unified scene is inherited unchanged
    assert cfg.stand_enabled is False
    assert cfg.arm_dist == pytest.approx(0.30)
    assert cfg.work_height == pytest.approx(0.1685)
    assert cfg.table_cube_center_z == pytest.approx(0.0785)
    assert cfg.rotator_tilt_rad == pytest.approx(0.0)
    # the fixed-role assignment of the increment
    assert (cfg.holder_side, cfg.turner_side) == ("left", "right")
    assert cfg.presented_layer == "U"
    assert cfg.allowed_layers == ("U", "D")
    # U presentation: the pZ layer faces the turner (E1 lay tilt -90 deg)
    assert cfg.cube_lay_tilt_rad == pytest.approx(-0.5 * 3.141592653589793)
    assert (cfg.layer_axis, cfg.layer_sign) == ("z", 1)
    assert cfg.roll_sign_for_presentation == pytest.approx(1.0)


def test_presentation_derives_the_lay_fields() -> None:
    """`presented_layer` is the single source of truth, even against overrides."""
    u = AssemblyConfig()
    d = AssemblyConfig(presented_layer="D")
    assert d.cube_lay_tilt_rad == pytest.approx(0.5 * 3.141592653589793)
    assert (d.layer_axis, d.layer_sign) == ("z", -1)
    assert d.roll_sign_for_presentation == pytest.approx(-1.0)
    # an explicit stale tilt/sign is overridden by the presentation
    stale = AssemblyConfig(presented_layer="D", cube_lay_tilt_rad=-1.5, layer_sign=1)
    assert stale.cube_lay_tilt_rad == pytest.approx(d.cube_lay_tilt_rad)
    assert stale.layer_sign == -1
    assert u.cube_lay_tilt_rad != d.cube_lay_tilt_rad


def test_presented_and_anchor_cubelets() -> None:
    u = AssemblyConfig()
    d = AssemblyConfig(presented_layer="D")
    pz = {"nX_nY_pZ", "nX_pY_pZ", "nY_pX_pZ", "pX_pY_pZ"}
    nz = {name for name in cube_logic.CUBIE_NAMES} - pz
    assert set(u.presented_layer_cubelets) == pz
    assert set(u.anchor_cubelets) == nz
    assert set(d.presented_layer_cubelets) == nz
    assert set(d.anchor_cubelets) == pz
    assert len(u.presented_layer_cubelets) == len(u.anchor_cubelets) == 4


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"holder_side": "left", "turner_side": "left"}, "different arms"),
        ({"holder_side": "middle"}, "holder_side/turner_side"),
        ({"presented_layer": "R"}, "presented_layer"),
        ({"allowed_layers": ()}, "allowed_layers must not be empty"),
        ({"allowed_layers": ("U", "D", "R")}, "unknown allowed_layers"),
        ({"presented_layer": "D", "allowed_layers": ("U",)}, "not in allowed_layers"),
        ({"scramble_length": 4}, "scramble_length"),
        ({"scramble_length": -1}, "scramble_length"),
        ({"max_solve_moves": 0}, "max_solve_moves"),
    ],
)
def test_invalid_fields_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AssemblyConfig(**overrides)


def test_move_algebra_round_trip() -> None:
    pairs = [("U", 1), ("U", -1), ("D", 1), ("D", -1)]
    for layer, direction in pairs:
        move = oracle_assembly.move_for(layer, direction)
        assert oracle_assembly.move_layer(move) == layer
        assert oracle_assembly.move_direction(move) == direction
    assert oracle_assembly.move_for("U", 1) is cube_logic.Move.U
    assert oracle_assembly.move_for("U", -1) is cube_logic.Move.U_PRIME
    assert oracle_assembly.move_for("D", 1) is cube_logic.Move.D
    assert oracle_assembly.move_for("D", -1) is cube_logic.Move.D_PRIME
    with pytest.raises(ValueError, match="layer"):
        oracle_assembly.move_for("R", 1)
    with pytest.raises(ValueError, match="direction"):
        oracle_assembly.move_for("U", 0)
    assert oracle_assembly.move_tokens([cube_logic.Move.U, cube_logic.Move.D_PRIME]) == (
        "U",
        "D'",
    )


def test_roll_sign_and_expected_hinge() -> None:
    u = AssemblyConfig()
    d = AssemblyConfig(presented_layer="D")
    # U presentation (E1-verified): a +90 wrist roll turns the layer +90
    assert oracle_assembly.roll_angle_deg(u, cube_logic.Move.U) == pytest.approx(90.0)
    assert oracle_assembly.roll_angle_deg(u, cube_logic.Move.U_PRIME) == pytest.approx(-90.0)
    # D presentation: the layer axis points the other way, so the roll flips
    assert oracle_assembly.roll_angle_deg(d, cube_logic.Move.D) == pytest.approx(-90.0)
    assert oracle_assembly.roll_angle_deg(d, cube_logic.Move.D_PRIME) == pytest.approx(90.0)
    # the hinge angle is the same in both presentations (the env resets the hinge)
    assert oracle_assembly.expected_hinge_deg(cube_logic.Move.U) == pytest.approx(90.0)
    assert oracle_assembly.expected_hinge_deg(cube_logic.Move.U_PRIME) == pytest.approx(-90.0)
    assert oracle_assembly.expected_hinge_deg(cube_logic.Move.D) == pytest.approx(90.0)
    assert oracle_assembly.expected_hinge_deg(cube_logic.Move.D_PRIME) == pytest.approx(-90.0)


def test_move_turn_tolerance() -> None:
    cfg = AssemblyConfig()
    assert oracle_assembly.move_turn_ok(90.0, cube_logic.Move.U, cfg)
    assert oracle_assembly.move_turn_ok(89.0, cube_logic.Move.U, cfg)
    assert oracle_assembly.move_turn_ok(91.0, cube_logic.Move.U, cfg)
    assert not oracle_assembly.move_turn_ok(88.9, cube_logic.Move.U, cfg)
    assert not oracle_assembly.move_turn_ok(90.0, cube_logic.Move.U_PRIME, cfg)
    assert oracle_assembly.move_turn_ok(-90.0, cube_logic.Move.D_PRIME, cfg)


def test_random_scramble_is_seeded_and_presentation_only() -> None:
    cfg = AssemblyConfig()
    first = oracle_assembly.random_scramble(cfg, np.random.default_rng(7))
    second = oracle_assembly.random_scramble(cfg, np.random.default_rng(7))
    assert first == second
    assert 1 <= len(first) <= cfg.scramble_length
    assert all(oracle_assembly.move_layer(move) == cfg.presented_layer for move in first)
    # every move of a sequence points the same way (the presented layer's Z4)
    assert len({oracle_assembly.move_direction(move) for move in first}) == 1
    state = oracle_assembly.scramble_moves(cfg, first)
    assert state == cube_logic.apply_moves(cube_logic.SOLVED, first)
    assert oracle_assembly.scramble_moves(cfg, first[:1]) == cube_logic.apply(
        cube_logic.SOLVED, first[0]
    )


def test_zero_scramble_length_is_the_solved_state() -> None:
    cfg = AssemblyConfig(scramble_length=0)
    moves = oracle_assembly.random_scramble(cfg, np.random.default_rng(1))
    assert moves == ()
    assert oracle_assembly.scramble_moves(cfg, moves) == cube_logic.SOLVED


def test_scramble_rejects_the_other_layer() -> None:
    cfg = AssemblyConfig()
    with pytest.raises(ValueError, match="presented"):
        oracle_assembly.scramble_moves(cfg, [cube_logic.Move.D])


def parse_assembly_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI args with both the E1 and the assembly override groups."""
    parser = argparse.ArgumentParser()
    add_e1_overrides(parser)
    add_assembly_overrides(parser)
    return parser.parse_args(argv)


def test_cli_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_e1_overrides(parser)
    add_assembly_overrides(parser)
    args = parser.parse_args(
        [
            "--presented-layer",
            "D",
            "--scramble-length",
            "2",
            "--work-height-mm",
            "170",
            "--move-roll-s",
            "0.9",
            "--move-tol-deg",
            "2.0",
        ]
    )
    cfg = cfg_from_assembly_args(args)
    assert isinstance(cfg, AssemblyConfig)
    assert cfg.presented_layer == "D"
    assert cfg.cube_lay_tilt_rad == pytest.approx(0.5 * 3.141592653589793)
    assert cfg.scramble_length == 2
    assert cfg.work_height == pytest.approx(0.170)
    assert cfg.dur_move_roll_s == pytest.approx(0.9)
    assert cfg.move_turn_tol_deg == pytest.approx(2.0)
    # no overrides: the shared base configuration
    default_cfg = cfg_from_assembly_args(parse_assembly_args([]))
    assert default_cfg == ASSEMBLY_CFG


def test_factory_and_base_config() -> None:
    assert assembly_config() is ASSEMBLY_CFG
    custom = assembly_config(holder_side="left", turner_side="right")
    # a dataclass with the same values compares equal even when built explicitly
    assert custom == ASSEMBLY_CFG
    assert isinstance(ASSEMBLY_CFG, E1Config)
    assert type(ASSEMBLY_CFG) is AssemblyConfig
