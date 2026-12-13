"""Pure tests of the E0-table configuration (no mujoco).

E0-table is the E0 handover primitive on the **same unified table scene** as E1:
`E0TableConfig` is an `E1Config` subclass that only adds the E0 tunables, so the
scene fields (no riser, `arm_dist=0.30`) are inherited unchanged and the generated
MJCF is bit-for-bit the E1 scene. The E0 lift spans from the tabletop
(`table_cube_center_z`) to the E1 working height, i.e.
``table_lift_height = work_height - table_cube_center_z``.
"""

import argparse
import importlib

import pytest

from callosum.experiments.bicube import e0_table_config
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_table_config import E0TableConfig
from callosum.experiments.bicube.e1_config import E1Config

PITCH = BiCubeConfig().pitch


def test_e0_table_inherits_the_unified_scene() -> None:
    """The scene half of the config is exactly E1's: one scene for all primitives."""
    cfg = E0TableConfig()
    assert isinstance(cfg, E1Config)
    assert cfg.stand_enabled is False  # no riser: the cube lies on the tabletop
    assert cfg.arm_dist == pytest.approx(0.30)  # same arm layout as E1
    assert cfg.arm_dist == E1Config().arm_dist
    assert cfg.stand_enabled == E1Config().stand_enabled
    # the cube rests upright on the table (the E1 lay tilt is for the layer turn)
    assert cfg.cube_lay_tilt_rad == 0.0
    assert cfg.table_cube_center_z == pytest.approx(0.0785)  # 0.05 + 0.0285


def test_e0_table_lift_span() -> None:
    """The E0 lift height is the gap between the tabletop rest and the E1 work height."""
    cfg = E0TableConfig()
    assert cfg.work_height == pytest.approx(0.1685)  # inherited E1 working height
    assert cfg.table_lift_height == pytest.approx(0.090)
    assert cfg.table_lift_height == pytest.approx(cfg.work_height - cfg.table_cube_center_z)
    # the config field documents the same default span for config/JSON readability
    assert cfg.lift_height == pytest.approx(cfg.table_lift_height)
    # overriding the working height keeps the derived span consistent
    raised = E0TableConfig(work_height=0.1785)
    assert raised.table_lift_height == pytest.approx(0.100)


def test_e0_table_per_hand_closing_depths() -> None:
    cfg = E0TableConfig()
    # the holder keeps E1's shallow table-pick grip, the receiver uses E0's 9 mm
    assert cfg.holder_close_depth == pytest.approx(0.006)
    assert cfg.receiver_close_depth == pytest.approx(0.009)
    assert cfg.receiver_close_depth > cfg.holder_close_depth
    # close_q is the E0 law: jaw target = pitch - commanded closure
    assert cfg.close_q(cfg.holder_close_depth) == pytest.approx(PITCH - 0.006)
    assert cfg.close_q(cfg.receiver_close_depth) == pytest.approx(PITCH - 0.009)


def test_e0_table_homes() -> None:
    cfg = E0TableConfig()
    assert cfg.holder_home_lift_z == pytest.approx(0.14)  # inherited from E1
    # the receiver parks at the E0 home height: the E1 0.14 m height is out of
    # reach for the 45-deg-tilted E0 receiver hand (measured on the pod)
    assert cfg.receiver_home_lift_z == pytest.approx(0.09)


def test_e0_table_plan_duration_matches_the_phase_sum() -> None:
    cfg = E0TableConfig()
    total = (
        cfg.dur_reach_s
        + cfg.dur_squeeze_s
        + cfg.dur_lift_s
        + cfg.dur_approach_s
        + cfg.dur_squeeze_s
        + cfg.dur_joint_hold_s
        + cfg.dur_release_s
        + cfg.dur_retreat_s
        + cfg.dur_end_s
    )
    assert total == pytest.approx(5.8)
    # every duration is a whole number of control ticks
    for duration in (
        cfg.dur_reach_s,
        cfg.dur_squeeze_s,
        cfg.dur_lift_s,
        cfg.dur_approach_s,
        cfg.dur_joint_hold_s,
        cfg.dur_release_s,
        cfg.dur_retreat_s,
        cfg.dur_end_s,
    ):
        ticks = duration / cfg.control_dt
        assert ticks == pytest.approx(round(ticks)), duration


def test_e0_table_config_helpers_and_cli_overrides() -> None:
    assert e0_table_config.e0_table_config() == e0_table_config.E0_TABLE_CFG
    assert e0_table_config.e0_table_config(arm_dist=0.31).arm_dist == pytest.approx(0.31)

    parser = argparse.ArgumentParser()
    e0_table_config.add_e0_table_overrides(parser)
    defaults = e0_table_config.cfg_from_e0_table_args(parser.parse_args([]))
    assert defaults == e0_table_config.E0_TABLE_CFG
    cli = e0_table_config.cfg_from_e0_table_args(
        parser.parse_args(
            [
                "--holder-close-depth-mm",
                "7",
                "--receiver-close-depth-mm",
                "10",
                "--work-height-mm",
                "170",
                "--joint-hold-ticks",
                "25",
            ]
        )
    )
    assert cli.holder_close_depth == pytest.approx(0.007)
    assert cli.receiver_close_depth == pytest.approx(0.010)
    assert cli.work_height == pytest.approx(0.170)
    assert cli.joint_hold_min_ticks == 25
    assert cli.table_lift_height == pytest.approx(0.170 - 0.0785)


def test_e0_table_fingerprint_differs_from_the_other_primitives() -> None:
    from callosum.experiments.bicube.e0_config import E0_CFG
    from callosum.experiments.bicube.gate import config_fingerprint

    fingerprint = config_fingerprint(E0TableConfig())
    assert fingerprint != config_fingerprint(E1Config())
    assert fingerprint != config_fingerprint(E0_CFG)
    assert fingerprint == config_fingerprint(E0TableConfig())


def test_modules_are_importable_without_mujoco() -> None:
    """The config/oracle/env modules must stay importable in CI (dev extra only)."""
    for module_name in ("oracle_e0_table", "env_e0_table"):
        module = importlib.import_module(f"callosum.experiments.bicube.{module_name}")
        assert module is not None
    from callosum.experiments.bicube import env_e0_table, oracle_e0_table

    assert hasattr(env_e0_table, "E0TableCubeEnv")
    assert hasattr(oracle_e0_table, "build_e0_table_plan")
