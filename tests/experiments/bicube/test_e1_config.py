"""Pure tests of the E1 configuration and the unified-scene XML switches (no mujoco).

E1 is the unified table scene: no riser, the cube lies on the tabletop, the arms
are further apart (`arm_dist=0.30`) and both hands close less deep than the E0
gate configuration. The E0 scene keeps its committed asset byte-for-byte: the
new fields only change the output when overridden by `E1Config`.
"""

import argparse
import importlib

import pytest

from callosum.experiments.bicube import e1_config
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.scene_config import Scene2Config

PITCH = BiCubeConfig().pitch


def test_e0_defaults_keep_the_committed_scene() -> None:
    """The new scene fields must not move the E0 defaults (bit-identical asset)."""
    cfg = Scene2Config()
    assert cfg.stand_enabled is True  # the committed scene2.xml has the riser
    assert cfg.arm_dist == pytest.approx(0.28)
    assert cfg.cube_center_z == pytest.approx(cfg.stand_top_z + PITCH)
    assert cfg.table_cube_center_z == pytest.approx(cfg.table_top_z + PITCH)
    # the E0 closing law is expressed through close_q() with the gate clearance
    assert cfg.gripper_close_q == pytest.approx(PITCH - cfg.close_q_clearance)
    assert cfg.close_q(cfg.close_q_clearance) == pytest.approx(cfg.gripper_close_q)


def test_e1_overrides_the_unified_scene() -> None:
    cfg = E1Config()
    assert cfg.stand_enabled is False  # no riser: the cube lies on the tabletop
    assert cfg.arm_dist == pytest.approx(0.30)
    assert cfg.table_cube_center_z == pytest.approx(0.0785)  # 0.05 + 0.0285
    assert cfg.cube_lay_tilt_rad == pytest.approx(-0.5 * 3.141592653589793)
    assert cfg.rotator_tilt_rad == pytest.approx(0.0)  # horizontal rotator hand
    assert cfg.work_height == pytest.approx(0.1685)
    # the E1 scene is never mistaken for the E0 one (no committed asset reuse)
    assert E1Config() != Scene2Config()
    assert type(E1Config()) is not type(Scene2Config())


def test_e1_per_hand_closing_depths() -> None:
    cfg = E1Config()
    assert cfg.holder_close_depth == pytest.approx(0.006)
    assert cfg.rotator_close_depth == pytest.approx(0.0035)
    # close_q is the E0 law: jaw target = pitch - commanded closure
    assert cfg.close_q(cfg.holder_close_depth) == pytest.approx(PITCH - 0.006)
    assert cfg.close_q(cfg.rotator_close_depth) == pytest.approx(PITCH - 0.0035)
    # the rotator closes less deep than the holder (softer layer grip)
    assert cfg.rotator_close_depth < cfg.holder_close_depth
    assert cfg.close_q(cfg.rotator_close_depth) > cfg.close_q(cfg.holder_close_depth)


def test_e1_turned_layer_is_the_pz_layer() -> None:
    cfg = E1Config()
    assert cfg.layer_axis == "z" and cfg.layer_sign == 1
    assert set(cfg.layer_cubelets) == {
        "nX_nY_pZ",
        "nX_pY_pZ",
        "nY_pX_pZ",
        "pX_pY_pZ",
    }
    assert len(cfg.layer_cubelets) == 4


def test_e1_plan_duration_matches_the_phase_sum() -> None:
    cfg = E1Config()
    total = (
        cfg.dur_reach_s
        + cfg.dur_squeeze_s
        + cfg.dur_grip_hold_s
        + cfg.dur_lift_s
        + cfg.dur_approach_s
        + cfg.dur_squeeze_s
        + cfg.dur_unlock_s
        + cfg.dur_roll_s
        + cfg.dur_roll_hold_s
        + cfg.dur_release_s
        + cfg.dur_end_s
    )
    assert total == pytest.approx(5.55)


def test_e1_config_helpers_and_cli_overrides() -> None:
    assert e1_config.e1_config() == e1_config.E1_CFG
    assert e1_config.e1_config(arm_dist=0.31).arm_dist == pytest.approx(0.31)

    parser = argparse.ArgumentParser()
    e1_config.add_e1_overrides(parser)
    defaults = e1_config.cfg_from_e1_args(parser.parse_args([]))
    assert defaults == e1_config.E1_CFG
    cli = e1_config.cfg_from_e1_args(
        parser.parse_args(["--holder-close-depth-mm", "7", "--roll-deg", "88"])
    )
    assert cli.holder_close_depth == pytest.approx(0.007)
    assert cli.roll_deg == pytest.approx(88.0)


def test_e1_and_e0_configs_fingerprint_differently() -> None:
    from callosum.experiments.bicube.gate import config_fingerprint

    assert config_fingerprint(E1Config()) != config_fingerprint(Scene2Config())


def test_env_e1_module_is_importable_without_mujoco() -> None:
    """`env_e1` must stay importable in CI (mujoco is imported lazily by env2)."""
    module = importlib.import_module("callosum.experiments.bicube.env_e1")
    assert hasattr(module, "E1CubeEnv")
    assert hasattr(module, "E1EpisodeResult")
