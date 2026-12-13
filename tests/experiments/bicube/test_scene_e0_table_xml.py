"""Structural tests of the E0-table unified-scene MJCF (skip when mujoco is unavailable).

The user requirement is **one scene for all primitives**: the E0 handover and the
E1 layer turn must run on the same table scene. E0-table therefore reuses
`E1Config`'s scene switches (`stand_enabled=False`, `arm_dist=0.30`) unchanged;
these tests pin that the generated MJCF is bit-for-bit the E1 scene and that the
committed E0 stand asset is still reproduced byte-for-byte from the default
configuration (so the closed E0 work keeps its own scene).
"""

import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.e0_config import build_scene_xml_text, temp_scene
from callosum.experiments.bicube.e0_table_config import E0TableConfig
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import default_scene_path

E0_TABLE = E0TableConfig()
E1 = E1Config()
E0 = Scene2Config()


def test_e0_table_scene_is_bit_identically_the_e1_scene() -> None:
    """One scene for all primitives: E0-table adds no scene change on top of E1."""
    assert build_scene_xml_text(E0_TABLE) == build_scene_xml_text(E1)


def test_e0_table_scene_keeps_the_committed_e0_asset_untouched() -> None:
    """The unified scene must not move the closed E0 stand scene (byte-for-byte)."""
    assert build_scene_xml_text(E0) == default_scene_path().read_text()


def test_e0_table_scene_compiles_without_the_riser() -> None:
    with temp_scene(E0_TABLE, "testxml") as path:
        model = mujoco.MjModel.from_xml_path(str(path))
    # same model size as E1: 9 free bodies (cube root + 8 cubelets), two 5-joint arms
    assert model.nq == 78 and model.nv == 69
    assert model.nu == 13  # 6 servos per arm + the cube layer servo
    assert model.neq == 18  # 2 gripper couples + 16 welds
    stand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stand")
    assert stand < 0, "the unified scene has no E0 riser"
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table") >= 0
    # the cube asset machinery the E0 physics relies on is still there
    for name, obj in (
        (logic.ROOT_BODY, mujoco.mjtObj.mjOBJ_BODY),
        (logic.LAYER_FRAME, mujoco.mjtObj.mjOBJ_BODY),
        (logic.LAYER_HINGE, mujoco.mjtObj.mjOBJ_JOINT),
        (logic.LAYER_SERVO, mujoco.mjtObj.mjOBJ_ACTUATOR),
    ):
        assert mujoco.mj_name2id(model, obj, name) >= 0, name
