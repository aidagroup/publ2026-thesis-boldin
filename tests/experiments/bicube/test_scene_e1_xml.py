"""Structural tests of the E1 unified-scene MJCF (skip when mujoco is unavailable).

E1 is the same scene assembly as E0 with `stand_enabled=False` (the cube lies on
the tabletop) and `arm_dist=0.30`. These tests pin the two properties the step
depends on: the committed E0 asset is still reproduced byte-for-byte from the
default configuration, and the E1 rebuild is the E0 scene minus exactly the
riser with the arms moved out.
"""

import xml.etree.ElementTree as ET

import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.e0_config import build_scene_xml_text, temp_scene
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import default_scene_path

E0 = Scene2Config()
E1 = E1Config()


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split()]


def test_e0_scene_is_still_byte_identical() -> None:
    """The E1 scene switches must not change the committed E0 asset."""
    assert build_scene_xml_text(E0) == default_scene_path().read_text()


def test_e1_scene_drops_only_the_stand_and_moves_the_arms() -> None:
    e0_root = ET.fromstring(build_scene_xml_text(E0))
    e1_root = ET.fromstring(build_scene_xml_text(E1))
    e1_world = e1_root.find("worldbody")
    assert e1_world is not None and e0_root.find("worldbody") is not None

    assert e1_world.find("geom[@name='stand']") is None
    assert e0_root.find("worldbody/geom[@name='stand']") is not None
    assert e1_world.find("geom[@name='table']") is not None

    # exactly one geom fewer (the stand); every other element still there
    assert len(list(e1_root.iter("geom"))) == len(list(e0_root.iter("geom"))) - 1
    assert len(e1_root.findall("equality/weld")) == 16
    assert len(e1_root.findall("actuator/position")) == 13
    assert {b.get("name") for b in e1_world.iter("body")} == {
        b.get("name") for b in e0_root.find("worldbody").iter("body")
    }

    arms = {b.get("name"): b for b in e1_world if (b.get("name") or "").endswith("base_link")}
    assert set(arms) == {"left_base_link", "right_base_link"}
    assert _floats(arms["left_base_link"].get("pos")) == pytest.approx([0.0, -0.30, 0.05])
    assert _floats(arms["right_base_link"].get("pos")) == pytest.approx([0.0, 0.30, 0.05])


def test_e1_scene_compiles_with_the_layer_machinery() -> None:
    with temp_scene(E1, "testxml") as path:
        model = mujoco.MjModel.from_xml_path(str(path))
    # 9 free bodies (cube root + 8 cubelets): qpos 7 / dof 6 each; two 5-joint arms
    assert model.nq == 78 and model.nv == 69
    assert model.nu == 13  # 6 servos per arm + the layer servo
    assert model.neq == 18  # 2 gripper couples + 16 welds
    for name, obj in (
        ("stand", mujoco.mjtObj.mjOBJ_GEOM),
        (logic.LAYER_SERVO, mujoco.mjtObj.mjOBJ_ACTUATOR),
        (logic.LAYER_HINGE, mujoco.mjtObj.mjOBJ_JOINT),
        (logic.LAYER_FRAME, mujoco.mjtObj.mjOBJ_BODY),
        (logic.ROOT_BODY, mujoco.mjtObj.mjOBJ_BODY),
    ):
        found = mujoco.mj_name2id(model, obj, name)
        if name == "stand":
            assert found < 0, "the E1 scene must not contain the E0 riser"
        else:
            assert found >= 0, name
