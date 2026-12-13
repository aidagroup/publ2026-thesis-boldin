"""Structural tests of the full 3-axis layer mechanism and its config gate (pure XML).

The cube assets are generated files:

- ``cube2_separate.xml`` is the committed z-only mechanism used by E0, E1 and the
  assembly primitive (one ``layer_frame`` body, the ``layer_hinge`` about +z
  limited to [0, 90 deg], eight switchable ``layer_weld_*`` equalities);
- ``cube2_separate_3axis.xml`` is the full 3-axis variant that the full 12-move
  2x2 solve needs (three frames, three hinges about +x/+y/+z each covering
  [-90 deg, +90 deg], three weld sets, three servos).

These tests pin, without touching the simulator:

- both assets to the generator output byte-for-byte, so regenerating is
  reproducible and the committed default cannot silently drift;
- the default asset to the historical z-only structure (and its sha256), so any
  change of the committed E0/E1/assembly cube is a deliberate one;
- the full asset to three mechanisms with the correct hinge axes/ranges, three
  weld sets (all inactive by default, cabinet-centre relposes) and three servos,
  while the cube root, cubelet bodies/geoms and meshes stay identical to the
  default asset;
- ``Scene2Config.layer_axes`` as the selector: the default keeps the committed
  E0 scene and the E1 unified scene byte-identical (sha256 pinned), the full
  axis set embeds and compiles the extra mechanisms, and anything else is
  rejected.

The sim imports are lazy/`importorskip` so the pure tests still run in CI,
which installs only the dev extra (no mujoco).
"""

import hashlib
import importlib.util
import math
import pathlib
import xml.etree.ElementTree as ET

import pytest

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import (
    LAYER_AXES_FULL,
    LAYER_AXES_Z_ONLY,
    Scene2Config,
    layer_frame_name,
    layer_hinge_name,
    layer_servo_name,
    layer_weld_name,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ASSETS = REPO_ROOT / "callosum" / "experiments" / "bicube" / "assets"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "experiments" / "bicube" / "build_cube2.py"

CFG = BiCubeConfig()
NAMES = logic.cubelet_names()
HALF_PI = 0.5 * math.pi
AXIS_VECTORS = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}

# sha256 of the committed assets the E0/E1/assembly work depends on. A mismatch
# means the committed default asset changed: that is allowed only when the
# change is intentional (update the constant and re-run the gates).
COMMITTED_Z_CUBE_SHA256 = "0907e0e8ff8820111c29bc5b8c38b4531af48922cfa1aafd73a1a4e0ec76e2fb"
COMMITTED_SCENE_SHA256 = "0c8600c22b8971b8f1c98e071b84d4e334e5170738e032754277e2d0549906b2"
# The E1 unified scene has no committed MJCF (it is rebuilt on every run from the
# config), so its byte identity is pinned by hash instead: the layer-axis gate
# must not change one byte of the scene the verified E1 gates run on.
EXPECTED_E1_SCENE_SHA256 = "2987f1db8d9a9d1771706dc43c0a56c15343d0f1b72b4c8457f230dd5c099981"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split()]


@pytest.fixture(scope="module")
def build_cube2():
    """The cube generator loaded as a module (scripts/ is not an importable package)."""
    spec = importlib.util.spec_from_file_location("bicube_build_cube2", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(filename: str) -> ET.Element:
    path = ASSETS / filename
    assert path.exists(), f"missing committed cube MJCF: {path}"
    return ET.parse(path).getroot()


def _layer_mechanisms(root: ET.Element) -> list[str]:
    """The layer axes present in a cube fragment, in XML order."""
    frames = {layer_frame_name(axis) for axis in LAYER_AXES_FULL}
    return [
        body.get("name", "")
        for body in root.findall("worldbody/body[@name='cube_root']/body")
        if body.get("name") in frames
    ]


# -- committed assets == generator output -------------------------------------


def test_committed_default_cube_is_reproducible(build_cube2) -> None:
    """The committed z-only cube equals the generator output byte-for-byte."""
    regenerated = build_cube2.BUILDERS["separate"](CFG, LAYER_AXES_Z_ONLY)
    committed = (ASSETS / "cube2_separate.xml").read_text()
    assert regenerated == committed
    assert _sha256(committed) == COMMITTED_Z_CUBE_SHA256


def test_committed_halves_cube_is_reproducible(build_cube2) -> None:
    regenerated = build_cube2.BUILDERS["halves"](CFG, LAYER_AXES_Z_ONLY)
    assert regenerated == (ASSETS / "cube2_halves.xml").read_text()


def test_committed_full_axis_cube_is_reproducible(build_cube2) -> None:
    """The committed 3-axis cube equals the full-axis generator output."""
    regenerated = build_cube2.BUILDERS["separate"](CFG, LAYER_AXES_FULL)
    committed = (ASSETS / "cube2_separate_3axis.xml").read_text()
    assert regenerated == committed


def test_halves_layout_rejects_the_full_axis_set(build_cube2) -> None:
    """The halves probe has one rigid moving half and no switchable layer welds."""
    with pytest.raises(ValueError):
        build_cube2.BUILDERS["halves"](CFG, LAYER_AXES_FULL)


# -- default (z-only) fragment ------------------------------------------------


def test_default_fragment_is_still_the_single_z_mechanism() -> None:
    root = _parse("cube2_separate.xml")
    assert _layer_mechanisms(root) == ["layer_frame"]
    joints = root.findall("worldbody//joint")
    assert [joint.get("name") for joint in joints] == ["layer_hinge"]
    assert _floats(joints[0].get("axis", "")) == AXIS_VECTORS["z"]
    # the committed default keeps the one-directional range (only +90 deg)
    assert _floats(joints[0].get("range", "")) == pytest.approx([0.0, HALF_PI])
    actuators = root.findall("actuator/position")
    assert [act.get("name") for act in actuators] == ["layer_servo"]
    assert actuators[0].get("joint") == "layer_hinge"
    layer_welds = root.findall(f"equality/weld[@body1='{layer_frame_name('z')}']")
    assert {w.get("name") for w in layer_welds} == {logic.layer_weld_name(n) for n in NAMES}
    assert all(w.get("active") == "false" for w in layer_welds)


# -- full (x/y/z) fragment ----------------------------------------------------


def test_full_fragment_has_the_three_frame_bodies() -> None:
    root = _parse("cube2_separate_3axis.xml")
    default = _parse("cube2_separate.xml")
    assert _layer_mechanisms(root) == [layer_frame_name(a) for a in LAYER_AXES_FULL]
    cube_root = root.find("worldbody/body[@name='cube_root']")
    assert cube_root is not None
    default_frame = default.find(
        f"worldbody/body[@name='cube_root']/body[@name='{layer_frame_name('z')}']"
    )
    assert default_frame is not None
    default_geom = default_frame.find("geom")
    assert default_geom is not None
    # every frame is a child of the cube root (the hinge axes follow the cube)
    for axis in LAYER_AXES_FULL:
        frame = cube_root.find(f"body[@name='{layer_frame_name(axis)}']")
        assert frame is not None, axis
        assert _floats(frame.get("pos", "")) == [0.0, 0.0, 0.0]
        assert frame.find("joint") is not None
        # the invisible marker geom mirrors the committed z one
        geom = frame.find("geom")
        assert geom is not None, axis
        assert geom.get("name") == f"{layer_frame_name(axis)}_geom"
        for attr in ("type", "size", "mass", "contype", "conaffinity", "group", "rgba"):
            assert geom.get(attr) == default_geom.get(attr), (axis, attr)


@pytest.mark.parametrize("axis", LAYER_AXES_FULL)
def test_full_fragment_hinge_axis_and_steerable_range(axis: str) -> None:
    """Every axis' hinge has its own unit axis and covers both directions."""
    root = _parse("cube2_separate_3axis.xml")
    joint = root.find(f"worldbody//joint[@name='{layer_hinge_name(axis)}']")
    assert joint is not None, axis
    assert joint.get("type") == "hinge"
    assert _floats(joint.get("axis", "")) == AXIS_VECTORS[axis]
    # full mode: a move and its inverse are each one physical wrist roll
    assert _floats(joint.get("range", "")) == pytest.approx([-HALF_PI, HALF_PI])
    # same hinge dynamics as the committed z hinge
    assert float(joint.get("armature", "")) == pytest.approx(CFG.hinge_armature)
    assert float(joint.get("damping", "")) == pytest.approx(CFG.hinge_damping)


@pytest.mark.parametrize("axis", LAYER_AXES_FULL)
def test_full_fragment_has_a_weld_set_per_axis(axis: str) -> None:
    """Eight inactive welds per axis, cubie-centre relpose, same strength as z."""
    root = _parse("cube2_separate_3axis.xml")
    default = _parse("cube2_separate.xml")
    default_weld = default.find("equality/weld[@body1='layer_frame']")
    assert default_weld is not None
    half_pitch = 0.5 * CFG.pitch
    welds = root.findall(f"equality/weld[@body1='{layer_frame_name(axis)}']")
    assert {w.get("name") for w in welds} == {layer_weld_name(axis, n) for n in NAMES}
    for weld in welds:
        assert weld.get("active") == "false"
        assert weld.get("solref") == default_weld.get("solref")
        assert weld.get("solimp") == default_weld.get("solimp")
        relpose = _floats(weld.get("relpose", ""))
        assert len(relpose) == 7
        signs = logic.cubelet_signs(weld.get("body2", ""))
        assert relpose[:3] == pytest.approx([half_pitch * s for s in signs])
        # (w, x, y, z) identity: an xyzw-style quat would be a 180 deg turn
        assert relpose[3:] == [1.0, 0.0, 0.0, 0.0]


def test_full_fragment_weld_inventory() -> None:
    root = _parse("cube2_separate_3axis.xml")
    welds = root.findall("equality/weld")
    assert len(welds) == 8 + len(LAYER_AXES_FULL) * 8
    assert len(root.findall("equality/weld[@body1='cube_root']")) == 8
    # the extra mechanisms add welds only: the root weld set is untouched
    default = _parse("cube2_separate.xml")
    root_welds = root.findall("equality/weld[@body1='cube_root']")
    default_root_welds = default.findall("equality/weld[@body1='cube_root']")
    assert [w.get("name") for w in root_welds] == [w.get("name") for w in default_root_welds]


def test_full_fragment_has_a_servo_per_axis() -> None:
    root = _parse("cube2_separate_3axis.xml")
    default_servo = _parse("cube2_separate.xml").find("actuator/position[@name='layer_servo']")
    assert default_servo is not None
    actuators = root.findall("actuator/position")
    assert [act.get("name") for act in actuators] == [
        layer_servo_name(axis) for axis in LAYER_AXES_FULL
    ]
    for axis, act in zip(LAYER_AXES_FULL, actuators, strict=True):
        assert act.get("joint") == layer_hinge_name(axis)
        # the servo is inert at the gates (envs set forcerange to 0), so it
        # mirrors the committed z servo exactly
        for attr in ("kp", "kv", "forcerange", "ctrlrange"):
            assert act.get(attr) == default_servo.get(attr)


def test_full_fragment_keeps_the_cube_bodies_identical() -> None:
    """The extra mechanisms must not move/reshape the cube itself."""
    full = _parse("cube2_separate_3axis.xml")
    default = _parse("cube2_separate.xml")

    def cube_bodies(root: ET.Element) -> dict[str, tuple[str, list[str]]]:
        bodies = {}
        for body in root.findall("worldbody/body"):
            name = body.get("name", "")
            if name == "cube_root" or name in NAMES:
                geoms = sorted(
                    (g.get("name", ""), g.get("mesh", ""), g.get("mass", ""))
                    for g in body.findall("geom")
                )
                bodies[name] = (body.get("pos", ""), geoms)
        return bodies

    assert cube_bodies(full) == cube_bodies(default)
    # free joints: the root and every cubelet (mujoco allows them only top-level)
    assert [j.get("name") for j in full.findall("worldbody/freejoint")] == [
        j.get("name") for j in default.findall("worldbody/freejoint")
    ]
    # the mesh/asset block is byte-identical
    assert ET.tostring(full.find("asset")) == ET.tostring(default.find("asset"))
    # same option/compiler/visual
    for tag in ("compiler", "option", "visual", "statistic"):
        assert ET.tostring(full.find(tag)) == ET.tostring(default.find(tag)), tag


# -- config gate ---------------------------------------------------------------


def test_scene_config_defaults_to_the_z_only_mechanism() -> None:
    cfg = Scene2Config()
    assert cfg.layer_axes == LAYER_AXES_Z_ONLY
    assert not cfg.full_layer_axes
    # every scene config used by the verified gates keeps the committed asset
    from callosum.experiments.bicube.e0_table_config import E0TableConfig
    from callosum.experiments.bicube.e1_config import E1Config

    for gate_cfg in (E1Config(), E0TableConfig(), E1Config(stand_enabled=True)):
        assert gate_cfg.layer_axes == LAYER_AXES_Z_ONLY, type(gate_cfg).__name__
        assert not gate_cfg.full_layer_axes


def test_scene_config_selects_the_full_axis_mechanism() -> None:
    from callosum.experiments.bicube.e1_config import E1Config

    cfg = Scene2Config(layer_axes=LAYER_AXES_FULL)
    assert cfg.layer_axes == LAYER_AXES_FULL
    assert cfg.full_layer_axes
    # the same switch on the unified (stand-less) scene used by the smoke
    assert E1Config(layer_axes=LAYER_AXES_FULL).full_layer_axes


@pytest.mark.parametrize(
    "bad",
    [(), ("x",), ("z", "x"), ("w",), ("X", "Y", "Z"), ("x", "y"), ("x", "y", "z", "z")],
)
def test_scene_config_rejects_unknown_layer_axes(bad: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        Scene2Config(layer_axes=bad)


def test_layer_mechanism_names_are_stable() -> None:
    """The z mechanism keeps the historical names; x/y are suffixed."""
    assert layer_frame_name("z") == "layer_frame"
    assert layer_hinge_name("z") == logic.LAYER_HINGE
    assert layer_servo_name("z") == logic.LAYER_SERVO
    assert layer_weld_name("z", "nY_nZ_pX") == logic.layer_weld_name("nY_nZ_pX")
    assert layer_frame_name("x") == "layer_frame_x"
    assert layer_hinge_name("y") == "layer_hinge_y"
    assert layer_servo_name("x") == "layer_servo_x"
    assert layer_weld_name("x", "nY_nZ_pX") == "layer_weld_x_nY_nZ_pX"


# -- scene assembly (needs mujoco for the URDF import) ------------------------


def test_committed_e0_scene_is_byte_identical_to_its_rebuild() -> None:
    pytest.importorskip("mujoco")
    from callosum.experiments.bicube.e0_config import build_scene_xml_text

    committed = ASSETS / "scene2.xml"
    assert committed.read_text() == build_scene_xml_text(Scene2Config())
    assert _sha256(committed.read_text()) == COMMITTED_SCENE_SHA256


def test_e1_unified_scene_is_byte_identical_hash() -> None:
    pytest.importorskip("mujoco")
    from callosum.experiments.bicube.e0_config import build_scene_xml_text
    from callosum.experiments.bicube.e1_config import E1Config

    assert _sha256(build_scene_xml_text(E1Config())) == EXPECTED_E1_SCENE_SHA256


def test_full_axis_scene_embeds_the_three_mechanisms() -> None:
    """A stand-less unified scene with layer_axes=("x","y","z") compiles."""
    mujoco = pytest.importorskip("mujoco")
    from callosum.experiments.bicube.e0_config import build_scene_xml_text, temp_scene
    from callosum.experiments.bicube.e1_config import E1Config

    cfg = E1Config(layer_axes=LAYER_AXES_FULL)
    text = build_scene_xml_text(cfg)
    root = ET.fromstring(text)
    for axis in LAYER_AXES_FULL:
        assert root.find(f".//body[@name='{layer_frame_name(axis)}']") is not None, axis
        hinge = root.find(f".//joint[@name='{layer_hinge_name(axis)}']")
        assert hinge is not None and _floats(hinge.get("range", "")) == pytest.approx(
            [-HALF_PI, HALF_PI]
        ), axis
        assert root.find(f"actuator/position[@name='{layer_servo_name(axis)}']") is not None, axis
    assert len(root.findall("equality/weld")) == 8 + 8 * len(LAYER_AXES_FULL)
    assert len(root.findall("actuator/position")) == 13 + 2

    with temp_scene(cfg, "testaxis") as path:
        model = mujoco.MjModel.from_xml_path(str(path))
    # 9 free bodies + two 5-joint arms + 3 layer hinges = 78 + 2 nq / 69 + 2 nv
    assert model.nq == 80 and model.nv == 71
    assert model.nu == 15  # 6 servos per arm + 3 layer servos
    assert model.neq == 18 + 16  # 2 gripper couples + 8 root + 24 layer welds
    for axis in LAYER_AXES_FULL:
        for obj, name in (
            (mujoco.mjtObj.mjOBJ_BODY, layer_frame_name(axis)),
            (mujoco.mjtObj.mjOBJ_JOINT, layer_hinge_name(axis)),
            (mujoco.mjtObj.mjOBJ_ACTUATOR, layer_servo_name(axis)),
        ):
            assert mujoco.mj_name2id(model, obj, name) >= 0, name
    # every layer weld compiles INACTIVE (the env switches exactly one set on) and
    # the cube is held together by the root welds; a missing active="false" would
    # silently weld all three layers to the hinges and lock the cube.
    for axis in LAYER_AXES_FULL:
        for name in NAMES:
            eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, layer_weld_name(axis, name))
            assert eq >= 0 and int(model.eq_active0[eq]) == 0, (axis, name)
    for name in NAMES:
        eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(name))
        assert eq >= 0 and int(model.eq_active0[eq]) == 1, name


def test_full_axis_scene_differs_from_e1_only_in_the_layer_mechanism() -> None:
    """The extra x/y mechanisms are additive: no other scene element moves."""
    pytest.importorskip("mujoco")
    from callosum.experiments.bicube.e0_config import build_scene_xml_text
    from callosum.experiments.bicube.e1_config import E1Config

    base = ET.fromstring(build_scene_xml_text(E1Config()))
    full = ET.fromstring(build_scene_xml_text(E1Config(layer_axes=LAYER_AXES_FULL)))

    def names(root: ET.Element, tag: str) -> set[str]:
        return {el.get("name", "") for el in root.iter(tag)}

    extra = {layer_frame_name(a) for a in LAYER_AXES_FULL} - {
        layer_frame_name(a) for a in LAYER_AXES_Z_ONLY
    }
    assert names(full, "body") - names(base, "body") == extra
    assert names(full, "joint") - names(base, "joint") == {
        layer_hinge_name(a) for a in LAYER_AXES_FULL
    } - {layer_hinge_name("z")}
    assert names(full, "actuator") - names(base, "actuator") == set()  # containers, not actuators
    assert names(full, "position") - names(base, "position") == {
        layer_servo_name("x"),
        layer_servo_name("y"),
    }
    assert len(full.findall("equality/weld")) - len(base.findall("equality/weld")) == 16
    # the arms, table and cubelets are untouched
    assert names(full, "geom") - names(base, "geom") == {
        layer_frame_name("x") + "_geom",
        layer_frame_name("y") + "_geom",
    }
