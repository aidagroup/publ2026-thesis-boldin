"""Structural tests of the committed bicube MJCF files (pure ElementTree, no mujoco)."""

import math
import pathlib
import xml.etree.ElementTree as ET

import pytest

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig

ASSETS = (
    pathlib.Path(__file__).resolve().parents[3] / "callosum" / "experiments" / "bicube" / "assets"
)
CFG = BiCubeConfig()
NAMES = logic.cubelet_names()
HALF_PI = 0.5 * math.pi


def _parse(layout: str) -> ET.Element:
    path = ASSETS / f"cube2_{layout}.xml"
    assert path.exists(), f"missing committed MJCF: {path}"
    return ET.parse(path).getroot()


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split()]


@pytest.mark.parametrize("layout", ["separate", "halves"])
def test_common_structure(layout: str) -> None:
    root = _parse(layout)
    assert root.tag == "mujoco"
    compiler = root.find("compiler")
    assert compiler is not None
    assert compiler.get("angle") == "radian"
    assert compiler.get("texturedir") == "../../../assets/rubik2"
    option = root.find("option")
    assert option is not None
    assert float(option.get("timestep", "")) == CFG.timestep
    assert option.get("integrator") == "implicitfast"
    assert _floats(option.get("gravity", "")) == [0.0, 0.0, 0.0]  # cube hangs on its welds
    # Texture atlas points at the vendored sticker.png; 8 cubelet meshes present.
    texture = root.find("asset/texture[@name='sticker']")
    assert texture is not None and texture.get("file") == "sticker.png"
    meshes = root.findall("asset/mesh")
    assert {m.get("name") for m in meshes} == set(NAMES)
    # Layer hinge about +z limited to [0, 90 deg] and its position servo.
    hinge = root.find(".//joint[@name='layer_hinge']")
    assert hinge is not None
    assert _floats(hinge.get("axis", "")) == [0.0, 0.0, 1.0]
    lo, hi = _floats(hinge.get("range", ""))
    assert lo == 0.0 and math.isclose(hi, HALF_PI, rel_tol=1e-6)
    actuator = root.find("actuator/position[@joint='layer_hinge']")
    assert actuator is not None and actuator.get("name") == "layer_servo"
    # Cubelets collide with the outside world but not with each other.
    for geom in root.findall(".//geom[@type='mesh']"):
        assert geom.get("contype") == "1" and geom.get("conaffinity") == "0"


def test_separate_structure() -> None:
    root = _parse("separate")
    root_body = root.find("worldbody/body[@name='cube_root']")
    assert root_body is not None and root_body.find("freejoint") is not None
    # layer_frame stays a child of cube_root so its hinge axis follows the cube.
    frame = root_body.find("body[@name='layer_frame']")
    assert frame is not None
    hinge = frame.find("joint[@name='layer_hinge']")
    assert hinge is not None and hinge.get("type") == "hinge"
    # 8 cubelet bodies at the worldbody level (mujoco allows free joints only
    # there), each a free body held at its nominal pose by the root welds;
    # switchable welds are what makes the layer turn possible.
    cubelets = [b for b in root.findall("worldbody/body") if b.get("name") != "cube_root"]
    by_name = {b.get("name"): b for b in cubelets}
    assert set(by_name) == set(NAMES)
    half_pitch = 0.5 * CFG.pitch
    for name in NAMES:
        body = by_name[name]
        assert body.find("freejoint") is not None
        sx, sy, sz = logic.cubelet_signs(name)
        assert _floats(body.get("pos", "")) == pytest.approx(
            [sx * half_pitch, sy * half_pitch, sz * half_pitch]
        )
        geom = body.find(f"geom[@name='{logic.geom_name(name)}']")
        assert geom is not None and geom.get("mesh") == name
        assert float(geom.get("mass", "")) == CFG.cubelet_mass
    # Welds: every cubelet welded to the root (active) and to layer_frame (inactive).
    welds = root.findall("equality/weld")
    root_welds = root.findall("equality/weld[@body1='cube_root']")
    layer_welds = root.findall("equality/weld[@body1='layer_frame']")
    assert len(welds) == 16 and len(root_welds) == 8 and len(layer_welds) == 8
    assert {w.get("body2") for w in root_welds} == set(NAMES)
    assert {w.get("body2") for w in layer_welds} == set(NAMES)
    assert {w.get("name") for w in root_welds} == {logic.root_weld_name(n) for n in NAMES}
    assert {w.get("name") for w in layer_welds} == {logic.layer_weld_name(n) for n in NAMES}
    for w in root_welds:
        assert w.get("active") in (None, "true")
        relpose = _floats(w.get("relpose", ""))
        assert len(relpose) == 7  # pos + quat
        # The quat slot is (w, x, y, z): identity MUST be "1 0 0 0". The
        # xyzw-style "0 0 0 1" parses as a 180-degree rotation and scrambles
        # the cube invisibly to position-only gates (regression guard).
        assert relpose[3:] == [1.0, 0.0, 0.0, 0.0]
    for w in layer_welds:
        assert w.get("active") == "false"
        assert w.get("solref") is not None and w.get("solimp") is not None
        relpose = _floats(w.get("relpose", ""))
        assert len(relpose) == 7 and relpose[3:] == [1.0, 0.0, 0.0, 0.0]


def test_halves_structure() -> None:
    root = _parse("halves")
    root_body = root.find("worldbody/body[@name='cube_root']")
    assert root_body is not None and root_body.find("freejoint") is not None
    static = root_body.find("body[@name='half_static']")
    moving = root_body.find("body[@name='half_moving']")
    assert static is not None and moving is not None
    # Rigid halves: geoms directly in the half bodies, no joints besides the hinge.
    static_names = {g.get("name") for g in static.findall("geom")}
    moving_names = {g.get("name") for g in moving.findall("geom")}
    assert len(static_names) == 4 and len(moving_names) == 4
    assert static_names | moving_names == {f"{n}_geom" for n in NAMES}
    assert not (static_names & moving_names)
    # The moving half is the +z layer; geoms sit at their nominal offsets.
    half_pitch = 0.5 * CFG.pitch
    for g in moving.findall("geom"):
        assert _floats(g.get("pos", ""))[2] == half_pitch
    for g in static.findall("geom"):
        assert _floats(g.get("pos", ""))[2] == -half_pitch
    assert moving.find("joint[@name='layer_hinge']") is not None
    # Graph-safe halves: no equality constraints at all.
    assert root.find("equality") is None
