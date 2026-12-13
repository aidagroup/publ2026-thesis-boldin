"""Structural tests of the committed two-arm scene MJCF (pure ElementTree).

E0 v2 assembly: arms face each other along +-y and grip the same +-x face pair,
the cube stands on a 90 mm riser at the arms' shoulder height, the render-only
visual geoms live in group 2 (contype 0) and the collision geoms in group 3
(hidden by MuJoCo's default `geomgroup=[1,1,1,0,0,0]`).
"""

import math
import pathlib
import xml.etree.ElementTree as ET

import pytest

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_LEFT_FINGER,
    CONT_RIGHT_ARM,
    CONT_RIGHT_FINGER,
    CONT_WORLD,
    Scene2Config,
)

ASSETS = (
    pathlib.Path(__file__).resolve().parents[3] / "callosum" / "experiments" / "bicube" / "assets"
)
CFG = Scene2Config()

# One visual mesh geom per URDF link (render-only, group 2).
VISUAL_LINKS = (
    "base_link",
    "link1_1",
    "link2_1",
    "link3_1",
    "link4_1",
    "link5_1",
    "clamp_1",
    "clamp_2",
)
CUBELET_NAMES = set(logic.cubelet_names())  # sorted-direction naming, e.g. nY_nZ_pX


@pytest.fixture(scope="module")
def root() -> ET.Element:
    path = ASSETS / "scene2.xml"
    assert path.exists(), f"missing committed scene MJCF: {path}"
    return ET.parse(path).getroot()


def _floats(text: str | None) -> list[float]:
    return [float(v) for v in (text or "").split()]


def test_option_gravity_and_timestep(root) -> None:
    option = root.find("option")
    assert option is not None
    assert float(option.get("timestep", "")) == 0.002
    assert option.get("integrator") == "implicitfast"
    assert _floats(option.get("gravity")) == [0.0, 0.0, -9.81]  # E0 runs with gravity ON
    assert float(option.get("impratio", "")) == CFG.solver_impratio


def test_two_mounted_arms_face_each_other(root) -> None:
    world = root.find("worldbody")
    arms = {b.get("name"): b for b in world if b.get("name", "").endswith("base_link")}
    assert set(arms) == {"left_base_link", "right_base_link"}
    # E0 v2 diametral layout: left on -y (azimuth 270), right on +y (azimuth 90)
    left = _floats(arms["left_base_link"].get("pos"))
    right = _floats(arms["right_base_link"].get("pos"))
    assert left[0] == pytest.approx(0.0, abs=1e-9)
    assert left[1] == pytest.approx(-CFG.arm_dist)
    assert right[0] == pytest.approx(0.0, abs=1e-9)
    assert right[1] == pytest.approx(CFG.arm_dist)
    assert left[2] == right[2] == pytest.approx(CFG.arm_base_z)
    # mount yaw = azimuth - 90 deg: left faces +y (yaw pi), right faces -y (yaw 0)
    left_q = _floats(arms["left_base_link"].get("quat"))
    right_q = _floats(arms["right_base_link"].get("quat"))
    assert left_q == pytest.approx([math.cos(math.pi / 2), 0.0, 0.0, math.sin(math.pi / 2)])
    assert right_q == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_stand_brings_the_cube_to_shoulder_height(root) -> None:
    world = root.find("worldbody")
    stand = world.find("geom[@name='stand']")
    assert stand is not None
    assert stand.get("type") == "box"
    size = _floats(stand.get("size"))
    pos = _floats(stand.get("pos"))
    assert size[0] == pytest.approx(CFG.stand_half_xy)
    assert size[1] == pytest.approx(CFG.stand_half_xy)
    assert size[2] == pytest.approx(0.5 * CFG.stand_height)
    assert pos == pytest.approx([0.0, 0.0, CFG.table_top_z + 0.5 * CFG.stand_height])
    # top surface == the cube's bottom face height == stand_top_z
    assert pos[2] + size[2] == pytest.approx(CFG.stand_top_z)
    assert CFG.cube_center_z == pytest.approx(CFG.stand_top_z + BiCubeConfig().pitch)
    # the stand is static world geometry that everything movable may touch
    assert int(stand.get("contype")) == CONT_WORLD
    arm_bits = CONT_LEFT_ARM | CONT_RIGHT_ARM | CONT_LEFT_FINGER | CONT_RIGHT_FINGER
    assert int(stand.get("conaffinity")) == arm_bits | CONT_CUBE


def test_visual_parts_have_distinct_colours(root) -> None:
    """Every link of both arms carries its own colour; the sides differ.

    The demo must read at a glance: the holder (green family) and the receiver
    (blue family) are told apart by hue, their links by shade, and the clamp
    fingers by a bright accent. A rebuild that drops `_LINK_RGBA` would tint
    every link of one arm identically, which this catches.
    """
    rgba_by_side: dict[str, dict[str, str]] = {}
    for side in ("left", "right"):
        colours = {}
        for link in VISUAL_LINKS:
            geom = root.find(f"worldbody//geom[@name='{side}_visual_{link}']")
            assert geom is not None, f"missing visual geom {side}_visual_{link}"
            rgba = geom.get("rgba")
            assert rgba is not None and rgba.endswith(" 1"), geom.get("name")
            colours[link] = rgba
        # 8 parts of one arm, 8 different shades
        assert len(set(colours.values())) == len(VISUAL_LINKS)
        # the clamp fingers are the bright accent: higher value than the links
        clamp_brightness = max(_value(colours["clamp_1"]))
        link_brightness = max(
            max(_value(v)) for k, v in colours.items() if not k.startswith("clamp")
        )
        assert clamp_brightness > link_brightness
        rgba_by_side[side] = colours
    # the same part of the two arms must have a different colour (green vs blue)
    for link in VISUAL_LINKS:
        assert rgba_by_side["left"][link] != rgba_by_side["right"][link]


def _value(rgba: str) -> tuple[float, float, float]:
    r, g, b = (float(v) for v in rgba.split()[:3])
    return (r, g, b)


def test_visual_geoms_are_render_only(root) -> None:
    """Full-resolution visual meshes: one per link per arm, group 2, no collision."""
    visual_geoms = {
        g.get("name"): g for g in root.iter("geom") if "_visual_" in (g.get("name") or "")
    }
    expected = {f"{side}_visual_{link}" for side in ("left", "right") for link in VISUAL_LINKS}
    assert set(visual_geoms) == expected
    for name, geom in visual_geoms.items():
        assert geom.get("type") == "mesh", name
        assert int(geom.get("group")) == 2, name  # visible: default geomgroup includes group 2
        assert int(geom.get("contype")) == 0, name
        assert int(geom.get("conaffinity")) == 0, name
        mesh = geom.get("mesh", "")
        assert mesh == f"visual_{name.split('_visual_', 1)[1]}", name


def test_arm_collision_geoms_are_hidden_in_group_3(root) -> None:
    """Every collidable arm geom is group 3 (hidden by the default geomgroup)."""
    for geom in root.iter("geom"):
        name = geom.get("name") or ""
        if "_visual_" in name or not name.startswith(("left", "right")):
            continue
        assert int(geom.get("group")) == 3, name
        assert int(geom.get("contype")) > 0, name


def test_geom_inventory(root) -> None:
    """Compiled ngeom == the XML geom count (stdlib counts the same elements)."""
    assert len(list(root.iter("geom"))) == 48


def test_committed_scene_is_reproducible_from_the_config() -> None:
    """The committed asset equals a fresh rebuild from `Scene2Config()` defaults."""
    pytest.importorskip("mujoco")
    from callosum.experiments.bicube.e0_config import build_scene_xml_text

    committed = (ASSETS / "scene2.xml").read_text()
    assert build_scene_xml_text(Scene2Config()) == committed


def test_both_arms_have_ee_sites_and_full_servos(root) -> None:
    for side in ("left", "right"):
        wrist = root.find(f".//body[@name='{side}_link5_1']")
        assert wrist is not None
        site = wrist.find(f"site[@name='{side}_ee']")
        assert site is not None
        for joint_name in (
            "base_link_to_link1",
            "link1_to_link2",
            "link2_to_link3",
            "link3_to_link4",
            "link4_to_link5",
            "right_clamp",
        ):
            act = root.find(f"actuator/position[@name='{side}_{joint_name}']")
            assert act is not None, f"missing servo {side}_{joint_name}"
            kp = float(act.get("kp"))
            lo, hi = _floats(act.get("forcerange"))
            assert kp > 0 and lo < 0 < hi
        # the tuned E0 v2 servo gains are baked in
        grip = root.find(f"actuator/position[@name='{side}_right_clamp']")
        assert float(grip.get("kp")) == pytest.approx(CFG.gripper_kp)
        arm = root.find(f"actuator/position[@name='{side}_base_link_to_link1']")
        assert float(arm.get("kp")) == pytest.approx(CFG.arm_kp)


def test_gripper_couple_equalities(root) -> None:
    for side in ("left", "right"):
        eq = root.find(f"equality/joint[@name='{side}_couple']")
        assert eq is not None
        assert eq.get("joint1") == f"{side}_left_clamp"
        assert eq.get("joint2") == f"{side}_right_clamp"
        assert _floats(eq.get("polycoef"))[1] == -1.0  # left = -right
        # stiff couple: the soft compiler default lets the slave jaw lag under load
        assert _floats(eq.get("solref")) == _floats(str(CFG.couple_solref)[1:-1].replace(", ", " "))


def test_table_and_cube_bodies(root) -> None:
    world = root.find("worldbody")
    table = world.find("geom[@name='table']")
    assert table is not None and table.get("type") == "box"
    assert float(table.get("size").split()[2]) == pytest.approx(CFG.table_half[2])
    assert float(table.get("pos").split()[2]) == pytest.approx(CFG.table_half[2])
    names = {b.get("name") for b in world.iter("body")}
    assert "cube_root" in names
    assert CUBELET_NAMES <= names
    # the cube's layer machinery survives the re-embedding
    assert root.find(".//joint[@name='layer_hinge']") is not None
    assert root.find("actuator/position[@name='layer_servo']") is not None


def test_weld_count_and_strength(root) -> None:
    welds = root.findall("equality/weld")
    assert len(welds) == 16  # 8 root welds + 8 layer welds
    for weld in welds:
        assert weld.get("solref") is not None
        assert _floats(weld.get("solref")) == _floats(str(CFG.weld_solref)[1:-1].replace(", ", " "))


def test_collision_map(root) -> None:
    """contype/conaffinity implement the E0 contact rules."""
    struct_l = "left_base_link"
    struct_r = "right_base_link"
    cubelet = next(iter(CUBELET_NAMES))

    def geom(name: str) -> ET.Element:
        found = root.find(f".//geom[@name='{name}']")
        assert found is not None, name
        return found

    pads = {}
    for side in ("left", "right"):
        for pad in ("clamp_1_pad", "clamp_2_pad"):
            pads[f"{side}_{pad}"] = geom(f"{side}_{pad}")
    for name, pad in pads.items():
        if name.startswith("left"):
            assert int(pad.get("contype")) == CONT_LEFT_FINGER
            assert int(pad.get("conaffinity")) == CONT_RIGHT_ARM | CONT_CUBE | CONT_WORLD
        else:
            assert int(pad.get("contype")) == CONT_RIGHT_FINGER
            assert int(pad.get("conaffinity")) == CONT_LEFT_ARM | CONT_CUBE | CONT_WORLD
    assert int(geom(struct_l).get("contype")) == CONT_LEFT_ARM
    assert int(geom(struct_r).get("contype")) == CONT_RIGHT_ARM
    # cubelets: grasping condim, collide with arms/world but not with each other
    cubelet_geom = geom(logic.geom_name(cubelet))
    assert int(cubelet_geom.get("contype")) == CONT_CUBE
    assert int(cubelet_geom.get("condim")) == CFG.cubelet_condim
    assert int(cubelet_geom.get("conaffinity")) == (
        CONT_LEFT_ARM | CONT_RIGHT_ARM | CONT_LEFT_FINGER | CONT_RIGHT_FINGER | CONT_WORLD
    )
    assert CONT_CUBE & int(cubelet_geom.get("conaffinity")) == 0
    assert int(geom(struct_l).get("conaffinity")) & CONT_LEFT_ARM == 0
    assert int(geom(struct_r).get("conaffinity")) & CONT_RIGHT_ARM == 0
    assert int(geom("table").get("contype")) == CONT_WORLD


def test_meshdir_and_texture_dirs(root) -> None:
    compiler = root.find("compiler")
    assert compiler.get("angle") == "radian"
    assert compiler.get("meshdir") == "../../../assets/so101_parallel_gripper"
    assert compiler.get("texturedir") == "../../../assets/rubik2"
    base = ASSETS
    assert (base / compiler.get("meshdir") / "meshes" / "collision" / "base_link.stl").exists()
    assert (base / compiler.get("meshdir") / "meshes" / "visual" / "link5_1.stl").exists()
    assert (base / compiler.get("texturedir") / "sticker.png").exists()


def test_visual_mesh_assets_are_declared(root) -> None:
    asset = root.find("asset")
    meshes = {mesh.get("name") for mesh in asset.iter("mesh")}
    for link in VISUAL_LINKS:
        assert f"visual_{link}" in meshes
    for mesh in asset.iter("mesh"):
        if mesh.get("name", "").startswith("visual_"):
            assert mesh.get("file") == f"meshes/visual/{mesh.get('name').split('_', 1)[1]}.stl"
            assert mesh.get("scale") == "0.001 0.001 0.001"


def test_actuator_inventory(root) -> None:
    actuators = root.findall("actuator/position")
    # 6 per arm + the cube's layer servo
    assert len(actuators) == 13
    names = {a.get("name") for a in actuators}
    assert "layer_servo" in names
    assert len([n for n in names if n.startswith("left_")]) == 6
    assert len([n for n in names if n.startswith("right_")]) == 6


def test_sites_of_both_arms_are_on_the_wrist(root) -> None:
    for side in ("left", "right"):
        site = root.find(f".//site[@name='{side}_ee']")
        assert site is not None
        pos = _floats(site.get("pos"))
        # the pad-frame midpoint in link5 coordinates (hand built geometry)
        assert pos[0] == pytest.approx(0.000438, abs=1e-6)
        assert pos[1] == pytest.approx(-0.119373, abs=1e-6)


def test_all_clamp_geoms_are_finger_class(root) -> None:
    """Every clamp-link COLLISION geom is finger-classed with pad friction.

    Regression: a stale committed asset shipped extra mesh geoms of the clamp
    links classified as arm structure with default friction — they, not the
    tuned pad boxes, were the geoms that actually touched the cube. The
    render-only `*_visual_clamp_*` geoms (group 2, contype 0) are excluded.
    """
    count = 0
    for geom in root.iter("geom"):
        name = geom.get("name") or ""
        if "clamp" not in name or "_visual_" in name:
            continue
        side = name.split("_", 1)[0]
        contype = CONT_LEFT_FINGER if side == "left" else CONT_RIGHT_FINGER
        assert int(geom.get("contype")) == contype, name
        assert float(geom.get("friction").split()[0]) == pytest.approx(CFG.finger_friction), name
        assert _floats(geom.get("solref")) == _floats(
            str(CFG.finger_solref)[1:-1].replace(", ", " ")
        ), name
        assert _floats(geom.get("solimp")) == _floats(
            str(CFG.finger_solimp)[1:-1].replace(", ", " ")
        ), name
        count += 1
    assert count >= 8  # pad + finger boxes per jaw, both arms
