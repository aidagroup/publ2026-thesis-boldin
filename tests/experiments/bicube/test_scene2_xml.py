"""Structural tests of the committed two-arm scene MJCF (pure ElementTree)."""

import math
import pathlib
import xml.etree.ElementTree as ET

import pytest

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
from callosum.experiments.bicube import logic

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


def test_two_mounted_arms(root) -> None:
    world = root.find("worldbody")
    arms = {b.get("name"): b for b in world if b.get("name", "").endswith("base_link")}
    assert set(arms) == {"left_base_link", "right_base_link"}
    # adjacent-faces layout: left on -y (azimuth 270), right on +x (azimuth 0)
    left = _floats(arms["left_base_link"].get("pos"))
    right = _floats(arms["right_base_link"].get("pos"))
    cfg_dist = CFG.arm_dist
    assert left[0] == pytest.approx(0.0, abs=1e-9)
    assert left[1] == pytest.approx(-cfg_dist)
    assert right[0] == pytest.approx(cfg_dist)
    assert right[1] == pytest.approx(0.0, abs=1e-9)
    assert left[2] == right[2] == pytest.approx(CFG.arm_base_z)
    # mount yaw = azimuth - 90 deg: left faces +y (yaw pi), right faces -x
    # (yaw -pi/2)
    left_q = _floats(arms["left_base_link"].get("quat"))
    right_q = _floats(arms["right_base_link"].get("quat"))
    assert left_q == pytest.approx([math.cos(math.pi / 2), 0.0, 0.0, math.sin(math.pi / 2)])
    assert right_q == pytest.approx([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)])


def test_both_arms_have_ee_sites_and_full_servos(root) -> None:
    for side in ("left", "right"):
        wrist = root.find(f".//body[@name='{side}_link5_1']")
        assert wrist is not None
        site = wrist.find(f"site[@name='{side}_ee']")
        assert site is not None
        for jn in (
            "base_link_to_link1",
            "link1_to_link2",
            "link2_to_link3",
            "link3_to_link4",
            "link4_to_link5",
            "right_clamp",
        ):
            act = root.find(f"actuator/position[@name='{side}_{jn}']")
            assert act is not None, f"missing servo {side}_{jn}"
            kp = float(act.get("kp"))
            lo, hi = _floats(act.get("forcerange"))
            assert kp > 0 and lo < 0 < hi


def test_gripper_couple_equalities(root) -> None:
    for side in ("left", "right"):
        eq = root.find(f"equality/joint[@name='{side}_couple']")
        assert eq is not None
        assert eq.get("joint1") == f"{side}_left_clamp"
        assert eq.get("joint2") == f"{side}_right_clamp"
        assert _floats(eq.get("polycoef"))[1] == -1.0  # left = -right
        # stiff couple: the soft compiler default lets the slave jaw lag the
        # master under squeeze load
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
    for w in welds:
        assert w.get("solref") is not None
        assert _floats(w.get("solref")) == _floats(str(CFG.weld_solref)[1:-1].replace(", ", " "))


def test_collision_map(root) -> None:
    """contype/conaffinity implement the E0 contact rules."""
    struct_l = "left_base_link"
    struct_r = "right_base_link"
    cubelet = next(iter(CUBELET_NAMES))

    def geom(name: str) -> ET.Element:
        g = root.find(f".//geom[@name='{name}']")
        assert g is not None, name
        return g

    # fingers: own-arm pairs and cubelet pairs excluded, world + other arm + cube on
    pads = {}
    for side in ("left", "right"):
        for pad in ("clamp_1_pad", "clamp_2_pad"):
            pads[f"{side}_{pad}"] = geom(f"{side}_{pad}")
    for name, g in pads.items():
        if name.startswith("left"):
            assert int(g.get("contype")) == CONT_LEFT_FINGER
            assert int(g.get("conaffinity")) == CONT_RIGHT_ARM | CONT_CUBE | CONT_WORLD
        else:
            assert int(g.get("contype")) == CONT_RIGHT_FINGER
            assert int(g.get("conaffinity")) == CONT_LEFT_ARM | CONT_CUBE | CONT_WORLD
    # arm structure
    assert int(geom(struct_l).get("contype")) == CONT_LEFT_ARM
    assert int(geom(struct_r).get("contype")) == CONT_RIGHT_ARM
    # cubelets: condim upgraded to 3, collide with arms/world but not each other
    g = geom(logic.geom_name(cubelet))
    assert int(g.get("contype")) == CONT_CUBE
    assert int(g.get("condim")) == CFG.cubelet_condim
    assert int(g.get("conaffinity")) == (
        CONT_LEFT_ARM | CONT_RIGHT_ARM | CONT_LEFT_FINGER | CONT_RIGHT_FINGER | CONT_WORLD
    )
    # sanity: cube-cube and same-arm pairs must be excluded by construction
    assert CONT_CUBE & int(g.get("conaffinity")) == 0
    assert int(geom(struct_l).get("conaffinity")) & CONT_LEFT_ARM == 0
    assert int(geom(struct_r).get("conaffinity")) & CONT_RIGHT_ARM == 0
    # table collides with everything movable
    t = geom("table")
    assert int(t.get("contype")) == CONT_WORLD


def test_meshdir_and_texture_dirs(root) -> None:
    compiler = root.find("compiler")
    assert compiler.get("angle") == "radian"
    assert compiler.get("meshdir") == "../../../assets/so101_parallel_gripper"
    assert compiler.get("texturedir") == "../../../assets/rubik2"
    base = ASSETS
    assert (base / compiler.get("meshdir") / "meshes" / "collision" / "base_link.stl").exists()
    assert (base / compiler.get("texturedir") / "sticker.png").exists()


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
        pos = _floats(site.get("pos"))
        # the pad-frame midpoint in link5 coordinates (hand built geometry)
        assert pos[0] == pytest.approx(0.000438, abs=1e-6)
        assert pos[1] == pytest.approx(-0.119373, abs=1e-6)


def test_all_clamp_geoms_are_finger_class(root) -> None:
    """Every clamp-link collision geom is finger-classed with pad friction.

    Regression: a stale committed asset shipped extra mesh geoms of the clamp
    links classified as arm structure with default friction — they, not the
    tuned pad boxes, were the geoms that actually touched the cube.
    """
    count = 0
    for g in root.iter("geom"):
        name = g.get("name") or ""
        if "clamp" not in name:
            continue
        side, _ = name.split("_", 1)
        contype = CONT_LEFT_FINGER if side == "left" else CONT_RIGHT_FINGER
        assert int(g.get("contype")) == contype, name
        assert float(g.get("friction").split()[0]) == pytest.approx(CFG.finger_friction), name
        # stiff finger-cubelet contact: MuJoCo averages solref across the
        # pair, so soft finger geoms would collapse the squeeze press
        assert _floats(g.get("solref")) == _floats(
            str(CFG.finger_solref)[1:-1].replace(", ", " ")
        ), name
        assert _floats(g.get("solimp")) == _floats(
            str(CFG.finger_solimp)[1:-1].replace(", ", " ")
        ), name
        count += 1
    assert count >= 8  # pad + finger boxes per jaw, both arms
