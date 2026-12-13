"""Scene2 MJCF assembly: two SO-101 arms + the 2x2 bicube on a table (pure XML).

This module builds the committed scene asset `assets/scene2.xml`. It has NO
mujoco import: the arm conversion URDF -> MJCF is done once by
`scripts/experiments/bicube/build_scene2.py` (via `mujoco.MjSpec`, which
honours the URDF mimic tag by emitting a `joint` equality), and this module
transforms that intermediate MJCF text into the final scene:

- the arm fragment is renamed with a side prefix (`left_`/`right_`), wrapped in
  a fixed mount body, given an EE site on `link5_1`, position servos on the
  5 arm joints + the `right_clamp` prismatic joint, and the contact-map
  classes from `scene_config`;
- the URDF `<visual>` meshes (dropped by `mujoco.MjSpec` 4.0.1) are re-attached
  from the original URDF by `parse_urdf_visuals` as render-only geoms: one
  `{side}_visual_{link}` mesh geom per link on group 2 (visible by default),
  tinted per link (`_LINK_RGBA`: green family for the holder, blue for the
  receiver, bright jaws, distinct shades per link),
  `contype=conaffinity=0`, so they never enter the contact map. The collision
  geoms stay in the model but move to group 3 (hidden by MuJoCo's default
  `geomgroup=[1,1,1,0,0,0]`), so a viewer/render shows the real hand instead of
  the hulls while physics is unchanged;
- the cube fragment is extracted from the committed `cube2_separate.xml`
  (bodies + welds + layer servo), with cubelet contact classes upgraded from
  the frictionless G1 probe values to grasping values, and weld strength
  taken from `Scene2Config` (the cube asset files themselves stay untouched);
- the stand the cube sits on (a box in the middle of the tabletop, top at
  `Scene2Config.stand_top_z`) is added as a static world geom.

Contact map (contype/conaffinity bits, see `scene_config`): cubelets do not
collide with each other; arm geoms never collide with their own arm; fingers
collide with the cube, the table/stand and the other arm's structure.
"""

from __future__ import annotations

import copy
import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_LEFT_FINGER,
    CONT_RIGHT_ARM,
    CONT_RIGHT_FINGER,
    CONT_WORLD,
    EE_SITE_POS,
    SIDES,
    Scene2Config,
)

SCENE_MODEL_NAME = "bicube2_scene2"
SCENE_FILENAME = "scene2.xml"

# Relative to callosum/experiments/bicube/assets/ (where scene2.xml lives).
ARM_MESHDIR = "../../../assets/so101_parallel_gripper"
CUBE_TEXTUREDIR = "../../../assets/rubik2"
# Upstream STLs are in millimetres (the URDF sets this scale on every mesh).
URDF_MESH_SCALE = "0.001 0.001 0.001"
# The URDF root link, whose collision geom `MjSpec` puts directly in worldbody
# (there is no body element for it; our mount body is its frame).
ROOT_LINK = "base_link"

# URDF link -> (visual mesh file relative to the asset root, visual xyz in the
# link frame), see `parse_urdf_visuals`.
VisualMap = dict[str, tuple[str, tuple[float, float, float]]]

# URDF collision-mesh geoms arrive unnamed; they are identified by their mesh.
_FINGER_GEOMS = frozenset({"clamp_1_pad", "clamp_1_finger", "clamp_2_pad", "clamp_2_finger"})
_ARM_JOINTS = (
    "base_link_to_link1",
    "link1_to_link2",
    "link2_to_link3",
    "link3_to_link4",
    "link4_to_link5",
    "right_clamp",
)

# Contact-map assignment per side: (struct contype, struct conaffinity,
# finger contype, finger conaffinity, rgba tint).
_SIDE_CONTACT: dict[str, tuple[int, int, int, int, str]] = {
    "left": (
        CONT_LEFT_ARM,
        CONT_RIGHT_ARM | CONT_RIGHT_FINGER | CONT_CUBE | CONT_WORLD,
        CONT_LEFT_FINGER,
        CONT_RIGHT_ARM | CONT_CUBE | CONT_WORLD,
        "0.55 0.75 0.55 1",
    ),
    "right": (
        CONT_RIGHT_ARM,
        CONT_LEFT_ARM | CONT_LEFT_FINGER | CONT_CUBE | CONT_WORLD,
        CONT_RIGHT_FINGER,
        CONT_LEFT_ARM | CONT_CUBE | CONT_WORLD,
        "0.55 0.65 0.85 1",
    ),
}


# Render colour scheme (visual geoms only, physics untouched): each arm gets
# its own hue family and every link a distinct shade so the parts read apart in
# the demo; the two clamp fingers get a bright accent that marks the gripper.
_LINK_RGBA: dict[str, dict[str, str]] = {
    "left": {  # holder: green family, yellow-green jaws
        "base_link": "0.09 0.23 0.13 1",
        "link1_1": "0.17 0.48 0.26 1",
        "link2_1": "0.31 0.66 0.37 1",
        "link3_1": "0.14 0.40 0.22 1",
        "link4_1": "0.38 0.74 0.45 1",
        "link5_1": "0.13 0.47 0.33 1",
        "clamp_1": "0.80 0.92 0.24 1",
        "clamp_2": "0.58 0.76 0.16 1",
    },
    "right": {  # receiver: blue family, cyan jaws
        "base_link": "0.10 0.13 0.28 1",
        "link1_1": "0.20 0.30 0.62 1",
        "link2_1": "0.34 0.47 0.82 1",
        "link3_1": "0.15 0.23 0.50 1",
        "link4_1": "0.42 0.57 0.88 1",
        "link5_1": "0.16 0.33 0.66 1",
        "clamp_1": "0.20 0.80 0.92 1",
        "clamp_2": "0.16 0.62 0.78 1",
    },
}
_TABLE_RGBA = "0.33 0.30 0.27 1"  # warm mid tabletop
_STAND_RGBA = "0.58 0.61 0.66 1"  # mid steel cube stand


def default_scene_path() -> pathlib.Path:
    """Path of the committed scene MJCF."""
    return pathlib.Path(__file__).resolve().parent / "assets" / SCENE_FILENAME


def default_urdf_path() -> pathlib.Path:
    """Path of the vendored SO-101 URDF (the source of the render-only visuals)."""
    return (
        pathlib.Path(__file__).resolve().parents[2]
        / "assets"
        / "so101_parallel_gripper"
        / "so101_parallel_gripper.urdf"
    )


def parse_urdf_visuals(urdf_path: pathlib.Path | str) -> VisualMap:
    """Collect the per-link `<visual>` meshes from the URDF (pure `xml.etree`).

    `mujoco.MjSpec.from_file` imports only the collision geometry of a URDF
    (MuJoCo 4.0.1 drops every `<visual>` element), so the render meshes of the
    real hand have to be re-attached by hand. Returns, for every link that has
    a visual mesh, `{link: (mesh filename, (x, y, z) visual origin)}`; the mesh
    filename is kept exactly as the URDF writes it (relative to the asset root,
    which is the scene's `meshdir`).

    The upstream visual origins are pure translations (rpy == 0); a non-zero
    rotation raises instead of silently placing the mesh wrongly.
    """
    root = ET.parse(urdf_path).getroot()
    visuals: VisualMap = {}
    for link in root.iter("link"):
        name = link.get("name")
        visual = link.find("visual")
        if not name or visual is None:
            continue
        mesh = visual.find("geometry/mesh")
        if mesh is None:
            raise ValueError(f"URDF link {name!r} has a visual without a mesh")
        filename = mesh.get("filename")
        if not filename:
            raise ValueError(f"URDF visual mesh of link {name!r} has no filename")
        origin = visual.find("origin")
        xyz = (0.0, 0.0, 0.0)
        rpy = (0.0, 0.0, 0.0)
        if origin is not None:
            xyz = tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
            rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
        if len(xyz) != 3 or len(rpy) != 3:
            raise ValueError(f"URDF visual origin of link {name!r} is not 3-3")
        if any(rpy):
            raise ValueError(
                f"URDF visual origin of link {name!r} has a rotation {rpy}; only "
                "translation-only visual origins are supported"
            )
        visuals[name] = (filename, xyz)
    return visuals


def _fmt(value: float) -> str:
    """Compact deterministic float formatting for XML attributes."""
    return f"{value:.9g}"


def _fmt_seq(values: np.ndarray | tuple[float, ...] | list[float]) -> str:
    return " ".join(_fmt(float(v)) for v in values)


def _set_pos_quat(
    el: ET.Element, pos: tuple[float, float, float], quat: tuple[float, ...] | np.ndarray
) -> None:
    el.set("pos", _fmt_seq(pos))
    el.set("quat", _fmt_seq(quat))


def _mat_to_quat(m: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix (columns = site axes) to a (w, x, y, z) quaternion."""
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        )
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return (
            (m[2, 1] - m[1, 2]) / s,
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
        )
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return (
            (m[0, 2] - m[2, 0]) / s,
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
        )
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return (
        (m[1, 0] - m[0, 1]) / s,
        (m[0, 2] + m[2, 0]) / s,
        (m[1, 2] + m[2, 1]) / s,
        0.25 * s,
    )


def grasp_quat_world(side: str, yaw_rad: float, tilt_rad: float, azimuth_rad: float) -> np.ndarray:
    """World-frame EE orientation for grasping a cube yawed by ``yaw_rad``.

    ``azimuth_rad`` is the world yaw of the arm's base position from the cube
    centre: the site leans toward the arm's own base (its +y axis picks up
    ``cos(tilt)`` along the base direction and ``sin(tilt)`` up), while the
    jaw closing axis stays horizontal, perpendicular to the base direction.
    ``tilt_rad`` is the hand pitch about that jaw axis (fingers descend at
    this angle); pass ``cfg.grasp_tilt_rad`` / ``cfg.tilt_for(side)`` and
    ``cfg.azimuth_rad(side)`` so the oracle and the probes agree.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    base_dir = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0])
    x_site = np.array(
        [math.cos(azimuth_rad - math.pi / 2.0), math.sin(azimuth_rad - math.pi / 2.0), 0.0]
    )
    y_site = math.cos(tilt_rad) * base_dir + np.array([0.0, 0.0, math.sin(tilt_rad)])
    z_site = np.cross(x_site, y_site)
    quat = np.asarray(_mat_to_quat(np.column_stack([x_site, y_site, z_site])), dtype=float)
    return logic.quat_multiply(logic.quat_about_axis("z", yaw_rad), quat)


def _transform_arm(
    urdf_mjcf: ET.Element, cfg: Scene2Config, side: str, visuals: VisualMap
) -> dict[str, list[ET.Element]]:
    """Turn the imported URDF MJCF into one prefixed, mounted arm fragment.

    `visuals` is the `parse_urdf_visuals` map of the same URDF: one render-only
    mesh geom (group 2, `contype=conaffinity=0`) is added to every link body,
    while the imported collision geoms are moved to group 3 (hidden).

    Returns the mount body element plus the shared mesh assets (collision and
    visual), position actuators and the gripper-couple equality (all to be
    merged into the scene document). The input element is not mutated.
    """
    urdf_mjcf = copy.deepcopy(urdf_mjcf)
    struct_contype, struct_conaffinity, finger_contype, finger_conaffinity, tint = _SIDE_CONTACT[
        side
    ]
    prefix = f"{side}_"
    mount = ET.Element("body", {"name": "base_link", "pos": "0 0 0", "quat": "1 0 0 0"})

    src_world = urdf_mjcf.find("worldbody")
    if src_world is None:
        raise ValueError("URDF MJCF has no worldbody")
    for child in list(src_world):
        mount.append(child)  # base geom + the link1_1 body tree

    # Rename + classify every element of the fragment.
    for body in mount.iter("body"):
        name = body.get("name")
        if name:
            body.set("name", prefix + name)
    for joint in mount.iter("joint"):
        name = joint.get("name")
        if name:
            joint.set("name", prefix + name)
        joint.set("armature", _fmt(cfg.joint_armature))
        joint.set("damping", _fmt(cfg.joint_damping))
        joint.set("frictionloss", _fmt(cfg.joint_frictionloss))
        joint.set("actuatorfrcrange", _fmt_seq(np.asarray(cfg.arm_forcerange)))
    for geom in mount.iter("geom"):
        name = geom.get("name")
        mesh = geom.get("mesh")
        if name:
            geom.set("name", prefix + name)
            is_finger = name in _FINGER_GEOMS
        elif mesh:
            geom.set("name", prefix + mesh)  # unnamed collision mesh -> mesh name
            # The unnamed collision meshes of the clamp links are the finger
            # hulls — they, not the small pad boxes, are what actually touches
            # the cube, so they must carry the finger contact class/friction.
            is_finger = "clamp" in mesh
        else:
            raise ValueError(f"unidentified geom in arm fragment: {ET.tostring(geom)!r}")
        geom.set("contype", str(finger_contype if is_finger else struct_contype))
        geom.set("conaffinity", str(finger_conaffinity if is_finger else struct_conaffinity))
        # The imported geoms are the collision hulls; the real hand is rendered
        # from the full-resolution visual meshes below. Group 3 is hidden by
        # MuJoCo's default geomgroup, group 2 (visuals) stays visible.
        geom.set("group", "3")
        geom.set("rgba", tint)
        if is_finger:
            if name.endswith("pad"):
                # widen the pad along the face (the box's z half-size): a wider
                # pad tolerates cube drift on the edge-strip grip (see
                # scene_config.pad_face_half). The pad height stays stock:
                # taller pads reach the tabletop at band -12 and jam the jaws.
                size = [float(v) for v in geom.get("size").split()]
                size[2] = cfg.pad_face_half
                geom.set("size", " ".join(f"{v:g}" for v in size))
            geom.set("friction", f"{_fmt(cfg.finger_friction)} 0.005 0.0001")
            # Contact stiffness: MuJoCo averages solref across the contact
            # pair, so the finger geoms must be stiff themselves or they
            # drag the pad-cubelet contact down to the soft compiler default
            # (see scene_config.finger_solref).
            geom.set("solref", _fmt_seq(np.asarray(cfg.finger_solref)))
            geom.set("solimp", _fmt_seq(np.asarray(cfg.finger_solimp)))

    # Render-only visuals: the URDF <visual> meshes that MjSpec drops, attached
    # to the same link bodies as the collision geoms. Group 2 is visible by
    # default; contype/conaffinity 0 keeps them out of the contact map.
    visual_meshes: list[ET.Element] = []
    for link, (mesh_file, xyz) in visuals.items():
        body = mount.find(f".//body[@name='{prefix}{link}']")
        if body is None and link == ROOT_LINK:
            # MjSpec emits the root link's geom directly in worldbody (no body
            # element); our mount body is exactly the root link frame.
            body = mount
        if body is None:
            raise ValueError(f"arm fragment has no body for visual link {prefix}{link}")
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{prefix}visual_{link}",
                "type": "mesh",
                "mesh": f"visual_{link}",
                "pos": _fmt_seq(xyz),
                "group": "2",
                "contype": "0",
                "conaffinity": "0",
                "rgba": _LINK_RGBA[side].get(link, tint),
            },
        )
        visual_meshes.append(
            ET.Element(
                "mesh",
                {"name": f"visual_{link}", "file": mesh_file, "scale": URDF_MESH_SCALE},
            )
        )

    # EE site on the wrist (link5_1): the TCP whose pose the oracle commands.
    wrist = mount.find(f".//body[@name='{prefix}link5_1']")
    if wrist is None:
        raise ValueError("arm fragment has no link5_1 body")
    ET.SubElement(
        wrist,
        "site",
        {
            "name": f"{prefix}ee",
            "pos": _fmt_seq(EE_SITE_POS),
            "quat": "1 0 0 0",
            "size": "0.005",
            "rgba": "0 1 0 0.5",
        },
    )

    # Position servos: 5 arm joints + the primary gripper joint.
    actuators: list[ET.Element] = []
    for joint_name in _ARM_JOINTS:
        joint = mount.find(f".//joint[@name='{prefix}{joint_name}']")
        if joint is None:
            raise ValueError(f"arm fragment has no joint {prefix}{joint_name}")
        gripper = joint_name == "right_clamp"
        actuators.append(
            ET.Element(
                "position",
                {
                    "name": f"{prefix}{joint_name}",
                    "joint": f"{prefix}{joint_name}",
                    "kp": _fmt(cfg.gripper_kp if gripper else cfg.arm_kp),
                    "kv": _fmt(cfg.gripper_kv if gripper else cfg.arm_kv),
                    "forcerange": _fmt_seq(
                        np.asarray(
                            (
                                cfg.gripper_forcerange
                                if side == "left"
                                else cfg.receiver_gripper_forcerange
                            )
                            if gripper
                            else cfg.arm_forcerange
                        )
                    ),
                    "ctrlrange": joint.get("range", ""),
                },
            )
        )

    equalities: list[ET.Element] = []
    for eq in urdf_mjcf.iter("equality"):
        for child in list(eq):
            child.set("name", prefix + child.get("name", "couple"))
            # Stiff jaw couple: the mimic equality must not lag under squeeze
            # load (default solref is the soft 0.02 s compiler default).
            child.set("solref", _fmt_seq(np.asarray(cfg.couple_solref)))
            # Remap element references onto the prefixed names.
            for ref in ("joint1", "joint2", "body1", "body2"):
                if child.get(ref):
                    child.set(ref, prefix + child.get(ref))
            equalities.append(child)

    meshes = [copy.deepcopy(m) for asset_el in urdf_mjcf.findall("asset") for m in asset_el]
    return {
        "body": mount,
        "meshes": meshes,
        "visual_meshes": visual_meshes,
        "actuators": actuators,
        "equalities": equalities,
    }


def _extract_cube(cfg: Scene2Config) -> dict[str, list[ET.Element]]:
    """Extract the cube fragment from the committed `separate` MJCF.

    Contact classes are upgraded for grasping (condim 1 -> 3, contype/conaffinity
    per the scene map) and weld strength comes from `Scene2Config`.
    """
    path = pathlib.Path(__file__).resolve().parent / "assets" / "cube2_separate.xml"
    root = ET.parse(path).getroot()
    cubelet_geoms = {logic.geom_name(n) for n in logic.cubelet_names()}

    assets = [
        el
        for el in root.find("asset")
        if not (el.tag == "texture" and el.get("type") == "skybox")  # scene's own backdrop
    ]
    world = [el for el in root.find("worldbody") if el.tag != "light"]  # scene's own lights
    for geom in root.iter("geom"):
        if geom.get("name") in cubelet_geoms:
            geom.set("contype", str(CONT_CUBE))
            geom.set(
                "conaffinity",
                str(
                    CONT_LEFT_ARM
                    | CONT_RIGHT_ARM
                    | CONT_LEFT_FINGER
                    | CONT_RIGHT_FINGER
                    | CONT_WORLD
                ),
            )
            geom.set("condim", str(cfg.cubelet_condim))
            geom.set("friction", f"{_fmt(cfg.cubelet_friction)} 0.005 0.0001")
            # MuJoCo's soft contact scales stiffness with the constraint's
            # effective mass: the light gripper jaws get k ~ 100 N/m at the
            # default solref, so a full close presses with ~0.1 N and the cube
            # slips out of the fingers. A short time constant makes the
            # pad-cubelet contact stiff enough to carry the squeeze.
            geom.set("solref", _fmt_seq(np.asarray(cfg.cubelet_solref)))
            geom.set("solimp", _fmt_seq(np.asarray(cfg.cubelet_solimp)))

    equalities = []
    for eq in root.find("equality"):
        eq.set("solref", _fmt_seq(np.asarray(cfg.weld_solref)))
        eq.set("solimp", _fmt_seq(np.asarray(cfg.weld_solimp)))
        equalities.append(eq)
    return {
        "assets": assets,
        "world": world,
        "equalities": equalities,
        "actuators": list(root.find("actuator")),
    }


def build_scene_xml(
    cfg: Scene2Config,
    urdf_mjcf: str | ET.Element,
    urdf_path: pathlib.Path | str | None = None,
) -> str:
    """Assemble the full scene MJCF text from an imported-URDF MJCF document.

    ``urdf_mjcf`` is the MuJoCo-format conversion of the SO-101 URDF (produced
    by ``MjSpec.from_file(...).to_xml()`` in the build script); it may be given
    as text or as a parsed Element.

    ``urdf_path`` is the URDF that was imported; its ``<visual>`` meshes are
    re-attached as render-only geoms (group 2), because MjSpec drops them.
    Defaults to the vendored `default_urdf_path()`.

    Geometry added here (all from `Scene2Config`, so a config override needs a
    regeneration of the committed asset): the cube stand (static box on the
    tabletop, top at `cfg.stand_top_z`) and, per arm, 8 visual mesh geoms.
    Contact map and physics are unaffected by the visual geoms.
    """
    if isinstance(urdf_mjcf, str):
        urdf_mjcf = ET.fromstring(urdf_mjcf)
    if urdf_path is None:
        urdf_path = default_urdf_path()
    visuals = parse_urdf_visuals(urdf_path)
    cube = _extract_cube(cfg)

    root = ET.Element("mujoco", {"model": SCENE_MODEL_NAME})
    ET.SubElement(
        root,
        "compiler",
        {
            "angle": "radian",
            "autolimits": "true",
            "meshdir": ARM_MESHDIR,
            "texturedir": CUBE_TEXTUREDIR,
        },
    )
    ET.SubElement(
        root,
        "option",
        {
            "timestep": _fmt(BiCubeConfig().timestep),
            "integrator": "implicitfast",
            "gravity": f"0 0 {_fmt(-9.81)}",
            # stiff friction constraints: without this the regularized
            # friction creeps and the cube slides out of the jaws under a
            # squeeze far below the Coulomb limit (see scene_config)
            "impratio": _fmt(cfg.solver_impratio),
        },
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual,
        "headlight",
        {"diffuse": "0.6 0.6 0.6", "ambient": "0.3 0.3 0.3", "specular": "0 0 0"},
    )
    ET.SubElement(visual, "global", {"azimuth": "180", "elevation": "-20"})
    ET.SubElement(root, "statistic", {"extent": "0.7", "meansize": "0.03"})

    asset = ET.SubElement(root, "asset")
    for el in cube["assets"]:
        asset.append(el)

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", {"pos": "0 0 0.9", "dir": "0 0 -1", "castshadow": "false"})
    ET.SubElement(
        world, "light", {"pos": "0.5 -0.5 0.7", "dir": "-0.5 0.5 -1", "castshadow": "false"}
    )
    ET.SubElement(
        world,
        "geom",
        {
            "name": "table",
            "type": "box",
            "size": _fmt_seq(np.asarray(cfg.table_half, dtype=float)),
            "pos": f"0 0 {_fmt(cfg.table_half[2])}",
            "rgba": _TABLE_RGBA,
            "contype": str(CONT_WORLD),
            "conaffinity": str(
                CONT_LEFT_ARM | CONT_RIGHT_ARM | CONT_LEFT_FINGER | CONT_RIGHT_FINGER | CONT_CUBE
            ),
        },
    )
    # Cube stand: a static box in the middle of the tabletop that brings the
    # cube centre to the arms' shoulder height (cfg.cube_center_z), so the
    # horizontal side grasp of E0 v2 is reachable. Same contact class as the
    # table (world: arms, fingers and the cube touch it). The E1 base scene
    # drops it (`stand_enabled=False`): the cube lies on the tabletop instead.
    if cfg.stand_enabled:
        ET.SubElement(
            world,
            "geom",
            {
                "name": "stand",
                "type": "box",
                "size": _fmt_seq((cfg.stand_half_xy, cfg.stand_half_xy, cfg.stand_height / 2.0)),
                "pos": f"0 0 {_fmt(cfg.table_top_z + cfg.stand_height / 2.0)}",
                "rgba": _STAND_RGBA,
                "contype": str(CONT_WORLD),
                "conaffinity": str(
                    CONT_LEFT_ARM
                    | CONT_RIGHT_ARM
                    | CONT_LEFT_FINGER
                    | CONT_RIGHT_FINGER
                    | CONT_CUBE
                ),
            },
        )

    # Arms: each base sits at its approach azimuth from the cube centre with
    # the mount yawed so the arm faces the centre (mount yaw = azimuth - 90
    # deg: the arm's forward direction at yaw 0 is -y, i.e. azimuth 270 deg).
    # Both bolted to the tabletop (fixed mount bodies).
    equality = ET.SubElement(root, "equality")
    actuator = ET.SubElement(root, "actuator")
    for side in SIDES:
        fragment = _transform_arm(urdf_mjcf, cfg, side, visuals)
        body = fragment["body"]
        body.set("name", f"{side}_base_link")
        alpha = cfg.azimuth_rad(side)
        mount_yaw = alpha - math.pi / 2.0
        _set_pos_quat(
            body,
            (
                cfg.arm_dist * math.cos(alpha),
                cfg.arm_dist * math.sin(alpha),
                cfg.arm_base_z,
            ),
            (
                math.cos(mount_yaw / 2.0),
                0.0,
                0.0,
                math.sin(mount_yaw / 2.0),
            ),
        )
        world.append(body)
        if side == "left":
            # collision and visual meshes are shared by both arms, add once
            for mesh in fragment["meshes"]:
                asset.append(mesh)
            for mesh in fragment["visual_meshes"]:
                asset.append(mesh)
        for eq in fragment["equalities"]:
            equality.append(eq)
        for act in fragment["actuators"]:
            actuator.append(act)
    for eq in cube["equalities"]:
        equality.append(eq)
    for act in cube["actuators"]:
        actuator.append(act)
    for el in cube["world"]:
        world.append(el)

    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"
