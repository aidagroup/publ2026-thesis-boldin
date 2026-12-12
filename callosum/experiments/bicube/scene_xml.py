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
- the cube fragment is extracted from the committed `cube2_separate.xml`
  (bodies + welds + layer servo), with cubelet contact classes upgraded from
  the frictionless G1 probe values to grasping values, and weld strength
  taken from `Scene2Config` (the cube asset files themselves stay untouched).

Contact map (contype/conaffinity bits, see `scene_config`): cubelets do not
collide with each other; arm geoms never collide with their own arm; fingers
collide with the cube, the table and the other arm's structure.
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


def default_scene_path() -> pathlib.Path:
    """Path of the committed scene MJCF."""
    return pathlib.Path(__file__).resolve().parent / "assets" / SCENE_FILENAME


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
    urdf_mjcf: ET.Element, cfg: Scene2Config, side: str
) -> dict[str, list[ET.Element]]:
    """Turn the imported URDF MJCF into one prefixed, mounted arm fragment.

    Returns the mount body element plus the shared mesh assets, position
    actuators and the gripper-couple equality (all to be merged into the scene
    document). The input element is not mutated.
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
                        np.asarray(cfg.gripper_forcerange if gripper else cfg.arm_forcerange)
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
    return {"body": mount, "meshes": meshes, "actuators": actuators, "equalities": equalities}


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


def build_scene_xml(cfg: Scene2Config, urdf_mjcf: str | ET.Element) -> str:
    """Assemble the full scene MJCF text from an imported-URDF MJCF document.

    ``urdf_mjcf`` is the MuJoCo-format conversion of the SO-101 URDF (produced
    by ``MjSpec.from_file(...).to_xml()`` in the build script); it may be given
    as text or as a parsed Element.
    """
    if isinstance(urdf_mjcf, str):
        urdf_mjcf = ET.fromstring(urdf_mjcf)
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
            "rgba": "0.35 0.32 0.30 1",
            "contype": str(CONT_WORLD),
            "conaffinity": str(
                CONT_LEFT_ARM | CONT_RIGHT_ARM | CONT_LEFT_FINGER | CONT_RIGHT_FINGER | CONT_CUBE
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
        fragment = _transform_arm(urdf_mjcf, cfg, side)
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
            for mesh in fragment["meshes"]:  # meshes are shared, add once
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
