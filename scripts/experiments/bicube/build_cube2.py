"""Generate the MJCF of the 2x2 bicube for the `separate` or `halves` layout.

Cubelet geometry and the UV sticker-atlas mapping are ported from
kevinzakka/mujoco_cube (Apache-2.0, see `callosum/assets/rubik2/README.md`);
only the vertex hull triangulation is vendored as data
(`callosum/assets/rubik2/cubelet_hull.json`), everything else is generated.

Usage (one-off CPU env with mujoco, from the repo root):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" \
        env PYTHONPATH=. python scripts/experiments/bicube/build_cube2.py \
        --layout separate --out callosum/experiments/bicube/assets/cube2_separate.xml

The script validates the result with mujoco when it is importable and only
prints a warning otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.logic import (
    DIR2COLOR,
    LAYER_FRAME,
    LAYER_HINGE,
    LAYER_SERVO,
    ROOT_BODY,
    cubelet_names,
    cubelet_signs,
    geom_name,
    layer_weld_name,
    nominal_positions,
    root_weld_name,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HULL_JSON = REPO_ROOT / "callosum" / "assets" / "rubik2" / "cubelet_hull.json"
DEFAULT_OUT_DIR = REPO_ROOT / "callosum" / "experiments" / "bicube" / "assets"
# Relative to the generated XML location (callosum/experiments/bicube/assets/).
TEXTUREDIR = "../../../assets/rubik2"

# Must match the committed sticker.png atlas (upstream build_textures.py).
SWATCH_ORDER: tuple[str, ...] = ("black", "white", "yellow", "red", "orange", "blue", "green")

# Cubelet chamfer length in mesh units (see callosum/assets/rubik2/README.md);
# the sticker faces are inset from the cubelet corners by this amount.
CHAMFER = 0.001425
# UV inset (swatch fractions) to avoid bilinear bleed at seams.
_UV_PAD = 0.01
_DIR2AXIS = {"pX": (0, 1), "nX": (0, -1), "pY": (1, 1), "nY": (1, -1), "pZ": (2, 1), "nZ": (2, -1)}


def _fmt(value: float) -> str:
    """Compact deterministic float formatting for XML attributes."""
    return f"{value:.9g}"


def _fmt_seq(values: np.ndarray) -> str:
    return " ".join(_fmt(float(v)) for v in values)


def _swatch_uv(name: str, tu: float, tv: float) -> tuple[float, float]:
    """Map an in-swatch coordinate (tu, tv) in [0, 1]^2 to atlas UV."""
    i = SWATCH_ORDER.index(name)
    u = (i + _UV_PAD + tu * (1.0 - 2.0 * _UV_PAD)) / len(SWATCH_ORDER)
    v = _UV_PAD + tv * (1.0 - 2.0 * _UV_PAD)
    return u, v


def _classify(
    normal: np.ndarray, centroid: np.ndarray, sticker_ext: float
) -> tuple[int, int] | None:
    """Return (axis, sign) if the triangle lies on a square sticker face, else None."""
    axis = int(np.argmax(np.abs(normal)))
    on_axis = abs(abs(normal[axis]) - 1.0) < 1e-6
    on_face = abs(abs(centroid[axis]) - sticker_ext) < 1e-6
    if on_axis and on_face:
        return axis, int(np.sign(normal[axis]))
    return None


def _cubelet_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
    signs: tuple[int, int, int],
    sticker_ext: float,
    sticker_half: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unindexed per-cubelet arrays (vertices, texcoords, faces), following upstream.

    Each triangle gets its own three vertex copies so that shared hull corners can
    carry different UVs for their sticker triangle and their black bevel triangles
    (the upstream generator does the same).
    """
    dirs = sorted(
        (
            "pX" if signs[0] > 0 else "nX",
            "pY" if signs[1] > 0 else "nY",
            "pZ" if signs[2] > 0 else "nZ",
        )
    )
    face_color = {_DIR2AXIS[d]: DIR2COLOR[d] for d in dirs}
    verts_out: list[np.ndarray] = []
    uv_out: list[tuple[float, float]] = []
    faces_out: list[tuple[int, int, int]] = []
    for tri in faces:
        a, b, c = (vertices[j] for j in tri)
        normal = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(normal))
        centroid = (a + b + c) / 3.0
        face = _classify(normal / norm, centroid, sticker_ext) if norm > 1e-12 else None
        color = face_color.get(face, "black") if face is not None else "black"
        base = len(verts_out)
        for j in tri:
            verts_out.append(vertices[j])
            if color == "black":
                uv_out.append(_swatch_uv("black", 0.5, 0.5))
            else:
                axis = face[0]  # type: ignore[index]
                u_ax, v_ax = (ax for ax in range(3) if ax != axis)
                tu = (vertices[j][u_ax] + sticker_half) / (2.0 * sticker_half)
                tv = (vertices[j][v_ax] + sticker_half) / (2.0 * sticker_half)
                uv_out.append(_swatch_uv(color, tu, tv))
        faces_out.append((base, base + 1, base + 2))
    return np.asarray(verts_out), np.asarray(uv_out), np.asarray(faces_out, dtype=int)


def _load_mesh_data(cfg: BiCubeConfig) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-cubelet (vertices, texcoords, faces) arrays, scaled to the pitch."""
    raw = json.loads(HULL_JSON.read_text())
    vertices = np.asarray(raw["vertices"], dtype=float)
    faces = np.asarray(raw["faces"], dtype=int)
    # The vendored hull is in mesh units: its half edge must equal
    # `cubelet_edge / 2` exactly, or the UV classification below breaks.
    sticker_ext = cfg.cubelet_edge / 2.0
    sticker_half = sticker_ext - CHAMFER
    max_abs = float(np.abs(vertices).max())
    if abs(max_abs - sticker_ext) > 1e-9:
        raise ValueError(
            f"vendored mesh half-edge {max_abs:.6g} != cubelet_edge/2 {sticker_ext:.6g} "
            "(stale callosum/assets/rubik2/cubelet_hull.json?)"
        )
    # Safety: keep every face pointing outward (the hull is convex and centred at ~0).
    oriented = []
    for tri in faces:
        a, b, c = (vertices[j] for j in tri)
        if float(np.dot(np.cross(b - a, c - a), (a + b + c) / 3.0)) < 0.0:
            tri = np.array([tri[0], tri[2], tri[1]])
        oriented.append(tri)
    faces = np.asarray(oriented, dtype=int)

    scale = cfg.mesh_scale
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in cubelet_names():
        verts, uvs, tris = _cubelet_arrays(
            vertices, faces, cubelet_signs(name), sticker_ext, sticker_half
        )
        out[name] = (verts * scale, uvs, tris)
    return out


def _mesh_assets(mesh_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[str]:
    lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.4 0.6 0.8" rgb2="0.9 0.9 0.9" width="256" height="256"/>',
        '    <texture type="2d" name="sticker" file="sticker.png"/>',
        '    <material name="sticker" texture="sticker" specular="0.5" shininess="0.3"/>',
    ]
    for name, (verts, uvs, faces) in mesh_data.items():
        lines.append(
            f'    <mesh name="{name}" vertex="{_fmt_seq(verts.ravel())}" '
            f'texcoord="{_fmt_seq(uvs.ravel())}" face="{_fmt_seq(faces.ravel())}"/>'
        )
    return lines


def _root_geom_xml(cfg: BiCubeConfig, indent: str) -> str:
    """Invisible mass-carrying geom of the cube root."""
    return (
        f'{indent}<geom name="root_mass" type="sphere" size="{_fmt(cfg.root_geom_size)}" '
        f'mass="{_fmt(cfg.root_mass)}" contype="0" conaffinity="0" group="3" rgba="0.2 0.2 0.2 0"/>'
    )


def _hinge_xml(cfg: BiCubeConfig, indent: str) -> str:
    """Layer hinge: axis +z, range [0, 90 deg]."""
    return (
        f'{indent}<joint name="{LAYER_HINGE}" type="hinge" axis="0 0 1" range="0 {_fmt(0.5 * math.pi)}" '
        f'armature="{_fmt(cfg.hinge_armature)}" damping="{_fmt(cfg.hinge_damping)}"/>'
    )


def _servo_xml(cfg: BiCubeConfig, indent: str) -> str:
    """Position servo on the layer hinge with a limited torque."""
    return (
        f'{indent}<position name="{LAYER_SERVO}" joint="{LAYER_HINGE}" kp="{_fmt(cfg.servo_kp)}" '
        f'kv="{_fmt(cfg.servo_kv)}" forcerange="{_fmt_seq(np.asarray(cfg.servo_forcerange))}" '
        f'ctrlrange="{_fmt(-0.5 * math.pi)} {_fmt(0.5 * math.pi)}"/>'
    )


def _cubelet_geom_xml(
    cfg: BiCubeConfig, name: str, indent: str, pos: np.ndarray | None = None
) -> str:
    """Stickered cubelet geom; collides with the world, not with sibling cubelets."""
    pos_attr = f' pos="{_fmt_seq(pos)}"' if pos is not None else ""
    return (
        f'{indent}<geom name="{geom_name(name)}" type="mesh" mesh="{name}"{pos_attr} material="sticker" '
        f'mass="{_fmt(cfg.cubelet_mass)}" condim="1" contype="1" conaffinity="0"/>'
    )


def _build_separate(cfg: BiCubeConfig) -> str:
    mesh_data = _load_mesh_data(cfg)
    pos = nominal_positions(cfg.pitch)
    weld_attr = (
        f' solref="{_fmt_seq(np.asarray(cfg.weld_solref))}"'
        f' solimp="{_fmt_seq(np.asarray(cfg.weld_solimp))}"'
    )
    lines = [
        '<mujoco model="bicube2_separate">',
        '  <compiler angle="radian" autolimits="true" texturedir="' + TEXTUREDIR + '"/>',
        f'  <option timestep="{_fmt(cfg.timestep)}" integrator="implicitfast" gravity="0 0 0"/>',
        "  <visual>",
        '    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>',
        '    <global azimuth="180" elevation="-20"/>',
        "  </visual>",
        '  <statistic extent="0.1" meansize="' + _fmt(0.5 * cfg.pitch) + '"/>',
        "  <asset>",
        *_mesh_assets(mesh_data),
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0 0 0.4" dir="0 0 -1" castshadow="false"/>',
        f'    <body name="{ROOT_BODY}">',
        '      <freejoint name="root"/>',
        _root_geom_xml(cfg, "      "),
        # layer_frame stays a child of cube_root so the hinge axis follows the cube.
        f'      <body name="{LAYER_FRAME}" pos="0 0 0">',
        _hinge_xml(cfg, "        "),
        (
            f'        <geom name="layer_frame_geom" type="sphere" size="{_fmt(cfg.layer_frame_geom_size)}" '
            f'mass="{_fmt(cfg.layer_frame_mass)}" contype="0" conaffinity="0" group="4" rgba="1 0 0 0"/>'
        ),
        "      </body>",
        "    </body>",
    ]
    for name in cubelet_names():
        # Top-level bodies (mujoco allows free joints only there), held at the
        # nominal pose by their root welds; a weld is switchable, a rigid child
        # is not, which is what makes the layer turn possible at all.
        lines += [
            f'    <body name="{name}" pos="{_fmt_seq(pos[name])}">',
            f'      <freejoint name="{name}_free"/>',
            _cubelet_geom_xml(cfg, name, "      "),
            "    </body>",
        ]
    lines += [
        "  </worldbody>",
        "  <equality>",
    ]
    for name in cubelet_names():
        # relpose quat is (w, x, y, z): the identity is "1 0 0 0" (writing it
        # xyzw-style would be a 180-degree rotation and scramble the cube).
        relpose = f"{_fmt_seq(pos[name])} 1 0 0 0"
        lines.append(
            f'    <weld name="{root_weld_name(name)}" body1="{ROOT_BODY}" body2="{name}"'
            f' relpose="{relpose}"{weld_attr}/>'
        )
    for name in cubelet_names():
        relpose = f"{_fmt_seq(pos[name])} 1 0 0 0"
        lines.append(
            f'    <weld name="{layer_weld_name(name)}" body1="{LAYER_FRAME}" body2="{name}"'
            f' relpose="{relpose}" active="false"{weld_attr}/>'
        )
    lines += [
        "  </equality>",
        "  <actuator>",
        _servo_xml(cfg, "    "),
        "  </actuator>",
        "</mujoco>",
    ]
    return "\n".join(lines) + "\n"


def _build_halves(cfg: BiCubeConfig) -> str:
    mesh_data = _load_mesh_data(cfg)
    pos = nominal_positions(cfg.pitch)
    static = [n for n in cubelet_names() if cubelet_signs(n)[2] < 0]
    moving = [n for n in cubelet_names() if cubelet_signs(n)[2] > 0]

    def geom(name: str) -> str:
        return _cubelet_geom_xml(cfg, name, "        ", pos[name])

    lines = [
        '<mujoco model="bicube2_halves">',
        '  <compiler angle="radian" autolimits="true" texturedir="' + TEXTUREDIR + '"/>',
        f'  <option timestep="{_fmt(cfg.timestep)}" integrator="implicitfast" gravity="0 0 0"/>',
        "  <visual>",
        '    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>',
        '    <global azimuth="180" elevation="-20"/>',
        "  </visual>",
        '  <statistic extent="0.1" meansize="' + _fmt(0.5 * cfg.pitch) + '"/>',
        "  <asset>",
        *_mesh_assets(mesh_data),
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0 0 0.4" dir="0 0 -1" castshadow="false"/>',
        f'    <body name="{ROOT_BODY}">',
        '      <freejoint name="root"/>',
        _root_geom_xml(cfg, "      "),
        '      <body name="half_static" pos="0 0 0">',
        *[geom(n) for n in static],
        "      </body>",
        '      <body name="half_moving" pos="0 0 0">',
        _hinge_xml(cfg, "        "),
        *[geom(n) for n in moving],
        "      </body>",
        "    </body>",
        "  </worldbody>",
        "  <actuator>",
        _servo_xml(cfg, "    "),
        "  </actuator>",
        "</mujoco>",
    ]
    return "\n".join(lines) + "\n"


BUILDERS = {"separate": _build_separate, "halves": _build_halves}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", choices=sorted(BUILDERS), default="separate")
    parser.add_argument("--pitch", type=float, default=BiCubeConfig().pitch)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    cfg = BiCubeConfig(pitch=args.pitch)
    xml_text = BUILDERS[args.layout](cfg)
    out = args.out if args.out is not None else DEFAULT_OUT_DIR / f"cube2_{args.layout}.xml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml_text)
    print(f"wrote {out} ({len(xml_text)} bytes, pitch={cfg.pitch})")

    try:
        import mujoco
    except ImportError:
        print("WARNING: mujoco not importable, skipping compile validation")
        return
    mujoco.MjModel.from_xml_path(str(out))
    print(f"compile validation OK: nq={mujoco.MjModel.from_xml_path(str(out)).nq}")


if __name__ == "__main__":
    main()
