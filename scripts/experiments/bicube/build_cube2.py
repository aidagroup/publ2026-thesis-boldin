"""Generate the MJCF of the 2x2 bicube for the `separate` or `halves` layout.

Cubelet geometry and the UV sticker-atlas mapping are ported from
kevinzakka/mujoco_cube (Apache-2.0, see `callosum/assets/rubik2/README.md`);
only the vertex hull triangulation is vendored as data
(`callosum/assets/rubik2/cubelet_hull.json`), everything else is generated.

`--layer-axes` selects the layer-turn mechanisms of the `separate` layout:

- `z` (default) is the committed z-only asset: one `layer_frame` body with the
  `layer_hinge` (axis +z, range [0, 90 deg]) and the switchable `layer_weld_*`
  equalities that attach a four-cubie layer to it. This is the E0/E1/assembly
  mechanism and the output must stay byte-identical to the committed
  `assets/cube2_separate.xml`.
- `x y z` is the full 3-axis asset (`assets/cube2_separate_3axis.xml`): two more
  bodies/hinges (`layer_frame_x` / `layer_hinge_x` about +x, `layer_frame_y` /
  `layer_hinge_y` about +y) with their own eight switchable welds and servos, and
  all three hinges range over [-90 deg, +90 deg] so a move and its inverse are
  each one physical wrist roll. This is what the full 12-move 2x2 solve needs
  (see `scene_config.LAYER_AXES_FULL`).

Usage (one-off CPU env with mujoco, from the repo root):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" \
        env PYTHONPATH=. python scripts/experiments/bicube/build_cube2.py \
        --layout separate --out callosum/experiments/bicube/assets/cube2_separate.xml

    # full 3-axis asset (writes assets/cube2_separate_3axis.xml by default)
    ... build_cube2.py --layout separate --layer-axes x y z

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
    ROOT_BODY,
    cubelet_names,
    cubelet_signs,
    geom_name,
    nominal_positions,
    root_weld_name,
)
from callosum.experiments.bicube.scene_config import (
    LAYER_AXES_FULL,
    LAYER_AXES_Z_ONLY,
    layer_frame_name,
    layer_hinge_name,
    layer_servo_name,
    layer_weld_name,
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


# Unit vectors of the three layer hinges (the hinge axis in the cube frame).
_AXIS_VECTORS: dict[str, str] = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}


def _validate_layer_axes(layer_axes: tuple[str, ...]) -> tuple[str, ...]:
    """Check that ``layer_axes`` names one of the two shipped cube assets."""
    axes = tuple(layer_axes)
    if axes not in (LAYER_AXES_Z_ONLY, LAYER_AXES_FULL):
        raise ValueError(
            f"layer_axes must be {LAYER_AXES_Z_ONLY} (committed z-only asset) or "
            f"{LAYER_AXES_FULL} (full 3-axis asset), got {axes!r}"
        )
    return axes


def _layer_hinge_xml(
    cfg: BiCubeConfig, indent: str, axis: str = "z", symmetric: bool = False
) -> str:
    """One axis' layer hinge: axis unit vector, range [0, 90 deg] or [-90, 90 deg]."""
    low = -0.5 * math.pi if symmetric else 0.0
    return (
        f'{indent}<joint name="{layer_hinge_name(axis)}" type="hinge" '
        f'axis="{_AXIS_VECTORS[axis]}" range="{_fmt(low)} {_fmt(0.5 * math.pi)}" '
        f'armature="{_fmt(cfg.hinge_armature)}" damping="{_fmt(cfg.hinge_damping)}"/>'
    )


def _layer_servo_xml(cfg: BiCubeConfig, indent: str, axis: str = "z") -> str:
    """Position servo on one layer hinge with a limited torque."""
    return (
        f'{indent}<position name="{layer_servo_name(axis)}" joint="{layer_hinge_name(axis)}" '
        f'kp="{_fmt(cfg.servo_kp)}" kv="{_fmt(cfg.servo_kv)}" '
        f'forcerange="{_fmt_seq(np.asarray(cfg.servo_forcerange))}" '
        f'ctrlrange="{_fmt(-0.5 * math.pi)} {_fmt(0.5 * math.pi)}"/>'
    )


def _layer_frame_xml(cfg: BiCubeConfig, indent: str, axis: str, symmetric: bool) -> list[str]:
    """The layer-frame body of one axis, with its hinge and its invisible marker geom."""
    frame = layer_frame_name(axis)
    return [
        f'{indent}<body name="{frame}" pos="0 0 0">',
        _layer_hinge_xml(cfg, indent + "  ", axis, symmetric),
        (
            f'{indent}  <geom name="{frame}_geom" type="sphere" '
            f'size="{_fmt(cfg.layer_frame_geom_size)}" mass="{_fmt(cfg.layer_frame_mass)}" '
            f'contype="0" conaffinity="0" group="4" rgba="1 0 0 0"/>'
        ),
        f"{indent}</body>",
    ]


def _cubelet_geom_xml(
    cfg: BiCubeConfig, name: str, indent: str, pos: np.ndarray | None = None
) -> str:
    """Stickered cubelet geom; collides with the world, not with sibling cubelets."""
    pos_attr = f' pos="{_fmt_seq(pos)}"' if pos is not None else ""
    return (
        f'{indent}<geom name="{geom_name(name)}" type="mesh" mesh="{name}"{pos_attr} material="sticker" '
        f'mass="{_fmt(cfg.cubelet_mass)}" condim="1" contype="1" conaffinity="0"/>'
    )


def _build_separate(cfg: BiCubeConfig, layer_axes: tuple[str, ...] = LAYER_AXES_Z_ONLY) -> str:
    layer_axes = _validate_layer_axes(layer_axes)
    symmetric = layer_axes == LAYER_AXES_FULL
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
        # The layer frames stay children of cube_root so each hinge axis follows
        # the cube. The z mechanism is the committed E0/E1 one; the full asset
        # adds the x and y mechanisms after it (see `LAYER_AXES_FULL`).
        *[line for axis in layer_axes for line in _layer_frame_xml(cfg, "      ", axis, symmetric)],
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
    for axis in layer_axes:
        for name in cubelet_names():
            # The welds are all inactive by default: switching one ON attaches
            # that four-cubie layer to the axis' hinge body.
            relpose = f"{_fmt_seq(pos[name])} 1 0 0 0"
            lines.append(
                f'    <weld name="{layer_weld_name(axis, name)}" '
                f'body1="{layer_frame_name(axis)}" body2="{name}"'
                f' relpose="{relpose}" active="false"{weld_attr}/>'
            )
    lines += [
        "  </equality>",
        "  <actuator>",
        *[_layer_servo_xml(cfg, "    ", axis) for axis in layer_axes],
        "  </actuator>",
        "</mujoco>",
    ]
    return "\n".join(lines) + "\n"


def _build_halves(cfg: BiCubeConfig, layer_axes: tuple[str, ...] = LAYER_AXES_Z_ONLY) -> str:
    if tuple(layer_axes) != LAYER_AXES_Z_ONLY:
        # The halves layout is a single rigid +z moving half welded to the
        # hinge: it has no switchable welds, so a per-axis mechanism is
        # meaningless there (it exists for physics probes, not for layer turns).
        raise ValueError("the halves layout only supports the single +z layer hinge")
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
        _layer_hinge_xml(cfg, "        ", "z", symmetric=False),
        *[geom(n) for n in moving],
        "      </body>",
        "    </body>",
        "  </worldbody>",
        "  <actuator>",
        _layer_servo_xml(cfg, "    ", "z"),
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
    parser.add_argument(
        "--layer-axes",
        nargs="+",
        choices=list(LAYER_AXES_FULL),
        default=list(LAYER_AXES_Z_ONLY),
        help="layer-turn mechanisms to emit: 'z' (committed z-only asset) or "
        "'x y z' (full 3-axis asset)",
    )
    args = parser.parse_args()

    cfg = BiCubeConfig(pitch=args.pitch)
    layer_axes = _validate_layer_axes(tuple(args.layer_axes))
    xml_text = BUILDERS[args.layout](cfg, layer_axes)
    if args.out is not None:
        out = args.out
    else:
        suffix = "_3axis" if layer_axes == LAYER_AXES_FULL else ""
        out = DEFAULT_OUT_DIR / f"cube2_{args.layout}{suffix}.xml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml_text)
    print(f"wrote {out} ({len(xml_text)} bytes, pitch={cfg.pitch}, layer_axes={layer_axes})")

    try:
        import mujoco
    except ImportError:
        print("WARNING: mujoco not importable, skipping compile validation")
        return
    mujoco.MjModel.from_xml_path(str(out))
    print(f"compile validation OK: nq={mujoco.MjModel.from_xml_path(str(out)).nq}")


if __name__ == "__main__":
    main()
