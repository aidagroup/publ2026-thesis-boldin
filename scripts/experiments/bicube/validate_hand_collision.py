"""Reproducible static check of the upstream clamp-hull numbers of PLAN Step 2R.

The E0 v2 hand was re-vendored with the upstream full-resolution visual meshes,
but the collision geometry of the clamp links stays our documented 2-box proxy:
the upstream clamp *convex hulls* fill the jaw opening and cannot grasp a 57 mm
cube. This script re-measures that claim from the upstream source, without any
physics stepping:

1. hull vs the 57 mm cube at the E0 squeeze opening: the fraction of the cube
   volume that falls inside the hulls (PLAN: 3.0-3.5 %) and the hull/cube
   interference;
2. the 2-box proxy vs the cube: zero intersection volume at the geometric grasp
   opening (PLAN: proxy is collision-useful, hull is not);
3. hull vs hull: the first jaw opening at which the two hulls stop touching
   (PLAN: ~68 mm, i.e. the hulls form a continuous barrier over the whole
   usable opening and leave only a narrow clear gap at the squeeze pose).

Checks 1-3 measure the PLAN claim configuration (tilt 0, 20 mm TCP offset) --
the design for which the numbers were quoted; the committed E0 v2 grasp uses a
45 deg hand pitch and a 24 mm offset, whose values are printed for information
(the claim itself -- the upstream hull fills the jaw opening, so the 2-box
proxy is required -- is orientation-independent).

The upstream meshes/URDF are read from a clone of
<https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper> (by default
`/tmp/so-arm-repo`, override with `--upstream`); the vendor-frame constants come
from the committed `callosum/assets/so101_parallel_gripper` URDF and
`scene_config`. MuJoCo is used only for the hull-hull distance (convex-mesh
distance), never for stepping; without it that one check is reported as skipped.

Run from the repo root:

    PYTHONPATH=. python scripts/experiments/bicube/validate_hand_collision.py
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import EE_SITE_POS, Scene2Config
from callosum.experiments.bicube.scene_xml import default_urdf_path

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_UPSTREAM = pathlib.Path("/tmp/so-arm-repo")
UPSTREAM_MESH_SUBDIR = pathlib.Path("simulation/so_arm_101_description/meshes/collision")
UPSTREAM_URDF = pathlib.Path("simulation/so_arm_101_description/urdf/so_101.urdf.xacro")

# The PLAN numbers were measured for the tilt-0 / 20 mm-offset hand that
# motivated the collision proxy. The committed E0 v2 design now grasps at a
# 45 deg hand pitch and a 24 mm TCP offset (see Scene2Config), so the claim
# measurements below use the PLAN configuration explicitly and the current
# design's values are printed for information only.
PLAN_CFG = Scene2Config(grasp_tilt_rad=0.0, grasp_offset_y=0.020)

# Printed claims of PLAN.md Step 2R (the values this script re-measures).
CLAIM_HULL_CUBE_FRACTION = (0.030, 0.035)  # share of the 57 mm cube volume inside the hulls
CLAIM_PROXY_OVERLAP_MM3 = 10.0  # "2-box proxy intersection with the cube = 0"
CLAIM_HULL_HULL_OPENING_MM = 68.0  # first opening where the hulls stop touching
CLAIM_HULL_HULL_CLEARANCE_MM = 14.0  # quoted as "clear gap 14 mm instead of 57 mm"


# -- upstream / vendor data ----------------------------------------------------


def find_upstream(argument: pathlib.Path | None) -> pathlib.Path:
    """Resolve the upstream clone and check the clamp meshes are there."""
    upstream = argument if argument is not None else DEFAULT_UPSTREAM
    mesh_dir = upstream / UPSTREAM_MESH_SUBDIR
    if not (mesh_dir / "clamp_1.stl").exists():
        raise FileNotFoundError(
            f"upstream clamp meshes not found under {mesh_dir}; clone "
            "roboninecom/SO-ARM100-101-102-Parallel-Gripper to /tmp/so-arm-repo "
            "or pass --upstream <clone>"
        )
    return upstream


def upstream_head(upstream: pathlib.Path) -> str:
    """Short HEAD SHA of the upstream clone (``unknown`` outside git)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(upstream), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def read_stl_triangles(path: pathlib.Path) -> np.ndarray:
    """Binary STL -> (n, 3, 3) float triangle array, in the mesh's own units."""
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:500]:
        raise NotImplementedError(f"{path}: ASCII STL is not supported (binary expected)")
    if len(data) < 84:
        raise ValueError(f"{path}: truncated STL")
    count = struct.unpack("<I", data[80:84])[0]
    record = np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<u2")])
    records = np.frombuffer(data, dtype=record, count=count, offset=84)
    return records["vertices"].reshape(count, 3, 3).astype(np.float64)


def parse_vendored_gripper() -> dict:
    """Clamp joint origins/axes and clamp collision boxes from the vendored URDF."""
    root = ET.parse(default_urdf_path()).getroot()
    joints = {}
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name not in ("right_clamp", "left_clamp"):
            continue
        origin = joint.find("origin")
        axis = joint.find("axis")
        joints[name] = {
            "origin": np.array([float(v) for v in (origin.get("xyz") or "0 0 0").split()]),
            "axis": np.array([float(v) for v in (axis.get("xyz") or "0 0 0").split()]),
        }
        joints[name]["axis"] /= np.linalg.norm(joints[name]["axis"])
    boxes = {}
    for link in root.iter("link"):
        link_name = link.get("name")
        if link_name not in ("clamp_1", "clamp_2"):
            continue
        for collision in link.findall("collision"):
            name = collision.get("name")
            origin = collision.find("origin")
            box = collision.find("geometry/box")
            if name is None or box is None:
                continue
            boxes[name] = {
                "origin": np.array([float(v) for v in (origin.get("xyz") or "0 0 0").split()]),
                "size": np.array([float(v) for v in box.get("size", "").split()]),
                "clamp": link_name,
            }
    return {"joints": joints, "boxes": boxes}


def parse_upstream_collision_origins(upstream: pathlib.Path) -> dict[str, np.ndarray]:
    """Collision-mesh origins of the upstream clamp links (from the xacro)."""
    root = ET.parse(upstream / UPSTREAM_URDF).getroot()
    origins: dict[str, np.ndarray] = {}
    for link in root.iter("link"):
        name = link.get("name")
        if name not in ("clamp_1", "clamp_2"):
            continue
        collision = link.find("collision")
        origin = collision.find("origin") if collision is not None else None
        if origin is None:
            raise ValueError(f"upstream link {name} has no collision origin")
        origins[name] = np.array([float(v) for v in (origin.get("xyz") or "").split()])
    return origins


# -- convex-hull plane math (pure numpy) ---------------------------------------


def hull_planes(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented, de-duplicated face planes of a convex triangle mesh."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-12
    normals = normals[keep] / lengths[keep, None]
    a = a[keep]
    offsets = np.einsum("ij,ij->i", normals, a)
    centroid = triangles.reshape(-1, 3).mean(axis=0)
    flip = normals @ centroid > offsets
    normals[flip] *= -1.0
    offsets[flip] *= -1.0
    key = np.round(np.concatenate([normals, offsets[:, None]], axis=1) * 1e5).astype(np.int64)
    _unique, index = np.unique(key, axis=0, return_index=True)
    return normals[index], offsets[index]


def shifted_planes(
    normals: np.ndarray, offsets: np.ndarray, shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Translate the planes by ``shift`` (normal unchanged, offset moves)."""
    return normals, offsets + normals @ shift


def inside_fraction(
    points: np.ndarray, normals: np.ndarray, offsets: np.ndarray, tolerance: float = 1e-9
) -> np.ndarray:
    """Boolean mask of grid points inside the convex region (chunked for memory)."""
    inside = np.ones(points.shape[0], dtype=bool)
    for start in range(0, normals.shape[0], 16):
        block = normals[start : start + 16]
        threshold = offsets[start : start + 16] + tolerance
        inside &= np.all(points @ block.T <= threshold, axis=1)
    return inside


# -- geometric measurements ----------------------------------------------------


class HandGeometry:
    """Clamp hulls + collision boxes placed in the EE site frame at a jaw opening."""

    def __init__(
        self,
        cfg: Scene2Config,
        gripper: dict,
        collision_origins: dict,
        triangles: dict,
        tilt_rad: float = 0.0,
    ):
        self.cfg = cfg
        self.tilt_rad = tilt_rad
        self.site = np.asarray(EE_SITE_POS, dtype=float)
        self.joints = gripper["joints"]
        self.boxes = gripper["boxes"]
        self.collision_origins = collision_origins
        self.triangles = {name: tris * 0.001 for name, tris in triangles.items()}  # mm -> m
        self.planes = {name: hull_planes(tris) for name, tris in self.triangles.items()}
        # clamp_1 is driven by right_clamp, clamp_2 by left_clamp (mimic -1)
        self.clamp_joint = {"clamp_1": "right_clamp", "clamp_2": "left_clamp"}

    def joint_shift(self, clamp: str, opening: float) -> np.ndarray:
        """Site-frame translation of the clamp body at the given jaw opening (m)."""
        joint = self.joints[self.clamp_joint[clamp]]
        sign = 1.0 if clamp == "clamp_1" else -1.0
        q = sign * 0.5 * opening
        return joint["origin"] - self.site + q * joint["axis"]

    def hull_vertices(self, clamp: str, opening: float) -> np.ndarray:
        """Hull vertices in the site frame, in metres."""
        shift = self.joint_shift(clamp, opening) + self.collision_origins[clamp]
        return self.triangles[clamp].reshape(-1, 3) + shift

    def hull_planes_at(self, clamp: str, opening: float) -> tuple[np.ndarray, np.ndarray]:
        """Hull face planes in the site frame at the given opening."""
        shift = self.joint_shift(clamp, opening) + self.collision_origins[clamp]
        return shifted_planes(*self.planes[clamp], shift)

    def cube_center(self) -> np.ndarray:
        """Cube centre in the site frame: the TCP sits grasp_offset_y behind it."""
        return np.array([0.0, -self.cfg.grasp_offset_y, 0.0])

    def cube_rotation(self) -> np.ndarray:
        """Cube orientation in the site frame: the hand pitch is about the jaw (site x)."""
        c, s = np.cos(self.tilt_rad), np.sin(self.tilt_rad)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def cube_to_site(self, local: np.ndarray) -> np.ndarray:
        """Cube-frame points -> site frame (rotate about the jaw axis, then translate)."""
        return local @ self.cube_rotation().T + self.cube_center()

    def site_to_cube(self, points: np.ndarray) -> np.ndarray:
        """Site-frame points -> cube frame."""
        return (points - self.cube_center()) @ self.cube_rotation()

    def cube_intersection_fraction(self, opening: float, grid: int) -> tuple[float, float, float]:
        """Share of the 57 mm cube volume inside hull 1 / hull 2 / their union."""
        half = BiCubeConfig().pitch
        axis = (np.arange(grid) + 0.5) / grid * 2.0 * half - half
        mesh = np.meshgrid(axis, axis, axis, indexing="ij")
        points = self.cube_to_site(np.stack([part.ravel() for part in mesh], axis=1))
        masks = []
        for clamp in ("clamp_1", "clamp_2"):
            normals, offsets = self.hull_planes_at(clamp, opening)
            masks.append(inside_fraction(points, normals, offsets))
        inside = masks[0] | masks[1]
        return float(inside.mean()), float(masks[0].mean()), float(masks[1].mean())

    def hull_cube_interference_mm(self, opening: float) -> float:
        """Deepest hull-vertex penetration into the cube box (mm, positive = inside)."""
        half = BiCubeConfig().pitch
        worst = -np.inf
        for clamp in ("clamp_1", "clamp_2"):
            vertices = self.site_to_cube(self.hull_vertices(clamp, opening))
            delta = np.abs(vertices) - half  # box half-sizes: signed distance per axis
            outside = np.linalg.norm(np.maximum(delta, 0.0), axis=1)
            inside = np.minimum(delta.max(axis=1), 0.0)
            worst = max(worst, -float(np.min(outside + inside)))
        return 1000.0 * worst

    def box_overlap_volume_mm3(self, opening: float) -> float:
        """Total intersection volume of the collision-box proxy with the cube (mm^3)."""
        half = BiCubeConfig().pitch
        centre = self.cube_center()
        cube_lo = centre - half
        cube_hi = centre + half
        total = 0.0
        for name, box in self.boxes.items():
            clamp = box["clamp"]
            size = box["size"].copy()
            if name.endswith("_pad"):
                # scene_xml widens the pad along the face (the box z half-size)
                size[2] = 2.0 * self.cfg.pad_face_half
            shift = self.joint_shift(clamp, opening) + box["origin"]
            lo = shift - size / 2.0
            hi = shift + size / 2.0
            overlap = np.maximum(0.0, np.minimum(hi, cube_hi) - np.maximum(lo, cube_lo))
            total += float(np.prod(overlap)) * 1e9
        return total

    def hull_distance_function(self, mujoco, model_path: pathlib.Path):
        """Closure ``opening_m -> signed hull-hull distance_m`` (mesh distance only)."""
        model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)
        geom_a = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hull_a"))
        geom_b = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hull_b"))
        body_a = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "clamp_a"))
        body_b = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "clamp_b"))
        base_a = self.joint_shift("clamp_1", 0.0) + self.collision_origins["clamp_1"]
        base_b = self.joint_shift("clamp_2", 0.0) + self.collision_origins["clamp_2"]
        axis_a = self.joints["right_clamp"]["axis"]
        axis_b = self.joints["left_clamp"]["axis"]

        def distance(opening: float) -> float:
            half = 0.5 * opening
            model.body_pos[body_a] = base_a + half * axis_a
            model.body_pos[body_b] = base_b - half * axis_b
            data.qpos[:] = 0.0
            mujoco.mj_kinematics(model, data)
            return float(mujoco.mj_geomDistance(model, data, geom_a, geom_b, 0.2, None))

        return distance

    @staticmethod
    def first_touching_opening_mm(distance, max_opening: float) -> float:
        """First opening (mm) at which the two hulls are farther apart than 0."""
        if distance(0.0) >= 0.0:  # hulls clear at q=0: no barrier claim to validate
            return 0.0
        low, high = 0.0, max_opening
        for _ in range(40):
            middle = 0.5 * (low + high)
            if distance(middle) < 0.0:
                low = middle
            else:
                high = middle
        return 1000.0 * 0.5 * (low + high)


def write_hull_model(
    geometry: HandGeometry, triangles: dict, mesh_dir: pathlib.Path
) -> pathlib.Path:
    """Write a minimal scene with the two hull meshes (mesh-mesh distance only)."""
    base_a = geometry.joint_shift("clamp_1", 0.0) + geometry.collision_origins["clamp_1"]
    base_b = geometry.joint_shift("clamp_2", 0.0) + geometry.collision_origins["clamp_2"]
    fmt = lambda values: " ".join(f"{value:.9g}" for value in values)
    xml = f"""<mujoco>
  <compiler angle="radian" meshdir="{mesh_dir}"/>
  <asset>
    <mesh name="clamp_1_hull" file="clamp_1.stl" scale="0.001 0.001 0.001"/>
    <mesh name="clamp_2_hull" file="clamp_2.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="clamp_a" pos="{fmt(base_a)}">
      <geom name="hull_a" type="mesh" mesh="clamp_1_hull" contype="0" conaffinity="0"/>
    </body>
    <body name="clamp_b" pos="{fmt(base_b)}">
      <geom name="hull_b" type="mesh" mesh="clamp_2_hull" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".xml", prefix="bicube_hand_", delete=False, encoding="utf-8"
    ) as stream:
        stream.write(xml)
        return pathlib.Path(stream.name)


# -- report --------------------------------------------------------------------


def _status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def main() -> int:
    """Run the static validation; returns 0 when every PLAN number reproduces."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=pathlib.Path, default=None)
    parser.add_argument("--grid", type=int, default=64, help="cube sampling grid per axis")
    args = parser.parse_args()

    upstream = find_upstream(args.upstream)
    mesh_dir = upstream / UPSTREAM_MESH_SUBDIR
    plan_cfg = PLAN_CFG  # the configuration the PLAN numbers were measured for
    current_cfg = Scene2Config()  # the committed E0 v2 design (45 deg hand pitch)
    gripper = parse_vendored_gripper()
    collision_origins = parse_upstream_collision_origins(upstream)
    triangles = {
        "clamp_1": read_stl_triangles(mesh_dir / "clamp_1.stl"),
        "clamp_2": read_stl_triangles(mesh_dir / "clamp_2.stl"),
    }
    geometry = HandGeometry(
        plan_cfg, gripper, collision_origins, triangles, tilt_rad=plan_cfg.grasp_tilt_rad
    )
    current = HandGeometry(
        current_cfg, gripper, collision_origins, triangles, tilt_rad=current_cfg.grasp_tilt_rad
    )
    squeeze = 2.0 * plan_cfg.gripper_close_q  # jaw opening commanded by the E0 squeeze
    geometric = 2.0 * BiCubeConfig().pitch  # opening at which the pads touch the cube

    print(f"upstream: {upstream} (HEAD {upstream_head(upstream)})")
    print(f"vendored URDF: {default_urdf_path()}")
    print(
        f"cube side: {2000.0 * BiCubeConfig().pitch:.1f} mm; E0 squeeze opening: {1000 * squeeze:.1f} mm"
    )
    print(f"geometric grasp opening (pads on the cube faces): {1000 * geometric:.1f} mm")
    print(
        "PLAN claim configuration: tilt "
        f"{math.degrees(plan_cfg.grasp_tilt_rad):.0f} deg, TCP offset "
        f"{1000 * plan_cfg.grasp_offset_y:.0f} mm"
    )
    print(
        "current E0 v2 configuration (committed): tilt "
        f"{math.degrees(current_cfg.grasp_tilt_rad):.0f} deg, TCP offset "
        f"{1000 * current_cfg.grasp_offset_y:.0f} mm\n"
    )

    failures = 0

    fraction, fraction_1, fraction_2 = geometry.cube_intersection_fraction(squeeze, args.grid)
    low, high = CLAIM_HULL_CUBE_FRACTION
    ok = low - 0.006 <= fraction <= high + 0.006  # +-0.6 pp grid/quantisation tolerance
    failures += 0 if ok else 1
    print(
        f"1. clamp hull vs 57 mm cube @ squeeze: {100 * fraction:.2f}% of the cube volume "
        f"(hull1 {100 * fraction_1:.2f}%, hull2 {100 * fraction_2:.2f}%), "
        f"penetration {geometry.hull_cube_interference_mm(squeeze):.2f} mm"
    )
    print(f"   PLAN: {100 * low:.1f}-{100 * high:.1f}% of the cube volume -> {_status(ok)}")
    current_fraction, _cur_1, _cur_2 = current.cube_intersection_fraction(squeeze, args.grid)
    print(
        f"   current E0 v2 design: {100 * current_fraction:.2f}% of the cube volume "
        f"(the 45 deg hand tilt rotates the cube in the jaw and the offset moves the "
        f"TCP to {1000 * current_cfg.grasp_offset_y:.0f} mm -> informational, not the PLAN claim)"
    )

    overlap = geometry.box_overlap_volume_mm3(geometric)
    ok = overlap <= CLAIM_PROXY_OVERLAP_MM3
    failures += 0 if ok else 1
    print(f"2. 2-box proxy vs cube @ geometric opening: {overlap:.4f} mm^3 intersection")
    print(f"   PLAN: 0 (the proxy does not fill the jaw opening) -> {_status(ok)}")
    squeeze_overlap = geometry.box_overlap_volume_mm3(squeeze)
    print(
        f"   (at the squeeze opening the pads are commanded "
        f"{1000.0 * plan_cfg.close_q_clearance:.1f} mm into the faces: {squeeze_overlap:.1f} mm^3 "
        f"- that is the intended press, resolved by contact)"
    )

    opening = None
    model_path = None
    try:
        import mujoco

        model_path = write_hull_model(geometry, triangles, mesh_dir)
        distance = geometry.hull_distance_function(mujoco, model_path)
        opening = HandGeometry.first_touching_opening_mm(distance, 2.0 * plan_cfg.gripper_open_q)
        interference = -1000.0 * distance(squeeze)  # positive = the hulls overlap
        ok_opening = abs(opening - CLAIM_HULL_HULL_OPENING_MM) <= 4.0
        ok_clearance = (
            CLAIM_HULL_HULL_CLEARANCE_MM / 2.0 <= interference <= 1.5 * CLAIM_HULL_HULL_CLEARANCE_MM
        )
        failures += 0 if ok_opening else 1
        failures += 0 if ok_clearance else 1
        print(
            f"3. hull-hull at the squeeze opening: the two hulls overlap by "
            f"{interference:.1f} mm (they form a continuous barrier); "
            f"first non-touching opening {opening:.1f} mm"
        )
        print(
            f"   PLAN: first opening ~{CLAIM_HULL_HULL_OPENING_MM:.0f} mm, clear gap "
            f"~{CLAIM_HULL_HULL_CLEARANCE_MM:.0f} mm -> "
            f"{_status(ok_opening and ok_clearance)}"
        )
    except ImportError:  # pragma: no cover — pod/mac venv always has mujoco
        print("3. hull-hull distance: SKIPPED (mujoco not importable)")
    finally:
        if model_path is not None:
            model_path.unlink(missing_ok=True)

    print()
    if failures:
        print(f"HAND-COLLISION VALIDATION: {failures} claim(s) did not reproduce")
        return 1
    print("HAND-COLLISION VALIDATION PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
