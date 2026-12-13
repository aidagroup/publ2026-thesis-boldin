"""Generate the committed two-arm scene MJCF `callosum/experiments/bicube/assets/scene2.xml`.

The SO-101+Robonine URDF is imported with `mujoco.MjSpec` (which honours the
URDF mimic tag by emitting a `joint` equality for the gripper couple) and the
resulting MJCF is assembled into the full scene by
`callosum.experiments.bicube.scene_xml` (pure XML module: prefixes, mount
bodies, EE sites, servos, contact map, cube fragment, table, stand, lights).
The URDF is also passed to the builder so that its `<visual>` meshes — dropped
by `MjSpec` — are re-attached as render-only geoms (group 2), while the
imported collision geoms are moved to group 3 (hidden by default). Physics and
the contact map are unaffected by the visual geoms.

Usage (from the repo root; the project `.venv` has mujoco 4.0.1):

    PYTHONPATH=. .venv/bin/python scripts/experiments/bicube/build_scene2.py

The script validates the result with mujoco when it is importable and only
prints a warning otherwise.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from callosum.experiments.bicube.scene_config import SIDES, Scene2Config
from callosum.experiments.bicube.scene_xml import (
    build_scene_xml,
    default_scene_path,
    default_urdf_path,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
URDF_PATH = (
    REPO_ROOT / "callosum" / "assets" / "so101_parallel_gripper" / "so101_parallel_gripper.urdf"
)

# Compiled-scene invariants of the E0 v2 assembly (scene_config defaults).
# nv counts 6 per free body (the cube root + 8 cubelets), nq counts 7.
EXPECTED_NQ = 78
EXPECTED_NV = 69
EXPECTED_NU = 13
EXPECTED_NEQ = 18
# Contacts at qpos=0 of the committed E0 v1 scene (the old layout). The stand
# and the visual geoms must not add contacts at rest: the visual geoms are
# contype=0, and the stand sits above the cube's default qpos=0 pose (the cube
# root is at the origin until env2 resets it onto the stand).
MAX_QPOS0_CONTACTS = 32

# One render-only visual geom per URDF link with a <visual> mesh.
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
# Arm links whose imported collision hulls are geoms too.
COLLISION_LINKS = ("base_link", "link1_1", "link2_1", "link3_1", "link4_1", "link5_1")
FINGER_GEOM_SUFFIXES = ("clamp_1_pad", "clamp_1_finger", "clamp_2_pad", "clamp_2_finger")


def urdf_to_mjcf(urdf_path: pathlib.Path) -> str:
    """Import the SO-101 URDF and return its MJCF conversion (MjSpec.to_xml)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(urdf_path))
    return spec.to_xml()


def _geom_id(mujoco, model, name: str) -> int:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        raise AssertionError(f"geom {name!r} missing from the generated scene")
    return gid


def validate_model(cfg: Scene2Config, model, data) -> None:
    """Static structural checks of the generated scene (no physics steps).

    Checks the compiled DOF/equality counts, the cube stand, the render-only
    visual geoms (one per link per arm, group 2, no contacts) and the hidden
    collision geoms (group 3), and that qpos=0 does not gain contacts.
    """
    import mujoco

    counts = (model.nq, model.nv, model.nu, model.neq)
    expected = (EXPECTED_NQ, EXPECTED_NV, EXPECTED_NU, EXPECTED_NEQ)
    if counts != expected:
        raise AssertionError(f"scene DOF counts {counts} != expected {expected}")

    # Cube stand: 0.064 x 0.064 x 0.090 m box on the tabletop, top at 0.14 m.
    stand = _geom_id(mujoco, model, "stand")
    if model.geom_type[stand] != mujoco.mjtGeom.mjGEOM_BOX:
        raise AssertionError("stand is not a box")
    np.testing.assert_allclose(
        model.geom_size[stand],
        (cfg.stand_half_xy, cfg.stand_half_xy, cfg.stand_height / 2.0),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        model.geom_pos[stand],
        (0.0, 0.0, cfg.table_top_z + cfg.stand_height / 2.0),
        atol=1e-9,
    )

    # Render-only visual geoms: 8 per arm, group 2, outside the contact map,
    # attached to the matching link body.
    for side in SIDES:
        for link in VISUAL_LINKS:
            gid = _geom_id(mujoco, model, f"{side}_visual_{link}")
            if model.geom_group[gid] != 2:
                raise AssertionError(f"{side}_visual_{link} is not in group 2")
            if model.geom_contype[gid] != 0 or model.geom_conaffinity[gid] != 0:
                raise AssertionError(f"{side}_visual_{link} is not contact-free")
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])
            )
            if body_name != f"{side}_{link}":
                raise AssertionError(
                    f"{side}_visual_{link} is attached to body {body_name!r}, "
                    f"expected {side}_{link!r}"
                )
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"visual_{link}") < 0:
                raise AssertionError(f"visual mesh asset visual_{link} missing")

    # Imported collision geoms of the arms are hidden (group 3).
    for side in SIDES:
        for link in COLLISION_LINKS:
            gid = _geom_id(mujoco, model, f"{side}_{link}")
            if model.geom_group[gid] != 3:
                raise AssertionError(f"{side}_{link} collision geom is not in group 3")
        for suffix in FINGER_GEOM_SUFFIXES:
            gid = _geom_id(mujoco, model, f"{side}_{suffix}")
            if model.geom_group[gid] != 3:
                raise AssertionError(f"{side}_{suffix} collision geom is not in group 3")

    # The render-only geoms and the stand must not add contacts at rest.
    if data.ncon > MAX_QPOS0_CONTACTS:
        raise AssertionError(
            f"ncon@qpos0={data.ncon} > {MAX_QPOS0_CONTACTS} (E0 v1 baseline); "
            "the visual geoms or the stand changed the contact map"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm-dist", type=float, default=None, help="override arm base |y|")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    cfg_kwargs: dict = {}
    if args.arm_dist is not None:
        cfg_kwargs["arm_dist"] = args.arm_dist
    cfg = Scene2Config(**cfg_kwargs)

    xml_text = build_scene_xml(cfg, urdf_to_mjcf(URDF_PATH), urdf_path=default_urdf_path())
    out = args.out if args.out is not None else default_scene_path()
    out.write_text(xml_text)
    print(f"wrote {out} ({len(xml_text)} bytes, arm_dist={cfg.arm_dist})")

    try:
        import mujoco
    except ImportError:
        print("WARNING: mujoco not importable, skipping compile validation")
        return
    m = mujoco.MjModel.from_xml_path(str(out))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(
        f"compile validation OK: nq={m.nq} nv={m.nv} nbody={m.nbody} ngeom={m.ngeom} "
        f"nu={m.nu} neq={m.neq} ncon@qpos0={d.ncon}"
    )
    validate_model(cfg, m, d)
    print("structural validation OK (stand, visual/collision groups, qpos0 contacts)")
    assert np.isfinite(d.qpos).all()


if __name__ == "__main__":
    main()
