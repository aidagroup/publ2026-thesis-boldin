"""Generate the committed two-arm scene MJCF `callosum/experiments/bicube/assets/scene2.xml`.

The SO-101+Robonine URDF is imported with `mujoco.MjSpec` (which honours the
URDF mimic tag by emitting a `joint` equality for the gripper couple) and the
resulting MJCF is assembled into the full scene by
`callosum.experiments.bicube.scene_xml` (pure XML module: prefixes, mount
bodies, EE sites, servos, contact map, cube fragment, table, lights).

Usage (one-off CPU env with mujoco, from the repo root):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" \
        env PYTHONPATH=. python scripts/experiments/bicube/build_scene2.py

The script validates the result with mujoco when it is importable and only
prints a warning otherwise.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import build_scene_xml, default_scene_path

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
URDF_PATH = (
    REPO_ROOT / "callosum" / "assets" / "so101_parallel_gripper" / "so101_parallel_gripper.urdf"
)


def urdf_to_mjcf(urdf_path: pathlib.Path) -> str:
    """Import the SO-101 URDF and return its MJCF conversion (MjSpec.to_xml)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(urdf_path))
    return spec.to_xml()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm-dist", type=float, default=None, help="override arm base |y|")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    cfg_kwargs: dict = {}
    if args.arm_dist is not None:
        cfg_kwargs["arm_dist"] = args.arm_dist
    cfg = Scene2Config(**cfg_kwargs)

    xml_text = build_scene_xml(cfg, urdf_to_mjcf(URDF_PATH))
    out = args.out if args.out is not None else default_scene_path()
    out.write_text(xml_text)
    print(f"wrote {out} ({len(xml_text)} bytes, arm_dist={cfg.arm_dist})")

    try:
        import mujoco
    except ImportError:
        print("WARNING: mujoco not importable, skipping compile validation")
        return
    m = mujoco.MjModel.from_xml_path(str(out))
    nq = int(m.nq)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(
        f"compile validation OK: nq={nq} nv={m.nv} nbody={m.nbody} ngeom={m.ngeom} "
        f"nu={m.nu} neq={m.neq} ncon@qpos0={d.ncon}"
    )
    # Expected DOF: 2 arms * 7 + cube root freejoint + 8 cubelet freejoints + hinge.
    expected_nq = 2 * 7 + 7 + 8 * 7 + 1
    if nq != expected_nq:
        print(f"WARNING: nq={nq} != expected {expected_nq}")
    assert np.isfinite(d.qpos).all()


if __name__ == "__main__":
    main()
