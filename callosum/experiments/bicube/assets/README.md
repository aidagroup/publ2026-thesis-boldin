# bicube scene assets (generated, committed)

The MJCF files in this directory are **generated, not hand-edited**; they are
committed because the probe/gate scripts and the CI structural tests compile
them directly. Regenerate them from the code after changing the corresponding
config:

| File | Generator | Source of truth |
|---|---|---|
| `cube2_separate.xml` | `scripts/experiments/bicube/build_cube2.py` (default `--layout separate`) | `callosum/experiments/bicube/config.py` (`BiCubeConfig`) + `callosum/assets/rubik2/` |
| `cube2_halves.xml` | `scripts/experiments/bicube/build_cube2.py --layout halves` | same as above |
| `scene2.xml` | `scripts/experiments/bicube/build_scene2.py` | `callosum/experiments/bicube/scene_config.py` (`Scene2Config`), `callosum/experiments/bicube/scene_xml.py`, vendored URDF `callosum/assets/so101_parallel_gripper/` |

From the repo root (the project `.venv` has mujoco 4.0.1):

```bash
PYTHONPATH=. .venv/bin/python scripts/experiments/bicube/build_cube2.py
PYTHONPATH=. .venv/bin/python scripts/experiments/bicube/build_scene2.py
```

## What `scene2.xml` bakes (E0 v2)

`build_scene2.py` is the **only** supported way to regenerate `scene2.xml`; the
script validates the compiled model (`nq=78`, `nv=69`, `nu=13`, `neq=18`,
`ngeom=48`, plus the clamp/pad/contact invariants) and exits non-zero on a
mismatch. The committed file is byte-identical to the builder output for the
committed `Scene2Config()` defaults; `tests/experiments/bicube/test_scene2_xml.py`
enforces that.

Baked contract (a change to any of these needs a rebuild):

- **mount**: two fixed arm bases at `arm_dist` from the cube centre, diametral
  layout — left at azimuth 270 deg (`-y`), right at azimuth 90 deg (`+y`);
  mount yaw = azimuth − 90 deg; arms bolted to the tabletop at `arm_base_z`.
- **table**: box `2*table_half` with its top at `table_top_z`.
- **stand**: `name="stand"`, box `2*stand_half_xy` x `2*stand_half_xy` x
  `stand_height`, centred on the table; its top (`stand_top_z`) is the cube's
  bottom face, i.e. the nominal cube centre is `cube_center_z = stand_top_z +
  pitch`. It carries the world contact class (everything movable may touch it).
- **contact map** (`scene_config.CONT_*`, contype/conaffinity bits): cubelets
  never collide with each other; an arm never collides with itself; the finger
  class (pads and finger boxes) collides with the cube, the stand/table and the
  other arm; finger-finger contacts are excluded. The contact map is tested in
  `tests/experiments/bicube/test_scene2_xml.py`.
- **collision vs visual geoms**: every collidable geom (arm link hulls, the
  pad/finger boxes, the cube, the table, the stand) is in geom group 3
  (hidden by MuJoCo's default `geomgroup=[1,1,1,0,0,0]`); the full-resolution
  visual STL meshes are render-only geoms `{side}_visual_{link}` in group 2
  (`contype=0`, `conaffinity=0`) and never affect the physics. Renderers must
  keep group 3 hidden explicitly (see `scripts/experiments/bicube/render_e0_demo.py`).
- **servo/contact tuning**: arm/gripper `kp`/`kv`/`forcerange`, `armature`,
  damping, frictionloss, pad width/friction/solref/solimp, cubelet
  `condim`/friction/solref, `impratio`, weld strength and the `nq`/`nv`
  invariant all come from `Scene2Config`; a probe with overrides rebuilds a
  throwaway scene next to this file (via `e0_config.temp_scene`, name
  `scene2_*.xml`, git-ignored and deleted on exit) instead of editing the
  committed asset.

After a **geometry** change in `Scene2Config` (layout, stand, table, servo
gains, pad geometry, contact classes) regenerate `scene2.xml`, rerun
`pytest tests/experiments/bicube/test_scene2_xml.py`, and re-validate the
static hand checks (`scripts/experiments/bicube/{validate_hand_collision,probe_reach2}.py`)
before a gate run. Runtime-only fields (phase durations, IK weights, success
tolerances, reset jitter) do not require a rebuild.
