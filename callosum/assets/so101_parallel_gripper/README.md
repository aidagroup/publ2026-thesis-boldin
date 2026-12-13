# SO-ARM101 + Robonine parallel gripper (simulation assets)

Robot description used by `callosum.robots.so101_parallel_gripper` (ManiSkill agent
`so101_pg`) and by the bicube two-arm scene (`callosum.experiments.bicube`, generated
into `callosum/experiments/bicube/assets/scene2.xml`). Simulation only: there is no real
hardware in this project.

## Source

- Repository: <https://github.com/roboninecom/SO-ARM100-101-Parallel-Gripper>
- Commit: `42b4e72` (HEAD when re-vendored on 2026-12-13) — the upstream model files
  (URDF/xacro and all meshes) are unchanged since `305ad0f`, the commit this copy was
  first taken from.
- Files taken: `simulation/so_arm_101_description/urdf/so_101.urdf.xacro` and
  `simulation/so_arm_101_description/meshes/{visual,collision}/*.stl`.

## What is vendored

| Directory | Content |
|---|---|
| `meshes/visual/*.stl` | 8 upstream visual meshes, **byte-identical to upstream HEAD** (no decimation). |
| `meshes/collision/base_link.stl`, `link1_1..link5_1.stl` | 6 upstream convex-hull collision meshes, byte-identical to upstream HEAD. Hulls for `clamp_1`/`clamp_2` are intentionally **not** shipped (see below). |
| `so101_parallel_gripper.urdf` | Upstream xacro flattened into a plain URDF (our modification). |
| `LICENSE-Apache-2.0.txt`, `LICENSE-CERN-OHL-P-2.0.txt` | Verbatim copies of the upstream `LICENSES/*.txt` texts (byte-identical). |
| `NOTICE` | Apache-2.0 §4 attribution for the vendored third-party material. |

### SHA-256 of the visual STLs

These are the exact upstream files
(`simulation/so_arm_101_description/meshes/visual/`); verify with
`shasum -a 256 meshes/visual/*.stl`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `base_link.stl` | 1456384 | `1210cbf788bfd044ac2d7ac44e3f08177ddd6b03da0bcbb16f735a25df80d3d5` |
| `clamp_1.stl` | 440484 | `a9540533009f872423431d8405613ee52a609e2d296a287c17867f941aae50ca` |
| `clamp_2.stl` | 440484 | `0a1c2caf47b97853e4dc0974efc5ed89f9969b89cae3c0b8f8d9e8705bff3498` |
| `link1_1.stl` | 1669384 | `69cf197f51ea55e1ef48257765f4cabc2c85cfe79080112aa117e69100592c0c` |
| `link2_1.stl` | 1437284 | `0828c52b0cda7256ea65015d593b8405e18e9cf77296bccf13b99b49b77d062a` |
| `link3_1.stl` | 1857784 | `a0709e754ae3c9543f191432a982eec781480a57526ddd08b746f48d67e1917b` |
| `link4_1.stl` | 2032084 | `d6c4746012aed28d936443f550269a5c92433fbdac98242ef76d5492509dc775` |
| `link5_1.stl` | 2239584 | `86c298ec7d649ccece4e2da43f04f7d3f59f8605ed033a17b632a5e11a3b95c7` |

Total 11.3 MB (the previous vendored copy was decimated ~10x; that decimation was removed
because the MuJoCo scene renders the real hand instead of the collision hulls).

## Modifications

The vendored files are modified versions of the upstream files only where listed here;
all meshes are unmodified.

- `so101_parallel_gripper.urdf`: the upstream xacro flattened into plain URDF.
  - ROS-only parts removed (xacro args/includes, mujoco tag, world link, safety_controller);
    `base_link` is the root.
  - Mesh paths made relative.
  - `clamp_1`/`clamp_2` collision: the upstream convex hulls fill the gap between the jaws,
    so each clamp uses two box collision shapes (fingertip pad + finger body), computed from
    the visual mesh, instead. The gear rack (inside the gripper housing) has no collision.
  - Added fixed `clamp_1_pad` / `clamp_2_pad` frames at the centre of each jaw's inner face
    (used for the TCP and grasp checks).
- `meshes/visual/*.stl`: **unmodified** upstream files (byte-identical, hashes above).
- `meshes/collision/*.stl`: unmodified upstream convex hulls of the arm links. Hulls for
  `clamp_1`/`clamp_2` are intentionally not shipped.

### Why the clamp collision hulls are not used

The upstream `clamp_1`/`clamp_2` convex hulls are unusable as grasp colliders for the 57 mm
cube and are deliberately replaced by the two-box proxy (measured, see PLAN.md step 2R):

- the hull of one clamp fills the jaw opening: with a 57 mm cube it interpenetrates
  3.0–3.5 % of the cube's volume, and the physical clearance between the hulls is 14 mm
  instead of 57 mm;
- the two hull jaws mutually interpenetrate at any gripper opening below 68 mm, so the
  gripper cannot close on a 57 mm cube at all.

The collision hulls of the arm links (`base_link`, `link1_1..link5_1`) are byte-identical
to upstream and are used as-is.

### How the scene uses the meshes

`scripts/experiments/bicube/build_scene2.py` imports the URDF through `mujoco.MjSpec` for
the kinematics/dynamics and collision geoms, then `scene_xml.py` re-attaches the 8
`<visual>` meshes per arm (which `MjSpec` 4.0.1 drops) as render-only geoms:

- visual meshes → geoms `{side}_visual_{link}`, `group="2"` (visible), `contype="0"`,
  `conaffinity="0"` — they never enter the contact map;
- collision geoms → `group="3"` (hidden by the default `geomgroup=[1,1,1,0,0,0]`);
- contact map and physics are unchanged by the visual geoms.

## Licences

Every file is covered by exactly one licence, assigned per file as upstream does
(see upstream `LICENSING.md`, `NOTICE` and `simulation/so_arm_101_description/meshes/LICENSE.md`).
The full texts are in `LICENSE-Apache-2.0.txt` and `LICENSE-CERN-OHL-P-2.0.txt` (verbatim
copies of the upstream files) and attribution is in `NOTICE`.

| Files | Licence | Copyright |
|---|---|---|
| `meshes/visual/clamp_1.stl`, `meshes/visual/clamp_2.stl` | CERN-OHL-P-2.0 | (c) 2025 Robonine |
| `meshes/visual/base_link.stl` | Apache-2.0 | TheRobotStudio (SO-ARM100 project) |
| `meshes/visual/link1_1.stl`, `link2_1.stl`, `link3_1.stl`, `link4_1.stl` | Apache-2.0 | TheRobotStudio (SO-ARM100 project) |
| `meshes/visual/link5_1.stl` | Apache-2.0 | fused mesh: upstream SO-ARM101 wrist (TheRobotStudio) + Robonine main frame; Apache-2.0 in its entirety |
| `meshes/collision/base_link.stl`, `link1_1.stl` .. `link5_1.stl` | same as the visual mesh each hull was generated from | as above |
| `so101_parallel_gripper.urdf` | Apache-2.0 | derived from Robonine's Apache-2.0 robot description (software) |

Upstream SO-ARM100 project: <https://github.com/TheRobotStudio/SO-ARM100>.

Recommended CERN-OHL-P-2.0 notice for the clamp meshes:

```
Copyright (c) 2025 Robonine

This source describes Open Hardware and is licensed under the CERN-OHL-P v2.
You may redistribute and modify this source and make products using it under
the terms of the CERN-OHL-P v2 (https://ohwr.org/cern_ohl_p_v2.txt).

This source is distributed WITHOUT ANY EXPRESS OR IMPLIED WARRANTY, INCLUDING
OF MERCHANTABILITY, SATISFACTORY QUALITY AND FITNESS FOR A PARTICULAR PURPOSE.

SPDX-License-Identifier: CERN-OHL-P-2.0
```
