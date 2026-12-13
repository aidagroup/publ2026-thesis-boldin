"""Full 3-axis asset smoke: turn the x (or y/z) layer of the cube with a wrist roll.

The committed cube asset only has the z layer mechanism, so E0/E1/assembly can
only turn the cube's U/D layers. The full 12-move 2x2 solve needs the x and y
mechanisms too; `assets/cube2_separate_3axis.xml` adds them
(`layer_frame_x`/`layer_hinge_x` about +x, `layer_frame_y`/`layer_hinge_y` about
+y, each with its own eight switchable welds, all three hinges covering +-90
deg; see `build_cube2.py --layer-axes x y z`).

This probe turns one of those layers physically on the stand-less unified scene
(`E1Config` + `Scene2Config.layer_axes == ("x", "y", "z")`), reusing the verified
E1 execution machinery (`E1CubeEnv`): the holder (left arm) picks the cube off
the table and lifts it to the working height, the rotator (right arm, horizontal
hand) grips the presented layer, the environment moves that layer's welds from
the cube root to the axis' hinge frame, and the rotator rolls its wrist by 90
deg. The episode must end with

- the layer hinge at 90 deg (supported value of the gated layer),
- the cube still in the holder's hand at the working height,
- the cube assembled (welded cubelet deviation within the E1 tolerance),
- the rotator pads off the cube and the holder pads still pressing.

Which layer is "presented" only changes the cube's *internal* partition: the
cube is symmetric under cube rotations, so the arm targets are exactly the E1
targets and the presented layer is always the front half of the cube at +y with
its hinge axis along the rotator's wrist-roll axis (world +y) — the smoke builds
the E1 plan unchanged and only re-aims the layer bookkeeping at the requested
axis. `--axis x` is the new mechanism; `--axis z` on the full asset is the
control run that must reproduce the E1 numbers.

Run from the repo root (pod: the project venv has mujoco):

    PYTHONPATH=. python scripts/experiments/bicube/smoke_layer_axes.py --axis x --episodes 4

Exit code 0 only when every episode succeeds. Nothing is written to the repo:
the 3-axis scene is a disposable `assets/scene2_*.xml` (git-ignored) deleted on
exit, like the E1 runs.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

from callosum.experiments.bicube import ik, logic, oracle_e1
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.env_e1 import E1CubeEnv
from callosum.experiments.bicube.scene_config import (
    LAYER_AXES_FULL,
    SIDES,
    layer_frame_name,
    layer_hinge_name,
    layer_servo_name,
    layer_weld_name,
)

# Which cube orientation presents each layer's front face (+y) to the rotator:
# (world yaw about z, lay tilt about x). The layer axis (cube x/y/z) then points
# along world +y, i.e. along the rotator's wrist-roll axis.
#   x: yaw 90 deg maps cube +x -> world +y (the E1 lay tilt keeps it on a face);
#   y: the upright cube has its +y axis already towards the rotator;
#   z: the E1 presentation (lay tilt -90 deg maps cube +z -> world +y).
_PRESENTATION_YAWS_TILTS: dict[str, tuple[float, float]] = {
    "x": (math.pi / 2.0, -math.pi / 2.0),
    "y": (0.0, 0.0),
    "z": (0.0, -math.pi / 2.0),
}
LAYER_SIGN = 1  # the presented (front, +y) layer of each axis
PITCH = BiCubeConfig().pitch


class LayerAxisE1Env(E1CubeEnv):
    """`E1CubeEnv` re-aimed at one cube axis' layer mechanism of the full asset.

    Only the axis-sensitive hooks are overridden: the model lookups
    (frame/hinge/servo/weld names), the reset cube orientation that presents the
    layer, and the weld bookkeeping. Everything else (IK, the C1 trajectory
    executor, pad bookkeeping, phase checks and the E1 success gate) is the
    verified E1 code.
    """

    def __init__(self, cfg: E1Config, axis: str, xml_path: str | pathlib.Path) -> None:
        if axis not in _PRESENTATION_YAWS_TILTS:
            raise ValueError(f"axis must be one of {tuple(_PRESENTATION_YAWS_TILTS)}, got {axis!r}")
        self._axis = axis
        super().__init__(cfg=cfg, xml_path=xml_path)

    # -- presentation ----------------------------------------------------------

    @property
    def canonical_yaw_rad(self) -> float:
        """World yaw of the reset cube that presents this axis' front layer."""
        return _PRESENTATION_YAWS_TILTS[self._axis][0]

    @property
    def lay_tilt_rad(self) -> float:
        """Lay tilt about world x of the reset cube (keeps it on a face)."""
        return _PRESENTATION_YAWS_TILTS[self._axis][1]

    def planning_pose(self, pose: oracle_e1.CubeLay) -> oracle_e1.CubeLay:
        """The E1-equivalent cube pose of the physical reset pose.

        The cube is symmetric under cube rotations, so a reset cube whose body
        frame is rotated by the presentation symmetry is *physically* the same
        cube; the E1 oracle targets only need the jitter (position + yaw) of the
        physical cube, not the symmetry rotation that selects the layer.
        """
        return oracle_e1.CubeLay(
            pose.center,
            pose.yaw_rad - self.canonical_yaw_rad,
            -math.pi / 2.0,  # E1 lay tilt; the plan targets do not use the tilt
        )

    # -- model / scene setup ---------------------------------------------------

    def _setup_model(self) -> None:
        """One-time model surgery: axis lookups, passive layer servos, cube geometry."""
        if getattr(self, "_axis_model_ready", False):
            return
        cfg = self.e1_cfg
        mj, m = self._mj, self.model
        axis = self._axis

        def obj_id(obj, name: str) -> int:
            oid = int(mj.mj_name2id(m, obj, name))
            if oid < 0:
                raise ValueError(f"{self.xml_path}: object {name!r} not found")
            return oid

        self._layer_cubelets = tuple(
            logic.layer_cubelets(logic.nominal_positions(PITCH), axis, LAYER_SIGN)
        )
        self._root_weld = {
            name: obj_id(mj.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(name))
            for name in logic.cubelet_names()
        }
        # all three weld sets exist in the full asset; only the requested axis'
        # set is switched during the episode
        self._all_layer_welds = {
            ax: {
                name: obj_id(mj.mjtObj.mjOBJ_EQUALITY, layer_weld_name(ax, name))
                for name in logic.cubelet_names()
            }
            for ax in LAYER_AXES_FULL
        }
        self._layer_weld = self._all_layer_welds[axis]
        # The hinges must be passive: the E0 cube asset ships weak position servos
        # on them, and a servo would drag the turned layer back to zero. The hand
        # is the only thing that may drive a layer.
        for ax in LAYER_AXES_FULL:
            servo = obj_id(mj.mjtObj.mjOBJ_ACTUATOR, layer_servo_name(ax))
            m.actuator_forcerange[servo] = (0.0, 0.0)
        self._hinge_joint = obj_id(mj.mjtObj.mjOBJ_JOINT, layer_hinge_name(axis))
        self._hinge_qadr = int(m.jnt_qposadr[self._hinge_joint])
        self._layer_frame = obj_id(mj.mjtObj.mjOBJ_BODY, layer_frame_name(axis))
        self._cube_center_nominal = np.array([0.0, 0.0, cfg.table_cube_center_z])
        self._pose = oracle_e1.CubeLay(
            (0.0, 0.0, cfg.table_cube_center_z), self.canonical_yaw_rad, self.lay_tilt_rad
        )
        self._axis_model_ready = True

    # -- reset -----------------------------------------------------------------

    def _reset_welds(self) -> None:
        """Assembled cube: root welds on, every axis' layer welds off."""
        for name in logic.cubelet_names():
            self.data.eq_active[self._root_weld[name]] = 1
            for ax in LAYER_AXES_FULL:
                self.data.eq_active[self._all_layer_welds[ax][name]] = 0

    def reset(self, seed: int | None = None) -> oracle_e1.CubeLay:
        """Reset arms to E1 home, place the jittered cube presenting ``axis``, settle."""
        self._setup_model()
        cfg = self.e1_cfg
        rng = np.random.default_rng(seed)
        jitter = rng.uniform(-cfg.cube_jitter_xy, cfg.cube_jitter_xy, size=2)
        yaw = self.canonical_yaw_rad + math.radians(
            rng.uniform(-cfg.cube_jitter_yaw_deg, cfg.cube_jitter_yaw_deg)
        )
        self._mj.mj_resetData(self.model, self.data)
        pose = oracle_e1.CubeLay(
            (float(jitter[0]), float(jitter[1]), cfg.table_cube_center_z),
            float(yaw),
            self.lay_tilt_rad,
        )
        self._place_cube(pose)
        self._reset_welds()
        for side in SIDES:
            self.data.qpos[self.iks[side].qpos_adr] = self._home_q[side]
            for j in range(len(ik.ARM_JOINT_NAMES)):
                self.data.ctrl[self._arm_act[(side, j)]] = self._home_q[side][j]
            self.data.ctrl[self._gripper_act[side]] = cfg.gripper_open_q
            for jname, sign in (("right_clamp", 1.0), ("left_clamp", -1.0)):
                jid = self._mj.mj_name2id(
                    self.model, self._mj.mjtObj.mjOBJ_JOINT, f"{side}_{jname}"
                )
                self.data.qpos[int(self.model.jnt_qposadr[jid])] = sign * cfg.gripper_open_q
        self._settle()
        self._reset_episode_state(pose)
        return pose

    # -- measurements used by the smoke report ---------------------------------

    def hinge_axis_world(self) -> np.ndarray:
        """World direction of the requested layer hinge (should be ~ +y)."""
        rot = self.data.xmat[self._cube_root].reshape(3, 3)
        return rot @ np.asarray(self.model.jnt_axis[self._hinge_joint], dtype=float)

    def layer_offset_world(self) -> np.ndarray:
        """Offset from the cube centre to the centre of the turned layer (should be ~ +y)."""
        layer = np.mean([self.data.xpos[b] for b in self._layer_body_ids()], axis=0)
        return layer - self.data.xpos[self._cube_root]

    def _layer_body_ids(self) -> list[int]:
        return [self._cubelet_bodies[name] for name in self._layer_cubelets]


def parse_args() -> argparse.Namespace:
    """CLI: which layer mechanism to turn plus the episode/seed range."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--axis",
        choices=sorted(_PRESENTATION_YAWS_TILTS),
        default="x",
        help="layer hinge to turn: x/y are the new mechanisms, z is the E1 control",
    )
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed0", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="also print one JSON summary line")
    return parser.parse_args()


def main() -> int:
    """Run the episodes; returns 0 only when all of them succeed."""
    args = parse_args()
    axis = args.axis
    cfg = E1Config(layer_axes=LAYER_AXES_FULL)
    # The plan targets are the verified E1 ones: for every presented layer the
    # lifted cube ends in the canonical presentation pose with the layer's front
    # face at +y (the cube is symmetric, only its internal partition differs).
    plan_cfg = E1Config()
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>24} {'phase':>20} {'steps':>6} "
        f"{'hold':>4} {'layer':>8} {'dev':>6} {'maxdev':>7} {'cubrot':>7} {'gripR':>5} "
        f"{'L/R':>5} {'z_mm':>7} {'xy_mm':>6}"
    )
    print(f"axis={axis} hinge={layer_hinge_name(axis)} frame={layer_frame_name(axis)}")
    print(
        "layer cubelets: "
        + ", ".join(logic.layer_cubelets(logic.nominal_positions(PITCH), axis, LAYER_SIGN))
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    successes = 0
    started = time.perf_counter()
    with temp_scene(cfg, f"smokeaxis_{axis}") as xml_path:
        env = LayerAxisE1Env(cfg, axis, xml_path)
        hinge_axis = env.hinge_axis_world()
        layer_offset = env.layer_offset_world()
        print(
            "hinge_axis_world="
            + " ".join(f"{v:+.4f}" for v in hinge_axis)
            + "  layer_offset_world_mm="
            + " ".join(f"{1000.0 * v:+.2f}" for v in layer_offset)
            + f"  hinge={layer_hinge_name(axis)} frame={layer_frame_name(axis)}"
        )
        for ep in range(args.episodes):
            seed = args.seed0 + ep
            pose = env.reset(seed=seed)
            plan = oracle_e1.build_e1_plan(env.planning_pose(pose), plan_cfg)
            result = env.run_episode(plan, seed=seed)
            successes += int(result.success)
            center = np.asarray(result.cube_center, dtype=float)
            xy_mm = 1000.0 * float(np.linalg.norm(center[:2]))
            print(
                f"{ep:>3d} {seed:>5d} {result.success!s:>5s} {result.reason:>24s} "
                f"{result.phase:>20s} {result.steps:>6d} {result.joint_hold_ticks:>4d} "
                f"{result.layer_angle_deg:>7.2f}d {result.cubelet_dev_mm:>5.2f}m "
                f"{result.max_cubelet_dev_mm:>6.2f}m {result.cube_rotation_deg:>6.2f}d "
                f"{result.rotator_grip_pads:>5d} "
                f"{result.holder_pads_final:>2d}/{result.rotator_pads_final:>2d} "
                f"{1000.0 * center[2]:>7.1f} {xy_mm:>6.1f}"
            )
            if result.violations:
                print(f"     violations: {', '.join(result.violations)}")
            results.append(
                {
                    "seed": seed,
                    "success": bool(result.success),
                    "reason": result.reason,
                    "phase": result.phase,
                    "steps": int(result.steps),
                    "layer_angle_deg": float(result.layer_angle_deg),
                    "cubelet_dev_mm": float(result.cubelet_dev_mm),
                    "max_cubelet_dev_mm": float(result.max_cubelet_dev_mm),
                    "cube_rotation_deg": float(result.cube_rotation_deg),
                    "joint_hold_ticks": int(result.joint_hold_ticks),
                    "rotator_grip_pads": int(result.rotator_grip_pads),
                    "holder_pads_final": int(result.holder_pads_final),
                    "rotator_pads_final": int(result.rotator_pads_final),
                    "cube_z_mm": float(1000.0 * center[2]),
                    "cube_xy_mm": float(xy_mm),
                    "violations": list(result.violations),
                }
            )
    elapsed = time.perf_counter() - started
    rate = successes / args.episodes if args.episodes else 0.0
    summary = {
        "axis": axis,
        "layer_cubelets": list(
            logic.layer_cubelets(logic.nominal_positions(PITCH), axis, LAYER_SIGN)
        ),
        "hinge": layer_hinge_name(axis),
        "frame": layer_frame_name(axis),
        "hinge_axis_world": [float(v) for v in hinge_axis],
        "layer_offset_world_mm": [float(1000.0 * v) for v in layer_offset],
        "episodes": args.episodes,
        "successes": successes,
        "rate": rate,
        "wall_s": elapsed,
        "results": results,
    }
    print("-" * len(header))
    print(
        f"axis={axis} episodes={args.episodes} success={successes}/{args.episodes} "
        f"rate={rate:.2f} wall={elapsed:.1f}s"
    )
    if args.json:
        print("SMOKE_JSON " + json.dumps(summary, sort_keys=True))
    if successes == args.episodes and args.episodes > 0:
        print(f"LAYER-AXIS SMOKE PASS ({axis})")
        return 0
    print(f"LAYER-AXIS SMOKE FAILED ({axis})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
