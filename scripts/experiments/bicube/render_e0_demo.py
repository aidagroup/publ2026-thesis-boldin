"""Render an E0 episode from two free cameras into PNG frames (run on the GPU pod).

Headless rendering via EGL: set MUJOCO_GL=egl (the pod has an NVIDIA driver).
Frames land in `--out` as `side_%04d.png` / `top_%04d.png`; assemble the video
locally with ffmpeg.

Usage (pod):
    MUJOCO_GL=egl PYTHONPATH=. python scripts/experiments/bicube/render_e0_demo.py \
        --out /workspace/callosum-jobs/e0_demo_frames --seed 7
"""

from __future__ import annotations

import argparse
import os
import pathlib

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.env2 import TwoArmCubeEnv
from callosum.experiments.bicube.scene_config import Scene2Config

# The G2-passing configuration (PLAN.md, step 2).
WORKING_CFG = Scene2Config(
    grasp_tilt_rad=__import__("math").radians(85.0),
    grasp_z_offset=-0.012,
    lift_height=0.03,
    close_q_clearance=0.006,
    finger_friction=3.0,
    gripper_kp=2000.0,
    arm_kp=3000.0,
)


def _save_png(img: np.ndarray, path: pathlib.Path) -> None:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("e0_demo_frames"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sample-every", type=int, default=20, help="physics steps per frame")
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--width", type=int, default=720)
    args = parser.parse_args()

    import mujoco

    env = TwoArmCubeEnv(cfg=WORKING_CFG)
    # the default offscreen framebuffer is 640x480: widen it to the render size
    env.model.vis.global_.offwidth = max(640, args.width)
    env.model.vis.global_.offheight = max(480, args.height)
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)

    def camera(azimuth: float, elevation: float, distance: float) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.0, 0.0, 0.12)
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        return cam

    cams = {
        # overhead views are blocked by the wrist plates standing ~200 mm above
        # the TCPs: use two side three-quarter views instead
        "side": camera(azimuth=150.0, elevation=-18.0, distance=0.5),
        "front": camera(azimuth=30.0, elevation=-28.0, distance=0.55),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    saved = 0
    step = 0

    orig_step = env._mj.mj_step

    def sampled(m, d, *a, **k):
        nonlocal saved, step
        orig_step(m, d, *a, **k)
        step += 1
        if step % args.sample_every == 0:
            for name, cam in cams.items():
                renderer.update_scene(d, camera=cam)
                _save_png(renderer.render(), args.out / f"{name}_{saved:04d}.png")
            saved += 1

    env._mj.mj_step = sampled
    res = env.run_episode(
        oracle.build_e0_plan(env.reset(seed=args.seed), WORKING_CFG), seed=args.seed
    )
    renderer.close()
    print(f"episode: success={res.success} reason={res.reason!r} steps={res.steps}")
    print(f"frames: {saved} pairs -> {args.out}")
    return 0 if res.success else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
