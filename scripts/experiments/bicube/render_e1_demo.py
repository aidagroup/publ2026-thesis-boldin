"""Render one E1 (side-layer-turn) episode from two three-quarter views + a close-up.

The scene is the unified table scene (no stand, the cube lies on the tabletop;
`E1Config`), the oracle takes the cube off the table, lifts it to the working
height, grips the presented layer, rolls the wrist 90 deg and releases. Frames
land in ``--out`` as ``side_left_%04d.png``, ``side_right_%04d.png`` and
``closeup_%04d.png`` at 50 fps (one frame every two 100 Hz control ticks); the
stage caption is burned in. Assemble the videos locally with ffmpeg (see
demo/README.md).

Usage (pod; EGL for headless rendering):

    MUJOCO_GL=egl PYTHONPATH=. python scripts/experiments/bicube/render_e1_demo.py \
        --out /workspace/callosum-runs/e1_demo_frames --seed 7
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from callosum.experiments.bicube import oracle_e1

# (phase-name prefix, caption) in timeline order; the first match wins.
STAGES: tuple[tuple[str, str], ...] = (
    ("A1", "1/6 green reaches the cube on the table"),
    ("A2", "2/6 green grips the cube"),
    ("A3", "2/6 green grips the cube"),
    ("A4", "2/6 green lifts it to the working height"),
    ("B1", "3/6 blue reaches the presented layer"),
    ("B2", "4/6 blue grips the layer"),
    ("B3", "4/6 blue grips the layer"),
    ("C1", "5/6 blue turns the layer 90 deg"),
    ("C2", "5/6 blue turns the layer 90 deg"),
    ("D1", "6/6 blue releases the turned layer"),
    ("D2", "6/6 done: layer turned, cube held by green"),
)
CAMS = {
    "side_left": (135.0, -14.0, 0.55),
    "side_right": (225.0, -14.0, 0.55),
    "closeup": (135.0, -6.0, 0.32),
}
LOOKAT_Z = 0.12


def _caption(phase_name: str) -> str:
    for prefix, caption in STAGES:
        if phase_name.startswith(prefix):
            return caption
    return phase_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sample-every", type=int, default=2, help="control ticks per frame")
    return parser.parse_args()


def main() -> int:
    import mujoco
    from PIL import Image, ImageDraw

    from callosum.experiments.bicube.e1_config import E1Config, episode_env

    args = parse_args()
    cfg = E1Config()
    args.out.mkdir(parents=True, exist_ok=True)
    with episode_env(cfg, "render") as env:
        pose = env.reset(seed=args.seed)
        plan = oracle_e1.build_e1_plan(pose, cfg)
        phase_ticks = [max(1, round(ph.duration_s / cfg.control_dt)) for ph in plan]
        caps: list[str] = []
        for ph, n in zip(plan, phase_ticks):
            caps.extend([_caption(ph.name)] * n)
        renderer = mujoco.Renderer(env.model, 480, 640)
        option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(option)
        option.geomgroup[3] = 0  # collision hulls are physics-only
        frame = {"step": -1}
        cams = {name: (az, el, dist) for name, (az, el, dist) in CAMS.items()}

        def _capture() -> None:
            for name, (az, el, dist) in cams.items():
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(env.model, cam)
                cam.azimuth, cam.elevation, cam.distance = az, el, dist
                cam.lookat[:] = (0.0, 0.0, LOOKAT_Z)
                renderer.update_scene(env.data, camera=cam, scene_option=option)
                pil = Image.fromarray(renderer.render().copy())
                draw = ImageDraw.Draw(pil)
                draw.rectangle((0, 0, 640, 34), fill=(0, 0, 0))
                draw.text(
                    (10, 10),
                    caps[min(frame["step"] // substeps, len(caps) - 1)],
                    fill=(255, 255, 255),
                )
                pil.save(
                    args.out / f"{name}_{frame['step'] // (substeps * args.sample_every):04d}.png"
                )

        substeps = max(1, round(cfg.control_dt / float(env.model.opt.timestep)))
        original_step = env._mj.mj_step

        def sampled(model, data, *a, **k):
            original_step(model, data, *a, **k)
            frame["step"] += 1
            every = substeps * max(1, args.sample_every)  # sample every N control ticks
            if frame["step"] % every == 0:
                _capture()

        env._mj.mj_step = sampled
        try:
            result = env.run_episode(plan, seed=args.seed)
        finally:
            env._mj.mj_step = original_step
            renderer.close()
        n_frames = (frame["step"] + 1) // (substeps * max(1, args.sample_every))
        print(
            f"frames={n_frames} x {len(cams)} cameras -> {args.out}\n"
            f"episode success={result.success} reason={result.reason!r} "
            f"layer={result.layer_angle_deg:.2f}deg cubelet_dev={result.max_cubelet_dev_mm:.3f}mm"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
