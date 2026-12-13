"""Render one CoP assembly episode from two three-quarter views plus a close-up.

The scene is the unified table scene (no stand; the cube lies on the tabletop and
is shuffled kinematically), the oracle takes it off the table, lifts it to the
working height and executes the solver's move list (each move: grip the presented
layer, unlock it onto the layer hinge, roll the wrist +-90 deg, commit it back,
release). Frames land in ``--out`` as ``side_left_%04d.png``,
``side_right_%04d.png`` and ``closeup_%04d.png`` at 50 fps (one frame every two
100 Hz control ticks) with the stage caption burned in. Assemble the videos
locally with ffmpeg (see demo/README.md).

Usage (pod; EGL for headless rendering):

    MUJOCO_GL=egl PYTHONPATH=. python scripts/experiments/bicube/render_assembly_demo.py \
        --out /workspace/callosum-runs/assembly_demo_frames --seed 7
"""

from __future__ import annotations

import argparse
import pathlib
import sys

# (phase-name prefix, caption); first match wins.
STAGES: tuple[tuple[str, str], ...] = (
    ("A1", "1/5 green reaches the shuffled cube"),
    ("A2", "2/5 green grips it"),
    ("A3", "2/5 green grips it"),
    ("A4", "2/5 green lifts it to the working height"),
    ("M1_turner", "3/5 blue grips the layer to turn"),
    ("M1_unlock", "3/5 blue grips the layer to turn"),
    ("M1_roll", "4/5 blue turns the layer 90 deg"),
    ("Z_end", "5/5 done: cube assembled, green holds it"),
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

    from callosum.experiments.bicube.assembly_config import AssemblyConfig, episode_env

    args = parse_args()
    cfg = AssemblyConfig()
    args.out.mkdir(parents=True, exist_ok=True)
    with episode_env(cfg, "render") as env:
        plan = env.plan_for_seed(args.seed)
        caps: list[str] = []
        for ph in plan:
            n = max(1, round(ph.duration_s / cfg.control_dt))
            caps.extend([_caption(ph.name)] * n)
        renderer = mujoco.Renderer(env.model, 480, 640)
        option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(option)
        option.geomgroup[3] = 0
        substeps = max(1, round(cfg.control_dt / float(env.model.opt.timestep)))
        frame = {"step": -1}

        def _capture() -> None:
            tick = frame["step"] // substeps
            for name, (az, el, dist) in CAMS.items():
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(env.model, cam)
                cam.azimuth, cam.elevation, cam.distance = az, el, dist
                cam.lookat[:] = (0.0, 0.0, LOOKAT_Z)
                renderer.update_scene(env.data, camera=cam, scene_option=option)
                pil = Image.fromarray(renderer.render().copy())
                draw = ImageDraw.Draw(pil)
                draw.rectangle((0, 0, 640, 34), fill=(0, 0, 0))
                draw.text((10, 10), caps[min(tick, len(caps) - 1)], fill=(255, 255, 255))
                pil.save(
                    args.out / f"{name}_{frame['step'] // (substeps * args.sample_every):04d}.png"
                )

        original_step = env._mj.mj_step

        def sampled(model, data, *a, **k):
            original_step(model, data, *a, **k)
            frame["step"] += 1
            if frame["step"] % (substeps * max(1, args.sample_every)) == 0:
                _capture()

        env._mj.mj_step = sampled
        try:
            result = env.run_assembly(seed=args.seed)
        finally:
            env._mj.mj_step = original_step
            renderer.close()
        n_frames = (frame["step"] + 1) // (substeps * max(1, args.sample_every))
        print(
            f"frames={n_frames} x {len(CAMS)} cameras -> {args.out}\n"
            f"episode success={result.success} solved={getattr(result, 'solved', None)} "
            f"moves={getattr(result, 'moves', None)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
