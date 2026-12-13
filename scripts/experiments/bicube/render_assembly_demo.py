"""Render one CoP assembly episode with a reference-style HUD (two views + close-up).

The scene is the unified table scene (no stand; the cube lies on the tabletop and
is shuffled kinematically). The oracle takes the cube off the table, lifts it to
the working height and executes the solver's move list (each move: grip the
presented layer, unlock it onto the layer hinge, roll the wrist +-90 deg, commit
it back, release). The HUD shows the title, the stage and the turn counter
``Turn k/N | L holding, R turning layer``; frames land in ``--out`` as
``side_left_%04d.png``, ``side_right_%04d.png`` and ``closeup_%04d.png`` at
50 fps (one frame every two 100 Hz control ticks). Assemble the videos locally
with ffmpeg (see demo/README.md).

Usage (pod; EGL for headless rendering):

    MUJOCO_GL=egl PYTHONPATH=. python scripts/experiments/bicube/render_assembly_demo.py \
        --out /workspace/callosum-runs/assembly_demo_frames --seed 1
"""

from __future__ import annotations

import argparse
import pathlib
import sys

TITLE = "Two-arm Rubik's cube assembly"
CAMS = {
    "side_left": (135.0, -14.0, 0.55),
    "side_right": (225.0, -14.0, 0.55),
    "closeup": (135.0, -6.0, 0.32),
}
LOOKAT_Z = 0.12


def _stage(phase_name: str, n_turns: int) -> str:
    """Human-readable HUD line for one assembly phase."""
    if phase_name.startswith(("A1", "A2")):
        return "Lifting cube for airborne assembly | L gripping the cube"
    if phase_name.startswith(("A3", "A4")):
        return "Lifting cube for airborne assembly | L lifting to working height"
    if phase_name.startswith("M"):
        turn = int(phase_name[1])
        kind = phase_name.split("_", 2)[-1]
        if kind.startswith(("approach", "squeeze", "unlock")):
            return f"Turn {turn}/{n_turns} | L holding, R gripping the layer"
        if kind.startswith(("roll", "hold")):
            return f"Turn {turn}/{n_turns} | L holding, R turning layer"
        return f"Turn {turn}/{n_turns} | L holding, R releasing the layer"
    if phase_name.startswith("Z_end"):
        return f"Solved in {n_turns} turns | cube assembled in the air"
    return phase_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sample-every", type=int, default=2, help="control ticks per frame")
    return parser.parse_args()


def main() -> int:
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from callosum.experiments.bicube.assembly_config import AssemblyConfig, episode_env

    args = parse_args()
    cfg = AssemblyConfig()
    args.out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    with episode_env(cfg, "render") as env:
        plan = env.plan_for_seed(args.seed)
        n_turns = sum(1 for ph in plan if ph.name.startswith("M") and ph.name.endswith("_roll"))
        caps: list[str] = []
        for ph in plan:
            n = max(1, round(ph.duration_s / cfg.control_dt))
            caps.extend([_stage(ph.name, n_turns)] * n)
        renderer = mujoco.Renderer(env.model, 480, 640)
        option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(option)
        option.geomgroup[3] = 0
        substeps = max(1, round(cfg.control_dt / float(env.model.opt.timestep)))
        frame = {"step": -1}

        def _draw(pil: Image.Image, tick: int) -> None:
            draw = ImageDraw.Draw(pil)
            draw.rectangle((0, 0, 640, 54), fill=(0, 0, 0))
            draw.text((10, 6), TITLE, fill=(255, 255, 255), font=font)
            draw.text((10, 30), caps[min(tick, len(caps) - 1)], fill=(255, 235, 0), font=small)
            draw.rectangle((0, 452, 640, 480), fill=(0, 0, 0))
            sec = (tick + 1) * cfg.control_dt
            draw.text(
                (10, 458),
                f"t = {sec:5.2f} s   |   unified table scene, no stand",
                fill=(180, 220, 255),
                font=small,
            )

        def _capture() -> None:
            tick = frame["step"] // substeps
            for name, (az, el, dist) in CAMS.items():
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(env.model, cam)
                cam.azimuth, cam.elevation, cam.distance = az, el, dist
                cam.lookat[:] = (0.0, 0.0, LOOKAT_Z)
                renderer.update_scene(env.data, camera=cam, scene_option=option)
                pil = Image.fromarray(renderer.render().copy())
                _draw(pil, tick)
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
            f"turns={n_turns} success={result.success} solved={getattr(result, 'solved', None)} "
            f"moves={getattr(result, 'moves', None)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
