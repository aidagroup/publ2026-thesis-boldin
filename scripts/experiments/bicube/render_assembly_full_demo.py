"""Render full 2x2 solve demos with a reference-style HUD (two views + close-up).

The scene is the full three-axis unified table scene (no stand; the cube lies on
the tabletop and is scrambled by a full-group 12-16 move sequence). The env lifts
the cube once and executes the real solver's whole optimal solution: one physical
wrist-roll turn per move (the layer welds switch to the move's axis hinge and back
at every turn) and, between presentation groups, the explicitly marked kinematic
re-presentation placeholder (the turner retreats, the environment re-places the
cube in the next presentation, the turner re-approaches).

The HUD shows the title, the stage, the turn counter and role line
``Turn k/N | L holding, R turning layer``, the presented axis/move token and the
full move sequence; frames land in ``--out`` as ``side_left_%04d.png``,
``side_right_%04d.png`` and ``closeup_%04d.png`` at 50 fps (one frame every two
100 Hz control ticks). With ``--ffmpeg`` the frames are assembled on the pod into
one mp4 per camera plus a side-by-side composite (left view + close-up).

Usage (pod; EGL for headless rendering):

    MUJOCO_GL=egl PYTHONPATH=. python scripts/experiments/bicube/render_assembly_full_demo.py \\
        --out /workspace/callosum-runs/assembly_full_demo_seed1 --seed 1 --ffmpeg
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

TITLE = "Two-arm Rubik's cube assembly - full 2x2 solve"
CAMS = {
    "side_left": (135.0, -14.0, 0.55),
    "side_right": (225.0, -14.0, 0.55),
    "closeup": (135.0, -6.0, 0.32),
}
LOOKAT_Z = 0.12
FPS = 50


def _move_axis(plan, move_index: int) -> str:
    """Axis letter of the ``move_index``-th planned move (1-based), else ``"?"``."""
    from callosum.experiments.bicube import oracle_assembly_full as oaf

    moves = oaf.plan_moves(plan)
    if 1 <= move_index <= len(moves):
        presentation = oaf.presentation_of_move(moves[move_index - 1])
        return f"{presentation.name} ({moves[move_index - 1].value})"
    return "?"


def _formatter(plan, n_turns: int, n_presentations: int):
    """Human-readable HUD stage line for each phase of a full-solve plan."""

    def stage(phase) -> str:
        name = phase.name
        if name.startswith(("A1", "A2")):
            return "Lifting cube off the table | L gripping, R parked"
        if name.startswith(("A3", "A4")):
            return "Lifting cube to the working height | L lifting, R parked"
        if name.startswith("C_holder_pull"):
            return (
                f"Presentation change | L pulls the cube clear, R holding still "
                f"({n_presentations} kinematic re-presentations)"
            )
        if name.startswith("C_turner_lift"):
            return "Presentation change | R lifting clear, L holding the cube"
        if name.startswith("C_turner_home"):
            return "Presentation change | R retreating home, L holding"
        if name.startswith("C_holder_return"):
            return "Presentation change | kinematic cube re-placement (placeholder)"
        if name.startswith("G_approach_M"):
            index = int(name.rsplit("M", 1)[-1])
            return (
                f"Turn {index}/{n_turns} | L holding, R approaching layer {_move_axis(plan, index)}"
            )
        if name.startswith("M"):
            index = int(name[1:].split("_", 1)[0])
            kind = name.split("_", 2)[-1]
            axis = _move_axis(plan, index)
            if kind.startswith(("squeeze", "unlock")):
                return f"Turn {index}/{n_turns} | L holding, R gripping layer {axis}"
            if kind.startswith(("roll", "hold")):
                return f"Turn {index}/{n_turns} | L holding, R turning layer {axis}"
            return f"Turn {index}/{n_turns} | L holding, R releasing layer {axis}"
        if name.startswith("Z_end"):
            return f"Solved: {n_turns} moves, {n_presentations} kinematic presentations"
        return name

    return stage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sample-every", type=int, default=2, help="control ticks per frame")
    parser.add_argument("--ffmpeg", action="store_true", help="assemble the mp4 videos too")
    parser.add_argument("--keep-frames", action="store_true", help="keep the PNG frames")
    return parser.parse_args()


def _assemble_videos(out: pathlib.Path) -> dict[str, pathlib.Path]:
    """Assemble one 50 fps mp4 per camera plus a side-by-side composite."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("ffmpeg not found; frames only")
        return {}
    videos: dict[str, pathlib.Path] = {}
    for name in CAMS:
        target = out / f"{name}.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                str(out / f"{name}_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                str(target),
            ],
            check=True,
        )
        videos[name] = target
    composite = out / "side_closeup.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(out / "side_left_%04d.png"),
            "-framerate",
            str(FPS),
            "-i",
            str(out / "closeup_%04d.png"),
            "-filter_complex",
            "hstack=inputs=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            str(composite),
        ],
        check=True,
    )
    videos["side_closeup"] = composite
    return videos


def main() -> int:
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from callosum.experiments.bicube import oracle_assembly_full as oaf
    from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig, episode_env

    args = parse_args()
    cfg = AssemblyFullConfig()
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in args.out.glob("*.png"):
        stale.unlink()
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    with episode_env(cfg, "renderfull") as env:
        plan = env.plan_for_seed(args.seed)
        moves = oaf.plan_moves(plan)
        n_turns = len(moves)
        n_presentations = oaf.presentation_changes(moves)
        stage = _formatter(plan, n_turns, n_presentations)
        move_text = " ".join(move.value for move in moves)
        caps: list[str] = []
        for ph in plan:
            ticks = max(1, round(ph.duration_s / cfg.control_dt))
            caps.extend([stage(ph)] * ticks)
        print(
            f"seed={args.seed} moves={n_turns} presentations={n_presentations} "
            f"plan={move_text}\nphases={len(plan)} durations={sum(p.duration_s for p in plan):.1f}s"
        )
        renderer = mujoco.Renderer(env.model, 480, 640)
        option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(option)
        option.geomgroup[3] = 0
        substeps = max(1, round(cfg.control_dt / float(env.model.opt.timestep)))
        sample = max(1, args.sample_every)
        frame = {"step": -1, "frame": 0}

        def _draw(pil: Image.Image, tick: int) -> None:
            draw = ImageDraw.Draw(pil)
            draw.rectangle((0, 0, 640, 54), fill=(0, 0, 0))
            draw.text((10, 6), TITLE, fill=(255, 255, 255), font=font)
            draw.text((10, 30), caps[min(tick, len(caps) - 1)], fill=(255, 235, 0), font=small)
            draw.rectangle((0, 424, 640, 480), fill=(0, 0, 0))
            shown = move_text if len(move_text) <= 78 else move_text[:75] + "..."
            draw.text((10, 428), f"moves: {shown}", fill=(180, 255, 180), font=small)
            draw.text(
                (10, 448),
                f"t = {(tick + 1) * cfg.control_dt:5.2f} s   |   "
                f"axis hinges x/y/z, kinematic re-presentation is a marked placeholder",
                fill=(180, 220, 255),
                font=small,
            )

        def _capture() -> None:
            tick = frame["step"] // substeps
            index = frame["frame"]
            for name, (az, el, dist) in CAMS.items():
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(env.model, cam)
                cam.azimuth, cam.elevation, cam.distance = az, el, dist
                cam.lookat[:] = (0.0, 0.0, LOOKAT_Z)
                renderer.update_scene(env.data, camera=cam, scene_option=option)
                pil = Image.fromarray(renderer.render().copy())
                _draw(pil, tick)
                pil.save(args.out / f"{name}_{index:04d}.png")
            frame["frame"] += 1

        original_step = env._mj.mj_step

        def sampled(model, data, *a, **k):
            original_step(model, data, *a, **k)
            frame["step"] += 1
            if frame["step"] % (substeps * sample) == 0:
                _capture()

        env._mj.mj_step = sampled
        try:
            result = env.run_full_solve(seed=args.seed)
        finally:
            env._mj.mj_step = original_step
            renderer.close()
        print(
            f"frames={frame['frame']} x {len(CAMS)} cameras -> {args.out}\n"
            f"success={result.success} solved={result.solved} "
            f"moves={result.executed_moves} presentations={result.presentation_changes} "
            f"violations={result.violations}"
        )
        videos = _assemble_videos(args.out) if args.ffmpeg else {}
        for name, path in videos.items():
            print(f"video {name}: {path}")
        if not result.success:
            print("DEMO RENDER FAILED (episode gate)")
            return 1
        if not args.keep_frames:
            for stale in args.out.glob("*.png"):
                stale.unlink()
            print(f"frames removed; videos kept in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
