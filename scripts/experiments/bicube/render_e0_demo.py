"""Render an E0 v3 hand-to-hand transfer episode from four cameras into PNG frames.

Run on the GPU pod: headless rendering via EGL, so set MUJOCO_GL=egl (the pod has
an NVIDIA driver). Four free cameras cover the transfer: two three-quarter side
views (135/225 deg, the open quadrants between the arms that face each other
along +-y), a close-up on the cube and a top view (90 deg azimuth, -60 deg
elevation). The full-resolution visual meshes are shown while the collision
group (3, the convex hulls) is hidden explicitly through an `MjvOption` passed
as `scene_option=`. Frames land in `--out` as `<camera>_%04d.png`; assemble the
video locally with ffmpeg (see demo/README.md).

Every frame gets a burned-in caption (PIL) of the current transfer stage, e.g.
"1/6 green takes the cube" .. "6/6 blue puts it back", plus a small "JOINT HOLD"
/ "TRANSFER DONE" badge on the two proof moments. The phase is derived from the
executed plan exactly like the env runs it: the plan's phases and their control
tick counts give the phase of every sampled physics step, so the captions follow
the real timeline instead of wall-clock guesses.

The script also collects one still per key moment of the E0 v3 timeline (holder
takes / holder lifted / receiver takes / joint hold / holder released / cube
placed / done) and composes the 7-moment x 3-camera sheet
`demo/e0_key_moments.png` (PIL), so the proof of the real transfer is one image.

The default (gate-physics) scene is rendered: this is the configuration the E0
gate runs on.

Usage (pod):
    MUJOCO_GL=egl PYTHONPATH=. python scripts/experiments/bicube/render_e0_demo.py \
        --out /workspace/callosum-jobs/e0_demo_frames --seed 7
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.e0_config import E0_CFG, episode_env

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_SHEET = REPO_ROOT / "demo" / "e0_key_moments.png"

# The E0 v3 transfer timeline in the demo's words. The plan phases are grouped
# into six human-readable stages: the holder is the green left arm, the
# receiver is the blue right arm (the scene tints the arms green/blue).
STAGE_COUNT = 6
STAGES: dict[str, tuple[int, str]] = {
    "A1": (1, "green takes the cube"),
    "A2": (1, "green takes the cube"),
    "A3": (2, "green lifts it"),
    "B1": (3, "blue takes it"),
    "B2": (3, "blue takes it"),
    "B3": (4, "joint hold"),
    "C1": (5, "green lets go"),
    "C2": (5, "green lets go"),
    "D1": (6, "blue puts it back"),
    "D2": (6, "blue puts it back"),
    "D3": (6, "blue puts it back"),
}
# The two proof moments of the transfer: both hands on the cube, then both hands off.
BADGES: dict[str, str] = {
    "B3": "JOINT HOLD",
    "D2": "TRANSFER DONE",
    "D3": "TRANSFER DONE",
}
# (phase name whose end is the moment, sheet label); the still is shot when the
# env finishes that phase, so it shows the outcome the check has just accepted.
MOMENTS: tuple[tuple[str, str], ...] = (
    ("A2_holder_squeeze", "1 holder takes"),
    ("A3_holder_lift_3", "2 holder lifted"),
    ("B2_receiver_squeeze", "3 receiver takes"),
    ("B3_joint_hold", "4 joint hold"),
    ("C1_holder_release", "5 holder released"),
    ("D1_receiver_lower_3", "6 cube placed"),
    ("D3_settle", "7 done"),
)
SHEET_CAMS = ("side_left", "side_right", "high")
ALL_CAMS = ("side_left", "side_right", "closeup", "high")


def _save_png(image: np.ndarray, path: pathlib.Path, tile_width: int = 0) -> None:
    """Write one RGB frame as PNG (optionally downscaled to a tile width)."""
    from PIL import Image

    picture = Image.fromarray(image)
    if tile_width and picture.width > tile_width:
        height = max(1, round(picture.height * tile_width / picture.width))
        picture = picture.resize((tile_width, height), Image.LANCZOS)
    picture.save(path)


def _camera(mujoco, model, azimuth: float, elevation: float, distance: float, lookat_z: float):
    """Free camera looking at the E0 working height (the cube on its stand)."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.0, 0.0, lookat_z)
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def _cameras(mujoco, model) -> dict:
    """Three-quarter side views, a close-up and a high front view.

    The arms face each other along +-y, so cameras on the +-x axes look straight
    down one arm's approach axis and the near arm occludes the grip. The open
    quadrants are the diagonals (135/225 deg); the high front view faces both hands
    head on, where the transfer reads from the front.
    """
    lookat_z = E0_CFG.cube_center_z
    return {
        "side_left": _camera(
            mujoco, model, azimuth=135.0, elevation=-14.0, distance=0.55, lookat_z=lookat_z
        ),
        "side_right": _camera(
            mujoco, model, azimuth=225.0, elevation=-14.0, distance=0.55, lookat_z=lookat_z
        ),
        "closeup": _camera(
            mujoco, model, azimuth=135.0, elevation=-6.0, distance=0.30, lookat_z=lookat_z
        ),
        "high": _camera(
            mujoco, model, azimuth=180.0, elevation=-35.0, distance=0.80, lookat_z=lookat_z
        ),
    }


def _scene_option(mujoco):
    """Render option hiding the collision geoms (group 3) explicitly."""
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.geomgroup[3] = 0  # collision hulls: physics-only, never rendered
    option.geomgroup[2] = 1  # full-resolution visual meshes
    return option


def _stage_caption(phase_name: str) -> tuple[str, str | None]:
    """Human-readable stage caption and proof badge of one plan phase."""
    prefix = phase_name.split("_", 1)[0]
    number, title = STAGES[prefix]
    return f"{number}/{STAGE_COUNT} {title}", BADGES.get(prefix)


def _phase_starts(plan: list[oracle.Phase], control_dt: float) -> list[tuple[int, str]]:
    """(first control tick, phase name) pairs of the plan (same as diag_e0)."""
    starts: list[tuple[int, str]] = []
    tick = 1
    for phase in plan:
        starts.append((tick, phase.name))
        tick += max(1, round(phase.duration_s / control_dt))
    return starts


def _phase_at(tick: int, starts: list[tuple[int, str]]) -> str:
    """Phase name owning the given 1-based control tick."""
    name = starts[0][1]
    for start, phase_name in starts:
        if tick >= start:
            name = phase_name
        else:
            break
    return name


def _annotate(image: np.ndarray, caption: str, badge: str | None) -> np.ndarray:
    """Burn the stage caption (and the proof badge) into one RGB frame."""
    from PIL import Image, ImageDraw

    from callosum.common.render_utils import fit_font

    picture = Image.fromarray(image).convert("RGBA")
    overlay = Image.new("RGBA", picture.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = picture.size
    pad = max(6, round(width / 90))

    title_font = fit_font(
        draw, caption, round(width * 0.72), max(14, round(height / 24)), bold=True
    )
    left, top, right, bottom = draw.textbbox((0, 0), caption, font=title_font)
    box = (pad, pad, pad + (right - left) + 2 * pad, pad + (bottom - top) + 2 * pad)
    draw.rounded_rectangle(box, radius=pad, fill=(15, 15, 15, 185))
    draw.text(
        (box[0] + pad - left, box[1] + pad - top),
        caption,
        font=title_font,
        fill=(245, 245, 245, 255),
    )

    if badge is not None:
        badge_font = fit_font(
            draw, badge, round(width * 0.34), max(11, round(height / 32)), bold=True
        )
        left, top, right, bottom = draw.textbbox((0, 0), badge, font=badge_font)
        badge_h = bottom - top
        x1 = width - pad
        box = (x1 - (right - left) - 2 * pad, pad, x1, pad + badge_h + 2 * pad)
        colour = (232, 170, 45, 230) if badge == "JOINT HOLD" else (70, 200, 110, 230)
        draw.rounded_rectangle(box, radius=pad, fill=colour)
        draw.text(
            (box[0] + pad - left, box[1] + pad - top),
            badge,
            font=badge_font,
            fill=(12, 12, 12, 255),
        )

    return np.asarray(Image.alpha_composite(picture, overlay).convert("RGB"))


def _compose_sheet(
    frames: dict, moment_labels: list[str], path: pathlib.Path, tile_width: int
) -> None:
    """Compose the 7-moment x 3-camera contact sheet and save it."""
    from PIL import Image, ImageDraw

    tiles: list[list[Image.Image]] = []
    for cam in SHEET_CAMS:
        row = []
        for label in moment_labels:
            frame = frames.get((cam, label))
            if frame is None:
                picture = Image.new("RGB", (tile_width, round(tile_width * 3 / 4)), (25, 25, 25))
            else:
                picture = Image.fromarray(frame)
                height = max(1, round(picture.height * tile_width / picture.width))
                picture = picture.resize((tile_width, height), Image.LANCZOS)
            row.append(picture)
        tiles.append(row)
    tile_height = max(tile.height for row in tiles for tile in row) + 26
    margin = 6
    sheet = Image.new(
        "RGB",
        (
            len(moment_labels) * tile_width + (len(moment_labels) + 1) * margin,
            len(SHEET_CAMS) * tile_height + (len(SHEET_CAMS) + 1) * margin,
        ),
        (12, 12, 12),
    )
    draw = ImageDraw.Draw(sheet)
    for row_index, cam in enumerate(SHEET_CAMS):
        for col_index, label in enumerate(moment_labels):
            tile = tiles[row_index][col_index]
            x = margin + col_index * (tile_width + margin)
            y = margin + row_index * (tile_height + margin)
            sheet.paste(tile, (x, y + 26))
            draw.rectangle((x, y, x + tile_width, y + 24), fill=(35, 35, 35))
            draw.text((x + 4, y + 5), f"{label} [{cam}]", fill=(230, 230, 230))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def parse_args() -> argparse.Namespace:
    """CLI: output directory, seed, frame sampling and sheet options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("e0_demo_frames"))
    parser.add_argument("--sheet", type=pathlib.Path, default=DEFAULT_SHEET)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--sample-every", type=int, default=20, help="physics steps per video frame"
    )
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--sheet-tile-width", type=int, default=360)
    return parser.parse_args()


def main() -> int:
    """Render the episode, save the captioned frames and the key-moments sheet."""
    args = parse_args()

    import mujoco  # after --help: importing it needs a usable MUJOCO_GL backend

    args.out.mkdir(parents=True, exist_ok=True)
    moment_labels = [label for _name, label in MOMENTS]
    moment_frames: dict[tuple[str, str], np.ndarray] = {}
    saved = 0
    started = time.perf_counter()
    cfg = E0_CFG  # the gate-physics scene, as committed

    with episode_env(cfg, "render") as env:
        env.model.vis.global_.offwidth = max(640, args.width)
        env.model.vis.global_.offheight = max(480, args.height)
        renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
        option = _scene_option(mujoco)
        cams = _cameras(mujoco, env.model)
        steps_per_tick = max(1, round(cfg.control_dt / float(env.model.opt.timestep)))
        # state["steps"] counts physics steps since the episode's reset; the
        # settle steps of `env.reset` are excluded so tick 1 is the first phase tick
        state: dict = {"steps": 0, "in_reset": False, "starts": []}

        def capture(cam_name: str) -> np.ndarray:
            renderer.update_scene(env.data, camera=cams[cam_name], scene_option=option)
            return renderer.render().copy()

        orig_step = env._mj.mj_step
        orig_reset = env.reset
        orig_check = env._phase_check
        moment_by_phase = {name: label for name, label in MOMENTS}

        def reset(seed=None):
            state["in_reset"] = True
            try:
                return orig_reset(seed)
            finally:
                state["in_reset"] = False
                state["steps"] = 0

        def sampled_step(model, data, *a, **k):
            nonlocal saved
            orig_step(model, data, *a, **k)
            if state["in_reset"]:
                return
            state["steps"] += 1
            if state["steps"] % args.sample_every:
                return
            phase_name = _phase_at(max(1, state["steps"] // steps_per_tick), state["starts"])
            caption, badge = _stage_caption(phase_name)
            for cam_name in ALL_CAMS:
                frame = _annotate(capture(cam_name), caption, badge)
                _save_png(frame, args.out / f"{cam_name}_{saved:04d}.png")
            saved += 1

        def checked(phase, nominal_z):
            fail = orig_check(phase, nominal_z)
            label = moment_by_phase.get(phase.name)
            if label is not None:
                for cam_name in ALL_CAMS:
                    moment_frames[(cam_name, label)] = capture(cam_name)
                    _save_png(
                        moment_frames[(cam_name, label)],
                        args.out / f"moment_{label.split()[0]}_{cam_name}.png",
                    )
            return fail

        pose = env.reset(seed=args.seed)
        plan = oracle.build_e0_plan(pose, cfg)
        plan_names = {ph.name for ph in plan}
        missing = [name for name, _label in MOMENTS if name not in plan_names]
        if missing:
            raise SystemExit(f"render_e0_demo: plan is missing the moment phases {missing}")
        state["starts"] = _phase_starts(plan, cfg.control_dt)
        env.reset = reset
        env._mj.mj_step = sampled_step
        env._phase_check = checked
        try:
            result = env.run_episode(plan, seed=args.seed)
        finally:
            env.reset = orig_reset
            env._mj.mj_step = orig_step
            env._phase_check = orig_check
        renderer.close()

    _compose_sheet(moment_frames, moment_labels, args.sheet, args.sheet_tile_width)
    print(f"frames: {saved} x {len(ALL_CAMS)} cameras -> {args.out}")
    print(f"key moments: {len(moment_frames)} stills -> {args.sheet}")
    print(f"episode: success={result.success} reason={result.reason!r} steps={result.steps}")
    print(f"wall={time.perf_counter() - started:.1f}s")
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
