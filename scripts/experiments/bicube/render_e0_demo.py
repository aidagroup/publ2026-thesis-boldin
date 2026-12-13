"""Render an E0 v2 episode from side cameras into PNG frames (run on the GPU pod).

Headless rendering via EGL: set MUJOCO_GL=egl (the pod has an NVIDIA driver).
Two side three-quarter views look at the stand from +-x (perpendicular to the
arms, which face each other along +-y), plus a close-up camera on the cube; the
full-resolution VRM visual meshes are shown while the collision group (3, the
convex hulls) is hidden explicitly through an `MjvOption` passed as
`scene_option=`. Frames land in `--out` as `side_left_%04d.png`,
`side_right_%04d.png` and `closeup_%04d.png`; assemble the video locally with
ffmpeg (see demo/README.md).

The script also collects one still per key moment of the E0 v2 timeline and
composes the 6-moment x 2-camera sheet `demo/e0_key_moments.png` (PIL), so the
proof of the joint hold / handover is a single image.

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

# (plan index, phase name, sheet label) — the six proof moments of E0 v2.
MOMENTS: tuple[tuple[int, str, str], ...] = (
    (0, "A1_holder_descend_1", "1 holder descends"),
    (3, "A2_holder_squeeze", "2 holder grip"),
    (6, "B1_receiver_descend_3", "3 receiver descends"),
    (8, "B3_joint_hold", "4 joint hold"),
    (9, "C1_holder_release", "5 holder releases"),
    (16, "D2_settle", "6 cube lifted"),
)
SHEET_CAMS = ("side_left", "side_right")
ALL_CAMS = ("side_left", "side_right", "closeup")


def _save_png(image: np.ndarray, path: pathlib.Path, tile_width: int = 0) -> None:
    """Write one RGB frame as PNG (optionally downscaled to a tile width)."""
    from PIL import Image

    picture = Image.fromarray(image)
    if tile_width and picture.width > tile_width:
        height = max(1, round(picture.height * tile_width / picture.width))
        picture = picture.resize((tile_width, height), Image.LANCZOS)
    picture.save(path)


def _camera(mujoco, model, azimuth: float, elevation: float, distance: float, lookat_z: float):
    """Free camera with the E0 v2 look-at height (the cube on its stand)."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.0, 0.0, lookat_z)
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def _cameras(mujoco, model) -> dict:
    """Two three-quarter views from the open quadrants plus a close-up.

    The arms face each other along +-y, so cameras on the +-x axes look straight
    down one arm's approach axis and the near arm occludes the grip. The open
    quadrants are the diagonals (135/225 deg): both hands and the cube are
    visible, with the pedestal behind.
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
    }


def _scene_option(mujoco):
    """Render option hiding the collision geoms (group 3) explicitly."""
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.geomgroup[3] = 0  # collision hulls: physics-only, never rendered
    option.geomgroup[2] = 1  # full-resolution visual meshes
    return option


def _moment_frames(plan: list, index: int, name: str):
    """Resolve the phase a moment belongs to: by name, else by plan index."""
    for phase in plan:
        if phase.name == name:
            return phase
    return plan[min(index, len(plan) - 1)]


def _compose_sheet(
    frames: dict, moment_labels: list[str], path: pathlib.Path, tile_width: int
) -> None:
    """Compose the 6-moment x 2-camera contact sheet and save it."""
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
    """Render the episode, save frames and the key-moments sheet."""
    import mujoco

    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    moment_labels = [label for _index, _name, label in MOMENTS]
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
        # the moment phases are resolved against the actual plan once it is built
        moment_phase: dict[str, str] = {}
        step_state = {"steps": 0}

        def capture(cam_name: str) -> np.ndarray:
            renderer.update_scene(env.data, camera=cams[cam_name], scene_option=option)
            return renderer.render().copy()

        orig_step = env._mj.mj_step

        def sampled_step(model, data, *a, **k):
            nonlocal saved
            orig_step(model, data, *a, **k)
            step_state["steps"] += 1
            if step_state["steps"] % args.sample_every:
                return
            for cam_name in ALL_CAMS:
                _save_png(capture(cam_name), args.out / f"{cam_name}_{saved:04d}.png")
            saved += 1

        orig_check = env._phase_check

        def checked(phase, nominal_z):
            fail = orig_check(phase, nominal_z)
            label = moment_phase.get(phase.name)
            if label is not None:
                for cam_name in SHEET_CAMS:
                    moment_frames[(cam_name, label)] = capture(cam_name)
                _save_png(capture("closeup"), args.out / f"moment_{label.split()[0]}_closeup.png")
            return fail

        pose = env.reset(seed=args.seed)
        plan = oracle.build_e0_plan(pose, cfg)
        moment_phase = {
            _moment_frames(plan, index, name).name: label for index, name, label in MOMENTS
        }
        env._mj.mj_step = sampled_step
        env._phase_check = checked
        try:
            result = env.run_episode(plan, seed=args.seed)
        finally:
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
