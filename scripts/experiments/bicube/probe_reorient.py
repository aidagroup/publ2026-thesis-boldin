"""Scratch physics probe: in-air in-grip rotations for the whole-cube reorientation.

Three variants, each a full episode on the full-axis unified scene:

A  "pitch+": holder holds the cube at the work pose, carries it up to the
   pitch pose P_h=(0,+80,+200) mm, pitches its wrist/wrist-pitch joint by
   R_x(+90) IN the grip (IK-verified target), hands the cube to the turner,
   rotates its open hand back to the canonical grasp, re-grips, the turner
   releases, the holder carries the cube back to the work pose.
B  "pitch-": the same with the turner at P_t=(0,-80,+200) mm and R_x(-90).
C  "roll": the turner grips the cube at the work pose with its horizontal (tilt
   0) grasp, the holder releases and retreats, the turner rolls its wrist by
   +-90 deg (the in-hand flip), the holder re-grips, the turner releases.

Each variant measures the cube attitude after the in-grip rotation and at the
end (expected presentation error) plus the logical state.

Empty scramble, so `logical_state()` must stay SOLVED throughout.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from callosum.experiments.bicube import cube_logic, logic, oracle, oracle_e1
from callosum.experiments.bicube import oracle_assembly_full as oaf
from callosum.experiments.bicube.assembly_full_config import ASSEMBLY_FULL_CFG
from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.env_assembly_full import AssemblyFullEnv
from callosum.experiments.bicube.env_e1 import E1EpisodeResult
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = ASSEMBLY_FULL_CFG
P_H = np.array([0.0, 0.080, 0.200])  # cube centre for the holder's X+ pitch
P_T = np.array([0.0, -0.080, 0.200])  # cube centre for the turner's X- pitch
DEEP_CLOSE = 0.009


def world_quat(axis: str, deg: float) -> np.ndarray:
    return logic.quat_about_axis(axis, math.radians(deg))


def rot(axis: str, deg: float) -> np.ndarray:
    angle = math.radians(deg)
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def presentation_error_deg(quat: np.ndarray, presentation) -> float:
    axis = np.eye(3)[presentation.axis] * presentation.sign
    world = quat_matrix(np.asarray(quat, float)) @ axis
    return math.degrees(math.acos(float(np.clip(world[1], -1.0, 1.0))))


def grasp_at(cube: np.ndarray, side: str, tilt: float, offset: float) -> oracle.ArmTarget:
    """45-deg / horizontal grasp target for the cube at ``cube`` (yaw 0)."""
    base = np.array([0.0, -1.0, 0.0]) if side == "left" else np.array([0.0, 1.0, 0.0])
    pos = cube + base * offset
    quat = grasp_quat_world(side, 0.0, tilt, CFG.azimuth_rad(side))
    return oracle.ArmTarget(tuple(map(float, pos)), tuple(map(float, quat)), CFG.gripper_open_q)


def with_q(target: oracle.ArmTarget, gripper_q: float) -> oracle.ArmTarget:
    return oracle.ArmTarget(target.pos, target.quat, float(gripper_q))


def rotated(target: oracle.ArmTarget, cube: np.ndarray, axis: str, deg: float):
    """The same grasp rotated about a world axis through ``cube`` (in-grip rotation)."""
    r = rot(axis, deg)
    rq = world_quat(axis, deg)
    pos = np.asarray(cube, float) + r @ (np.asarray(target.pos, float) - np.asarray(cube, float))
    quat = logic.quat_multiply(rq, np.asarray(target.quat, float))
    return oracle.ArmTarget(tuple(map(float, pos)), tuple(map(float, quat)), target.gripper_q)


class ProbeEnv(AssemblyFullEnv):
    """Env subclass: relaxed motion guards + cube measurements at probe phases."""

    def __init__(self, *args, **kwargs) -> None:
        self.records: list[dict] = []
        self.relaxed = False
        super().__init__(*args, **kwargs)

    def _hard_fail(self, phase_name, steps, pose):
        if not self.relaxed:
            return super()._hard_fail(phase_name, steps, pose)
        if not self.is_finite():
            return self._finish(
                self._blank_result(), False, "nonfinite", phase_name, steps, pose
            )
        for side in ("left", "right"):
            if self._latched[side] and self._lost_ticks[side] >= 10:
                return self._finish(
                    self._blank_result(), False, f"grip_lost_{side}", phase_name, steps, pose
                )
        return None

    def _blank_result(self):
        return E1EpisodeResult(
            success=False, reason="", phase="", steps=0,
            cube_center=self.cube_center(), layer_angle_deg=0.0,
            cubelet_dev_mm=0.0, max_cubelet_dev_mm=0.0, cube_rotation_deg=0.0,
            max_cube_rotation_deg=0.0, joint_hold_ticks=0, rotator_grip_pads=0,
            holder_pads_final=0, rotator_pads_final=0,
            max_cubelet_speed=0.0, max_cubelet_wspeed=0.0,
        )

    def _take_measurement(self, phase_name: str) -> None:
        centre = self.cube_center()
        quat = np.asarray(self.data.xquat[self._cube_root], float).copy()
        try:
            state = self.logical_state()
            solved = cube_logic.is_solved(state)
        except ValueError as error:
            solved = None
            state = f"unreadable: {error}"
        force = self.e1_cfg.grip_contact_min_force
        forbidden = self.forbidden_contact_pair()
        self.records.append(
            {
                "phase": phase_name,
                "centre_mm": [float(1000.0 * v) for v in centre],
                "quat": [float(v) for v in quat],
                "holder_pads": int(self.pads_on_cube("left", force)),
                "turner_pads": int(self.pads_on_cube("right", force)),
                "weld_dev_mm": float(self.cubelet_deviation_mm()),
                "solved": solved,
                "forbidden_contact": forbidden,
            }
        )

    def _phase_check(self, ph):
        if ph.check == "probe_measure":
            self._take_measurement(ph.name)
            return None
        return super()._phase_check(ph)


def phase(name, h_tgt, t_tgt, dur, check=None):
    return oaf.FullPhase(
        name=name,
        side_cmds={CFG.holder_side: h_tgt, CFG.turner_side: t_tgt},
        duration_s=float(dur),
        check=check,
    )


def variant_a_plan(pose) -> list:
    """Holder in-grip R_x(+90) at P_h, handoff, back to the work pose."""
    hold = oaf.holder_hold_target(CFG)
    hold_open = with_q(hold, CFG.gripper_open_q)
    homes = oaf.home_targets(CFG)
    h_ph = with_q(grasp_at(P_H, "left", CFG.grasp_tilt_rad, CFG.grasp_offset_y),
                  cfg_close(CFG.holder_close_depth))
    h_ph_pitched = with_q(rotated(h_ph, P_H, "x", 90), cfg_close(CFG.holder_close_depth))
    h_ph_pitched_open = with_q(h_ph_pitched, CFG.gripper_open_q)
    h_ph_open = with_q(h_ph, CFG.gripper_open_q)
    t_ph_open = grasp_at(P_H, "right", CFG.grasp_tilt_rad, CFG.grasp_offset_y)
    t_ph_closed = with_q(t_ph_open, cfg_close(DEEP_CLOSE))
    return [
        *oaf.pick_from_table_plan(pose, CFG),
        phase("R1_translate_in", h_ph, homes[CFG.turner_side], 1.4),
        phase("R2_pitch", h_ph_pitched, homes[CFG.turner_side], 1.6),
        phase("M1_after_pitch", h_ph_pitched, homes[CFG.turner_side], 0.6, "probe_measure"),
        phase("R3_turner_in", h_ph_pitched, t_ph_open, 1.2),
        phase("R4_turner_grip", h_ph_pitched, t_ph_closed, 0.5),
        phase("R5_holder_open", h_ph_pitched_open, t_ph_closed, 0.5),
        phase("R6_holder_back", h_ph_open, t_ph_closed, 1.0),
        phase("R7_holder_close", h_ph, t_ph_closed, 0.5),
        phase("R8_turner_open", h_ph, with_q(t_ph_closed, CFG.gripper_open_q), 0.4),
        phase("R9_turner_home", h_ph, homes[CFG.turner_side], 1.0),
        phase("R10_translate_out", hold, homes[CFG.turner_side], 1.4),
        phase("M2_final", hold, homes[CFG.turner_side], 0.6, "probe_measure"),
    ]


def variant_b_plan(pose) -> list:
    """Turner in-grip R_x(-90) at P_t, handoff, back to the work pose."""
    hold = oaf.holder_hold_target(CFG)
    homes = oaf.home_targets(CFG)
    h_pt = with_q(grasp_at(P_T, "left", CFG.grasp_tilt_rad, CFG.grasp_offset_y),
                  cfg_close(CFG.holder_close_depth))
    h_pt_open = with_q(h_pt, CFG.gripper_open_q)
    t_pt_open = grasp_at(P_T, "right", CFG.grasp_tilt_rad, CFG.grasp_offset_y)
    t_pt_closed = with_q(t_pt_open, cfg_close(DEEP_CLOSE))
    t_pt_pitched = with_q(rotated(t_pt_closed, P_T, "x", -90), cfg_close(DEEP_CLOSE))
    t_pt_pitched_open = with_q(t_pt_pitched, CFG.gripper_open_q)
    return [
        *oaf.pick_from_table_plan(pose, CFG),
        phase("R1_translate_in", h_pt, homes[CFG.turner_side], 1.4),
        phase("R2_turner_in", h_pt, t_pt_open, 1.2),
        phase("R3_turner_grip", h_pt, t_pt_closed, 0.5),
        phase("R4_holder_open", h_pt_open, t_pt_closed, 0.5),
        phase("R5_pitch", h_pt_open, t_pt_pitched, 1.6),
        phase("M1_after_pitch", h_pt_open, t_pt_pitched, 0.6, "probe_measure"),
        phase("R6_holder_close", h_pt, t_pt_pitched, 0.5),
        phase("R7_turner_open", h_pt, t_pt_pitched_open, 0.4),
        phase("R8_turner_home", h_pt, homes[CFG.turner_side], 1.2),
        phase("R9_translate_out", hold, homes[CFG.turner_side], 1.4),
        phase("M2_final", hold, homes[CFG.turner_side], 0.6, "probe_measure"),
    ]


def cfg_close(depth: float) -> float:
    return CFG.close_q(depth)


def variant_c_plan(pose) -> list:
    """Turner in-grip R_y(+90) roll at the work pose, holder re-grips."""
    work = np.array([0.0, 0.0, CFG.work_height])
    hold = oaf.holder_hold_target(CFG)
    hold_open = with_q(hold, CFG.gripper_open_q)
    holder_away = with_q(
        oracle.ArmTarget(
            (hold.pos[0], hold.pos[1] - 0.045, hold.pos[2]), hold.quat, CFG.gripper_open_q
        ),
        CFG.gripper_open_q,
    )
    homes = oaf.home_targets(CFG)
    off0 = 0.5 * 0.0285 + CFG.grasp_offset_y
    t0_open = grasp_at(work, "right", 0.0, off0)
    t0_closed = with_q(t0_open, cfg_close(DEEP_CLOSE))
    roll = oaf.roll_target_deg(with_q(t0_closed, cfg_close(DEEP_CLOSE)), CFG, 90.0)
    return [
        *oaf.pick_from_table_plan(pose, CFG),
        phase("R1_turner_in", hold, t0_open, 1.1),
        phase("R2_turner_grip", hold, t0_closed, 0.5),
        phase("R3_holder_open", hold_open, t0_closed, 0.4),
        phase("R4_holder_away", holder_away, t0_closed, 0.8),
        phase("R5_roll", holder_away, roll, 1.6),
        phase("M1_after_roll", holder_away, roll, 0.6, "probe_measure"),
        phase("R6_holder_back", hold_open, roll, 0.8),
        phase("R7_holder_close", hold, roll, 0.5),
        phase("R8_turner_open", hold, with_q(roll, CFG.gripper_open_q), 0.4),
        phase("R9_turner_home", hold, homes[CFG.turner_side], 1.0),
        phase("M2_final", hold, homes[CFG.turner_side], 0.6, "probe_measure"),
    ]


def run_variant(env: ProbeEnv, presentation, label: str, plan_fn, seed: int = 0) -> dict:
    env.relaxed = True
    env._reset_presentation = presentation
    env._forced_scramble = ()
    env._setup_model()
    pose = env.reset(seed=seed)
    plan = plan_fn(pose)
    env.records = []
    result = env.run_episode(plan, seed=seed)
    records = env.records
    reference = np.asarray(records[0]["quat"], float) if records else None
    rows = []
    for record in records:
        row = dict(record)
        row["presentation_err_deg"] = presentation_error_deg(
            np.asarray(record["quat"], float), presentation
        )
        rows.append(row)
    return {
        "label": label,
        "start_presentation": presentation.name,
        "success": bool(result.success),
        "reason": result.reason,
        "phase": result.phase,
        "steps": int(result.steps),
        "reference_quat": None if reference is None else reference.tolist(),
        "records": rows,
    }


def variant_d_plan(pose) -> list:
    """Holder in-grip 180-deg roll about its own 45-deg wrist-roll axis.

    A 180-deg rotation about the holder's wrist-roll axis (0,-1,1)/sqrt(2) IS a
    lattice rotation of the cube (it permutes the world axes), so it changes the
    presentation without needing a pitch. The cube centre is ~17 mm off the roll
    axis, so it swings ~34 mm and turns 180 deg in the grip.
    """
    hold = oaf.holder_hold_target(CFG)
    homes = oaf.home_targets(CFG)
    rolled = oaf.roll_target_deg(hold, CFG, -180.0)
    return [
        *oaf.pick_from_table_plan(pose, CFG),
        phase("M0_start", hold, homes[CFG.turner_side], 0.5, "probe_measure"),
        phase("R1_roll180", rolled, homes[CFG.turner_side], 3.0),
        phase("M1_after_roll", rolled, homes[CFG.turner_side], 0.8, "probe_measure"),
        phase("M2_final", rolled, homes[CFG.turner_side], 0.8, "probe_measure"),
    ]


def variant_e_plan(pose) -> list:
    """Turner in-grip 180-deg roll about its own 45-deg wrist-roll axis."""
    work = np.array([0.0, 0.0, CFG.work_height])
    hold = oaf.holder_hold_target(CFG)
    hold_open = with_q(hold, CFG.gripper_open_q)
    holder_away = with_q(
        oracle.ArmTarget(
            (hold.pos[0], hold.pos[1] - 0.055, hold.pos[2]), hold.quat, CFG.gripper_open_q
        ),
        CFG.gripper_open_q,
    )
    homes = oaf.home_targets(CFG)
    t45_open = grasp_at(work, "right", CFG.grasp_tilt_rad, CFG.grasp_offset_y)
    t45_closed = with_q(t45_open, cfg_close(DEEP_CLOSE))
    rolled = oaf.roll_target_deg(t45_closed, CFG, -180.0)
    # recentre the cube on the work pose after the 180-deg swing
    axis = logic.quat_rotate(np.asarray(t45_closed.quat, float),
                             np.asarray(CFG.wrist_roll_axis_site, float))
    r = np.asarray(quat_matrix(axis_quat(axis, -180.0)), float)
    offset = np.asarray(t45_closed.pos, float) - work
    recentred = oracle.ArmTarget(
        tuple(map(float, work + r @ offset)), rolled.quat, rolled.gripper_q
    )
    return [
        *oaf.pick_from_table_plan(pose, CFG),
        phase("R1_turner_in", hold, t45_open, 1.2),
        phase("R2_turner_grip", hold, t45_closed, 0.5),
        phase("R3_holder_open", hold_open, t45_closed, 0.4),
        phase("R4_holder_away", holder_away, t45_closed, 0.8),
        phase("R5_roll", holder_away, rolled, 2.6),
        phase("M1_after_roll", holder_away, recentred, 1.2, "probe_measure"),
        phase("R6_holder_back", hold_open, recentred, 1.0),
        phase("R7_holder_close", hold, recentred, 0.5),
        phase("R8_turner_open", hold, with_q(recentred, CFG.gripper_open_q), 0.4),
        phase("R9_turner_home", hold, homes[CFG.turner_side], 1.1),
        phase("M2_final", hold, homes[CFG.turner_side], 0.6, "probe_measure"),
    ]


def axis_quat(axis: np.ndarray, deg: float) -> np.ndarray:
    """Quaternion (w,x,y,z) of a rotation about an arbitrary world axis."""
    from callosum.experiments.bicube import oracle_e1

    return oracle_e1.quat_about_vector(np.asarray(axis, float), math.radians(deg))


def main() -> int:
    presentation = oaf.Presentation(2, 1)  # z+ : the E1 lay presentation
    variants = sys.argv[1:] or ["A", "C"]
    with temp_scene(CFG, "probepitch") as xml_path:
        env = ProbeEnv(cfg=CFG, xml_path=xml_path)
        for variant in variants:
            if variant == "A":
                row = run_variant(env, presentation, "pitch_plus_holder", variant_a_plan)
            elif variant == "B":
                row = run_variant(env, presentation, "pitch_minus_turner", variant_b_plan)
            elif variant == "D":
                row = run_variant(env, presentation, "roll180_holder", variant_d_plan)
            elif variant == "E":
                row = run_variant(env, presentation, "roll180_turner", variant_e_plan)
            else:
                row = run_variant(env, presentation, "roll_turner", variant_c_plan)
            print(json.dumps(row))
    print("PROBE PITCH DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
