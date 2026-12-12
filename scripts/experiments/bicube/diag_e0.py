"""Instrumented single-episode diagnostic for the E0 grasp/lift failure.

Runs full E0 episodes with per-control-tick telemetry of the holder gripper:
master/slave jaw joint positions, gripper actuator force, per-pad cube
contacts (count, normal force, contact-normal alignment with the site closing
axis) and the pad-face-to-cube-face gap along the site x axis. Prints a compact
time series around the squeeze (A) and lift (B) phases plus per-phase min/max
summaries, so the one-sided-press / jaw-drag failure mode can be localised.

Knobs mirror smoke_e0.py. Run on the pod (repo root):

    PYTHONPATH=. python scripts/experiments/bicube/diag_e0.py \
        --tilt-deg 85 --grasp-z-offset-mm -12 --lift-mm 30 \
        --pad-friction 3.0 --gripper-kp 2000 --arm-kp 3000
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import numpy as np

from callosum.experiments.bicube import ik, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.env2 import TwoArmCubeEnv
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_RIGHT_ARM,
    Scene2Config,
)
from callosum.experiments.bicube.scene_xml import default_scene_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed0", type=int, default=1)
    p.add_argument("--arm-dist", type=float, default=None)
    p.add_argument("--grasp-z-offset-mm", type=float, default=None)
    p.add_argument("--close-clearance-mm", type=float, default=None)
    p.add_argument("--tilt-deg", type=float, default=None)
    p.add_argument("--tilt-right-deg", type=float, default=None)
    p.add_argument("--lift-mm", type=float, default=None)
    p.add_argument("--pad-friction", type=float, default=None)
    p.add_argument("--gripper-kp", type=float, default=None)
    p.add_argument("--arm-kp", type=float, default=None)
    p.add_argument("--yaw-jitter-deg", type=float, default=None)
    p.add_argument("--print-every", type=int, default=5, help="print every Nth control tick")
    p.add_argument(
        "--phases",
        type=str,
        default="A4,B3,D,E4,F3",
        help="comma-separated phase-name prefixes to print ticks for",
    )
    return p.parse_args()


def kwargs_from_args(args: argparse.Namespace) -> dict:
    """Scene2Config overrides from CLI knobs (same mapping as smoke_e0.py)."""
    kw: dict = {}
    if args.arm_dist is not None:
        kw["arm_dist"] = args.arm_dist
    if args.grasp_z_offset_mm is not None:
        kw["grasp_z_offset"] = args.grasp_z_offset_mm / 1000.0
    if args.close_clearance_mm is not None:
        kw["close_q_clearance"] = args.close_clearance_mm / 1000.0
    if args.tilt_deg is not None:
        kw["grasp_tilt_rad"] = math.radians(args.tilt_deg)
    if args.tilt_right_deg is not None:
        kw["receiver_tilt_rad"] = math.radians(args.tilt_right_deg)
    if args.lift_mm is not None:
        kw["lift_height"] = args.lift_mm / 1000.0
    if args.pad_friction is not None:
        kw["finger_friction"] = args.pad_friction
    if args.gripper_kp is not None:
        kw["gripper_kp"] = args.gripper_kp
    if args.arm_kp is not None:
        kw["arm_kp"] = args.arm_kp
    if args.yaw_jitter_deg is not None:
        kw["cube_jitter_yaw_deg"] = args.yaw_jitter_deg
    return kw


def build_env(args: argparse.Namespace) -> TwoArmCubeEnv:
    kw = kwargs_from_args(args)
    cfg = Scene2Config(**kw)
    xml_path = None
    if args.pad_friction is not None or args.gripper_kp is not None or args.arm_kp is not None:
        import mujoco

        repo_root = pathlib.Path(__file__).resolve().parents[3]
        urdf = (
            repo_root
            / "callosum"
            / "assets"
            / "so101_parallel_gripper"
            / "so101_parallel_gripper.urdf"
        )
        spec = mujoco.MjSpec.from_file(str(urdf))
        from callosum.experiments.bicube.scene_xml import build_scene_xml

        xml_path = default_scene_path().with_name("scene2_diag.xml")
        xml_path.write_text(build_scene_xml(cfg, spec.to_xml()))
    env = TwoArmCubeEnv(cfg=cfg, xml_path=xml_path)
    if xml_path is not None:
        xml_path.unlink()
    return env


class GripperProbe:
    """Per-tick telemetry of one arm's gripper (jaws, actuator, pad contacts)."""

    def __init__(self, env: TwoArmCubeEnv, side: str) -> None:
        import mujoco

        self.mj = mujoco
        m = env.model
        self.side = side
        self.site = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee"))
        self.master_jid = int(
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_right_clamp")
        )
        self.slave_jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_left_clamp"))
        self.master_qadr = int(m.jnt_qposadr[self.master_jid])
        self.slave_qadr = int(m.jnt_qposadr[self.slave_jid])
        self.act = int(env._gripper_act[side])
        self.pads = list(env._pad_geoms[side])  # [jaw1 (master), jaw2 (slave)]
        self.pad_half_x = [float(m.geom_size[g][0]) for g in self.pads]
        # finger-body geoms of the same jaws (they also touch the cube)
        self.finger_geoms = []
        for j in (1, 2):
            gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_clamp_{j}_finger"))
            if gid >= 0:
                self.finger_geoms.append(gid)
        # struct (non-finger) geoms of this side, for contact dumping
        self.side_body_prefix = f"{side}_"
        self.struct_geoms = [
            int(g)
            for g in range(m.ngeom)
            if m.geom_contype[g] in (CONT_LEFT_ARM, CONT_RIGHT_ARM)
            and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "").startswith(side)
        ]
        self.cube_root = int(env._cube_root)
        self.half = BiCubeConfig().pitch
        self.arm_act = [(env._arm_act[(side, j)], j) for j in range(5)]
        self.jnt_names = list(ik.ARM_JOINT_NAMES[:5])
        eq = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{side}_couple"))
        self.eq_solref = np.asarray(m.eq_solref[eq]).copy()
        self.eq_solimp = np.asarray(m.eq_solimp[eq]).copy()

    def sample(self, env: TwoArmCubeEnv) -> dict:
        d, m = env.data, env.model
        xhat = np.asarray(d.site_xmat[self.site]).reshape(3, 3)[:, 0]
        cube_c = np.asarray(d.xpos[self.cube_root], dtype=float)
        cube_proj = float(cube_c @ xhat)
        pads = []
        for j, (gid, hx) in enumerate(zip(self.pads, self.pad_half_x)):
            Rg = np.asarray(d.geom_xmat[gid]).reshape(3, 3)
            # inner face: jaw1 (master, +x side) inner face faces -x, jaw2's +x
            sign = -1.0 if j == 0 else 1.0
            face = np.asarray(d.geom_xpos[gid], dtype=float) + sign * hx * Rg[:, 0]
            proj = float(face @ xhat)
            # penetration: >0 = pad face inside the cube's face plane
            pen = (cube_proj + self.half - proj) if j == 0 else (proj - cube_proj + self.half)
            f_norm = 0.0
            f_z = 0.0
            align = 0.0
            n_con = 0
            slip_v = 0.0
            n_z = 0.0
            bodies: list[str] = []
            jacp1 = np.zeros((3, m.nv))
            jacp2 = np.zeros((3, m.nv))
            for i in range(d.ncon):
                con = d.contact[i]
                other = -1
                if int(con.geom1) == gid:
                    other = int(con.geom2)
                elif int(con.geom2) == gid:
                    other = int(con.geom1)
                if other < 0 or int(m.geom_contype[other]) != CONT_CUBE:
                    continue
                n_con += 1
                f6 = np.zeros(6)
                self.mj.mj_contactForce(m, d, i, f6)
                f_norm += float(f6[0])
                # world-frame force of this contact: frame rows = (n, t1, t2)
                fr = np.asarray(con.frame, dtype=float).reshape(3, 3)
                fw = fr.T @ np.asarray(f6[:3], dtype=float)
                f_z += float(fw[2])
                normal = np.asarray(con.frame[:3], dtype=float)
                align = max(align, float(abs(normal @ xhat)))
                # vertical component of the normal pressure (wedge detector)
                n_z += float(f6[0] * normal[2])
                # tangential slip speed of the cube body relative to the pad
                self.mj.mj_jac(m, d, jacp1, None, np.asarray(con.pos), int(m.geom_bodyid[gid]))
                self.mj.mj_jac(m, d, jacp2, None, np.asarray(con.pos), int(m.geom_bodyid[other]))
                rel = jacp2 @ d.qvel - jacp1 @ d.qvel
                slip_v = max(slip_v, float(np.linalg.norm(rel - (rel @ normal) * normal)))
                name = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[other]))
                if name and name not in bodies:
                    bodies.append(name)
            pads.append(
                {
                    "n": n_con,
                    "f": f_norm,
                    "fz": f_z,
                    "pen_mm": 1000.0 * float(pen),
                    "align": align,
                    "slip": slip_v,
                    "nz": n_z,
                    "bodies": ",".join(b.split("_")[-1] for b in bodies) or "-",
                }
            )
        site_z = float(d.site_xpos[self.site][2])
        pad_z = 0.5 * (float(d.geom_xpos[self.pads[0]][2]) + float(d.geom_xpos[self.pads[1]][2]))
        site_xy = np.asarray(d.site_xpos[self.site][:2], dtype=float)
        cube_xy = cube_c[:2] - site_xy
        act_f = float(d.actuator_force[self.act])
        ctrl = 1000.0 * float(d.ctrl[self.act])
        # arm tracking: worst |qpos - ctrl| over the 5 arm servos + limits hit
        jerr = 0.0
        jname = "-"
        at_limit = 0
        for aid, j in self.arm_act:
            qadr = int(m.jnt_qposadr[int(m.actuator_trnid[aid, 0])])
            err = abs(float(d.qpos[qadr]) - float(d.ctrl[aid]))
            if err > jerr:
                jerr = err
                jname = self.jnt_names[j]
            jid = int(m.actuator_trnid[aid, 0])
            lo, hi = m.jnt_range[jid]
            qv = float(d.qpos[qadr])
            if qv <= lo + 1e-4 or qv >= hi - 1e-4:
                at_limit += 1
        # contacts of this side's struct geoms (what blocks the arm) plus any
        # high-force contact anywhere (nothing may hide from the dump)
        side_hits: list[str] = []
        big: list[str] = []
        aabb_dumped = getattr(self, "_aabb_dumped", False)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            n1 = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, g1) or "?"
            n2 = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, g2) or "?"
            hit = None
            if g1 in self.struct_geoms and not n2.startswith(self.side_body_prefix):
                hit = (n1, n2)
            elif g2 in self.struct_geoms and not n1.startswith(self.side_body_prefix):
                hit = (n2, n1)
            if hit is not None:
                f6 = np.zeros(6)
                self.mj.mj_contactForce(m, d, i, f6)
                p = np.asarray(con.pos, dtype=float) * 1000.0
                label = f"{hit[0]}x{hit[1]}={f6[0]:.0f}N@({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})mm"
                if label not in side_hits:
                    side_hits.append(label)
                big.append(f"{n1}x{n2}={f6[0]:.0f}N")
                if not aabb_dumped:
                    aabb_dumped = True
                    for gid in (g1, g2):
                        bid = int(m.geom_bodyid[gid])
                        c = np.asarray(d.xpos[bid], dtype=float) * 1000.0
                        rb = 1000.0 * float(m.geom_rbound[gid])
                        bn = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, bid)
                        side_hits.append(
                            f"AABB {bn}: center ({c[0]:.0f},{c[1]:.0f},{c[2]:.0f}) r={rb:.0f}mm"
                        )
        self._aabb_dumped = aabb_dumped
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            n1 = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, g1) or "?"
            n2 = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, g2) or "?"
            f6 = np.zeros(6)
            self.mj.mj_contactForce(m, d, i, f6)
            if float(f6[0]) > 1.0:
                label = f"ANY {n1}x{n2}={f6[0]:.0f}N"
                if label not in big:
                    big.append(label)
        self._big = " ".join(big[:4]) or "-"
        # finger-body contacts: with the cube (force sums) and with the world
        # (the finger tips may reach the tabletop at the grasp band)
        ff_norm = ff_z = 0.0
        finger_world = []
        for gid in self.finger_geoms:
            for i in range(d.ncon):
                con = d.contact[i]
                other = -1
                if int(con.geom1) == gid:
                    other = int(con.geom2)
                elif int(con.geom2) == gid:
                    other = int(con.geom1)
                if other < 0:
                    continue
                if int(m.geom_contype[other]) != CONT_CUBE:
                    oname = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, other) or "?"
                    f6 = np.zeros(6)
                    self.mj.mj_contactForce(m, d, i, f6)
                    if float(f6[0]) > 1.0:
                        finger_world.append(f"{oname.split('_')[-1]}:{f6[0]:.0f}N")
                    continue
                f6 = np.zeros(6)
                self.mj.mj_contactForce(m, d, i, f6)
                ff_norm += float(f6[0])
                fr = np.asarray(con.frame, dtype=float).reshape(3, 3)
                ff_z += float((fr.T @ np.asarray(f6[:3], dtype=float))[2])
        return {
            "tcp_mm": 1000.0 * (site_z - float(env._cube_center_nominal[2])),
            "pad_mm": 1000.0 * (pad_z - float(env._cube_center_nominal[2])),
            "cube_dz_mm": 1000.0 * float(cube_c[2] - env._cube_center_nominal[2]),
            "fin_n": ff_norm,
            "fin_z": ff_z,
            "fworld": " ".join(finger_world[:3]) or "-",
            "cxy": (1000.0 * float(cube_xy[0]), 1000.0 * float(cube_xy[1])),
            "act_f": act_f,
            "ctrl_mm": ctrl,
            "jerr_mm": 1000.0 * jerr,
            "jname": jname,
            "at_limit": at_limit,
            "hits": " ".join(side_hits[:3]) or "-",
            "big": self._big,
            "pads": pads,
        }

    def header(self) -> str:
        return (
            f"{'phase':>20} {'t':>5} {'pen1':>7} {'f1':>6} {'fz1':>6} {'a1':>4} {'s1':>5} "
            f"{'pen2':>7} {'f2':>6} {'fz2':>6} {'a2':>4} {'s2':>5} "
            f"{'finN':>6} {'finZ':>6} {'tcp':>7} {'padz':>7} {'dz':>7} "
            f"{'jerr':>6} {'joint':>16} {'lim':>4}"
        )

    def row(self, s: dict, phase: str, t: float) -> str:
        p1, p2 = s["pads"]
        return (
            f"{phase:>20} {t:>5.2f} {p1['pen_mm']:>7.2f} {p1['f']:>6.2f} {p1['fz']:>6.2f} "
            f"{p1['align']:>4.2f} {p1['slip']:>5.0f} "
            f"{p2['pen_mm']:>7.2f} {p2['f']:>6.2f} {p2['fz']:>6.2f} {p2['align']:>4.2f} "
            f"{p2['slip']:>5.0f} "
            f"{s['fin_n']:>6.2f} {s['fin_z']:>6.2f} "
            f"{s['tcp_mm']:>7.2f} {s['pad_mm']:>7.2f} {s['cube_dz_mm']:>7.2f} "
            f"{s['cxy'][0]:>6.1f} {s['cxy'][1]:>6.1f} "
            f"{s['act_f']:>6.2f} {s['ctrl_mm']:>6.2f} "
            f"{s['jerr_mm']:>6.1f} {s['jname']:>16} {s['at_limit']:>4d} {s['fworld']:>24}  {s['hits']} | {s['big']}"
        )


def run_instrumented(
    env: TwoArmCubeEnv, holder: GripperProbe, receiver: GripperProbe, plan, seed: int, args
) -> None:
    """Copy of TwoArmCubeEnv.run_episode with per-tick gripper telemetry.

    A-D phases print the holder; E/F/G phases print the receiver.
    """
    cfg = env.cfg
    mj = env._mj
    env.reset(seed=seed)
    steps_per_tick = max(1, round(cfg.control_dt / env.model.opt.timestep))
    steps = 0
    cur_q = {s: np.array(env._home_q[s], dtype=float) for s in ("left", "right")}
    nominal_z = float(env._cube_center_nominal[2])
    show = tuple(args.phases.split(","))
    every = max(1, args.print_every)
    print(holder.header())
    print(f"couple eq solref={holder.eq_solref} solimp={holder.eq_solimp}")

    def probe_for(name: str) -> GripperProbe:
        return holder if name[0] in "ABCD" else receiver

    for ph in plan:
        tgt_q: dict[str, np.ndarray] = {}
        ik_res = {}
        for side in ("left", "right"):
            tgt = ph.side_cmds[side]
            warm = np.array(env.data.qpos, dtype=float)
            warm[env.iks[side].qpos_adr] = cur_q[side]
            ok, q_sol, ep, er = env.iks[side].solve_with_seeds(
                np.asarray(tgt.pos), np.asarray(tgt.quat), warm, env._seed_fallbacks(side, warm)
            )
            ik_res[side] = (1000.0 * float(ep), math.degrees(float(er)))
            if not ok:
                print(f"IK FAIL {side} in {ph.name} (ep={ik_res[side][0]:.1f}mm)")
                return
            tgt_q[side] = q_sol
        tgt_z = 1000.0 * (ph.side_cmds["right"].pos[2] - nominal_z)
        print(
            f"-- {ph.name}: right tgt_z={tgt_z:.1f}mm "
            f"ik_ep L/R = {ik_res['left'][0]:.1f}/{ik_res['right'][0]:.1f}mm "
            f"er = {ik_res['left'][1]:.1f}/{ik_res['right'][1]:.1f}deg"
        )
        q0 = {s: cur_q[s].copy() for s in ("left", "right")}
        n_ticks = max(1, round(ph.duration_s / cfg.control_dt))
        for k in range(n_ticks):
            t = (k + 1) / n_ticks
            for side in ("left", "right"):
                tgt = ph.side_cmds[side]
                cur_q[side] = q0[side] + t * (tgt_q[side] - q0[side])
                for j, name in enumerate(ik.ARM_JOINT_NAMES):
                    env.data.ctrl[env._arm_act[(side, j)]] = float(cur_q[side][j])
                env.data.ctrl[env._gripper_act[side]] = float(tgt.gripper_q)
            for _ in range(steps_per_tick):
                mj.mj_step(env.model, env.data)
            steps += steps_per_tick
            if ph.name.startswith(show) and (k % every == every - 1 or k == n_ticks - 1):
                probe = probe_for(ph.name)
                print(probe.row(probe.sample(env), ph.name, (k + 1) * cfg.control_dt))
        fail = env._phase_check(ph, nominal_z)
        if fail is not None:
            probe = probe_for(ph.name)
            print(f"PHASE CHECK FAIL: {ph.name} -> {fail}")
            print(probe.row(probe.sample(env), ph.name + "!", 0.0))
            return
    print(f"episode finished, steps={steps}")


def main() -> int:
    args = parse_args()
    env = build_env(args)
    holder = GripperProbe(env, "left")
    receiver = GripperProbe(env, "right")
    m = env.model
    for nm in ("left_clamp_1_pad", "left_clamp_1_finger", "nY_nZ_pX_geom"):
        gid = env._mj.mj_name2id(m, env._mj.mjtObj.mjOBJ_GEOM, nm)
        if gid >= 0:
            print(
                f"friction {nm}: {np.asarray(m.geom_friction[gid])} "
                f"solref={np.asarray(m.geom_solref[gid])}"
            )
    started = time.perf_counter()
    for ep in range(args.episodes):
        seed = args.seed0 + ep
        pose = env.reset(seed=seed)
        plan = oracle.build_e0_plan(pose, env.cfg)
        print(f"\n=== episode {ep} seed {seed} yaw={math.degrees(pose.yaw_rad):.2f}deg ===")
        run_instrumented(env, holder, receiver, plan, seed, args)
    print(f"wall={time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
