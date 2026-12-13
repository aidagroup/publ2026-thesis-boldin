"""Lightweight CPU environment over the generated bicube MJCF (scripted-probe harness).

This is the harness for the G1 gate (`scripts/experiments/bicube/smoke_cube2.py`);
it is not a Gymnasium RL environment. mujoco is imported lazily inside
`BiCubeEnv.__init__` so that the module (and the pure-logic tests) stay
importable in CI, which installs only the dev extra.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig

LAYOUTS: tuple[str, str] = ("separate", "halves")
HALF_PI = 0.5 * math.pi


def default_xml_path(layout: str) -> pathlib.Path:
    """Path of the committed MJCF for the given layout."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    return pathlib.Path(__file__).resolve().parent / "assets" / f"cube2_{layout}.xml"


class BiCubeEnv:
    """Single-world MuJoCo env for scripted 90-degree layer turns of the 2x2 cube."""

    def __init__(
        self,
        cfg: BiCubeConfig | None = None,
        layout: str = "separate",
        xml_path: str | pathlib.Path | None = None,
    ) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        import mujoco  # lazy: keeps CI (dev extra only) clean

        self._mj = mujoco
        self.cfg = cfg if cfg is not None else BiCubeConfig()
        self.layout = layout
        self.xml_path = pathlib.Path(xml_path) if xml_path else default_xml_path(layout)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        m = self.model

        def obj_id(obj: int, name: str) -> int:
            return int(mujoco.mj_name2id(m, obj, name))

        self._root_body = obj_id(mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
        hinge_id = obj_id(mujoco.mjtObj.mjOBJ_JOINT, logic.LAYER_HINGE)
        self.actuator_id = obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, logic.LAYER_SERVO)
        self._geom_ids = {
            name: obj_id(mujoco.mjtObj.mjOBJ_GEOM, logic.geom_name(name))
            for name in logic.cubelet_names()
        }
        self._root_welds: dict[str, int] = {}
        self._layer_welds: dict[str, int] = {}
        if layout == "separate":
            self._root_welds = {
                name: obj_id(mujoco.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(name))
                for name in logic.cubelet_names()
            }
            self._layer_welds = {
                name: obj_id(mujoco.mjtObj.mjOBJ_EQUALITY, logic.layer_weld_name(name))
                for name in logic.cubelet_names()
            }
        # Every looked-up id must exist: -1 is a valid numpy index and would
        # silently toggle/overwrite a different constraint (or crash opaquely).
        expected = {
            logic.ROOT_BODY: self._root_body,
            logic.LAYER_HINGE: hinge_id,
            logic.LAYER_SERVO: self.actuator_id,
            **{logic.geom_name(n): g for n, g in self._geom_ids.items()},
            **{logic.root_weld_name(n): w for n, w in self._root_welds.items()},
            **{logic.layer_weld_name(n): w for n, w in self._layer_welds.items()},
        }
        missing = [name for name, obj in expected.items() if obj < 0]
        if missing:
            raise ValueError(f"{self.xml_path}: missing objects {missing}")
        self._hinge_qposadr = int(m.jnt_qposadr[hinge_id])

        # Runtime-mutated model fields: weld relposes (`eq_data`) and servo gains
        # live in `mjModel`, which `mj_resetData` does NOT reset. reset() must
        # restore them, so snapshot the pristine values here.
        self._eq_data_init = self.model.eq_data.copy()
        self._gainprm_init = self.model.actuator_gainprm.copy()
        self._biasprm_init = self.model.actuator_biasprm.copy()

        self._nominal = logic.nominal_positions(self.cfg.pitch)
        self.layer_names = logic.layer_cubelets(self._nominal, "z", +1)
        self.static_names = [n for n in logic.cubelet_names() if n not in self.layer_names]

        self.reset()

    # -- state access ---------------------------------------------------------

    def reset(self) -> None:
        """Reset to the nominal configuration, restoring mutated model fields.

        `mj_resetData` resets only `mjData` (qpos, ctrl, eq_active); weld
        relposes and servo gains mutated at runtime live in `mjModel`, so they
        are restored from the snapshots taken in `__init__`.
        """
        self._mj.mj_resetData(self.model, self.data)
        self.model.eq_data[:] = self._eq_data_init
        self.model.actuator_gainprm[:] = self._gainprm_init
        self.model.actuator_biasprm[:] = self._biasprm_init
        self._mj.mj_forward(self.model, self.data)

    @property
    def angle(self) -> float:
        """Current layer hinge angle (radians)."""
        return float(self.data.qpos[self._hinge_qposadr])

    def cubelet_positions_root(self) -> dict[str, np.ndarray]:
        """Cubelet centre positions in the cube-root frame."""
        root_pos = self.data.xpos[self._root_body]
        root_mat = self.data.xmat[self._root_body].reshape(3, 3)
        out = {}
        for name, gid in self._geom_ids.items():
            out[name] = root_mat.T @ (self.data.geom_xpos[gid] - root_pos)
        return out

    def max_drift_mm(self, expected: dict[str, np.ndarray]) -> float:
        """Max cubelet deviation (mm) from the expected positions (root frame)."""
        actual = self.cubelet_positions_root()
        return 1000.0 * max(
            float(np.linalg.norm(actual[name] - pos)) for name, pos in expected.items()
        )

    def orient_err_deg(self, expected_quats: dict[str, np.ndarray]) -> float:
        """Max cubelet orientation error (deg) vs expected quats in the ROOT frame.

        Reads `geom_xmat` (world frame) and transforms it into the current root
        frame first: with gravity 0 the free-floating root counter-rotates under
        the servo reaction torque (angular momentum is conserved), so the whole
        cube turns as one while the welds hold perfectly in the root frame.
        Works for both layouts: cubelet bodies exist only in `separate`, the
        geoms exist in both.
        """
        mat = np.empty(9)
        r_root = self.data.xmat[self._root_body].reshape(3, 3)
        worst = 0.0
        for name, quat in expected_quats.items():
            self._mj.mju_quat2Mat(mat, np.asarray(quat, dtype=float))
            r_expected = mat.reshape(3, 3)
            r_actual = r_root.T @ self.data.geom_xmat[self._geom_ids[name]].reshape(3, 3)
            r_rel = r_expected.T @ r_actual
            cos_half = float(np.clip((np.trace(r_rel) - 1.0) / 2.0, -1.0, 1.0))
            worst = max(worst, math.degrees(math.acos(cos_half)))
        return worst

    def is_finite(self) -> bool:
        """True while qpos/qvel/ctrl contain no NaN/inf."""
        return bool(
            np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and np.isfinite(self.data.ctrl).all()
        )

    # -- servo overrides (runtime tuning during probes) -----------------------

    def set_servo_kp(self, kp: float) -> None:
        """Override the layer position-servo proportional gain.

        The stiffness of a MuJoCo `position` actuator is split across
        `gainprm[0] = kp` and `biasprm[1] = -kp`; both must change together or
        the force law becomes `kp_new*ctrl - kp_old*q` and the equilibrium
        drifts to `(kp_new / kp_old) * ctrl`.
        """
        self.model.actuator_gainprm[self.actuator_id, 0] = kp
        self.model.actuator_biasprm[self.actuator_id, 1] = -kp

    def set_servo_kv(self, kv: float) -> None:
        """Override the layer position-servo damping gain."""
        self.model.actuator_biasprm[self.actuator_id, 2] = -kv

    # -- stepping -------------------------------------------------------------

    def settle(self, steps: int) -> None:
        """Advance the simulation by ``steps`` physics steps."""
        for _ in range(steps):
            self._mj.mj_step(self.model, self.data)

    # -- scripted turn (G1 harness) -------------------------------------------

    def run_turn(
        self, index: int, direction: int, target_rad: float, cumulative_before_rad: float
    ) -> logic.TurnResult:
        """Run one scripted layer turn and return its metrics.

        `separate`: un-weld the layer from the root, weld it to `layer_frame`,
        servo to `target_rad`, hold, re-weld to the root at the updated relpose
        and rewind the unloaded hinge to zero. The commit happens only when the
        servo actually reached the target (and the turn did not hard-fail);
        otherwise the turn is left uncommitted and the caller must stop.

        `halves`: the layer is a rigid half, so the turn is just the servo
        motion; the caller alternates the direction between turns.

        ``cumulative_before_rad`` is the layer orientation (radians about z, root
        frame) BEFORE this turn; the layer is expected to end at
        ``cumulative_before_rad + direction * 90 deg``. The attach relpose is
        taken from the pre-turn pose so the weld engages without snapping.
        """
        if self.layout == "separate" and direction != 1:
            # The hinge range is [0, 90 deg] and rewinds to 0 after each commit,
            # so a -90 deg sweep is mechanically impossible in this layout.
            raise ValueError("direction=-1 is only supported by the halves layout")
        cfg = self.cfg
        quat_before = logic.quat_about_axis("z", cumulative_before_rad)
        quat_after = logic.quat_about_axis("z", cumulative_before_rad + direction * HALF_PI)
        self.settle(cfg.settle_steps)

        if self.layout == "separate":
            for name in self.layer_names:
                # Weld the cubelet to the layer frame at its CURRENT pose (the
                # hinge is rewound to zero, so frame frame == root frame here).
                pos = logic.quat_rotate(quat_before, self._nominal[name])
                self._set_weld_relpose(self._layer_welds, name, pos, quat_before)
                self._set_welds(name, root_active=False, layer_active=True)

        reached, steps = self._servo(target_rad)
        self.settle(cfg.hold_steps)

        expected_pos = {
            **{name: self._nominal[name] for name in self.static_names},
            **logic.rotate_positions(
                {name: self._nominal[name] for name in self.layer_names}, quat_after
            ),
        }
        expected_quats = {
            **{name: logic.quat_identity() for name in self.static_names},
            **{name: quat_after for name in self.layer_names},
        }
        result = logic.TurnResult(
            index=index,
            direction=direction,
            drift_mm=self.max_drift_mm(expected_pos),
            angle_err_deg=logic.angle_error_deg(self.angle, target_rad),
            orient_err_deg=self.orient_err_deg(expected_quats),
            finite=self.is_finite(),
            servo_steps=steps,
            servo_reached=reached,
        )

        if self.layout == "separate" and result.servo_reached and not result.failed(cfg):
            # Commit: freeze the layer at its new pose via the root welds ...
            for name in self.layer_names:
                pos = logic.quat_rotate(quat_after, self._nominal[name])
                self._set_weld_relpose(self._root_welds, name, pos, quat_after)
                self._set_welds(name, root_active=True, layer_active=False)
            # ... and rewind the unloaded hinge for the next turn.
            self._servo(0.0)
        return result

    # -- internals ------------------------------------------------------------

    def _servo(
        self,
        target_rad: float,
        max_steps: int | None = None,
        tol_rad: float | None = None,
    ) -> tuple[bool, int]:
        """Servo the hinge towards ``target_rad``; return (reached, steps used)."""
        cfg = self.cfg
        max_steps = cfg.servo_max_steps if max_steps is None else max_steps
        tol_rad = cfg.servo_tol_rad if tol_rad is None else tol_rad
        lo, hi = self.model.actuator_ctrlrange[self.actuator_id]
        for i in range(max_steps):
            self.data.ctrl[self.actuator_id] = float(np.clip(target_rad, lo, hi))
            self._mj.mj_step(self.model, self.data)
            if abs(self.angle - target_rad) < tol_rad:
                return True, i + 1
        return False, max_steps

    def _set_welds(self, name: str, root_active: bool, layer_active: bool) -> None:
        """Toggle the root/layer-frame welds of one cubelet."""
        self.data.eq_active[self._root_welds[name]] = 1 if root_active else 0
        self.data.eq_active[self._layer_welds[name]] = 1 if layer_active else 0

    def _set_weld_relpose(
        self, weld_ids: dict[str, int], name: str, pos: np.ndarray, quat: np.ndarray
    ) -> None:
        """Update a weld relpose (pos + quat of the cubelet in the weld's body1 frame).

        eq_data layout: [anchor(3), relpose pos(3), relpose quat(4), torquescale(1)].
        The quat is (w, x, y, z) — identity is (1, 0, 0, 0).
        """
        eq = self.model.eq_data[weld_ids[name]]
        eq[3:6] = pos
        eq[6:10] = quat
