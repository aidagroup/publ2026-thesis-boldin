"""Configuration for the 2x2 bicube (geometry, weld physics, servo, G1 gates)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BiCubeConfig:
    """All tunables of the 2x2 bicube object and the scripted-turn probe.

    Geometry mirrors the upstream 3x3 model (5.7 cm cube, ~0.0685 kg total):
    the vendored cubelet mesh has a 1.9 cm edge and is rescaled so that a
    cubelet edge equals `pitch`, giving an overall cube side of `2 * pitch`.
    """

    # Geometry (metres).
    pitch: float = 0.0285  # distance between adjacent cubelet centres (cube side = 2*pitch)
    cubelet_edge: float = 0.019  # vendored mesh edge length at scale 1.0

    # Mass distribution (kg); total ~0.07 kg as the upstream 3x3 cube.
    cubelet_mass: float = 0.0075
    root_mass: float = 0.0085  # carried by the invisible root geom
    layer_frame_mass: float = 0.001
    root_geom_size: float = 0.008
    layer_frame_geom_size: float = 0.004

    # Simulation.
    timestep: float = 0.002

    # Weld constraints (cubelets <-> cube_root / layer_frame), `separate` layout only.
    # Cubelets are free-floating bodies held by their welds (a ball joint would fix
    # the cubelet centre in the root frame and make a layer turn impossible).
    weld_solref: tuple[float, float] = (0.005, 1.0)  # timeconst >= 2*timestep
    weld_solimp: tuple[float, float, float] = (0.95, 0.99, 0.0001)

    # Layer hinge + position servo.
    hinge_armature: float = 1e-4
    hinge_damping: float = 5e-3
    servo_kp: float = 0.6
    servo_kv: float = 0.02
    servo_forcerange: tuple[float, float] = (-0.3, 0.3)

    # Scripted-turn protocol (steps at `timestep`).
    settle_steps: int = 150  # 0.3 s settle after weld switching
    hold_steps: int = 100  # 0.2 s hold at the turn end before measuring
    servo_tol_rad: float = 0.01  # ~0.57 deg: keep servoing until this close
    servo_max_steps: int = 1500  # 3 s cap per servo phase

    # G1 success/failure gates.
    drift_tol_mm: float = 2.0  # welded cubelets stay within this of the nominal pose
    angle_tol_deg: float = 2.0  # layer angle within 90 deg +/- this
    orient_tol_deg: float = 1.0  # cubelet orientation within this of the expected quat
    fail_drift_mm: float = 10.0  # hard failure: mechanism has come apart

    @property
    def mesh_scale(self) -> float:
        """Uniform mesh scale so that a cubelet edge equals `pitch`."""
        return self.pitch / self.cubelet_edge
