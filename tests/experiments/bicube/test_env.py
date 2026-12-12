"""CPU sim tests of the bicube env harness (skipped without mujoco, e.g. in CI)."""

import math

import pytest

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube.env import BiCubeEnv

CFG = BiCubeConfig()
HALF_PI = 0.5 * math.pi


@pytest.mark.parametrize("layout", ["separate", "halves"])
def test_reset_and_settle(layout: str) -> None:
    env = BiCubeEnv(cfg=CFG, layout=layout)
    env.settle(50)
    assert env.is_finite()
    assert abs(env.angle) < 1e-6
    drift = env.max_drift_mm(logic.nominal_positions(CFG.pitch))
    assert drift < 0.1  # welds hold the nominal configuration


@pytest.mark.parametrize("layout", ["separate", "halves"])
def test_single_turn_passes_gate(layout: str) -> None:
    env = BiCubeEnv(cfg=CFG, layout=layout)
    res = env.run_turn(0, +1, HALF_PI, 0.0)  # layer starts at 0, turns +90 deg
    assert res.finite
    assert res.ok(CFG), res
    # After the turn the layer sits at 90 deg (halves: back at 0 for the next sweep).
    if layout == "separate":
        assert abs(env.angle) < CFG.servo_tol_rad  # hinge rewound after the commit
    assert res.drift_mm < CFG.drift_tol_mm
    assert res.angle_err_deg <= CFG.angle_tol_deg
