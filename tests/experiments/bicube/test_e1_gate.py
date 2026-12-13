"""Gate wiring of `run_e1_gate.py` (pure: no mujoco, no episodes).

The E1 gate contract is ">= 0.95 success on 256 episodes" over 4 batches x 64
seeds, with an atomic JSON summary and a `--resume` that may only skip recorded
seeds. The batch/gate math itself is shared with the E0 runner
(`callosum.experiments.bicube.gate`) and tested in `test_e0_gate.py`; here we
pin the E1 runner's defaults, its row format and the 0.95 threshold.
"""

import importlib.util
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from callosum.experiments.bicube import gate
from callosum.experiments.bicube.e1_config import E1Config

SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "scripts"
    / "experiments"
    / "bicube"
    / "run_e1_gate.py"
)
_spec = importlib.util.spec_from_file_location("run_e1_gate", SCRIPT)
assert _spec is not None and _spec.loader is not None
run_e1_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_e1_gate)

SEEDS = list(range(1, 257))


def test_gate_defaults() -> None:
    assert run_e1_gate.DEFAULT_GATE == 0.95
    assert run_e1_gate.DEFAULT_BATCHES == 4
    assert run_e1_gate.DEFAULT_BATCH_SIZE == 64
    assert run_e1_gate.DEFAULT_SEED0 == 1
    assert run_e1_gate.DEFAULT_OUT.name == "e1_gate.json"
    assert run_e1_gate.batch_spans(256, 64) == [(0, 64), (64, 128), (128, 192), (192, 256)]


def test_gate_math_is_shared_with_the_e0_runner() -> None:
    assert run_e1_gate.summarize is gate.summarize
    assert run_e1_gate.batch_spans is gate.batch_spans
    assert run_e1_gate.config_fingerprint is gate.config_fingerprint


def test_095_threshold() -> None:
    # 244/256 = 0.953 passes, 243/256 = 0.949 fails
    assert gate.passes_gate(244, 256, 0.95) is True
    assert gate.passes_gate(243, 256, 0.95) is False
    assert gate.passes_gate(0, 0, 0.95) is False


def test_row_from_result() -> None:
    result = SimpleNamespace(
        success=True,
        reason="",
        phase="D2_end_settle",
        steps=1070,
        joint_hold_ticks=250,
        rotator_grip_pads=1,
        layer_angle_deg=90.0,
        cubelet_dev_mm=0.4,
        max_cubelet_dev_mm=0.6,
        cube_rotation_deg=6.0,
        max_cube_rotation_deg=6.1,
        holder_pads_final=2,
        rotator_pads_final=0,
        cube_center=np.array([0.001, -0.001, 0.168]),
        max_cubelet_speed=0.002,
        max_cubelet_wspeed=0.02,
        forbidden_contact=None,
        violations=[],
    )
    row = run_e1_gate._row_from_result(7, result, sim_s=5.35)
    assert row["seed"] == 7 and row["success"] is True
    assert row["layer_angle_deg"] == pytest.approx(90.0)
    assert row["holder_pads_final"] == 2 and row["rotator_pads_final"] == 0
    assert row["rotator_grip_pads"] == 1
    assert row["violations"] == []
    assert set(row) >= {"cubelet_dev_mm", "cube_rotation_deg", "cube_center", "sim_s"}


def test_e1_config_fingerprint_differs_from_e0() -> None:
    from callosum.experiments.bicube.scene_config import Scene2Config

    cfg = E1Config()
    assert run_e1_gate.config_fingerprint(cfg) != run_e1_gate.config_fingerprint(Scene2Config())
    assert run_e1_gate.config_fingerprint(cfg) == run_e1_gate.config_fingerprint(E1Config())
