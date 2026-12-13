"""Gate wiring of `run_e0_table_gate.py` (pure: no mujoco, no episodes).

The E0-table gate contract is ">= 0.99 success on 256 episodes" over 4 batches x
64 seeds, with an atomic JSON summary and a `--resume` that may only skip
recorded seeds. The batch/gate math itself is shared with the E0 and E1 runners
(`callosum.experiments.bicube.gate`, tested in `test_e0_gate.py`); here we pin
the E0-table runner's defaults, its row format and the 0.99 threshold.
"""

import importlib.util
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from callosum.experiments.bicube import gate
from callosum.experiments.bicube.e0_table_config import E0TableConfig

SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "scripts"
    / "experiments"
    / "bicube"
    / "run_e0_table_gate.py"
)
_spec = importlib.util.spec_from_file_location("run_e0_table_gate", SCRIPT)
assert _spec is not None and _spec.loader is not None
run_e0_table_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_e0_table_gate)

SEEDS = list(range(1, 257))


def test_gate_defaults() -> None:
    assert run_e0_table_gate.DEFAULT_GATE == 0.99
    assert run_e0_table_gate.DEFAULT_BATCHES == 4
    assert run_e0_table_gate.DEFAULT_BATCH_SIZE == 64
    assert run_e0_table_gate.DEFAULT_SEED0 == 1
    assert run_e0_table_gate.DEFAULT_OUT.name == "e0_table_gate.json"
    assert run_e0_table_gate.batch_spans(256, 64) == [(0, 64), (64, 128), (128, 192), (192, 256)]


def test_gate_math_is_shared_with_the_other_runners() -> None:
    assert run_e0_table_gate.summarize is gate.summarize
    assert run_e0_table_gate.batch_spans is gate.batch_spans
    assert run_e0_table_gate.config_fingerprint is gate.config_fingerprint


def test_099_threshold() -> None:
    # 254/256 = 0.9922 passes, 253/256 = 0.9883 fails
    assert gate.passes_gate(254, 256, 0.99) is True
    assert gate.passes_gate(253, 256, 0.99) is False
    assert gate.passes_gate(0, 0, 0.99) is False


def test_row_from_result() -> None:
    result = SimpleNamespace(
        success=True,
        reason="",
        phase="D_end_settle",
        steps=820,
        joint_hold_ticks=140,
        receiver_grip_pads=2,
        holder_pads_final=0,
        receiver_pads_final=2,
        cube_center=np.array([0.001, -0.001, 0.168]),
        cube_rotation_deg=2.5,
        max_cube_rotation_deg=3.0,
        weld_drift_mm=0.2,
        max_cubelet_speed=0.002,
        max_cubelet_wspeed=0.02,
        forbidden_contact=None,
        violations=[],
    )
    row = run_e0_table_gate._row_from_result(7, result, sim_s=5.8)
    assert row["seed"] == 7 and row["success"] is True
    assert row["joint_hold_ticks"] == 140
    assert row["receiver_grip_pads"] == 2
    assert row["holder_pads_final"] == 0 and row["receiver_pads_final"] == 2
    assert row["max_cube_rotation_deg"] == pytest.approx(3.0)
    assert row["violations"] == []
    assert set(row) >= {"cube_center", "weld_drift_mm", "sim_s", "cube_rotation_deg"}


def test_e0_table_fingerprint_differs_from_the_other_primitives() -> None:
    from callosum.experiments.bicube.e0_config import E0_CFG
    from callosum.experiments.bicube.e1_config import E1Config

    cfg = E0TableConfig()
    fingerprint = run_e0_table_gate.config_fingerprint
    assert fingerprint(cfg) != fingerprint(E1Config())
    assert fingerprint(cfg) != fingerprint(E0_CFG)
    assert fingerprint(cfg) == fingerprint(E0TableConfig())


def test_summary_uses_the_shared_batch_layout() -> None:
    rows = {seed: {"seed": seed, "success": seed <= 254} for seed in SEEDS}
    stats = gate.summarize(rows, SEEDS, 64, 0.99)
    assert [b["success"] for b in stats["batches"]] == [64, 64, 64, 62]
    assert stats["pass"] is True and stats["rate"] == pytest.approx(254 / 256)
