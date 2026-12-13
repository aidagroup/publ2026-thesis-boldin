"""Gate math of `run_e0_gate.py` (pure: no mujoco, no episodes).

The E0 gate is ">= 0.99 success on 256 episodes": 254/256 (0.9922) passes,
253/256 (0.9883) fails. The per-batch reporting/splitting is part of the gate
contract (4 batches x 64 seeds, a `--resume` may only skip recorded seeds), so
it is tested here too.
"""

import importlib.util
import pathlib

import pytest

SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "scripts"
    / "experiments"
    / "bicube"
    / "run_e0_gate.py"
)
_spec = importlib.util.spec_from_file_location("run_e0_gate", SCRIPT)
assert _spec is not None and _spec.loader is not None
run_e0_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_e0_gate)

SEEDS = list(range(1, 257))  # 4 batches x 64


def _rows(total: int, success: int) -> dict[int, dict]:
    """Synthetic episode rows: the first ``success`` seeds succeed."""
    return {seed: {"seed": seed, "success": seed <= success} for seed in SEEDS[:total]}


def test_254_of_256_passes_the_gate() -> None:
    stats = run_e0_gate.summarize(_rows(256, 254), SEEDS, 64, 0.99)
    assert stats["pass"] is True
    assert stats["success"] == 254
    assert stats["total"] == 256
    assert stats["rate"] == pytest.approx(254 / 256)
    assert run_e0_gate.passes_gate(254, 256, 0.99) is True


def test_253_of_256_fails_the_gate() -> None:
    stats = run_e0_gate.summarize(_rows(256, 253), SEEDS, 64, 0.99)
    assert stats["pass"] is False
    assert stats["rate"] == pytest.approx(253 / 256)
    assert run_e0_gate.passes_gate(253, 256, 0.99) is False


def test_gate_is_inclusive_at_the_exact_threshold() -> None:
    # 0.99 exactly must pass: the contract is ">= 0.99"
    assert run_e0_gate.passes_gate(99, 100, 0.99) is True
    assert run_e0_gate.passes_gate(98, 100, 0.99) is False


def test_perfect_run_passes() -> None:
    stats = run_e0_gate.summarize(_rows(256, 256), SEEDS, 64, 0.99)
    assert stats["pass"] is True and stats["rate"] == 1.0


def test_empty_run_is_not_a_pass() -> None:
    assert run_e0_gate.success_rate(0, 0) == 0.0
    assert run_e0_gate.passes_gate(0, 0, 0.99) is False


def test_batch_spans_are_four_batches_of_64() -> None:
    assert run_e0_gate.batch_spans(256, 64) == [(0, 64), (64, 128), (128, 192), (192, 256)]
    # a short tail still forms its own batch (e.g. a smoke subset)
    assert run_e0_gate.batch_spans(10, 4) == [(0, 4), (4, 8), (8, 10)]
    with pytest.raises(ValueError):
        run_e0_gate.batch_spans(10, 0)


def test_batch_stats_split_the_256_seeds_by_64() -> None:
    stats = run_e0_gate.summarize(_rows(256, 256), SEEDS, 64, 0.99)
    batches = stats["batches"]
    assert [b["seed_start"] for b in batches] == [1, 65, 129, 193]
    assert [b["seed_end"] for b in batches] == [64, 128, 192, 256]
    assert [b["total"] for b in batches] == [64, 64, 64, 64]
    assert sum(b["success"] for b in batches) == 256


def test_batch_line_format() -> None:
    assert run_e0_gate.batch_line(1, 1, 64, 64, 64) == "batch 1 seeds 1-64: 64/64"
    assert run_e0_gate.batch_line(4, 193, 256, 63, 64) == "batch 4 seeds 193-256: 63/64"


def test_partial_resume_counts_only_recorded_seeds() -> None:
    # 100 recorded seeds: batches keep their full seed ranges but report the
    # number of episodes actually recorded (nothing is invented on resume)
    stats = run_e0_gate.summarize(_rows(100, 100), SEEDS, 64, 0.99)
    assert [b["total"] for b in stats["batches"]] == [64, 36, 0, 0]
    assert stats["total"] == 100
    assert stats["pass"] is True


def test_seed_ranges_are_stable_under_resume() -> None:
    rows = _rows(256, 250)
    first = run_e0_gate.summarize(rows, SEEDS, 64, 0.99)
    # resuming with the same rows must give the same per-batch lines
    again = run_e0_gate.summarize(dict(rows), SEEDS, 64, 0.99)
    assert first["batches"] == again["batches"]


def test_config_fingerprint_tracks_overrides() -> None:
    from callosum.experiments.bicube.scene_config import Scene2Config

    cfg = Scene2Config()
    assert run_e0_gate.config_fingerprint(cfg) == run_e0_gate.config_fingerprint(Scene2Config())
    assert len(run_e0_gate.config_fingerprint(cfg)) == 16
    assert run_e0_gate.config_fingerprint(cfg) != run_e0_gate.config_fingerprint(
        Scene2Config(lift_height=0.031)
    )
