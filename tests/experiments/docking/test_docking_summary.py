"""Unit tests of `scripts/analysis/summarize_docking.py` (pure stdlib, no torch).

The summariser is a script, not a package module, so it is loaded by path. Its run-name pattern
must accept both the original `docking_K<K>_...` names and the no-partner-velocity
`docking_novel_K<K>_...` names, while never merging the two observation layouts in one table.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/analysis/summarize_docking.py"


def _load_summary_script():
    """Import the summariser by path (it has no package-relative imports)."""
    name = "summarize_docking_under_test"
    spec = importlib.util.spec_from_file_location(name, _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_eval(path: Path, *, velocity: bool, success: float = 0.5, delay: int = 2) -> None:
    """A minimal eval JSON of the docking schema (only the fields the summariser reads)."""
    path.write_text(
        json.dumps(
            {
                "task": "docking",
                "obs_delay_steps": delay,
                "observe_partner_velocity": velocity,
                "success_rate": success,
                "mean_episode_len": 60.0,
                "mean_diagnostic": 0.5,
            }
        )
    )


def test_parse_name_accepts_both_layout_names() -> None:
    """The regex reads the original and the no-velocity run names, and rejects non-run files."""
    script = _load_summary_script()
    assert script.parse_name(Path("docking_K2_oracle_s1_base1000000.json")) == (
        "legacy",
        2,
        "oracle",
        1,
        1000000,
    )
    assert script.parse_name(Path("docking_novel_K2_predicted_s0_base0.json")) == (
        "novel",
        2,
        "predicted",
        0,
        0,
    )
    assert script.parse_name(Path("summary.json")) is None
    assert script.parse_name(Path("docking_K2_none_s0.json")) is None
    assert script.parse_name(Path("docking_novel_none_s0_base0.json")) is None


def test_collect_keeps_the_two_layouts_apart(tmp_path) -> None:
    """Each directory's names fix its variant, and the rows keep the summariser's shape."""
    script = _load_summary_script()
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    _write_eval(legacy / "docking_K2_none_s0_base0.json", velocity=True, success=0.2)
    grouped, variant = script.collect(legacy)
    assert variant == "legacy"
    assert grouped[(2, "none")][0]["success_rate"] == pytest.approx(0.2)

    novel = tmp_path / "novel"
    novel.mkdir()
    _write_eval(novel / "docking_novel_K2_none_s0_base0.json", velocity=False, success=0.3)
    grouped, variant = script.collect(novel)
    assert variant == "novel"
    assert grouped[(2, "none")][0]["success_rate"] == pytest.approx(0.3)


def test_collect_rejects_a_name_json_layout_mismatch(tmp_path) -> None:
    """A `docking_novel_...` JSON that records the velocity as observed is not summable."""
    script = _load_summary_script()
    _write_eval(tmp_path / "docking_novel_K2_none_s0_base0.json", velocity=True)
    with pytest.raises(SystemExit, match="observe_partner_velocity"):
        script.collect(tmp_path)


def test_collect_rejects_a_mixed_directory(tmp_path) -> None:
    """Two layouts in one results directory would silently merge two different tasks."""
    script = _load_summary_script()
    _write_eval(tmp_path / "docking_K2_none_s0_base0.json", velocity=True)
    _write_eval(tmp_path / "docking_novel_K2_oracle_s0_base0.json", velocity=False)
    with pytest.raises(SystemExit, match="mixes"):
        script.collect(tmp_path)


def test_summary_reports_the_gaps_and_marks_the_novel_layout() -> None:
    """The table/gaps are the same for both variants; the novel layout gets its footnote."""
    script = _load_summary_script()

    def rows(success: float) -> list[dict]:
        return [
            {
                "seed": 0,
                "base": 0,
                "success_rate": success,
                "mean_episode_len": 70.0,
                "mean_distance": 1.0,
            }
        ]

    grouped = {
        (2, "none"): rows(0.2),
        (2, "oracle"): rows(0.5),
        (2, "predicted"): rows(0.4),
    }
    summary = script.summarize(grouped, variant="novel")
    assert summary["variant"] == "novel"
    block = summary["delays"]["2"]
    assert block["gap_oracle_none"] == pytest.approx(0.3)
    assert block["gap_predicted_none"] == pytest.approx(0.2)
    markdown = script.render_markdown(summary)
    assert "| K | oracle − none | predicted − none |" in markdown
    assert "`docking_novel_*`" in markdown
    legacy = script.render_markdown(script.summarize(grouped, variant="legacy"))
    assert "docking_novel" not in legacy
