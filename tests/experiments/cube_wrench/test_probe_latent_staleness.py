"""Unit tests of `scripts/analysis/probe_latent_staleness.py`'s pure core (PLAN.md Этап 1).

The script is a file, not a package module, so it is loaded by path. Its heavy simulator
imports live inside the pod-only collection function, so importing and testing it needs
torch only. The synthetic-stream test pins the probe's headline property: a latent stream
linearly coupled to the partner observation `delta_star` control steps ahead must peak at
exactly the `delta_star` column of the δ sweep -- with `done` masking excluding the
cross-episode pairs. In a stream delayed by `K`, the column `delta = K` is the true present
(the skill note of the plan's Этап 1).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/analysis/probe_latent_staleness.py"


def _load_probe_script():
    """Import the probe script by path (it has no package-relative imports of its own)."""
    name = "probe_latent_staleness_under_test"
    spec = importlib.util.spec_from_file_location(name, _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_pair_stream_alignment_and_shape_checks() -> None:
    """`pair_stream` pairs `ẑ(t)` with `o(t + delta)`, time-major, and rejects bad input."""
    script = _load_probe_script()
    steps, dim = 10, 3
    z = torch.arange(steps * dim, dtype=torch.float32).reshape(steps, dim)
    obs = 2.0 * z
    features, targets = script.pair_stream(z, obs, 2)
    assert features.shape == (steps - 2, dim) and targets.shape == (steps - 2, dim)
    assert torch.equal(features[0], z[0]) and torch.equal(targets[0], obs[2])
    assert torch.equal(features[-1], z[steps - 3]) and torch.equal(targets[-1], obs[steps - 1])
    # delta 0 is the identity alignment (the trainer's synchronous target).
    features0, targets0 = script.pair_stream(z, obs, 0)
    assert torch.equal(features0, z) and torch.equal(targets0, obs)
    with pytest.raises(ValueError, match="leaves no pairs"):
        script.pair_stream(z, obs, steps)
    with pytest.raises(ValueError, match="delta must be"):
        script.pair_stream(z, obs, -1)
    with pytest.raises(ValueError, match="stream lengths differ"):
        script.pair_stream(z, obs[: steps - 4], 1)
    with pytest.raises(ValueError, match="done must be"):
        script.pair_stream(z, obs, 1, done=torch.zeros(steps + 1))


def test_pair_stream_masks_cross_episode_pairs() -> None:
    """A pair whose horizon `(t, t + delta]` contains a done of that env is dropped."""
    script = _load_probe_script()
    steps, num_envs, dim = 8, 2, 4
    z = torch.zeros(steps, num_envs, dim)
    obs = torch.zeros(steps, num_envs, dim)
    z[..., 0] = torch.arange(steps).view(steps, 1) + 100.0 * torch.arange(num_envs)
    obs[..., 0] = z[..., 0]  # identical markers: pairs are identifiable by value
    done = torch.zeros(steps, num_envs)
    done[5, 1] = 1.0  # env 1's episode ends after step 4 (trainer's before-step convention)

    features, targets = script.pair_stream(z, obs, 2, done)
    # Candidates are t in [0, 6) x 2 envs; env 1 loses t = 3 (done at t + 2) and t = 4 (t + 1).
    expected = [
        (t, e)
        for t in range(steps - 2)
        for e in range(num_envs)
        if (t, e) != (3, 1) and (t, e) != (4, 1)
    ]
    assert features.shape[0] == targets.shape[0] == len(expected) == 10
    for row, (t, e) in enumerate(expected):
        assert float(features[row, 0]) == float(z[t, e, 0])
        assert float(targets[row, 0]) == float(obs[t + 2, e, 0])


def test_staleness_probe_peaks_at_the_true_shift() -> None:
    """A latent linearly coupled to `o(t + delta_star)` peaks at exactly that δ column.

    This is the Mac-side unit of the plan's Этап 1 check ("synthetic stream with a known
    shift -> the R² peak lands in the right column"). Reading it against real checkpoints:
    the sync aux target IS the column `delta = 0` (the window's last slot, the delayed
    present), so a sync-target checkpoint peaks there, and its staleness shows as the
    TRUE-present column `delta = K` scoring below; a successful `lead = K` moves the peak
    to `delta = K`. The test itself pins only the mechanical property (known
    `delta_star = 2` -> peak at 2) and does not depend on that reading.
    """
    script = _load_probe_script()
    torch.manual_seed(0)
    delta_star = 2
    steps, num_envs, dim = 120, 4, 6
    base = torch.randn(steps + delta_star, num_envs, dim)
    weight = torch.randn(dim, dim)
    z_hat = base[delta_star:] @ weight  # ẑ(t) = W @ o(t + delta_star), exactly linear
    partner_obs = base[:steps]
    # Periodic auto-resets: dones[s] = 1 every 10 steps (trainer's before-step convention).
    done = torch.zeros(steps, num_envs)
    done[10::10, :] = 1.0

    deltas = list(range(6))
    result = script.staleness_probe(z_hat, partner_obs, deltas, done=done)
    assert result["peak_delta"] == delta_star
    rows = {row["delta"]: row for row in result["rows"]}
    assert rows[delta_star]["n_pairs"] > 0
    assert rows[delta_star]["r2"] > 0.95
    # Every other column relates independent frames: no linear signal survives the split.
    for delta in deltas:
        if delta != delta_star:
            assert rows[delta]["r2"] < 0.2, delta
    # The rendered table annotates the true-present column of a delayed stream.
    table = script.render_table(result, delay=delta_star)
    assert "K, true present" in table
    assert f"R² peak at delta = {delta_star}" in table


def test_staleness_probe_reports_unscored_and_default_columns() -> None:
    """Columns without enough surviving pairs are `None`-scored; defaults follow `2K + 2`.

    A δ beyond the stream length kills only its own column (a `None`-scored row), not the
    sweep.
    """
    script = _load_probe_script()
    z = torch.randn(4, 1, 3)
    obs = torch.randn(4, 1, 3)
    done = torch.zeros(4, 1)
    done[3, 0] = 1.0  # kills every pair with horizon beyond step 2
    result = script.staleness_probe(z, obs, [0, 1, 3, 9], done=done)
    rows = {row["delta"]: row for row in result["rows"]}
    assert rows[3]["n_pairs"] == 0 and rows[3]["r2"] is None
    # delta 9 does not even fit into a 4-step stream: unscored row, sweep completes.
    assert rows[9]["n_pairs"] == 0 and rows[9]["r2"] is None
    assert rows[0]["r2"] is not None
    # A noise stream has no meaningful peak: the argmax is reported but unconstrained here.
    assert result["peak_delta"] in (0, 1)
    assert script.default_deltas(2) == [0, 1, 2, 3, 4, 5, 6]
    assert script.parse_deltas(None, 2) == [0, 1, 2, 3, 4, 5, 6]
    assert script.parse_deltas("0,2,5", 0) == [0, 2, 5]
    with pytest.raises(SystemExit, match="deltas"):
        script.parse_deltas("0,-2", 0)
    # Empty/unparsable tokens exit cleanly too (no raw ValueError traceback).
    for bad in ("0,,2", "a,1", ","):
        with pytest.raises(SystemExit, match="deltas"):
            script.parse_deltas(bad, 0)


def test_collect_cli_refuses_non_linux_hosts() -> None:
    """`--collect` rolls a real env, so it hard-refuses on a non-Linux (Mac) host."""
    script = _load_probe_script()
    argv = ["--collect", "--checkpoint", "runs/obsdelay_cartpole_K2_predicted_s0/latest.pt"]
    if sys.platform != "linux":
        with pytest.raises(SystemExit, match="POD ONLY"):
            script.parse_args(argv)
    else:
        # On the Linux pod the CLI parses; the refusal must not fire there.
        assert script.parse_args(argv).collect is True
