"""Mac-side tests of the skill-level Bi-JEPA integration (issue #3).

Covers the `callosum.experiments.arm.skills_bijepa` layer used by both the IPPO trainer
(`--use-bijepa`) and the BC pipeline: input widths, oracle-leak freedom, the next-step
auxiliary loss (gradient routing, EMA targets), the offline windows, checkpoint round
trips and the config validation. Pure torch/numpy, no simulator.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from callosum.experiments.arm.ppo_config import IPPOConfig
from callosum.experiments.arm.skills import Role, num_primitives
from callosum.experiments.arm.skills_bijepa import (
    DEFAULT_HISTORY_LEN,
    DEFAULT_LATENT_DIM,
    SkillsLatentBuilder,
    aux_loss_terms,
    aux_update,
    build_bijepa,
    episode_windows,
    event_auc,
    latent_probe,
    load_bijepa_checkpoint,
    partner_ids_of,
    policy_input_dims,
    ridge_class_accuracy,
    save_bijepa_checkpoint,
)
from callosum.experiments.arm.skills_obs import own_block_size, policy_input_size

HOLDER_SIZE = own_block_size(num_primitives(Role.HOLDER))
ROTATOR_SIZE = own_block_size(num_primitives(Role.ROTATOR))
OWN_DIMS = [HOLDER_SIZE, ROTATOR_SIZE]


def _own(batch: int, dim: int, offset: float = 0.0) -> torch.Tensor:
    """Deterministic, distinct own observations of one role."""
    return torch.arange(batch * dim, dtype=torch.float32).reshape(batch, dim) / 1000.0 + offset


# --- construction and widths ---------------------------------------------------------------


def test_build_bijepa_matches_contract_widths() -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=2)
    assert bijepa.obs_dims == tuple(OWN_DIMS)
    assert bijepa.cfg.latent_dim == 8
    assert bijepa.cfg.history_len == 2
    assert not bijepa.cfg.shared_encoder  # the roles' own blocks have different widths
    assert bijepa.cfg.ema_target
    dims = policy_input_dims(OWN_DIMS, 8)
    for role, dim in zip((Role.HOLDER, Role.ROTATOR), dims):
        # the `predicted` partner block is exactly the latent width
        assert dim == policy_input_size("predicted", role, 8)
    assert SkillsLatentBuilder(bijepa).input_dims == dims


def test_builder_input_width_and_content() -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=3)
    builder = SkillsLatentBuilder(bijepa)
    own = [_own(5, OWN_DIMS[0]), _own(5, OWN_DIMS[1], 0.5)]
    inputs = builder.reset(own)
    assert [tuple(x.shape) for x in inputs] == [(5, OWN_DIMS[0] + 8), (5, OWN_DIMS[1] + 8)]
    for i in range(2):
        assert torch.equal(inputs[i][:, : OWN_DIMS[i]], own[i])
        assert torch.isfinite(inputs[i]).all()


def test_builder_requires_equal_batch() -> None:
    builder = SkillsLatentBuilder(build_bijepa(OWN_DIMS, latent_dim=4))
    with pytest.raises(ValueError, match="batch"):
        builder.reset([_own(3, OWN_DIMS[0]), _own(4, OWN_DIMS[1])])
    with pytest.raises(ValueError, match="batch"):
        builder.step([_own(3, OWN_DIMS[0]), _own(4, OWN_DIMS[1])], None)


# --- oracle-leak freedom --------------------------------------------------------------------


def test_latent_uses_only_own_observation() -> None:
    """The policy input must depend ONLY on the agent's own observation history.

    Mutating the partner's observation (as the oracle mode would see it) must not change
    an agent's `predicted` input, and neither must oracle info keys.
    """
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=3)
    torch.manual_seed(0)
    builder = SkillsLatentBuilder(bijepa)
    own_a, own_b = _own(4, OWN_DIMS[0]), _own(4, OWN_DIMS[1], 2.0)
    inputs = builder.reset([own_a, own_b])
    perturbed = builder.reset([own_a, own_b * 3.0 + 17.0])
    # agent 0's whole input (own part AND latent) is unchanged by the partner change
    assert torch.equal(inputs[0], perturbed[0])
    # and the history step keeps that property
    own_a2, own_b2 = _own(4, OWN_DIMS[0], 1.0), _own(4, OWN_DIMS[1], 3.0)
    done = torch.tensor([0.0, 1.0, 0.0, 0.0])
    step = builder.step([own_a2, own_b2], done)
    perturbed_builder = SkillsLatentBuilder(bijepa)
    perturbed_builder.reset([own_a, own_b * 3.0])
    step_perturbed = perturbed_builder.step([own_a2, own_b2 * 5.0], done)
    assert torch.equal(step[0], step_perturbed[0])


def test_history_resets_on_done_envs() -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=4, history_len=3)
    builder = SkillsLatentBuilder(bijepa)
    builder.reset([_own(2, OWN_DIMS[0]), _own(2, OWN_DIMS[1])])
    fresh = _own(2, OWN_DIMS[0], 9.0)
    builder.step([fresh, _own(2, OWN_DIMS[1], 9.0)], torch.tensor([1.0, 0.0]))
    window = builder.history[0]
    # env 0's window is repetitions of the fresh obs (new episode); env 1 rolled
    assert torch.equal(window[0, 0], fresh[0])
    assert torch.equal(window[0, -1], fresh[0])
    assert not torch.equal(window[1, 0], fresh[1])


def test_history_inputs_does_not_commit() -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=4, history_len=2)
    builder = SkillsLatentBuilder(bijepa)
    builder.reset([_own(2, OWN_DIMS[0]), _own(2, OWN_DIMS[1])])
    before = [w.clone() for w in builder.history]
    builder.history_inputs([_own(2, OWN_DIMS[0], 5.0), _own(2, OWN_DIMS[1], 5.0)])
    assert all(torch.equal(a, b) for a, b in zip(builder.history, before))


# --- auxiliary loss -------------------------------------------------------------------------


def test_aux_loss_targets_partner_next_observation() -> None:
    """Direction a's target must be the partner's NEXT obs through its target encoder."""
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=2)
    hist_a = _own(6, OWN_DIMS[0]).unsqueeze(1).repeat(1, 2, 1)
    hist_b = _own(6, OWN_DIMS[1]).unsqueeze(1).repeat(1, 2, 1)
    next_a, next_b = _own(6, OWN_DIMS[0], 10.0), _own(6, OWN_DIMS[1], 10.0)
    terms = aux_loss_terms(bijepa, hist_a, hist_b, next_a, next_b, aux_coef=2.0)
    with torch.no_grad():
        expected_a = bijepa.encode_target(next_b, 1)  # holder predicts the rotator
        expected_b = bijepa.encode_target(next_a, 0)
    assert torch.allclose(terms["z_target_a"], expected_a)
    assert torch.allclose(terms["z_target_b"], expected_b)
    assert not terms["z_target_a"].requires_grad
    cfg = bijepa.cfg
    expected = 2.0 * (
        float(terms["mse"].detach())
        + cfg.var_weight * float(terms["var"].detach())
        + cfg.cov_weight * float(terms["cov"].detach())
    )
    assert float(terms["loss"].detach()) == pytest.approx(expected, rel=1e-5)


def test_aux_loss_gradient_routing() -> None:
    """Gradients reach the online encoders/predictors, never the EMA targets."""
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=1)
    hist_a = _own(4, OWN_DIMS[0]).unsqueeze(1)
    hist_b = _own(4, OWN_DIMS[1]).unsqueeze(1)
    next_a, next_b = _own(4, OWN_DIMS[0], 1.0), _own(4, OWN_DIMS[1], 1.0)
    terms = aux_loss_terms(bijepa, hist_a, hist_b, next_a, next_b)
    terms["loss"].backward()
    for encoder in bijepa.encoders:
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())
    for predictor in bijepa.predictors:
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in predictor.parameters())
    for target in bijepa.target_encoders:
        assert all(p.grad is None for p in target.parameters())


def test_aux_update_runs_ema_step() -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=1)
    optimizer = torch.optim.Adam(bijepa.trainable_parameters(), lr=1e-3)
    target_before = [p.clone() for p in bijepa.target_encoders[0].parameters()]
    hist_a = _own(8, OWN_DIMS[0]).unsqueeze(1)
    hist_b = _own(8, OWN_DIMS[1]).unsqueeze(1)
    next_a, next_b = _own(8, OWN_DIMS[0], 1.0), _own(8, OWN_DIMS[1], 1.0)
    metrics = aux_update(
        bijepa, optimizer, hist_a, hist_b, next_a, next_b, aux_coef=1.0, max_grad_norm=0.5
    )
    assert all(np.isfinite(v) for v in metrics.values())
    assert {"aux/loss", "aux/mse", "latent/std", "latent/effective_rank"} <= set(metrics)
    assert "aux/probe/latent_r2" in metrics
    changed = any(
        not torch.equal(before, after)
        for before, after in zip(target_before, bijepa.target_encoders[0].parameters(), strict=True)
    )
    assert changed  # ema_momentum < 1: one step moves the target


def test_aux_update_next_primitive_probe() -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=16, history_len=1)
    optimizer = torch.optim.Adam(bijepa.trainable_parameters(), lr=0.0)
    n = 24
    hist_a = _own(n, OWN_DIMS[0]).unsqueeze(1)
    hist_b = _own(n, OWN_DIMS[1]).unsqueeze(1)
    next_a, next_b = _own(n, OWN_DIMS[0], 1.0), _own(n, OWN_DIMS[1], 1.0)
    # rotator's next primitive is a function of its next obs (row parity); holder's constant
    ids = torch.zeros(n, 2, dtype=torch.long)
    ids[:, 0] = torch.arange(n) % num_primitives(Role.ROTATOR)
    metrics = aux_update(
        bijepa,
        optimizer,
        hist_a,
        hist_b,
        next_a,
        next_b,
        probe_partner_next=ids,
        n_partner_primitives=(partner_ids_of(Role.HOLDER), partner_ids_of(Role.ROTATOR)),
    )
    assert "aux/probe/next_primitive_a" in metrics
    # the holder direction's labels vary, the rotator direction's are constant -> NaN
    assert not np.isnan(metrics["aux/probe/next_primitive_a"])
    assert np.isnan(metrics["aux/probe/next_primitive_b"])


# --- offline windows and probes ---------------------------------------------------------------


def test_episode_windows_match_online_convention() -> None:
    k = 3
    own = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    windows = episode_windows(own, k)
    assert windows.shape == (5, 3, 4)
    for t in range(5):
        assert np.array_equal(windows[t, -1], own[t])  # the current obs is the last row
        for j in range(k - 1):
            expected = own[max(t - (k - 1) + j, 0)]
            assert np.array_equal(windows[t, j], expected)


def test_ridge_class_accuracy_rejects_constant_labels() -> None:
    x = torch.randn(40, 6)
    varied = (torch.arange(40) % 3).long()
    assert not np.isnan(ridge_class_accuracy(x, varied, 3))
    assert np.isnan(ridge_class_accuracy(x, torch.zeros(40, dtype=torch.long), 3))


def test_event_auc_perfect_separation() -> None:
    x = np.zeros((40, 3))
    x[:20, 0] = 1.0
    labels = np.zeros(40)
    labels[:20] = 1
    assert event_auc(x, labels) == pytest.approx(1.0)
    assert np.isnan(event_auc(x, np.zeros(40)))  # single class


def test_latent_probe_reports_r2() -> None:
    rng = torch.Generator().manual_seed(0)
    features = torch.randn(64, 8, generator=rng)
    weights = torch.randn(8, 3, generator=rng)
    targets = features @ weights
    out = latent_probe(features, targets)
    assert out["aux/probe/latent_r2"] > 0.99
    noise = torch.randn(64, 3, generator=rng)
    out_noise = latent_probe(torch.randn(64, 8, generator=rng), noise)
    assert out_noise["aux/probe/latent_r2"] < out["aux/probe/latent_r2"]


# --- checkpoints ------------------------------------------------------------------------------


def test_bijepa_checkpoint_round_trip(tmp_path) -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=2)
    optimizer = torch.optim.Adam(bijepa.trainable_parameters(), lr=1e-3)
    # one real step so optimizer/EMA state differs from the init
    terms = aux_loss_terms(
        bijepa,
        _own(8, OWN_DIMS[0]).unsqueeze(1).repeat(1, 2, 1),
        _own(8, OWN_DIMS[1]).unsqueeze(1).repeat(1, 2, 1),
        _own(8, OWN_DIMS[0], 1.0),
        _own(8, OWN_DIMS[1], 1.0),
    )
    optimizer.zero_grad()
    terms["loss"].backward()
    optimizer.step()
    bijepa.update_target()
    path = tmp_path / "bijepa_latest.pt"
    save_bijepa_checkpoint(path, bijepa, optimizer, meta={"iteration": 7})

    clone = build_bijepa(OWN_DIMS, latent_dim=8, history_len=2)
    clone_opt = torch.optim.Adam(clone.trainable_parameters(), lr=1e-3)
    meta = load_bijepa_checkpoint(path, clone, clone_opt)
    assert meta["iteration"] == 7
    own_a, own_b = _own(3, OWN_DIMS[0]), _own(3, OWN_DIMS[1])
    with torch.no_grad():
        for agent, obs in enumerate((own_a, own_b)):
            assert torch.allclose(bijepa.encode(obs, agent), clone.encode(obs, agent))
            assert torch.allclose(bijepa.encode_target(obs, agent), clone.encode_target(obs, agent))
        z = bijepa.encode(own_a, 0).unsqueeze(1).repeat(1, 2, 1)
        assert torch.allclose(bijepa.predict_partner(z, 0), clone.predict_partner(z, 0))


def test_bijepa_checkpoint_rejects_mismatched_widths(tmp_path) -> None:
    bijepa = build_bijepa(OWN_DIMS, latent_dim=8, history_len=2)
    optimizer = torch.optim.Adam(bijepa.trainable_parameters())
    path = tmp_path / "bijepa_latest.pt"
    save_bijepa_checkpoint(path, bijepa, optimizer)
    other = build_bijepa(OWN_DIMS, latent_dim=16, history_len=2)
    with pytest.raises(ValueError, match="latent_dim"):
        load_bijepa_checkpoint(path, other, None)
    other_k = build_bijepa(OWN_DIMS, latent_dim=8, history_len=4)
    with pytest.raises(ValueError, match="history_len"):
        load_bijepa_checkpoint(path, other_k, None)
    other_obs = build_bijepa([OWN_DIMS[0], OWN_DIMS[0]], latent_dim=8, history_len=2)
    with pytest.raises(ValueError, match="obs dims"):
        load_bijepa_checkpoint(path, other_obs, None)


# --- config -----------------------------------------------------------------------------------


def test_config_use_bijepa_requires_none_partner_mode() -> None:
    with pytest.raises(ValueError, match="partner_mode 'none'"):
        IPPOConfig(use_bijepa=True, partner_mode="oracle")
    cfg = IPPOConfig(use_bijepa=True, partner_mode="none")
    assert cfg.latent_dim == DEFAULT_LATENT_DIM
    assert cfg.bijepa_history_len == DEFAULT_HISTORY_LEN


def test_config_use_bijepa_validation() -> None:
    with pytest.raises(ValueError, match="latent_dim"):
        IPPOConfig(use_bijepa=True, latent_dim=0)
    with pytest.raises(ValueError, match="history_len"):
        IPPOConfig(use_bijepa=True, bijepa_history_len=0)
    with pytest.raises(ValueError, match="aux_coef"):
        IPPOConfig(use_bijepa=True, aux_coef=-1.0)


def test_config_round_trip_through_dict() -> None:
    """The dataclass fields survive the checkpoint/config.json round trip (no numpy)."""
    import dataclasses
    import json

    cfg = IPPOConfig(use_bijepa=True, latent_dim=16, bijepa_history_len=2, aux_coef=0.5)
    values = json.loads(json.dumps(dataclasses.asdict(cfg)))
    assert IPPOConfig(**values) == cfg
