"""[cloud] Collect scripted-conductor demos for the skill-level line and train categorical BC.

The must-have E1 check of the skill-level (FaceTurnSkills-v0) line: two SO-ARM101 agents
each pick ONE discrete primitive per decision, so the policies are categorical
(`callosum.common.categorical.CategoricalPolicy`) and behaviour cloning is plain
cross-entropy of the conductor's primitive ids under the per-agent inputs
(`callosum.experiments.arm.skills_agent_obs.SkillsObsBuilder`).

Pipeline (all in one process, one pod_job):
  1. COLLECT: run the scripted conductor on a FIXED plan (`--plan-notation`, default the
     one-move `"U"` = turn the up face by 90 deg) for a range of seeds; save per-decision
     `(holder obs, rotator obs, holder primitive id, rotator primitive id)` of SUCCESSFUL
     episodes only (failure trajectories are never used for BC).
  2. TRAIN: two categorical policies, cross-entropy to the conductor's ids, episode-wise
     train/validation split, validation accuracy per epoch.
  3. SAVE: a format-1 weights checkpoint via `common.checkpoint.save_weights_checkpoint`
     (the format `arm/trainer.py --checkpoint` and `skills_eval` load: per-agent state
     dicts, obs_dims, obs_fields, agent_uids).
  4. EVAL: run the LEARNED policies (argmax logits) for `--eval-episodes` episodes on seeds
     OUTSIDE the collection seeds; report success rate / decisions / timeouts.

The conductor itself remains the upper bound and the demo source; the learned policy is the
claim ("learned skill-level policy for one face turn"). `--plan-notation "R U R' U'"` runs
the same pipeline on the full pif-paf plan (six executable moves), which needs the flips to
work first.

`--use-bijepa` (with `--partner-mode none`, forced) is the `predicted` arm of the
coordination ablation: a `callosum.common.bijepa.BiJEPA` module is trained FIRST on the
collected episodes' transition streams (auxiliary latent loss, target = the partner's
NEXT-decision observation through the partner's EMA target encoder), then the categorical
policies are BC-trained on `[own observation, z_hat_partner]` inputs computed from the
module (the latent is a no-grad feature, as in the IPPO integration). The report also
carries the Bi-JEPA probe block: next-partner-primitive accuracy from the latent vs the
own observation vs the oracle block, partner-event anticipation AUC, the latent ridge
probe (MSE/R2) and latent collapse statistics. The checkpoint stores the module in its
`extra` block, so `arm/trainer.py --eval-only --use-bijepa` can reload it.

Usage (pod, repo root, CPU sim is fine and faster than the one-env GPU fetch path):
```
/root/.callosum/venv/bin/python scripts/experiments/arm/train_skills_bc.py \
  --plan-notation U --collect-episodes 32 --eval-episodes 64 \
  --sim-backend cpu --out runs/skills_bc_U --exp-name skills_bc_U
```

Ablation (3 modes x seeds, issue #3):
```
... --partner-mode none   --exp-name skills_bc_U_none_s0  --seed 0
... --partner-mode oracle  --exp-name skills_bc_U_oracle_s0 --seed 0
... --partner-mode none --use-bijepa --exp-name skills_bc_U_pred_s0 --seed 0
```

Never run this on the Mac (needs the simulator); the pure torch parts would run, but the
collection does not.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from callosum.common.categorical import CategoricalPolicy
from callosum.common.checkpoint import save_weights_checkpoint
from callosum.experiments.arm.skills import Role, num_primitives, primitives
from callosum.experiments.arm.skills_bijepa import (
    SkillsLatentBuilder,
    aux_loss_terms,
    build_bijepa,
    episode_windows,
    event_auc,
    latent_probe,
    ridge_class_accuracy,
)
from callosum.experiments.arm.skills_conductor import SkillsConductor
from callosum.experiments.arm.skills_config import FaceTurnSkillsConfig
from callosum.experiments.arm.skills_obs import INFO_SUCCESS, own_block_slices

ROLES = (Role.HOLDER, Role.ROTATOR)
ROLE_NAMES = ("holder", "rotator")
N_ACTIONS = tuple(num_primitives(role) for role in ROLES)
EVENT_SETS = {
    "flip": ("flip90", "flip180"),
    "turn": ("turn90", "turn180"),
    "release": ("release",),
}
"""Partner events anticipated in the probe block: primitive names of the partner's registry."""


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _extra_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env-id", default="FaceTurnSkills-v0")
    parser.add_argument(
        "--plan-notation",
        default="U",
        help='Fixed plan in standard face-turn notation. (default: "U" = one 90 deg turn)',
    )
    parser.add_argument(
        "--partner-mode",
        default="oracle",
        help="Partner-visibility mode the policies are trained/evaluated in. (default: oracle)",
    )
    parser.add_argument("--collect-episodes", type=int, default=32)
    parser.add_argument("--collect-seed-start", type=int, default=0)
    parser.add_argument(
        "--max-collect-seeds",
        type=int,
        default=40,
        help="Stop collecting after this many reset seeds even if fewer successes appeared.",
    )
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--eval-seed-start", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0, help="Torch seed of the BC training.")
    parser.add_argument("--max-episode-decisions", type=int, default=200)
    parser.add_argument("--sim-backend", default="cpu")
    parser.add_argument(
        "--use-bijepa",
        action="store_true",
        help="Train a Bi-JEPA module on the collected transitions and append the predicted "
        "partner latent to the policy inputs (the real 'predicted' mode; forces "
        "--partner-mode none).",
    )
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--bijepa-history-len", type=int, default=4)
    parser.add_argument("--bijepa-epochs", type=int, default=300)
    parser.add_argument("--bijepa-lr", type=float, default=1e-3)
    parser.add_argument("--bijepa-batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("runs/skills_bc"))
    parser.add_argument("--exp-name", default="skills_bc")


def _make_env(args: argparse.Namespace):
    """The fixed-plan skills env (one process, state observations, no renderer)."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  (registers the stock ManiSkill envs)

    import callosum.experiments.arm.skills_env  # noqa: F401  (registers FaceTurnSkills-v0)
    from callosum.experiments.arm.sim_compat import prepare_sim_backend
    from callosum.experiments.arm.skills_agent_obs import SkillsObsBuilder

    prepare_sim_backend(args.sim_backend)
    config = FaceTurnSkillsConfig(
        plan_notation=args.plan_notation,
        max_episode_decisions=int(args.max_episode_decisions),
    )
    # ManiSkill's TimeLimitWrapper OVERWRITES the env's truncation flag with
    # `elapsed_steps >= max_episode_steps`, and the registration pins that budget to the
    # DEFAULT config's decision count (150 x decision_period substeps) -- a custom
    # `max_episode_decisions` would be silently ignored and episodes would truncate at
    # the registered default instead. Pass the aligned budget explicitly.
    env = gym.make(
        args.env_id,
        num_envs=1,
        obs_mode="state",
        sim_backend=args.sim_backend,
        render_backend="none",
        render_mode=None,
        partner_mode=args.partner_mode,
        skills_config=config,
        max_episode_steps=config.max_episode_decisions * config.decision_period,
    )
    base = env.unwrapped
    obs, _infos = env.reset(seed=args.collect_seed_start)
    builder = SkillsObsBuilder.from_env_obs(
        base.get_obs(unflattened=True), obs, args.partner_mode, tuple(env.action_space.spaces)
    )
    args._obs_fields = [list(fields) for fields in builder.fields]
    args._agent_uids = list(env.action_space.spaces)
    return env, base, builder, config


def _rows(infos: dict, n: int) -> list[dict]:
    return [
        {
            key: (_np(value).reshape(-1)[e] if hasattr(value, "reshape") else value)
            for key, value in infos.items()
        }
        for e in range(n)
    ]


def rollout(
    args: argparse.Namespace,
    actor,
    *,
    seed_start: int,
    episodes_wanted: int,
    bijepa=None,
):
    """Run `actor` and return `(successful_episodes, eval_records)`.

    `actor(inputs, infos) -> (holder_ids, rotator_ids)` gives one primitive id per env.
    Successful episodes are returned as sample dicts (`obs_holder`, `obs_rotator`,
    `act_holder`, `act_rotator`); every episode (successful or not) adds an eval record.
    With `bijepa` (a `callosum.common.bijepa.BiJEPA` module) the actor's inputs are the
    `predicted` construction `[own observation, z_hat_partner]` from a rolling
    own-observation window (`SkillsLatentBuilder`, reset per episode); the buffers keep
    the OWN observations, which is what the BC/Bi-JEPA training consumes.
    """
    import torch

    env, base, builder, _config = _make_env(args)
    n = base.num_envs
    uids = tuple(env.action_space.spaces)
    conductor = SkillsConductor()
    latent = SkillsLatentBuilder(bijepa) if bijepa is not None else None
    successful: list[dict] = []
    records: list[dict] = []
    seed = seed_start
    seed_cap = seed_start + max(args.max_collect_seeds, episodes_wanted + 2)
    try:
        with torch.no_grad():
            while len(records) < episodes_wanted and seed < seed_cap:
                obs, infos = env.reset(seed=seed)
                buffers = [{"h": [], "r": [], "ah": [], "ar": []} for _ in range(n)]
                decisions = np.zeros(n, dtype=np.int64)
                step = 0
                episode_start = time.time()
                fresh = True  # every window starts as repetitions of the first obs
                while step < args.max_episode_decisions and len(records) < episodes_wanted:
                    inputs = builder(obs, infos)
                    if latent is not None:
                        actor_inputs = latent.reset(inputs) if fresh else latent.step(inputs, None)
                    else:
                        actor_inputs = inputs
                    info_rows = _rows(infos, n)
                    if actor is None:  # scripted conductor
                        holder_ids = [
                            conductor.act("holder", inputs[0][e].cpu().numpy(), info_rows[e])
                            for e in range(n)
                        ]
                        rotator_ids = [
                            conductor.act("rotator", inputs[1][e].cpu().numpy(), info_rows[e])
                            for e in range(n)
                        ]
                    else:
                        holder_ids, rotator_ids = actor(actor_inputs, infos)
                    for e in range(n):
                        buffers[e]["h"].append(inputs[0][e].cpu().numpy().copy())
                        buffers[e]["r"].append(inputs[1][e].cpu().numpy().copy())
                        buffers[e]["ah"].append(int(holder_ids[e]))
                        buffers[e]["ar"].append(int(rotator_ids[e]))
                    action = {
                        uids[0]: torch.as_tensor(holder_ids, dtype=torch.long, device=base.device),
                        uids[1]: torch.as_tensor(rotator_ids, dtype=torch.long, device=base.device),
                    }
                    obs, _reward, terminated, truncated, infos = env.step(action)
                    step += 1
                    decisions += 1
                    fresh = False
                    if step % 25 == 0:
                        print(
                            f"    ... seed {seed} step {step}/{args.max_episode_decisions} "
                            f"({time.time() - episode_start:.1f}s)",
                            flush=True,
                        )
                    success = _np(infos.get(INFO_SUCCESS, 0)).astype(bool)
                    done = _np(terminated).astype(bool) | _np(truncated).astype(bool)
                    if done.any():
                        for e in np.nonzero(done)[0]:
                            ok = bool(success[e])
                            records.append(
                                {
                                    "success": ok,
                                    "decisions": int(decisions[e]),
                                    "timeout": bool(not ok and _np(truncated)[e]),
                                }
                            )
                            print(
                                f"    episode {len(records)}/{episodes_wanted} (seed {seed}, "
                                f"env {e}): success={ok} decisions={int(decisions[e])} "
                                f"timeout={bool(not ok and _np(truncated)[e])}",
                                flush=True,
                            )
                            if ok:
                                successful.append(
                                    {
                                        "obs_holder": np.stack(buffers[e]["h"]),
                                        "obs_rotator": np.stack(buffers[e]["r"]),
                                        "act_holder": np.asarray(buffers[e]["ah"], dtype=np.int64),
                                        "act_rotator": np.asarray(buffers[e]["ar"], dtype=np.int64),
                                        "seed": seed,
                                    }
                                )
                        # A finished (raw, unvectorised) ManiSkill episode keeps reporting
                        # `terminated` on every later step -- future steps belong to NO
                        # episode. Reset explicitly for the next episode instead of
                        # recording one bogus "success" record per leftover step.
                        obs, infos = env.reset(seed=seed + 1 + len(records))
                        buffers = [{"h": [], "r": [], "ah": [], "ar": []} for _ in range(n)]
                        decisions = np.zeros(n, dtype=np.int64)
                        conductor = SkillsConductor()
                        step = 0
                        episode_start = time.time()
                        fresh = True
                seed += 1
    finally:
        env.close()
    return successful, records


def episode_split(args: argparse.Namespace, n_episodes: int) -> tuple[list[int], list[int]]:
    """Episode-wise train/validation ids (the same split the BC training uses)."""
    order = np.random.permutation(n_episodes)
    n_val = max(1, round(args.val_fraction * n_episodes)) if n_episodes > 2 else 0
    val_ids = sorted(order[:n_val].tolist())
    return [i for i in range(n_episodes) if i not in set(val_ids)], val_ids


def _transition_tensors(episodes: list[dict], ids: list[int], history_len: int):
    """`(hists, nexts)` per role: windows at t and own observations at t+1, same episode.

    The Bi-JEPA auxiliary loss's dataset: for each collected episode and each decision
    t < T-1, the role's own-observation window ending at t and both roles' own
    observations at t+1 (the partner's row is the prediction target).
    """
    hists: list[list[np.ndarray]] = [[], []]
    nexts: list[list[np.ndarray]] = [[], []]
    for i in ids:
        episode = episodes[i]
        own = [episode["obs_holder"], episode["obs_rotator"]]
        windows = [episode_windows(own[r], history_len) for r in range(2)]
        for t in range(len(own[0]) - 1):
            for r in range(2):
                hists[r].append(windows[r][t])
                nexts[r].append(own[r][t + 1])
    return (
        [torch.as_tensor(np.stack(h), dtype=torch.float32) for h in hists],
        [torch.as_tensor(np.stack(x), dtype=torch.float32) for x in nexts],
    )


def train_bijepa(
    args: argparse.Namespace, episodes: list[dict], train_ids: list[int], own_dims: list[int]
):
    """Train the Bi-JEPA module on the collected train episodes; `(module, stats)`.

    Mini-batch Adam over the t -> t+1 transitions (both directions per batch), EMA
    target update per step, VICReg anti-collapse terms at the module defaults. The
    validation episodes are never touched, so the probe block below measures held-out
    quality.
    """
    torch.manual_seed(args.seed)
    bijepa = build_bijepa(own_dims, args.latent_dim, args.bijepa_history_len)
    optimizer = torch.optim.Adam(bijepa.trainable_parameters(), lr=args.bijepa_lr)
    hists, nexts = _transition_tensors(episodes, train_ids, args.bijepa_history_len)
    stats = {"epochs": [], "final": {}}

    def evaluate_terms():
        with torch.no_grad():
            terms = aux_loss_terms(bijepa, hists[0], hists[1], nexts[0], nexts[1])
        return {
            "loss": float(terms["loss"]),
            "mse": float(terms["mse"]),
            "var": float(terms["var"]),
            "cov": float(terms["cov"]),
        }

    for epoch in range(args.bijepa_epochs):
        order = torch.randperm(hists[0].shape[0])
        for start in range(0, len(order), args.bijepa_batch_size):
            index = order[start : start + args.bijepa_batch_size]
            terms = aux_loss_terms(
                bijepa,
                hists[0][index],
                hists[1][index],
                nexts[0][index],
                nexts[1][index],
                aux_coef=1.0,
            )
            optimizer.zero_grad(set_to_none=True)
            terms["loss"].backward()
            torch.nn.utils.clip_grad_norm_(bijepa.trainable_parameters(), 0.5)
            optimizer.step()
            bijepa.update_target()
        if epoch % 50 == 0 or epoch == args.bijepa_epochs - 1:
            snapshot = evaluate_terms()
            stats["epochs"].append({"epoch": epoch, **snapshot})
            print(
                f"  bijepa epoch {epoch:3d}: loss {snapshot['loss']:.4f} "
                f"mse {snapshot['mse']:.4f} var {snapshot['var']:.4f} "
                f"cov {snapshot['cov']:.4f}",
                flush=True,
            )
    stats["final"] = evaluate_terms()
    return bijepa, stats


def _episode_latent_features(bijepa, episodes: list[dict]) -> list[np.ndarray]:
    """Per-episode `[own, z_hat]` feature blocks per role (no grad, fixed for BC)."""
    features: list[np.ndarray] = [[], []]
    with torch.no_grad():
        for episode in episodes:
            own = [episode["obs_holder"], episode["obs_rotator"]]
            for r in range(2):
                windows = torch.as_tensor(
                    episode_windows(own[r], bijepa.cfg.history_len), dtype=torch.float32
                )
                z_hist = bijepa.encode(windows, r)
                z_hat = bijepa.predict_partner(z_hist, r)
                features[r].append(
                    np.concatenate([own[r], z_hat.numpy().astype(np.float32)], axis=1)
                )
    return features  # per role: a list of `(T, own_dim + latent_dim)` arrays


def probe_report(
    args: argparse.Namespace,
    episodes: list[dict],
    train_ids: list[int],
    val_ids: list[int],
    bijepa,
) -> dict:
    """The Bi-JEPA probe block of the report (held-out, episode-wise split).

    * `next_primitive`: top-1 accuracy of ridge one-hot probes for the partner's NEXT
      primitive from three feature kinds -- `latent` (z_hat alone: does the predicted
      latent carry the partner's next action?), `own` (the agent's own observation: the
      `none`-mode information), `oracle` (own + the partner's current primitive one-hot
      + progress: the `oracle`-mode information / upper bound).
    * `events`: anticipation AUC of the partner's flip/turn/release events at horizons
      1/2/4 decisions, per feature kind.
    * `latent`: the ridge probe z_hat -> stop-grad target latent (MSE/R2) and the
      collapse statistics of z_hat (std / effective rank).
    """
    from callosum.common.bijepa import latent_stats

    roles = (Role.HOLDER, Role.ROTATOR)
    report: dict = {"next_primitive": {}, "events": {}, "latent": {}}
    kinds = ("latent", "own", "oracle")
    horizons = (1, 2, 4)
    train_set = set(train_ids)
    for role_index, role in enumerate(roles):
        partner = roles[1 - role_index]
        partner_names = [p.name for p in primitives(partner)]
        n_partner = len(partner_names)
        progress_slice = own_block_slices(n_partner)["own_primitive_progress"]
        feat = {k: [] for k in kinds}
        labels_next: list[np.ndarray] = []
        # Per-horizon event data: features/flags trimmed per episode to rows whose t+h
        # step exists (no cross-episode label leakage).
        event_parts: dict[int, dict] = {
            h: {"feat": {k: [] for k in kinds}, "flags": [], "labels": {}} for h in horizons
        }
        flags: list[np.ndarray] = []  # +1: train episode row, -1: val episode row
        z_hat_rows: list[np.ndarray] = []
        target_rows: list[np.ndarray] = []
        with torch.no_grad():
            for i in train_ids + val_ids:
                episode = episodes[i]
                own = episode[f"obs_{role.value}"]
                partner_obs = episode[f"obs_{partner.value}"]
                partner_ids = episode[f"act_{partner.value}"]
                windows = torch.as_tensor(
                    episode_windows(own, bijepa.cfg.history_len), dtype=torch.float32
                )
                z_hist = bijepa.encode(windows, role_index)
                z_hat = bijepa.predict_partner(z_hist, role_index).numpy()
                # target latent: the partner's NEXT observation through its target encoder
                partner_next = torch.as_tensor(partner_obs[1:], dtype=torch.float32)
                if len(partner_next):
                    target_rows.append(bijepa.encode_target(partner_next, 1 - role_index).numpy())
                    z_hat_rows.append(z_hat[:-1])
                onehot = np.eye(n_partner, dtype=np.float32)[partner_ids]
                progress = partner_obs[:, progress_slice]
                t = len(own) - 1  # the last decision has no next step
                oracle = np.concatenate([own, onehot, progress], axis=1)
                episode_flag = 1 if i in train_set else -1
                feat["latent"].append(z_hat[:t])
                feat["own"].append(own[:t])
                feat["oracle"].append(oracle[:t])
                labels_next.append(partner_ids[1:])
                flags.append(np.full(t, episode_flag, dtype=np.int64))
                for h in horizons:
                    if len(own) <= h:
                        continue
                    rows = len(own) - h
                    event_parts[h]["feat"]["latent"].append(z_hat[:rows])
                    event_parts[h]["feat"]["own"].append(own[:rows])
                    event_parts[h]["feat"]["oracle"].append(oracle[:rows])
                    event_parts[h]["flags"].append(np.full(rows, episode_flag, dtype=np.int64))
                    for event, names in EVENT_SETS.items():
                        ids = [j for j, name in enumerate(partner_names) if name in names]
                        if ids:
                            event_parts[h]["labels"].setdefault(event, []).append(
                                np.isin(partner_ids[h:], ids).astype(int)
                            )
        arrays = {k: np.concatenate(v, axis=0) for k, v in feat.items()}
        labels = np.concatenate(labels_next, axis=0)
        row_flags = np.concatenate(flags, axis=0)
        assert arrays["own"].shape[0] == labels.shape[0] == row_flags.shape[0]
        split = (np.nonzero(row_flags == 1)[0], np.nonzero(row_flags == -1)[0])
        val_idx = split[1]
        report["next_primitive"][role.value] = {
            kind: {
                "accuracy": ridge_class_accuracy(arrays[kind], labels, n_partner, split=split),
                "chance": _majority_share(labels[val_idx]) if len(val_idx) else float("nan"),
            }
            for kind in kinds
        }
        for h in horizons:
            parts = event_parts[h]
            if not parts["flags"]:
                continue
            h_arrays = {k: np.concatenate(v, axis=0) for k, v in parts["feat"].items()}
            h_flags = np.concatenate(parts["flags"], axis=0)
            h_split = (np.nonzero(h_flags == 1)[0], np.nonzero(h_flags == -1)[0])
            for event, label_parts in parts["labels"].items():
                labels_event = np.concatenate(label_parts, axis=0)
                report["events"].setdefault(f"h{h}/{event}", {})[role.value] = {
                    kind: {"auc": event_auc(h_arrays[kind], labels_event, split=h_split)}
                    for kind in kinds
                }
        if z_hat_rows:
            z_all = np.concatenate(z_hat_rows, axis=0)
            target_all = np.concatenate(target_rows, axis=0)
            probe = latent_probe(
                torch.as_tensor(z_all, dtype=torch.float32),
                torch.as_tensor(target_all, dtype=torch.float32),
            )
            report["latent"][role.value] = {
                "probe_mse": probe["aux/probe/latent_mse"],
                "probe_r2": probe["aux/probe/latent_r2"],
                **latent_stats(torch.as_tensor(z_all, dtype=torch.float32)),
            }
    return report


def _majority_share(labels: np.ndarray) -> float:
    from collections import Counter

    if labels.size == 0:
        return float("nan")
    return Counter(labels.tolist()).most_common(1)[0][1] / labels.size


def train_bc(args: argparse.Namespace, episodes: list[dict]) -> tuple[list, dict]:
    """Cross-entropy BC of the two categorical actors; returns the policies and stats.

    With `--use-bijepa` the `episodes` carry precomputed `feat_holder` / `feat_rotator`
    blocks (`[own, z_hat]`, see `_episode_latent_features`), which replace the raw
    observations as the policies' inputs.
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Episode-wise split so validation measures generalisation to unseen trajectories.
    train_ids, val_ids = episode_split(args, len(episodes))
    splits = {"train": train_ids, "val": val_ids}

    def tensors(ids):
        data: dict = {}
        for role in ROLE_NAMES:
            key = f"feat_{role}" if f"feat_{role}" in episodes[ids[0]] else f"obs_{role}"
            data[f"{role}_obs"] = torch.as_tensor(
                np.concatenate([episodes[i][key] for i in ids]), dtype=torch.float32
            )
            data[f"{role}_act"] = torch.as_tensor(
                np.concatenate([episodes[i][f"act_{role}"] for i in ids]), dtype=torch.long
            )
        data["size"] = sum(len(episodes[i]["act_holder"]) for i in ids)
        return data

    data = {name: tensors(ids) for name, ids in splits.items()}
    obs_dims = [data["train"][f"{role}_obs"].shape[1] for role in ROLE_NAMES]
    policies = [CategoricalPolicy(obs_dim, n_act) for obs_dim, n_act in zip(obs_dims, N_ACTIONS)]
    optimizers = [
        torch.optim.Adam(policy.actor_logits.parameters(), lr=args.lr) for policy in policies
    ]
    loss_fn = torch.nn.CrossEntropyLoss()
    stats = {
        "obs_dims": obs_dims,
        "train_size": data["train"]["size"],
        "epochs": [],
        "best_val": 0.0,
    }
    best_state = [policy.state_dict() for policy in policies]
    for epoch in range(args.epochs):
        for policy in policies:
            policy.train()
        total_loss = 0.0
        for role, policy, optimizer in zip(ROLE_NAMES, policies, optimizers):
            obs_t, act_t = data["train"][f"{role}_obs"], data["train"][f"{role}_act"]
            permutation = torch.randperm(obs_t.shape[0])
            for start in range(0, len(permutation), args.batch_size):
                index = permutation[start : start + args.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(policy.actor_logits(obs_t[index]), act_t[index])
                loss.backward()
                optimizer.step()
                total_loss += float(loss) * len(index)
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            val_accuracy = {}
            for role, policy in zip(ROLE_NAMES, policies):
                policy.eval()
                if data["val"]["size"]:
                    with torch.no_grad():
                        logits = policy.actor_logits(data["val"][f"{role}_obs"])
                        val_accuracy[role] = float(
                            (logits.argmax(-1) == data["val"][f"{role}_act"]).float().mean()
                        )
                else:
                    val_accuracy[role] = float("nan")
            stats["epochs"].append(
                {
                    "epoch": epoch,
                    "train_loss": total_loss / max(data["train"]["size"], 1),
                    "val_accuracy": val_accuracy,
                }
            )
            print(
                f"  epoch {epoch:3d}: train loss {total_loss / max(data['train']['size'], 1):.4f} "
                f"| val acc h/r {val_accuracy['holder']:.3f}/{val_accuracy['rotator']:.3f}",
                flush=True,
            )
            mean_val = float(np.nanmean(list(val_accuracy.values())))
            if mean_val >= stats["best_val"]:
                stats["best_val"] = mean_val
                best_state = [policy.state_dict() for policy in policies]
    for policy, state in zip(policies, best_state, strict=True):
        policy.load_state_dict(state)
        policy.eval()
    return policies, stats


def evaluate(args: argparse.Namespace, policies: list, bijepa=None) -> dict:
    """Run the learned policies (argmax) on eval seeds outside the collection range.

    With `bijepa` the actor's inputs are augmented with the predicted partner latent
    (rolling windows, reset per episode) exactly as at training time.
    """

    def actor(inputs, infos):
        del infos
        with torch.no_grad():
            return (
                policies[0].get_action(inputs[0], deterministic=True).tolist(),
                policies[1].get_action(inputs[1], deterministic=True).tolist(),
            )

    _samples, records = rollout(
        args,
        actor,
        seed_start=args.eval_seed_start,
        episodes_wanted=args.eval_episodes,
        bijepa=bijepa,
    )
    successes = [record for record in records if record["success"]]
    decisions = np.array([record["decisions"] for record in records], dtype=float)
    return {
        "episodes": len(records),
        "success_rate": len(successes) / max(len(records), 1),
        "timeout_rate": float(np.mean([record["timeout"] for record in records]))
        if records
        else 0.0,
        "decisions_mean": float(decisions.mean()) if len(records) else None,
        "decisions_to_success_mean": (
            float(np.mean([record["decisions"] for record in successes])) if successes else None
        ),
    }


def main(argv: list[str] | None = None) -> None:
    if sys.platform == "darwin":
        print("this pipeline needs the simulator; run it on the compute box")
        return
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    _extra_flags(parser)
    args = parser.parse_args(argv)
    if args.use_bijepa and args.partner_mode != "none":
        # The predicted latent must be the policy's ONLY partner information; the env
        # would otherwise already hand the oracle block to the inputs.
        parser.error(
            "--use-bijepa needs --partner-mode none (the latent is the only partner input)"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    mode_label = "predicted (Bi-JEPA)" if args.use_bijepa else args.partner_mode
    print(
        f"collect: plan {args.plan_notation!r} | mode {mode_label} | "
        f"up to {args.collect_episodes} successful episodes from seeds "
        f"{args.collect_seed_start}..",
        flush=True,
    )
    episodes, collect_records = rollout(
        args, None, seed_start=args.collect_seed_start, episodes_wanted=args.collect_episodes
    )
    print(
        f"  collected {len(episodes)} successful of {len(collect_records)} episodes "
        f"({time.time() - started:.1f}s)",
        flush=True,
    )
    if len(episodes) < 2:
        raise SystemExit(f"not enough successful conductor episodes ({len(episodes)}) for BC")
    bijepa = None
    bijepa_stats: dict = {}
    probes = None
    if args.use_bijepa:
        train_ids, val_ids = episode_split(args, len(episodes))
        own_dims = [episodes[0]["obs_holder"].shape[1], episodes[0]["obs_rotator"].shape[1]]
        print(
            f"bijepa: own dims {own_dims} | latent {args.latent_dim} | history "
            f"{args.bijepa_history_len} | {args.bijepa_epochs} epochs on {len(train_ids)} "
            "train episodes",
            flush=True,
        )
        bijepa, bijepa_stats = train_bijepa(args, episodes, train_ids, own_dims)
        # The policies' inputs: [own, z_hat] as fixed (no-grad) features of the module.
        feat = _episode_latent_features(bijepa, episodes)
        for i, episode in enumerate(episodes):
            episode["feat_holder"] = feat[0][i]
            episode["feat_rotator"] = feat[1][i]
        probes = probe_report(args, episodes, train_ids, val_ids, bijepa)
        _print_probes(probes)
    policies, bc_stats = train_bc(args, episodes)
    checkpoint = args.out / "bc.pt"
    extra = {"bc": {k: v for k, v in bc_stats.items() if k != "obs_dims"}}
    obs_fields = getattr(args, "_obs_fields", [["own/*", "partner/*"], ["own/*", "partner/*"]])
    if bijepa is not None:
        extra["bijepa"] = bijepa.state_dict()
        extra["bijepa_config"] = {
            "latent_dim": args.latent_dim,
            "history_len": args.bijepa_history_len,
            "obs_dims": [int(d) for d in bijepa.obs_dims],
        }
        extra["bijepa_train"] = bijepa_stats
        obs_fields = [list(fields) + ["partner/latent_pred"] for fields in obs_fields]
    save_weights_checkpoint(
        checkpoint,
        list(policies),
        {
            "partner_mode": args.partner_mode,
            "plan_notation": args.plan_notation,
            "env_id": args.env_id,
            "use_bijepa": bool(args.use_bijepa),
            "latent_dim": int(args.latent_dim),
            "bijepa_history_len": int(args.bijepa_history_len),
        },
        bc_stats["obs_dims"],
        getattr(args, "_agent_uids", ["so101_pg-0", "so101_pg-1"]),
        obs_fields,
        extra=extra,
    )
    print(f"  saved {checkpoint} (val acc {bc_stats['best_val']:.3f})", flush=True)
    evaluation = evaluate(args, policies, bijepa=bijepa)
    report = {
        "plan_notation": args.plan_notation,
        "partner_mode": args.partner_mode,
        "use_bijepa": bool(args.use_bijepa),
        "collect": {
            "episodes": len(collect_records),
            "success_rate": float(np.mean([r["success"] for r in collect_records])),
            "successful_kept": len(episodes),
        },
        "bc": {
            "train_size": bc_stats["train_size"],
            "best_val_accuracy": bc_stats["best_val"],
            "history": bc_stats["epochs"],
        },
        "eval": evaluation,
        "checkpoint": str(checkpoint),
        "elapsed_s": time.time() - started,
    }
    if bijepa is not None:
        report["bijepa"] = {
            "latent_dim": args.latent_dim,
            "history_len": args.bijepa_history_len,
            "epochs": args.bijepa_epochs,
            "train": bijepa_stats,
        }
        report["probe"] = probes
    (args.out / "bc_report.json").write_text(json.dumps(report, indent=2, default=float))
    print("=== BC summary ===")
    print(f"plan                 : {args.plan_notation!r} (mode {mode_label})")
    print(f"collect episodes     : {len(collect_records)} ({len(episodes)} successful kept)")
    print(f"BC train size        : {bc_stats['train_size']} decisions")
    print(f"BC best val accuracy : {bc_stats['best_val']:.3f}")
    print(
        f"LEARNED eval         : {evaluation['success_rate']:.3f} over "
        f"{evaluation['episodes']} episodes | decisions "
        f"{evaluation['decisions_mean']:.1f} | timeouts {evaluation['timeout_rate']:.3f}"
    )
    print(f"checkpoint           : {checkpoint}")
    print(f"report               : {args.out / 'bc_report.json'}")


def _print_probes(probes: dict) -> None:
    """Human-readable Bi-JEPA probe block of the stdout summary."""
    print("--- Bi-JEPA probes (held-out episodes) ---", flush=True)
    for role, kinds in probes.get("next_primitive", {}).items():
        parts = [
            f"{kind} acc {data['accuracy']:.3f} (chance {data['chance']:.3f})"
            for kind, data in kinds.items()
        ]
        print(f"  next partner primitive [{role}]: " + "; ".join(parts), flush=True)
    for event, roles in probes.get("events", {}).items():
        for role, kinds in roles.items():
            parts = [
                f"{kind} AUC {data['auc']:.3f}"
                for kind, data in kinds.items()
                if not math.isnan(data["auc"])
            ]
            if parts:
                print(f"  anticipation {event} [{role}]: " + "; ".join(parts), flush=True)
    for role, data in probes.get("latent", {}).items():
        print(
            f"  latent [{role}]: probe r2 {data['probe_r2']:.3f} mse {data['probe_mse']:.3f} | "
            f"std {data['std_mean']:.3f} (min {data['std_min']:.3f}) | eff rank "
            f"{data['eff_rank']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
