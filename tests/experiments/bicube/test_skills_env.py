"""Tests of the batched skill-level bicube environment (step A1).

The registry/mask/logical-state/visibility/observation/reward tests are pure numpy
and run anywhere (CI installs only the dev extra).  The batched-environment test is
gated on the GPU stack (`mujoco_warp` + `torch` + CUDA) and runs on the pod only:

    scripts/ops/pod_pytest.sh --python /workspace/gpu-venv/bin/python \\
        -q tests/experiments/bicube/test_skills_env.py

It covers the three A1 acceptance points on two seeds: reset determinism (same seed
-> same qpos), the action-mask invariants (always-legal WAIT, shape, frozen-mask
coupling) and scripted-oracle success on the batched E1 scene.
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from callosum.experiments.bicube import cube_logic, skills_actions, skills_obs
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.skills_env import (
    SkillsEnvConfig,
    cubelet_deviation_mm,
    pad_contact_counts,
)

ROLES = skills_actions.ROLES
CFG = E1Config()
PITCH = BiCubeConfig().pitch

HAS_MUJOCO_WARP = importlib.util.find_spec("mujoco_warp") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None

requires_gpu_stack = pytest.mark.skipif(
    not (HAS_MUJOCO_WARP and HAS_TORCH and HAS_MUJOCO),
    reason="mujoco + mujoco-warp + torch not installed (GPU pod only)",
)


# --- skill registry ---------------------------------------------------------------------------


def test_skill_registry_roles_and_names() -> None:
    assert ROLES == ("left", "right")
    assert skills_actions.num_skills("left") == 7
    assert skills_actions.num_skills("right") == 7
    assert skills_actions.skill_names("left") == (
        "WAIT",
        "APPROACH",
        "GRASP",
        "LIFT",
        "HOLD",
        "RELEASE",
        "RETREAT",
    )
    assert skills_actions.skill_names("right") == (
        "WAIT",
        "APPROACH_LAYER",
        "GRASP_LAYER",
        "TURN_PLUS",
        "TURN_MINUS",
        "RELEASE",
        "RETREAT",
    )
    for role in ROLES:
        assert skills_actions.wait_index(role) == 0
        assert skills_actions.skill_index(role, "WAIT") == 0
        names = skills_actions.skill_names(role)
        assert len(set(names)) == len(names)


def test_skill_specs_are_valid() -> None:
    for role in ROLES:
        for index in range(skills_actions.num_skills(role)):
            spec = skills_actions.skill(role, index)
            assert spec.role == role
            assert spec.rounds >= 1
            assert spec.pose is None or spec.pose in skills_actions.POSE_KEYS
            assert spec.gripper in skills_actions.GRIPPER_KINDS
            assert spec.duration_ticks(20) == spec.rounds * 20
    assert skills_actions.skill("left", 1).pose == skills_actions.POSE_HOLDER_TABLE
    assert skills_actions.skill("right", 3).pose == skills_actions.POSE_TURNER_ROLL_PLUS
    assert skills_actions.skill("right", 4).pose == skills_actions.POSE_TURNER_ROLL_MINUS


def test_skill_gripper_targets() -> None:
    from callosum.experiments.bicube import oracle_e1

    open_q = float(CFG.gripper_open_q)
    holder = skills_actions.skill("left", skills_actions.skill_index("left", "GRASP"))
    turner = skills_actions.skill("right", skills_actions.skill_index("right", "GRASP_LAYER"))
    assert skills_actions.gripper_target("left", holder, CFG) == oracle_e1.holder_close_q(CFG)
    assert skills_actions.gripper_target("right", turner, CFG) == oracle_e1.rotator_close_q(CFG)
    approach = skills_actions.skill("left", skills_actions.skill_index("left", "APPROACH"))
    assert skills_actions.gripper_target("left", approach, CFG) == open_q
    wait = skills_actions.skill("left", 0)
    assert skills_actions.gripper_target("left", wait, CFG) is None


def test_skill_lookup_errors() -> None:
    with pytest.raises(IndexError):
        skills_actions.skill("left", 7)
    with pytest.raises(ValueError):
        skills_actions.skill_index("left", "TURN_PLUS")
    with pytest.raises(ValueError):
        skills_actions.num_skills("middle")


# --- action masks -----------------------------------------------------------------------------


def test_action_mask_wait_always_legal() -> None:
    for role in ROLES:
        mask = skills_actions.action_mask(role, skills_actions.SkillContext())
        assert len(mask) == skills_actions.num_skills(role)
        assert mask[skills_actions.wait_index(role)]


def test_action_mask_holder_coupling() -> None:
    context = skills_actions.SkillContext(holder_latched=False, holder_at_table=False)
    mask = dict(
        zip(skills_actions.skill_names("left"), skills_actions.action_mask("left", context))
    )
    assert mask["APPROACH"] and mask["RETREAT"] and mask["WAIT"]
    assert not mask["GRASP"]  # not at the table grasp pose yet
    assert not mask["LIFT"] and not mask["HOLD"] and not mask["RELEASE"]
    at_table = skills_actions.SkillContext(holder_latched=False, holder_at_table=True)
    assert dict(
        zip(skills_actions.skill_names("left"), skills_actions.action_mask("left", at_table))
    )["GRASP"]
    latched = skills_actions.SkillContext(holder_latched=True, holder_at_table=True)
    mask = dict(
        zip(skills_actions.skill_names("left"), skills_actions.action_mask("left", latched))
    )
    assert not mask["APPROACH"] and not mask["GRASP"]
    assert mask["LIFT"] and mask["HOLD"] and mask["RELEASE"]


def test_action_mask_turner_coupling() -> None:
    empty = skills_actions.SkillContext()
    names = skills_actions.skill_names("right")
    mask = dict(zip(names, skills_actions.action_mask("right", empty)))
    assert mask["WAIT"] and mask["RETREAT"]
    assert not mask["APPROACH_LAYER"] and not mask["GRASP_LAYER"]
    assert not mask["TURN_PLUS"] and not mask["TURN_MINUS"] and not mask["RELEASE"]
    presented = skills_actions.SkillContext(cube_presented=True, turner_at_layer=True)
    mask = dict(zip(names, skills_actions.action_mask("right", presented)))
    assert mask["APPROACH_LAYER"] and mask["GRASP_LAYER"]
    latched = skills_actions.SkillContext(
        cube_presented=True, turner_at_layer=True, turner_latched=True, layer_unlocked=True
    )
    mask = dict(zip(names, skills_actions.action_mask("right", latched)))
    assert mask["TURN_PLUS"] and mask["TURN_MINUS"] and mask["RELEASE"]
    assert not mask["APPROACH_LAYER"] and not mask["GRASP_LAYER"] and not mask["RETREAT"]
    # a latched grip without the layer unlock must not allow a turn
    locked = skills_actions.SkillContext(
        cube_presented=True, turner_latched=True, layer_unlocked=False
    )
    mask = dict(zip(names, skills_actions.action_mask("right", locked)))
    assert not mask["TURN_PLUS"] and not mask["TURN_MINUS"]


# --- scripted oracle schedule -----------------------------------------------------------------


def test_oracle_schedule_is_the_e1_plan() -> None:
    schedule = skills_actions.oracle_schedule_actions()
    rounds = skills_actions.oracle_schedule_rounds()
    assert rounds == sum(phase.rounds for phase in skills_actions.ORACLE_SCHEDULE)
    assert rounds >= 30
    for role in ROLES:
        assert len(schedule[role]) == rounds
        for index in schedule[role]:
            assert 0 <= index < skills_actions.num_skills(role)
    holder = [skills_actions.skill_names("left")[index] for index in schedule["left"]]
    turner = [skills_actions.skill_names("right")[index] for index in schedule["right"]]
    # the plan order: the holder lifts before the turner approaches, the turn
    # happens after the layer grip, the turner releases before the end
    assert holder.index("LIFT") < turner.index("APPROACH_LAYER")
    assert turner.index("APPROACH_LAYER") < turner.index("GRASP_LAYER") < turner.index("TURN_PLUS")
    assert turner.index("TURN_PLUS") < turner.index("RELEASE")
    # a phase lasting k rounds repeats its token k times in the per-round schedule
    lift_rounds = sum(p.rounds for p in skills_actions.ORACLE_SCHEDULE if p.holder == "LIFT")
    turn_rounds = sum(p.rounds for p in skills_actions.ORACLE_SCHEDULE if p.turner == "TURN_PLUS")
    assert holder.count("LIFT") == lift_rounds
    assert turner.count("TURN_PLUS") == turn_rounds


# --- logical cube state -----------------------------------------------------------------------


def test_quarter_quantization() -> None:
    assert skills_obs.quarter_index_from_hinge(0.0, 90.0) == 0
    assert skills_obs.quarter_index_from_hinge(90.0, 90.0) == 1
    assert skills_obs.quarter_index_from_hinge(-90.0, 90.0) == -1
    assert skills_obs.quarter_index_from_hinge(89.5, 90.0) == 1
    assert skills_obs.quarter_index_from_hinge(40.0, 90.0) == 0
    assert skills_obs.quarter_index_from_hinge(-40.0, 90.0) == 0
    assert skills_obs.quarter_index_from_hinge(60.0, 90.0) == 1
    assert skills_obs.quarter_index_from_hinge(200.0, 90.0) == 1
    assert skills_obs.quarter_index_from_hinge(-200.0, 90.0) == -1
    with pytest.raises(ValueError):
        skills_obs.quarter_index_from_hinge(0.0, 0.0)
    with pytest.raises(ValueError):
        skills_obs.logical_state(2)


def test_logical_state_matches_cube_logic() -> None:
    solved = cube_logic.SOLVED
    assert skills_obs.logical_state(0) == solved
    assert skills_obs.logical_state(1) == cube_logic.apply_moves(solved, ["U"])
    assert skills_obs.logical_state(-1) == cube_logic.apply_moves(solved, ["U'"])
    assert skills_obs.goal_state() == skills_obs.logical_state(1)
    slots = skills_obs.layer_slots()
    assert len(slots) == 4
    goal = skills_obs.goal_state()
    assert skills_obs.layer_match_fraction(goal, goal, slots) == pytest.approx(1.0)
    assert skills_obs.layer_match_fraction(solved, goal, slots) == pytest.approx(0.0)
    match_table = skills_obs.quarter_match_table()
    assert match_table.shape == (3,)
    assert match_table[1] == pytest.approx(0.0)  # rest state is not "turned"
    assert match_table[2] == pytest.approx(1.0)  # the goal quarter
    assert match_table[0] == pytest.approx(0.0)  # the wrong quarter is not progress
    state_table = skills_obs.state_match_table()
    assert state_table[1] == pytest.approx(0.5)  # 4 static cubies still match the goal


def test_layer_move_for_other_axes() -> None:
    for axis, legacy in (("z", "U"), ("x", "R"), ("y", "F")):
        move = skills_obs.layer_move(axis, 1, 1)
        assert move is not None
        assert move.value == legacy
        assert skills_obs.layer_move(axis, 1, 0) is None
    assert skills_obs.layer_move("z", 1, -1) == cube_logic.Move.U_PRIME
    with pytest.raises(ValueError):
        skills_obs.layer_move("w", 1, 1)


# --- partner visibility -----------------------------------------------------------------------


def test_segment_aabb_occlusion() -> None:
    visibility = skills_obs.WristVisibility(fov_half_angle_rad=math.radians(55.0))
    camera = np.array([[-0.2, 0.0, 0.0]])
    axis = np.array([[1.0, 0.0, 0.0]])
    # the partner is behind the cube centre: the cube box blocks the line of sight
    occluded = visibility.visible(camera, axis, np.array([[0.15, 0.0, 0.0]]), np.zeros((1, 3)))
    assert not bool(occluded[0])
    # off to the side of the cube the same target is visible
    clear = visibility.visible(
        camera, axis, np.array([[0.15, 0.0, 0.0]]), np.array([[0.0, 0.4, 0.0]])
    )
    assert bool(clear[0])
    # behind the camera: outside the field of view
    behind = visibility.visible(
        camera, axis, np.array([[-0.35, 0.0, 0.0]]), np.array([[0.0, 0.4, 0.0]])
    )
    assert not bool(behind[0])
    # in front but far outside the cone
    outside = visibility.visible(
        camera, axis, np.array([[-0.15, 0.0, 0.2]]), np.array([[0.0, 0.4, 0.0]])
    )
    assert not bool(outside[0])
    # beyond the range
    far = skills_obs.WristVisibility(max_range_m=0.1)
    too_far = far.visible(camera, axis, np.array([[0.15, 0.0, 0.0]]), np.array([[0.0, 0.4, 0.0]]))
    assert not bool(too_far[0])


def test_visibility_shapes_are_checked() -> None:
    visibility = skills_obs.WristVisibility()
    with pytest.raises(ValueError):
        visibility.visible(np.zeros((2, 3)), np.zeros((1, 3)), np.zeros((2, 3)), np.zeros((2, 3)))


def test_partner_mode_mapping() -> None:
    assert skills_obs.partner_block_enabled("none") is False
    for mode in ("oracle", "linear", "predicted"):
        assert skills_obs.partner_block_enabled(mode) is True
    assert skills_obs.partner_mode_uses_camera("linear") is True
    assert skills_obs.partner_mode_uses_camera("predicted") is True
    assert skills_obs.partner_mode_uses_camera("oracle") is False
    # the repo rule: own fields always, partner only under the privileged end
    assert skills_obs.partner_mode_visibility("oracle", 0, 1) is True
    assert skills_obs.partner_mode_visibility("none", 0, 1) is False
    with pytest.raises(ValueError):
        skills_obs.validate_partner_obs("full")


# --- observations -----------------------------------------------------------------------------


def _obs_state(num: int = 2) -> skills_obs.ObsState:
    rng = np.random.default_rng(3)
    return skills_obs.ObsState(
        ee_pos={role: rng.normal(size=(num, 3)) for role in ROLES},
        ee_forward={role: rng.normal(size=(num, 3)) for role in ROLES},
        joint_angles={role: rng.normal(size=(num, 5)) for role in ROLES},
        gripper_q={role: rng.normal(size=num) for role in ROLES},
        last_skill={role: np.zeros(num, dtype=np.int64) for role in ROLES},
        skill_elapsed={role: np.zeros(num) for role in ROLES},
        cube_center=np.zeros((num, 3)),
        cube_center_nominal=np.tile(np.array([0.0, 0.0, CFG.table_cube_center_z]), (num, 1)),
        layer_angle_deg=np.zeros(num),
        quarter_index=np.zeros(num, dtype=np.int64),
        layer_match=np.zeros(num),
        cube_dev_mm=np.zeros(num),
        holder_latched=np.zeros(num, dtype=bool),
        turner_latched=np.zeros(num, dtype=bool),
        layer_unlocked=np.zeros(num, dtype=bool),
        episode_progress=np.zeros(num),
        remaining_fraction=np.ones(num),
        partner_visible={role: np.array([True, False])[:num] for role in ROLES},
    )


def test_obs_layout_widths() -> None:
    for role in ROLES:
        partner_width = 6 + skills_actions.num_skills(role)
        none_dim = skills_obs.obs_dim(role, "none")
        for mode in ("oracle", "linear", "predicted"):
            assert skills_obs.obs_dim(role, mode) == none_dim + partner_width
        assert sum(width for _, width in skills_obs.obs_layout(role, "none")) == none_dim
        slices = skills_obs.obs_field_slices(role, "oracle")
        assert slices["own/ee_pos"] == slice(0, 3)
        assert slices["partner/partner_skill_elapsed"].stop == skills_obs.obs_dim(role, "oracle")


def test_assemble_obs_modes() -> None:
    state = _obs_state()
    none_obs = skills_obs.assemble_obs(state, "none", CFG)
    oracle_obs = skills_obs.assemble_obs(state, "oracle", CFG)
    camera_obs = skills_obs.assemble_obs(state, "linear", CFG)
    for role in ROLES:
        assert none_obs[role].shape == (2, skills_obs.obs_dim(role, "none"))
        assert none_obs[role].dtype == np.float32
        assert np.isfinite(none_obs[role]).all()
        assert oracle_obs[role].shape == (2, skills_obs.obs_dim(role, "oracle"))
    # oracle partner block: visible flag set for every row
    oracle_slices = skills_obs.obs_field_slices("left", "oracle")
    flag = oracle_obs["left"][:, oracle_slices["partner/partner_visible"]]
    assert flag[:, 0].tolist() == [1.0, 1.0]
    # camera modes keep the visibility flag and zero the hidden rows
    camera_slices = skills_obs.obs_field_slices("left", "linear")
    flag = camera_obs["left"][:, camera_slices["partner/partner_visible"]][:, 0]
    assert flag.tolist() == [1.0, 0.0]
    hidden = camera_obs["left"][1, camera_slices["partner/partner_ee_pos"]]
    assert np.allclose(hidden, 0.0)
    assert np.any(none_obs["left"][1] != 0.0)


# --- reward -----------------------------------------------------------------------------------


def test_reward_potential_and_step_reward() -> None:
    layer_match = np.array([0.0, 1.0])
    angle = np.array([0.0, 90.0])
    potential = skills_obs.reward_potential(layer_match, angle, CFG)
    assert potential[0] == pytest.approx(0.0)
    assert potential[1] == pytest.approx(skills_obs.LOGICAL_WEIGHT + skills_obs.HINGE_WEIGHT)
    # wrong-direction hinge shaping is clipped away (no reward for -90)
    negative = skills_obs.reward_potential(np.zeros(1), np.array([-90.0]), CFG)
    assert negative[0] == pytest.approx(0.0)
    reward = skills_obs.step_reward(
        np.array([0.0, 1.0]),
        np.array([0.0, 0.0]),
        success=np.array([False, True]),
        failed=np.array([False, False]),
    )
    assert reward[0] == pytest.approx(-skills_obs.TIME_PENALTY)
    assert reward[1] == pytest.approx(1.0 - skills_obs.TIME_PENALTY + skills_obs.SUCCESS_BONUS)
    failed_reward = skills_obs.step_reward(
        np.zeros(1), np.zeros(1), success=np.zeros(1, dtype=bool), failed=np.ones(1, dtype=bool)
    )
    assert failed_reward[0] == pytest.approx(-skills_obs.TIME_PENALTY - skills_obs.FAILURE_PENALTY)


# --- measurement helpers ----------------------------------------------------------------------


def test_cubelet_deviation_mm() -> None:
    nominal = np.array(
        [
            [x, y, z]
            for x in (-PITCH / 2, PITCH / 2)
            for y in (-PITCH / 2, PITCH / 2)
            for z in (-PITCH / 2, PITCH / 2)
        ]
    )
    root_pos = np.array([[0.0, 0.0, 0.1]])
    root_mat = np.eye(3)[None]
    layer_mask = np.array([False, False, False, False, True, True, True, True])
    geom_pos = nominal[None] + root_pos[:, None, :]
    deviation = cubelet_deviation_mm(
        geom_pos, root_pos, root_mat, root_pos, root_mat, layer_mask, nominal
    )
    assert deviation[0] == pytest.approx(0.0, abs=1e-9)
    shifted = geom_pos.copy()
    shifted[0, 3, 0] += 0.001
    deviation = cubelet_deviation_mm(
        shifted, root_pos, root_mat, root_pos, root_mat, layer_mask, nominal
    )
    assert deviation[0] == pytest.approx(1.0, rel=1e-6)


def test_pad_contact_counts() -> None:
    cube_geoms = np.arange(10, 18)
    pads = np.array([3, 4])
    contact_geom = np.array([[3, 10], [3, 11], [4, 10], [0, 2], [3, 10]], dtype=np.int32)
    contact_world = np.array([0, 1, 0, 0, -1], dtype=np.int32)
    contact_force = np.array([2.0, 0.1, 1.0, 5.0, 9.0])
    touching, pressing, pad_force = pad_contact_counts(
        contact_geom, contact_world, contact_force, pads, cube_geoms, 2, 0.5
    )
    assert touching.tolist() == [[True, True], [True, False]]
    assert pressing.tolist() == [[True, True], [False, False]]
    assert pad_force.tolist() == [[2.0, 1.0], [0.1, 0.0]]
    # margin-only contacts (dist > 0, i.e. not a real touch) are dropped by the mask
    active = np.array([True, True, True, True, True])
    touching, pressing, _ = pad_contact_counts(
        contact_geom, contact_world, contact_force, pads, cube_geoms, 2, 0.5, contact_active=active
    )
    assert touching.tolist() == [[True, True], [True, False]]
    inactive = np.zeros_like(active)
    touching, pressing, _ = pad_contact_counts(
        contact_geom,
        contact_world,
        contact_force,
        pads,
        cube_geoms,
        2,
        0.5,
        contact_active=inactive,
    )
    assert not touching.any() and not pressing.any()
    empty = pad_contact_counts(
        np.zeros((0, 2), dtype=np.int32),
        np.zeros(0, dtype=np.int32),
        np.zeros(0),
        pads,
        cube_geoms,
        2,
        0.5,
    )
    assert not empty[0].any() and not empty[1].any() and not empty[2].any()


# --- config -----------------------------------------------------------------------------------


def test_env_config_validation() -> None:
    SkillsEnvConfig().validate()
    with pytest.raises(ValueError):
        SkillsEnvConfig(num_envs=0).validate()
    with pytest.raises(ValueError):
        SkillsEnvConfig(decision_ticks=0).validate()
    with pytest.raises(ValueError):
        SkillsEnvConfig(max_ticks=10, decision_ticks=20).validate()
    with pytest.raises(ValueError):
        SkillsEnvConfig(partner_obs="full").validate()


def test_ppo_config_defaults() -> None:
    from callosum.experiments.bicube import skills_ppo_config

    config = skills_ppo_config.skills_ppo_config()
    assert config.roles == ROLES
    assert config.num_actions("left") == 7
    assert config.obs_dim("left") > 0
    payload = config.as_dict()
    assert payload["env"]["num_envs"] == config.env.num_envs
    assert payload["batch_rounds"] == config.env.num_envs * config.rollout_rounds
    assert {cell["partner_obs"] for cell in skills_ppo_config.grid_cells()} == set(
        skills_obs.PARTNER_OBS_MODES
    )
    with pytest.raises(ValueError):
        skills_ppo_config.skills_ppo_config(clip_coef=1.5)


# --- gated batched environment (GPU pod only) --------------------------------------------------


@requires_gpu_stack
def test_batched_env_gated() -> None:
    """Reset determinism, action-mask invariants and oracle success on two seeds."""
    import torch

    if not torch.cuda.is_available():  # pragma: no cover - CPU-only environments
        pytest.skip("CUDA is required for the batched skill environment")
    from callosum.experiments.bicube.skills_env import BatchedSkillsEnv

    config = SkillsEnvConfig(
        num_envs=2,
        decision_ticks=20,
        max_ticks=800,
        num_variants=2,
        seed=0,
        device="cuda",
    )
    env = BatchedSkillsEnv(config=config)
    try:
        # 1) reset determinism: the same seed reproduces the same state
        env.reset(seed=11)
        first = env.t_qpos.detach().cpu().numpy().copy()
        first_variants = env._variant_ids.copy()
        env.reset(seed=11)
        second = env.t_qpos.detach().cpu().numpy().copy()
        assert np.array_equal(first_variants, env._variant_ids)
        assert np.allclose(first, second, atol=1e-6)
        env.reset(seed=12)
        assert not np.array_equal(first, env.t_qpos.detach().cpu().numpy())

        # 2) action masks: right shape, WAIT always legal, holder coupling frozen
        masks = env.action_masks()
        for role in ROLES:
            assert masks[role].shape == (2, skills_actions.num_skills(role))
            assert masks[role][:, skills_actions.wait_index(role)].all()
        assert np.isfinite(env.observe()["left"]).all()

        # 3) the scripted oracle schedule solves the batched E1 episode
        schedule = skills_actions.oracle_schedule_actions()
        for seed in (0, 1):
            env.reset(seed=seed)
            done = np.zeros(env.num_worlds, dtype=bool)
            for round_index in range(len(schedule["left"]) + 2):
                if done.all():
                    break
                actions = {
                    role: np.full(
                        env.num_worlds,
                        int(schedule[role][min(round_index, len(schedule[role]) - 1)]),
                        dtype=np.int64,
                    )
                    for role in ROLES
                }
                _, _, done, _ = env.step(actions)
            final = env.final_info()
            assert final["success"].all(), (
                f"seed {seed}: {final['reason'].tolist()} "
                f"angle={final['layer_angle_deg'].tolist()} "
                f"dev={final['cube_dev_mm'].tolist()} "
                f"holder_pads={final['holder_pads'].tolist()} "
                f"turner_pads={final['turner_pads'].tolist()}"
            )
            assert final["ticks"].max() <= config.max_ticks
    finally:
        env.close()
