# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym
from rsl_rl.algorithms import AMPPPO
from rsl_rl.utils import resolve_callable

from isaaclab_tasks.utils import resolve_task_config

import z_parkour.tasks  # noqa: F401
from z_parkour.tasks.parkour.config.g1_23.agents.rsl_rl_ppo_cfg import G1_23DOFParkourPPORunnerCfg

TASK_ID = "ZParkour-Parkour-PPO-G1-23DOF"


def test_task_registration():
    spec = gym.registry[TASK_ID]
    assert spec.kwargs["env_cfg_entry_point"].startswith("z_parkour.tasks.parkour")
    env_cfg, agent_cfg = resolve_task_config(
        TASK_ID,
        "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", "agent.algorithm.gamma=0.95", "agent.algorithm.amp_reward_coef=0.2"],
    )

    assert env_cfg.decimation == 4
    assert env_cfg.sim.dt == 0.005
    assert env_cfg.compute_final_obs
    assert len(env_cfg.actions.joint_pos.joint_names) == 23
    assert isinstance(agent_cfg, G1_23DOFParkourPPORunnerCfg)
    assert resolve_callable(str(agent_cfg.algorithm.class_name)) is AMPPPO
    assert agent_cfg.algorithm.gamma == 0.95
    assert agent_cfg.algorithm.amp_reward_coef == 0.2
    assert agent_cfg.obs_groups == {"actor": ["actor", "vision"], "critic": ["critic"]}
    for groups in agent_cfg.obs_groups.values():
        assert all(getattr(env_cfg.observations, group).concatenate_terms for group in groups)
    actor = env_cfg.observations.actor
    assert actor.history_length == 5
    assert actor.flatten_history_dim
    assert env_cfg.observations.vision.depth.params["crop"] == (15, 3, 14, 14)
    assert env_cfg.observations.vision.depth.params["frames"] == 8
    assert env_cfg.observations.vision.depth.params["stride"] == 5
    assert env_cfg.observations.vision.depth.delay_min_lag == 0
    assert env_cfg.observations.vision.depth.delay_max_lag == 3
    assert env_cfg.scene.depth_camera.update_period == 0.02
    for term_name in ("goal_progress", "track_anchor_lin_vel_xy", "overspeed", "anchor_lin_vel_z_l2"):
        term = getattr(env_cfg.rewards, term_name)
        assert term.params["anchor_cfg"].body_names == ["torso_link"]
    assert env_cfg.rewards.anchor_lin_vel_z_l2.weight == -0.5
    assert env_cfg.rewards.foot_stumble.weight == -1.0
    assert env_cfg.rewards.foot_stumble.params["horizontal_to_vertical_ratio"] == 4.0
    for term_name in ("body_pos_b", "body_ori_b", "body_lin_vel_b", "body_ang_vel_b"):
        amp = getattr(env_cfg.observations.amp, term_name).params
        assert amp["anchor_cfg"].body_names == [agent_cfg.algorithm.amp_anchor_name]
        assert amp["body_cfg"].body_names == agent_cfg.algorithm.amp_body_names
        assert amp["body_cfg"].preserve_order
    assert env_cfg.events.reset_from_expert.params["motion_file"] == agent_cfg.algorithm.amp_motion_files
