# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

from isaaclab_tasks.utils import resolve_task_config

import z_parkour.tasks  # noqa: F401

TASK_ID = "ZParkour-Parkour-GenCoord-G1-23DOF"


def test_task_registration():
    """The Parkour task exposes loadable environment and PPO configurations."""
    spec = gym.registry[TASK_ID]
    assert spec.kwargs["env_cfg_entry_point"].startswith("z_parkour.tasks.parkour")
    env_cfg, agent_cfg = resolve_task_config(
        TASK_ID, "rsl_rl_cfg_entry_point", overrides=["agent.algorithm.gamma=0.95"]
    )
    assert env_cfg.decimation == 4
    assert env_cfg.sim.dt == 0.005
    assert len(env_cfg.actions.joint_pos.joint_names) == 23
    assert getattr(env_cfg.observations, "vision")
    assert agent_cfg.algorithm.class_name == "PPO"
    assert agent_cfg.algorithm.gamma == 0.95
