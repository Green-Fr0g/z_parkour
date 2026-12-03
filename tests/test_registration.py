# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import z_parkour.tasks  # noqa: F401

Z_PARKOUR_TASKS = {
    "ZParkour-Parkour-GenCoord-G1-23DOF",
}


def test_task_registrations():
    """Every registered task must expose a loadable env config and agent entry point."""
    registered = {key for key in gym.registry if key.startswith("ZParkour-")}
    assert registered >= Z_PARKOUR_TASKS

    for task_id in sorted(Z_PARKOUR_TASKS):
        spec = gym.registry[task_id]
        env_cfg_entry = spec.kwargs["env_cfg_entry_point"]
        module_name, attr_name = env_cfg_entry.split(":")
        assert module_name.startswith("z_parkour.tasks.parkour")

        import importlib

        env_cfg_cls = getattr(importlib.import_module(module_name), attr_name)
        env_cfg = env_cfg_cls()
        assert env_cfg.decimation == 4
        assert env_cfg.sim.dt == 0.005
        assert (
            env_cfg.observations.full_state.state.params["asset_cfg"].joint_names
            == env_cfg.actions.joint_pos.joint_names
        )
        assert len(env_cfg.actions.joint_pos.joint_names) == 23
        assert "vision" in env_cfg.observations.__class__.__dict__ or hasattr(env_cfg.observations, "vision")
        assert "rsl_rl_cfg_entry_point" in spec.kwargs
