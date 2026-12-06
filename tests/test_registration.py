# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

from pathlib import Path

import gymnasium as gym

from isaaclab_rl.entrypoints.common import dump_train_configs

from isaaclab_tasks.utils import resolve_task_config

import z_parkour.tasks  # noqa: F401
from z_parkour.tasks.parkour.rl_cfg import ParkourRunnerCfg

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
        assert not hasattr(env_cfg.observations, "full_state")
        assert len(env_cfg.actions.joint_pos.joint_names) == 23
        assert "vision" in env_cfg.observations.__class__.__dict__ or hasattr(env_cfg.observations, "vision")
        assert "rsl_rl_cfg_entry_point" in spec.kwargs
        assert spec.kwargs["world_model_cfg_entry_point"].startswith(f"{module_name.rsplit('.', 1)[0]}.agents.")
        _, agent_cfg = resolve_task_config(
            task_id, "world_model_cfg_entry_point", overrides=["agent.world_model.horizon=3", "agent.policy.gamma=0.95"]
        )
        assert isinstance(agent_cfg, ParkourRunnerCfg)
        assert agent_cfg.experiment_name == task_id
        assert agent_cfg.world_model.horizon == 3
        assert agent_cfg.policy.gamma == 0.95


def test_saved_run_configs_restore_environment_and_agent_before_cli_overrides(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "world_model"))
    from cli_args import AGENT_ENTRY_POINT, _restore_run_configs

    task_id = "ZParkour-Parkour-GenCoord-G1-23DOF"
    env_cfg, agent_cfg = resolve_task_config(task_id, AGENT_ENTRY_POINT, overrides=["physics=newton_mjwarp"])
    env_cfg.episode_length_s = 9.0
    env_cfg.scene.num_envs = 2
    env_cfg.seed = 123
    env_cfg.sim.physics.solver_cfg.iterations = 53
    agent_cfg.policy.gamma = 0.95
    agent_cfg.depth.history_stride = 2
    dump_train_configs(str(tmp_path), env_cfg, agent_cfg)

    env, agent = _restore_run_configs(
        task_id, tmp_path / "params", ["env.episode_length_s=12.0", "agent.policy.learning_rate=0.0003"], play=False
    )
    assert env.episode_length_s == 12.0
    assert env.scene.num_envs == 2
    assert env.seed == 123
    assert env.sim.physics.solver_cfg.iterations == 53
    assert agent.policy.gamma == 0.95
    assert agent.depth.history_stride == 2
    assert agent.policy.learning_rate == 0.0003
