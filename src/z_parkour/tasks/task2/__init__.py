"""Task 2: whole-body motion tracking (MGMT tracker, stage 0)."""

import gymnasium as gym

from . import mdp  # noqa: F401
from .config import climb58_env_cfg, rsl_rl_ppo_cfg  # noqa: F401

gym.register(
    id="Z-Parkour-Task2-Tracking-Climb58-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{climb58_env_cfg.__name__}:Climb58TrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{rsl_rl_ppo_cfg.__name__}:Task2TrackerPPORunnerCfg",
    },
)
