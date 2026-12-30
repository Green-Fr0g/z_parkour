"""Task 2: whole-body motion tracking (MGMT tracker, stage 0)."""

import gymnasium as gym

gym.register(
    id="Z-Parkour-Task2-Tracking-Climb58-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.climb58_env_cfg:Climb58TrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.config.rsl_rl_ppo_cfg:Task2TrackerPPORunnerCfg",
    },
)
