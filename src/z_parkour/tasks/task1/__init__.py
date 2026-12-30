"""Task 1: bidirectional locomotion on stairs, ramps, and rough ground."""

import gymnasium as gym

gym.register(
    id="Z-Parkour-Task1-Scan-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.base_env_cfg:Task1ScanEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.config.rsl_rl_ppo_cfg:Task1ScanPPORunnerCfg",
    },
)

gym.register(
    id="Z-Parkour-Task1-Camera-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.camera_env_cfg:Task1CameraEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.config.rsl_rl_ppo_cfg:Task1CameraPPORunnerCfg",
    },
)
