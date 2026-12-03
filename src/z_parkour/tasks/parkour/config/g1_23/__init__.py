"""G1 23-DOF Parkour task registrations."""

import gymnasium as gym

gym.register(
    id="ZParkour-Parkour-GenCoord-G1-23DOF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.parkour_env_cfg:G1_23DOFParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1_23DOFParkourPPORunnerCfg",
    },
)

gym.register(
    id="ZParkour-Parkour-MaxCoord-G1-23DOF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.parkour_env_cfg:G1_23DOFParkourMaxCoordEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1_23DOFParkourPPORunnerCfg",
    },
)
