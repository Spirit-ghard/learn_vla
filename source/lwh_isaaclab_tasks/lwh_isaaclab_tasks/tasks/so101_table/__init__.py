"""Register the LWH SO101 tasks (table rod & multi-object fruits)."""

import gymnasium as gym


gym.register(
    id="Lwh-SO101-Table-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_table_env_cfg:LwhSO101TableEnvCfg",
    },
)

gym.register(
    id="Lwh-SO101-Fruits-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_fruits_env_cfg:LwhSO101FruitsEnvCfg",
    },
)

