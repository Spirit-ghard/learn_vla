"""MDP helpers for the LWH SO101 table task."""

from __future__ import annotations

import torch

import isaaclab.envs.mdp as isaaclab_mdp
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
from isaaclab.envs.mdp import *  # noqa: F403
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer


def reset_scene_to_default(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """重置场景到默认状态，并同步恢复关节位置目标（兼容 IsaacLab 0.41）。"""
    isaaclab_mdp.reset_scene_to_default(env, env_ids)
    for articulation in env.scene.articulations.values():
        articulation.set_joint_position_target(
            articulation.data.default_joint_pos[env_ids].clone(),
            env_ids=env_ids,
        )


def ee_frame_state(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """返回末端执行器在机器人根坐标系下的位置和四元数。"""
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_frame_pos = ee_frame.data.target_pos_w[:, 0, :]
    ee_frame_quat = ee_frame.data.target_quat_w[:, 0, :]
    ee_frame_pos_robot, ee_frame_quat_robot = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        ee_frame_pos,
        ee_frame_quat,
    )
    return torch.cat([ee_frame_pos_robot, ee_frame_quat_robot], dim=1)


def joint_pos_target(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """读取 IsaacLab articulation 当前关节位置目标。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_pos_target[:, asset_cfg.joint_ids]
