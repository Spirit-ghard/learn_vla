"""SO101 follower articulation config for IsaacLab."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from .so101_constants import SO101_JOINT_NAMES


ASSETS_ROOT = Path(os.environ.get("LWH_SIM_ASSETS_ROOT", Path(__file__).resolve().parent)).expanduser()
SO101_SIM_ASSET_PATH = ASSETS_ROOT / "robots" / "so101_follower.usd"

SO101_FOLLOWER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(SO101_SIM_ASSET_PATH),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=4,
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(2.2, -0.61, 0.89),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={joint_name: 0.0 for joint_name in SO101_JOINT_NAMES},
    ),
    actuators={
        "sts3215-gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            # 参考 leisaac 动态限力（45g 物体约 0.30 N·m），避免 10 N·m 过大夹力把轻质水果挤穿弹飞。
            effort_limit_sim=0.5,
            velocity_limit_sim=5.0,
            stiffness=17.8,
            damping=0.60,
        ),
        "sts3215-arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            # 对齐真实飞特 STS3215 舵机力矩与转速上限（~2.5 N·m / ~5.0 rad/s）。
            effort_limit_sim=2.5,
            velocity_limit_sim=5.0,
            stiffness=17.8,
            damping=0.60,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
