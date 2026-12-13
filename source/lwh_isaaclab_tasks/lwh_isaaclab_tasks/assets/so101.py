"""SO101 follower articulation config for IsaacLab."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import schemas
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.utils import bind_physics_material, clone
from pxr import Usd

from .so101_constants import SO101_JOINT_NAMES


ASSETS_ROOT = Path(os.environ.get("LWH_SIM_ASSETS_ROOT", Path(__file__).resolve().parent)).expanduser()
SO101_SIM_ASSET_PATH = ASSETS_ROOT / "robots" / "so101_follower.usd"


@clone
def spawn_so101(prim_path, cfg, translation=None, orientation=None) -> Usd.Prim:
    """Apply grip friction before cloning, preserving the USD articulation setup."""
    prim = spawn_from_usd(prim_path, cfg, translation, orientation)
    material_path = f"{prim_path}/gripper_physics_material"
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=0.55,
        dynamic_friction=0.45,
        restitution=0.0,
        friction_combine_mode="average",
    )
    material_cfg.func(material_path, material_cfg)
    for link_name in ("gripper", "jaw"):
        link_path = f"{prim_path}/{link_name}"
        pending = [prim.GetStage().GetPrimAtPath(link_path)]
        while pending:
            child = pending.pop()
            # IsaacLab 0.41 skips instances when applying nested physics overrides.
            if child.IsInstance():
                child.SetInstanceable(False)
            pending.extend(child.GetChildren())
        schemas.modify_collision_properties(link_path, cfg.collision_props)
        bind_physics_material(link_path, material_path)
    return prim


SO101_FOLLOWER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        func=spawn_so101,
        usd_path=str(SO101_SIM_ASSET_PATH),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=8,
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
            # 限制夹持力，避免轻质水果被挤穿或弹飞。
            effort_limit_sim=0.25,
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
