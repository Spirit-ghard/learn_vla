"""Manager-based configuration for the LWH SO101 multi-object table task."""

from __future__ import annotations

from dataclasses import MISSING
import math
from typing import Any

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg as RecordTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg, TiledCameraCfg
from isaaclab.utils import configclass

from lwh_isaaclab_tasks.assets.props import (
    make_rigid_mesh_spawner,
    make_static_container_spawner,
    prop_usd_path,
)
from lwh_isaaclab_tasks.assets.so101 import SO101_FOLLOWER_CFG
from lwh_isaaclab_tasks.assets.so101_constants import (
    SO101_FOLLOWER_JOINT_LIMITS_DEG,
    SO101_JOINT_NAMES,
    SO101_LEADER_MOTOR_LIMITS,
)

from .. import dr_utils, mdp
from ..physx_utils import configure_physx_gpu_buffers

# wrist 相机位姿（以 gripper 为 parent，已对齐真机腕部视角）
wrist_camera_pos = (-0.01191, 0.0662, -0.02179)
wrist_camera_rot_xyz_deg = (-46.181, -9.993, -4.197)

# front 相机位姿（手外眼，以 base 为 parent）
front_camera_pos = (0.0, -0.20545, 0.52257)
front_camera_rot_xyz_deg = (0.0, 0.0, 0.0)

# overview 相机位姿
overview_camera_pos = (0.13108, -0.89468, 0.64109)
overview_camera_rot_xyz_deg = (44.18174, 0.0, -12.69987)

camera_width = 640
camera_height = 480
camera_update_period = 1 / 30.0

SO101_FRUITS_REST_JOINT_POS = {
    "shoulder_pan": 0.026, "shoulder_lift": -1.664, "elbow_flex": 1.492,
    "wrist_flex": 1.016, "wrist_roll": -0.041, "gripper": -0.019,
}

# 桌面上表面高度
table_top_z = 0.04

# 4 个抓取物体初始位姿（按 UI 实调位置与朝向对齐；开启 DR 时在 4 个槽位间随机洗牌）
GRASP_OBJECT_NAMES = ("banana", "strawberry", "orange", "starfruit")
banana_init_pos = (0.148, -0.395, 0.0567)
banana_init_rot_xyz_deg = (-98.451, -2.459, -13.280)
strawberry_init_pos = (0.420, -0.305, table_top_z + 0.002)
orange_init_pos = (0.25, -0.35741, table_top_z + 0.002)
starfruit_init_pos = (0.33634, -0.31, table_top_z + 0.002)
GRASP_SLOT_CENTERS_XY = (
    (banana_init_pos[0], banana_init_pos[1]),
    (orange_init_pos[0], orange_init_pos[1]),
    (starfruit_init_pos[0], starfruit_init_pos[1]),
    (strawberry_init_pos[0], strawberry_init_pos[1]),
)
grasp_object_xy_jitter_m = 0.015
grasp_object_yaw_jitter_rad = math.radians(20.0)

# 2 个纯色塑料碗（红色 + 蓝色，8.8 cm × 4.2 cm 实拍同款比例）
CONTAINER_CENTERS_XY = {
    "red_bowl": (0.50, -0.40),
    "blue_bowl": (0.54, -0.503),
}

# 草莓物理参数版本表（保留历史档位便于一键回滚与消融对照）
STRAWBERRY_PHYSICS_PROFILES: dict[str, dict[str, float | str]] = {
    # v1（2026-12-21）：45g + 0.65/0.55，配合旧 DR(0.48-0.65) 偏重偏滑，偶发 2-4mm 偏心挤滑
    "v1_stone_legacy": {
        "mass": 0.045,
        "static_friction": 0.65,
        "dynamic_friction": 0.55,
        "linear_damping": 0.50,
        "angular_damping": 1.50,
        "max_depenetration_velocity": 0.35,
        "contact_offset": 0.003,
        "rest_offset": 0.001,
        "approximation": "convexDecomposition",
    },
    # v2（2026-12-23）：20g 贴合真实草莓/道具重量 + 0.95/0.85 模拟硅胶防滑指垫，保留防弹飞/防穿模接触参数
    "v2_realistic_fruit": {
        "mass": 0.020,
        "static_friction": 0.95,
        "dynamic_friction": 0.85,
        "linear_damping": 0.50,
        "angular_damping": 1.50,
        "max_depenetration_velocity": 0.35,
        "contact_offset": 0.003,
        "rest_offset": 0.001,
        "approximation": "convexDecomposition",
    },
}
ACTIVE_STRAWBERRY_PHYSICS_PROFILE = "v2_realistic_fruit"
_STRAWBERRY_PHYS = STRAWBERRY_PHYSICS_PROFILES[ACTIVE_STRAWBERRY_PHYSICS_PROFILE]


def quat_from_euler_xyz_deg(rot_xyz_deg: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """把 UI 里的 XYZ 欧拉角转换为四元数 (w, x, y, z)。"""
    roll, pitch, yaw = (math.radians(value) for value in rot_xyz_deg)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        sy * cp * sr + cy * sp * cr,
        sy * cp * cr - cy * sp * sr,
    )


def normalized_positions_to_sim_radians(normalized_positions: dict[str, float]) -> list[float]:
    """把 Leader 归一化关节位置换算为仿真关节弧度。"""
    joint_positions = []
    for joint_name in SO101_JOINT_NAMES:
        motor_min, motor_max = SO101_LEADER_MOTOR_LIMITS[joint_name]
        joint_min, joint_max = SO101_FOLLOWER_JOINT_LIMITS_DEG[joint_name]
        normalized = min(motor_max, max(motor_min, float(normalized_positions[joint_name])))
        joint_degree = ((normalized - motor_min) / (motor_max - motor_min)) * (joint_max - joint_min) + joint_min
        joint_positions.append(math.radians(joint_degree))
    return joint_positions


def rotate_vector_by_quat(
    quat: tuple[float, float, float, float],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """用四元数旋转向量。"""
    w, x, y, z = quat
    q_vec = (x, y, z)

    def cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    t = tuple(2.0 * value for value in cross(q_vec, vector))
    second_cross = cross(q_vec, t)
    return tuple(vector[i] + w * t[i] + second_cross[i] for i in range(3))


def camera_target_from_euler_xyz_deg(
    pos: tuple[float, float, float],
    rot_xyz_deg: tuple[float, float, float],
    distance: float = 1.0,
) -> tuple[float, float, float]:
    """根据 UI 相机姿态计算主窗口注视点。"""
    forward = rotate_vector_by_quat(quat_from_euler_xyz_deg(rot_xyz_deg), (0.0, 0.0, -1.0))
    return tuple(pos[i] + distance * forward[i] for i in range(3))


@configclass
class LwhSO101FruitsSceneCfg(InteractiveSceneCfg):
    """SO101、桌面、4 个多语义抓取物体、2 个纯色塑料碗（红碗 + 蓝碗）、灯光和相机的场景配置。"""

    robot: ArticulationCfg = SO101_FOLLOWER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SO101_FOLLOWER_CFG.init_state.replace(joint_pos=dict(SO101_FRUITS_REST_JOINT_POS)),
    )

    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper", name="gripper"),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/jaw",
                name="jaw",
                offset=OffsetCfg(pos=(-0.021, -0.070, 0.02)),
            ),
        ],
    )

    wrist: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wrist_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=wrist_camera_pos,
            rot=quat_from_euler_xyz_deg(wrist_camera_rot_xyz_deg),
            convention="opengl",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=36.5,
            focus_distance=400.0,
            horizontal_aperture=36.83,
            clipping_range=(0.01, 50.0),
            lock_camera=True,
        ),
        width=camera_width,
        height=camera_height,
        update_period=camera_update_period,
    )

    front: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=front_camera_pos,
            rot=quat_from_euler_xyz_deg(front_camera_rot_xyz_deg),
            convention="opengl",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.7,
            focus_distance=400.0,
            horizontal_aperture=38.11,
            clipping_range=(0.01, 50.0),
            lock_camera=True,
        ),
        width=camera_width,
        height=camera_height,
        update_period=camera_update_period,
    )

    overview: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/overview_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=overview_camera_pos,
            rot=quat_from_euler_xyz_deg(overview_camera_rot_xyz_deg),
            convention="opengl",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=38.11,
            clipping_range=(0.01, 50.0),
            lock_camera=True,
        ),
        width=camera_width,
        height=camera_height,
        update_period=camera_update_period,
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(
            size=(20.0, 20.0),
            color=(0.16, 0.18, 0.20),
        ),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, -0.34, 0.02), rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.66, 0.50, 0.04),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.7),
            # 哑光中深灰（炭灰卡纸）：与红碗/蓝碗/4 物体/机械臂均有高对比度，且不反光不过曝
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.20, 0.20, 0.21),
                roughness=0.85,
                metallic=0.0,
            ),
        ),
    )

    # 1. 香蕉（黄长条弧形，略增粗截面并使用凸分解贴合内弯弧面）
    banana: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Banana",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=banana_init_pos,
            rot=quat_from_euler_xyz_deg(banana_init_rot_xyz_deg),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=prop_usd_path("banana"),
            scale=(0.62, 0.78, 0.85),
            func=make_rigid_mesh_spawner(mass=0.045, approximation="convexDecomposition"),
        ),
    )

    # 2. 草莓（红锥形，约 4.5 cm；防弹飞同时提高接触检测与微距 rest_offset，减轻夹爪视觉穿模）
    strawberry: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Strawberry",
        init_state=RigidObjectCfg.InitialStateCfg(pos=strawberry_init_pos, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=prop_usd_path("strawberry"),
            scale=(1.0, 1.0, 1.0),
            func=make_rigid_mesh_spawner(**_STRAWBERRY_PHYS),
        ),
    )

    # 3. 橘子（橙圆球，缩放到约 4.1 cm 留出合爪裕量，并提高角阻尼防轻碰乱滚）
    orange: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Orange",
        init_state=RigidObjectCfg.InitialStateCfg(pos=orange_init_pos, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=prop_usd_path("orange"),
            scale=(0.76, 0.76, 0.76),
            func=make_rigid_mesh_spawner(
                mass=0.085,
                static_friction=0.50,
                dynamic_friction=0.40,
                linear_damping=0.10,
                angular_damping=1.30,
            ),
        ),
    )

    # 4. 杨桃（黄绿色五棱果，约 7.2 × 4.6 cm，凸分解贴合五棱凹槽）
    starfruit: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Starfruit",
        init_state=RigidObjectCfg.InitialStateCfg(pos=starfruit_init_pos, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=prop_usd_path("starfruit"),
            scale=(1.0, 1.0, 1.0),
            visual_material_path="fruit_material",
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.46, 0.72, 0.12),
                roughness=0.45,
                metallic=0.0,
            ),
            func=make_rigid_mesh_spawner(mass=0.045, approximation="convexDecomposition"),
        ),
    )

    # 容器 1：纯色红色 PP 塑料碗（1:1 实拍尺寸：口径 8.8 cm，底径 4.5 cm，高 4.2 cm）
    red_bowl = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RedBowl",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(CONTAINER_CENTERS_XY["red_bowl"][0], CONTAINER_CENTERS_XY["red_bowl"][1], table_top_z),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=prop_usd_path("plastic_bowl"),
            scale=(1.0, 1.0, 1.0),
            visual_material_path="plastic_material",
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.82, 0.055, 0.028),
                roughness=0.42,
                metallic=0.0,
            ),
            func=make_static_container_spawner(),
        ),
    )

    # 容器 2：纯色蓝色 PP 塑料碗（1:1 实拍尺寸：口径 8.8 cm，底径 4.5 cm，高 4.2 cm）
    blue_bowl = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BlueBowl",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(CONTAINER_CENTERS_XY["blue_bowl"][0], CONTAINER_CENTERS_XY["blue_bowl"][1], table_top_z),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=prop_usd_path("plastic_bowl"),
            scale=(1.0, 1.0, 1.0),
            visual_material_path="plastic_material",
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.025, 0.25, 0.85),
                roughness=0.42,
                metallic=0.0,
            ),
            func=make_static_container_spawner(),
        ),
    )

    # 全局漫反射环境光 + 1 盏方向光（供 reset DR 变化色温与阴影方向，不随 num_envs 叠加过曝）
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.92, 0.92, 0.92), intensity=900.0),
    )
    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        init_state=AssetBaseCfg.InitialStateCfg(rot=quat_from_euler_xyz_deg((45.0, 0.0, 35.0))),
        spawn=sim_utils.DistantLightCfg(color=(0.98, 0.96, 0.92), intensity=800.0, angle=4.0),
    )


@configclass
class LwhSO101ActionsCfg:
    """SO101 动作项配置，运行入口会按遥操作设备填充。"""

    arm_action: mdp.ActionTermCfg = MISSING
    gripper_action: mdp.ActionTermCfg = MISSING


@configclass
class LwhSO101FruitsEventCfg:
    """默认 reset 行为：恢复场景并小幅随机化 4 个抓取物体的位置与朝向。"""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # 4 种水果在 4 个安全槽位间随机洗牌 + ±1.5cm XY / ±20° Yaw 微扰（破除固定坐标捷径）
    randomize_object_slots = EventTerm(
        func=dr_utils.randomize_object_slots,
        mode="reset",
        params={
            "object_names": GRASP_OBJECT_NAMES,
            "slot_centers_xy": GRASP_SLOT_CENTERS_XY,
            "xy_jitter_m": grasp_object_xy_jitter_m,
            "yaw_jitter_rad": grasp_object_yaw_jitter_rad,
        },
    )

    # 外观 DR 默认关闭，按需通过 --visual_dr 显式开启。
    dr_lighting: EventTerm | None = None
    dr_table_appearance: EventTerm | None = None
    dr_camera_poses: EventTerm | None = None
    dr_props_appearance: EventTerm | None = None
    dr_object_physics = EventTerm(
        func=dr_utils.randomize_rigid_object_physics,
        mode="reset",
        params={"object_names": GRASP_OBJECT_NAMES},
    )


@configclass
class LwhSO101ObservationsCfg:
    """Policy 观测契约：关节状态、相机图像、末端状态和上一帧动作。"""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        wrist = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("wrist"), "data_type": "rgb", "normalize": False},
        )
        front = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("front"), "data_type": "rgb", "normalize": False},
        )
        overview = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("overview"), "data_type": "rgb", "normalize": False},
        )
        ee_frame_state = ObsTerm(
            func=mdp.ee_frame_state,
            params={"ee_frame_cfg": SceneEntityCfg("ee_frame"), "robot_cfg": SceneEntityCfg("robot")},
        )
        joint_pos_target = ObsTerm(func=mdp.joint_pos_target, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class LwhSO101RewardsCfg:
    """暂不启用 RL 稠密奖励；后续 RL 阶段直接接 0/1 稀疏结果判定。"""


@configclass
class LwhSO101TerminationsCfg:
    """默认只保留超时终止；遥操作与策略评估入口会关闭自动超时。"""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class LwhSO101FruitsEnvCfg(ManagerBasedRLEnvCfg):
    """SO101 多物体桌面任务的 ManagerBasedRLEnv 配置。"""

    scene: LwhSO101FruitsSceneCfg = LwhSO101FruitsSceneCfg(num_envs=1, env_spacing=8.0)
    observations: LwhSO101ObservationsCfg = LwhSO101ObservationsCfg()
    actions: LwhSO101ActionsCfg = LwhSO101ActionsCfg()
    events: LwhSO101FruitsEventCfg = LwhSO101FruitsEventCfg()
    rewards: LwhSO101RewardsCfg = LwhSO101RewardsCfg()
    terminations: LwhSO101TerminationsCfg = LwhSO101TerminationsCfg()
    recorders: RecordTerm = RecordTerm()

    def __post_init__(self) -> None:
        super().__post_init__()

        self.decimation = 2
        self.episode_length_s = 25.0
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        self.viewer.eye = overview_camera_pos
        self.viewer.lookat = camera_target_from_euler_xyz_deg(overview_camera_pos, overview_camera_rot_xyz_deg)

        self.sim.dt = 1 / 120.0
        self.sim.render_interval = 2
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.00625
        # 按实际 num_envs 分档动态配置 PhysX GPU 预分配缓冲，避免小环境白占显存、大环境溢出。
        self.sync_physx_gpu_buffers()
        self.sim.render.enable_translucency = True

        self.scene.ee_frame.visualizer_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)

        self.scene.robot.init_state.pos = (0.35, -0.55, 0.01)
        self.scene.robot.init_state.joint_pos = dict(SO101_FRUITS_REST_JOINT_POS)

    def sync_physx_gpu_buffers(self):
        """根据当前 scene.num_envs 动态对齐 PhysX GPU 缓冲档位（parse_env_cfg 改写 num_envs 后需同步）。"""
        return configure_physx_gpu_buffers(self.sim.physx, int(self.scene.num_envs))

    def set_domain_randomization(self, enabled: bool) -> None:
        """一键开关全部 reset 随机化（含水果位姿与 5 项 Sim2Real DR）；关闭后每次 reset 为完全固定的默认场景。"""
        if enabled:
            return
        for term_name in (
            "randomize_object_slots",
            "dr_lighting",
            "dr_table_appearance",
            "dr_camera_poses",
            "dr_props_appearance",
            "dr_object_physics",
        ):
            if hasattr(self.events, term_name):
                setattr(self.events, term_name, None)

    def set_visual_dr(self, enabled: bool) -> None:
        """开关外观 DR，保留物体位姿随机化与物理参数。"""
        terms = {
            "dr_lighting": dr_utils.randomize_lighting,
            "dr_table_appearance": dr_utils.randomize_table_appearance,
            "dr_props_appearance": dr_utils.randomize_props_appearance,
        }
        for term_name, func in terms.items():
            setattr(
                self.events,
                term_name,
                EventTerm(func=func, mode="reset") if enabled else None,
            )

    def set_num_slots(self, num_slots: int, *, target_object: str = "orange") -> None:
        """设置槽位随机模式：4=全 4 槽位拉丁方阵均衡；2=Slot 0 与 Slot 2 严格 1:1 互换且保留其余 3 个水果。"""
        if num_slots not in (2, 4):
            raise ValueError(f"num_slots 仅支持 2 或 4，收到：{num_slots}")
        term = getattr(self.events, "randomize_object_slots", None)
        if term is None:
            return
        if num_slots == 2:
            term.params["target_object"] = target_object
            term.params["target_slot_indices"] = (0, 2)
        else:
            term.params.pop("target_object", None)
            term.params.pop("target_slot_indices", None)

    def use_teleop_device(self, teleop_device: str) -> None:
        """按设备填充动作空间；键盘走 IK，真实 SO101 Leader 走关节位置。"""
        self.sync_physx_gpu_buffers()
        self.scene.robot.spawn.rigid_props.disable_gravity = True
        if teleop_device == "so101leader":
            self.actions.arm_action = mdp.JointPositionActionCfg(
                asset_name="robot",
                joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                scale=1.0,
                use_default_offset=False,
            )
            self.actions.gripper_action = mdp.JointPositionActionCfg(
                asset_name="robot",
                joint_names=["gripper"],
                scale=1.0,
                use_default_offset=False,
            )
        elif teleop_device == "keyboard":
            self.actions.arm_action = mdp.DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                body_name="gripper",
                controller=mdp.DifferentialIKControllerCfg(
                    command_type="pose",
                    ik_method="dls",
                    use_relative_mode=True,
                ),
            )
            self.actions.gripper_action = mdp.RelativeJointPositionActionCfg(
                asset_name="robot",
                joint_names=["shoulder_pan", "gripper"],
                scale=1.0,
            )
        else:
            raise ValueError(f"Unsupported teleop device: {teleop_device}")

    def preprocess_device_action(self, action: dict[str, Any], teleop_device) -> torch.Tensor:
        """将遥操作设备动作整理成 IsaacLab action tensor。"""
        device = teleop_device.env.device
        num_envs = teleop_device.env.num_envs
        if "so101leader" in action:
            joint_state = normalized_positions_to_sim_radians(action["joint_state"])
            return torch.as_tensor(joint_state, device=device, dtype=torch.float32).repeat(num_envs, 1)

        joint_state = torch.as_tensor(action["joint_state"], device=device, dtype=torch.float32)
        return joint_state.reshape(1, -1).repeat(num_envs, 1)
