"""Reusable USD prop spawners for tabletop objects and concave containers."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.utils import bind_physics_material, clone
from isaacsim.core.utils.stage import get_current_stage
from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics


DEFAULT_PROPS_ROOT = Path(__file__).resolve().parents[4] / "lwh_isaac_assets"
PROPS_ROOT = Path(os.environ.get("LWH_ISAAC_ASSETS_ROOT", DEFAULT_PROPS_ROOT)).expanduser()


def prop_usd_path(name: str) -> str:
    """返回 lwh_isaac_assets/<name>/<name>.usd 的字符串路径。"""
    return str(PROPS_ROOT / name / f"{name}.usd")


def make_rigid_mesh_spawner(
    *,
    mass: float = 0.04,
    static_friction: float = 0.45,
    dynamic_friction: float = 0.35,
    linear_damping: float = 0.05,
    angular_damping: float = 0.15,
    max_depenetration_velocity: float = 0.5,
    contact_offset: float = 0.002,
    rest_offset: float = 0.0,
    approximation: str = "convexHull",
    max_convex_hulls: int = 16,
    hull_vertex_limit: int = 64,
    voxel_resolution: int = 100_000,
):
    """构造带刚体、质量、阻尼、接触偏移和可选碰撞近似（convexHull / convexDecomposition）的 USD spawn 函数。"""

    @clone
    def _spawn(
        prim_path: str,
        cfg: sim_utils.UsdFileCfg,
        translation: tuple[float, float, float] | None = None,
        orientation: tuple[float, float, float, float] | None = None,
    ) -> Usd.Prim:
        prim = spawn_from_usd(prim_path=prim_path, cfg=cfg, translation=translation, orientation=orientation)
        stage = get_current_stage()
        schemas.define_rigid_body_properties(
            prim_path,
            sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                linear_damping=linear_damping,
                angular_damping=angular_damping,
                max_linear_velocity=3.0,
                max_angular_velocity=30.0,
                max_depenetration_velocity=max_depenetration_velocity,
                disable_gravity=False,
            ),
            stage=stage,
        )
        schemas.define_mass_properties(
            prim_path,
            sim_utils.MassPropertiesCfg(mass=mass),
            stage=stage,
        )
        collision_cfg = sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=contact_offset,
            rest_offset=rest_offset,
        )
        # 碰撞属性必须直接挂在 UsdGeom.Mesh 子节点上：
        # 避免挂在父 Xform 上触发 PhysX "triangle mesh fallback" 警告并导致 contact_offset 失效。
        for child_prim in Usd.PrimRange(prim):
            if child_prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(child_prim)
                mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(child_prim)
                mesh_collision.CreateApproximationAttr(approximation)
                if approximation == "convexDecomposition":
                    decomp_api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(child_prim)
                    decomp_api.CreateMaxConvexHullsAttr(int(max_convex_hulls))
                    decomp_api.CreateHullVertexLimitAttr(int(hull_vertex_limit))
                    decomp_api.CreateVoxelResolutionAttr(int(voxel_resolution))
                    decomp_api.CreateErrorPercentageAttr(2.0)
                    decomp_api.CreateShrinkWrapAttr(True)
                schemas.define_collision_properties(str(child_prim.GetPath()), collision_cfg, stage=stage)
        mat_path = f"{prim_path}/physics_material"
        mat_cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=0.0,
            friction_combine_mode="average",
        )
        mat_cfg.func(mat_path, mat_cfg)
        bind_physics_material(prim_path, mat_path)
        return prim

    return _spawn


def make_static_container_spawner(*, static_friction: float = 0.95, dynamic_friction: float = 0.8):
    """构造固定在桌面上的凹面容器（盘子/碗）spawn 函数，使用精确三角网格碰撞避免封口。"""

    @clone
    def _spawn(
        prim_path: str,
        cfg: sim_utils.UsdFileCfg,
        translation: tuple[float, float, float] | None = None,
        orientation: tuple[float, float, float, float] | None = None,
    ) -> Usd.Prim:
        prim = spawn_from_usd(prim_path=prim_path, cfg=cfg, translation=translation, orientation=orientation)
        for child_prim in Usd.PrimRange(prim):
            if child_prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(child_prim)
                # 静态无刚体网格支持精确三角网格（none），确保物体能落入碗/盘内部。
                child_prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token, False).Set("none")
        mat_path = f"{prim_path}/physics_material"
        mat_cfg = sim_utils.RigidBodyMaterialCfg(static_friction=static_friction, dynamic_friction=dynamic_friction)
        mat_cfg.func(mat_path, mat_cfg)
        bind_physics_material(prim_path, mat_path)
        return prim

    return _spawn
