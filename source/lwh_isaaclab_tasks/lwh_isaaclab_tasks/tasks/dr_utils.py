"""可复用的轻量级 Sim2Real 域随机化（DR）reset 事件工具。

设计原则（适配本机 6GB 显存与云端多环境并行）：
1. 仅在 episode reset 时修改已有 USD / PhysX 属性，不在 60Hz step() 中做重操作；
2. 绝不动态创建或删除 USD prim，不加载高分辨率贴图；
3. 首次访问时缓存基准色 / 基准位姿 / 基准质量，每次 reset 基于基准值做有界微扰，避免漂移；
4. 全部函数均兼容 num_envs = 1 与多环境并行（局部 env_ids reset）。
"""

from __future__ import annotations

import math
import random
from typing import Sequence

import torch
from isaaclab.envs import ManagerBasedEnv

# 进程级缓存：按 prim / 属性路径缓存首次读取的基准值，避免多次 reset 累积漂移。
_BASE_COLOR_CACHE: dict[str, tuple[float, float, float]] = {}
_BASE_CAMERA_XFORM_CACHE: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float], str]] = {}
_BASE_MASS_CACHE: dict[int, torch.Tensor] = {}
_BASE_INERTIA_CACHE: dict[int, torch.Tensor] = {}
_BALANCED_SLOT_BAGS: dict[tuple[int, int, int, int], list[list[int]]] = {}
_TARGET_SLOT_BAGS: dict[tuple[int, int, tuple[int, ...]], list[int]] = {}


def _quat_from_euler_xyz_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """将 XYZ 欧拉角（度）转换为四元数 (w, x, y, z)。"""
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        sy * cp * sr + cy * sp * cr,
        sy * cp * cr - cy * sp * sr,
    )


def _quat_mul(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """四元数乘法 q1 * q2，格式 (w, x, y, z)。"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _get_stage():
    """延迟导入 Omniverse USD Stage，避免非仿真环境（如 py_compile/单测）导入失败。"""
    import omni.usd

    return omni.usd.get_context().get_stage()


def _iter_shaders(stage, root_prim_path: str):
    """遍历 root_prim_path 子树中的所有 UsdShade.Shader。"""
    from pxr import Usd, UsdShade

    root_prim = stage.GetPrimAtPath(root_prim_path)
    if not root_prim or not root_prim.IsValid():
        return
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdShade.Shader):
            yield UsdShade.Shader(prim)


def _set_vec3_attr(attr, rgb: tuple[float, float, float]) -> None:
    """按属性原有类型写回 3 维颜色向量（兼容 Vec3f / Vec3d / Color3f）。"""
    from pxr import Gf

    val = attr.Get()
    if isinstance(val, Gf.Vec3d):
        attr.Set(Gf.Vec3d(*rgb))
    else:
        attr.Set(Gf.Vec3f(*rgb))


def _set_quat_xform_op(prim, quat_wxyz: tuple[float, float, float, float], precision_tag: str) -> None:
    """将四元数 (w, x, y, z) 写回 prim 的 xformOp:orient。"""
    from pxr import Gf, UsdGeom

    w, x, y, z = quat_wxyz
    attr = prim.GetAttribute("xformOp:orient")
    if attr and attr.IsValid():
        if precision_tag == "d":
            attr.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        else:
            attr.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        return

    xformable = UsdGeom.Xformable(prim)
    op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    op.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))


def _next_balanced_slot_indices(env_key: int, env_id: int, num_objects: int, num_slots: int) -> list[int]:
    """用随机拉丁方阵洗牌袋分配槽位：每 num_slots 次 reset，每个物体精确覆盖所有槽位各 1 次。"""
    bag_key = (env_key, env_id, num_objects, num_slots)
    bag = _BALANCED_SLOT_BAGS.get(bag_key)
    if not bag:
        col_perm = list(range(num_slots))
        row_perm = list(range(num_objects))
        random.shuffle(col_perm)
        random.shuffle(row_perm)
        # 拉丁方阵：shift=0..num_slots-1 保证每物体（每行）各命中全部槽位恰好 1 次，且同帧无碰撞。
        bag = [
            [col_perm[(row_perm[obj_idx] + shift) % num_slots] for obj_idx in range(num_objects)]
            for shift in range(num_slots)
        ]
        random.shuffle(bag)
        _BALANCED_SLOT_BAGS[bag_key] = bag
    return bag.pop()


def _next_target_slot_assignment(
    env_key: int,
    env_id: int,
    object_names: Sequence[str],
    num_slots: int,
    target_object: str,
    target_slot_indices: Sequence[int],
    balanced: bool,
) -> list[int]:
    """将目标物体限定在指定槽位集合内（默认均衡 1:1 交替），其余物体随机占满剩余槽位。"""
    if target_object not in object_names:
        raise ValueError(f"target_object={target_object!r} 不在 object_names={list(object_names)} 中")
    target_slots = tuple(int(i) for i in target_slot_indices)
    if not target_slots or any(i < 0 or i >= num_slots for i in target_slots):
        raise ValueError(f"非法 target_slot_indices={target_slots}（num_slots={num_slots}）")

    if balanced:
        bag_key = (env_key, env_id, target_slots)
        bag = _TARGET_SLOT_BAGS.get(bag_key)
        if not bag:
            bag = list(target_slots)
            random.shuffle(bag)
            _TARGET_SLOT_BAGS[bag_key] = bag
        chosen_slot = bag.pop()
    else:
        chosen_slot = random.choice(target_slots)

    remaining_slots = [i for i in range(num_slots) if i != chosen_slot]
    random.shuffle(remaining_slots)
    rem_iter = iter(remaining_slots)
    return [chosen_slot if name == target_object else next(rem_iter) for name in object_names]


def randomize_object_slots(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    object_names: Sequence[str] = ("banana", "strawberry", "orange", "starfruit"),
    slot_centers_xy: Sequence[tuple[float, float]],
    xy_jitter_m: float = 0.015,
    yaw_jitter_rad: float = math.radians(20.0),
    balanced: bool = True,
    target_object: str | None = None,
    target_slot_indices: Sequence[int] | None = None,
) -> None:
    """将多个抓取物体分配到安全槽位并叠加 XY/Yaw 微扰；默认启用均衡洗牌袋避免小样本偏科。"""
    if len(env_ids) == 0:
        return
    num_objects = len(object_names)
    num_slots = len(slot_centers_xy)
    if num_slots < num_objects:
        raise ValueError(f"槽位数量 ({num_slots}) 少于物体数量 ({num_objects})")

    env_id_list = env_ids.tolist()
    origins = env.scene.env_origins[env_ids]
    num_reset = len(env_id_list)
    env_key = id(env)
    if target_object is not None and target_slot_indices is not None:
        assignments = [
            [
                slot_centers_xy[idx]
                for idx in _next_target_slot_assignment(
                    env_key, env_id, object_names, num_slots, target_object, target_slot_indices, balanced
                )
            ]
            for env_id in env_id_list
        ]
    elif balanced:
        assignments = [
            [slot_centers_xy[idx] for idx in _next_balanced_slot_indices(env_key, env_id, num_objects, num_slots)]
            for env_id in env_id_list
        ]
    else:
        assignments = [random.sample(list(slot_centers_xy), num_objects) for _ in range(num_reset)]

    for obj_idx, obj_name in enumerate(object_names):
        if obj_name not in env.scene.rigid_objects:
            continue
        asset = env.scene.rigid_objects[obj_name]
        root_states = asset.data.default_root_state[env_ids].clone()

        for row_idx in range(num_reset):
            slot_x, slot_y = assignments[row_idx][obj_idx]
            root_states[row_idx, 0] = origins[row_idx, 0] + slot_x + random.uniform(-xy_jitter_m, xy_jitter_m)
            root_states[row_idx, 1] = origins[row_idx, 1] + slot_y + random.uniform(-xy_jitter_m, xy_jitter_m)
            root_states[row_idx, 2] = origins[row_idx, 2] + root_states[row_idx, 2]

            base_q = tuple(float(v) for v in root_states[row_idx, 3:7].tolist())
            yaw_deg = math.degrees(random.uniform(-yaw_jitter_rad, yaw_jitter_rad))
            new_q = _quat_mul(_quat_from_euler_xyz_deg(0.0, 0.0, yaw_deg), base_q)
            root_states[row_idx, 3:7] = torch.tensor(new_q, device=root_states.device, dtype=root_states.dtype)

        root_states[:, 7:] = 0.0
        asset.write_root_state_to_sim(root_states, env_ids=env_ids)


def randomize_lighting(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    dome_prim_path: str = "/World/DomeLight",
    distant_prim_path: str = "/World/SunLight",
    dome_intensity_range: tuple[float, float] = (450.0, 1550.0),
    distant_intensity_range: tuple[float, float] = (300.0, 1400.0),
    distant_angle_range: tuple[float, float] = (2.0, 8.0),
    distant_pitch_deg_range: tuple[float, float] = (25.0, 68.0),
    color_temp_rgb_range: tuple[float, float] = (0.84, 1.0),
) -> None:
    """DR-1：随机化全局环境光（DomeLight）强度/色温与方向光（DistantLight）阴影方向。"""
    if len(env_ids) == 0:
        return
    # 全局灯光只在包含 env 0（或全量 reset）时更新一次，避免多环境并发 reset 反复抖动。
    if env.num_envs > 1 and 0 not in env_ids.tolist():
        return

    from pxr import Gf

    stage = _get_stage()
    if stage is None:
        return

    # 1. 环境漫反射光（DomeLight）
    dome_prim = stage.GetPrimAtPath(dome_prim_path)
    if dome_prim and dome_prim.IsValid():
        intensity_attr = dome_prim.GetAttribute("inputs:intensity")
        if intensity_attr and intensity_attr.IsValid():
            intensity_attr.Set(float(random.uniform(*dome_intensity_range)))
        color_attr = dome_prim.GetAttribute("inputs:color")
        if color_attr and color_attr.IsValid():
            # 模拟偏暖（低蓝）到偏冷（低红）的自然室内色温
            warm_shift = random.uniform(-1.0, 1.0)
            lo, hi = color_temp_rgb_range
            mid = 0.5 * (lo + hi)
            span = 0.5 * (hi - lo)
            r = max(lo, min(hi, mid + span * max(0.0, warm_shift) + random.uniform(-0.03, 0.03)))
            g = max(lo, min(hi, mid + random.uniform(-0.03, 0.03)))
            b = max(lo, min(hi, mid + span * max(0.0, -warm_shift) + random.uniform(-0.03, 0.03)))
            color_attr.Set(Gf.Vec3f(r, g, b))

    # 2. 主方向光（DistantLight：制造方向性阴影）
    sun_prim = stage.GetPrimAtPath(distant_prim_path)
    if sun_prim and sun_prim.IsValid():
        intensity_attr = sun_prim.GetAttribute("inputs:intensity")
        if intensity_attr and intensity_attr.IsValid():
            intensity_attr.Set(float(random.uniform(*distant_intensity_range)))
        angle_attr = sun_prim.GetAttribute("inputs:angle")
        if angle_attr and angle_attr.IsValid():
            angle_attr.Set(float(random.uniform(*distant_angle_range)))
        color_attr = sun_prim.GetAttribute("inputs:color")
        if color_attr and color_attr.IsValid():
            c_lo, c_hi = color_temp_rgb_range
            color_attr.Set(
                Gf.Vec3f(
                    random.uniform(c_lo, c_hi),
                    random.uniform(c_lo, c_hi),
                    random.uniform(c_lo, c_hi),
                )
            )
        pitch_deg = random.uniform(*distant_pitch_deg_range)
        yaw_deg = random.uniform(0.0, 360.0)
        quat = _quat_from_euler_xyz_deg(pitch_deg, 0.0, yaw_deg)
        orient_attr = sun_prim.GetAttribute("xformOp:orient")
        precision = "d" if (orient_attr and orient_attr.IsValid() and isinstance(orient_attr.Get(), Gf.Quatd)) else "f"
        _set_quat_xform_op(sun_prim, quat, precision)


def randomize_table_appearance(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    table_rel_path: str = "Table",
    gray_range: tuple[float, float] = (0.14, 0.28),
    tint_jitter: float = 0.018,
    roughness_range: tuple[float, float] = (0.65, 0.95),
) -> None:
    """DR-2：随机化哑光中深灰桌面（现实深灰卡纸）的明暗色差与粗糙度（不加载贴图）。"""
    stage = _get_stage()
    if stage is None:
        return

    for env_id in env_ids.tolist():
        base_gray = random.uniform(*gray_range)
        rgb = (
            max(0.02, min(0.95, base_gray + random.uniform(-tint_jitter, tint_jitter))),
            max(0.02, min(0.95, base_gray + random.uniform(-tint_jitter, tint_jitter))),
            max(0.02, min(0.95, base_gray + random.uniform(-tint_jitter, tint_jitter))),
        )
        roughness = float(random.uniform(*roughness_range))

        table_prim_path = f"/World/envs/env_{env_id}/{table_rel_path}"
        for shader in _iter_shaders(stage, table_prim_path):
            for color_name in ("diffuseColor", "diffuse_color_constant"):
                inp = shader.GetInput(color_name)
                if inp and inp.GetAttr().IsValid() and not inp.HasConnectedSource():
                    _set_vec3_attr(inp.GetAttr(), rgb)
            for rough_name in ("roughness", "reflection_roughness_constant"):
                inp = shader.GetInput(rough_name)
                if inp and inp.GetAttr().IsValid() and not inp.HasConnectedSource():
                    inp.GetAttr().Set(roughness)


def randomize_camera_poses(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    camera_rel_paths: dict[str, str] | None = None,
    pos_jitter_m: float = 0.005,
    rot_jitter_deg: float = 1.0,
) -> None:
    """DR-3：在基准局部外参上叠加小幅位置/姿态扰动，模拟外置相机支架误差（默认仅扰动 front，不扰动固连的 wrist）。"""
    from pxr import Gf

    stage = _get_stage()
    if stage is None:
        return

    if camera_rel_paths is None:
        camera_rel_paths = {
            "front": "Robot/base/front_camera",
        }

    for cam_name, rel_path in camera_rel_paths.items():
        # 如果 --camera_mode 裁剪掉了某路相机，安全跳过。
        if cam_name not in env.scene.sensors:
            continue

        for env_id in env_ids.tolist():
            prim_path = f"/World/envs/env_{env_id}/{rel_path}"
            prim = stage.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                continue

            trans_attr = prim.GetAttribute("xformOp:translate")
            orient_attr = prim.GetAttribute("xformOp:orient")
            if not (trans_attr and trans_attr.IsValid() and orient_attr and orient_attr.IsValid()):
                continue

            if prim_path not in _BASE_CAMERA_XFORM_CACHE:
                t_val = trans_attr.Get()
                q_val = orient_attr.Get()
                if t_val is None or q_val is None:
                    continue
                imag = q_val.GetImaginary()
                precision = "d" if isinstance(q_val, Gf.Quatd) else "f"
                _BASE_CAMERA_XFORM_CACHE[prim_path] = (
                    (float(t_val[0]), float(t_val[1]), float(t_val[2])),
                    (float(q_val.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])),
                    precision,
                )

            base_pos, base_quat, precision = _BASE_CAMERA_XFORM_CACHE[prim_path]
            new_pos = (
                base_pos[0] + random.uniform(-pos_jitter_m, pos_jitter_m),
                base_pos[1] + random.uniform(-pos_jitter_m, pos_jitter_m),
                base_pos[2] + random.uniform(-pos_jitter_m, pos_jitter_m),
            )
            delta_quat = _quat_from_euler_xyz_deg(
                random.uniform(-rot_jitter_deg, rot_jitter_deg),
                random.uniform(-rot_jitter_deg, rot_jitter_deg),
                random.uniform(-rot_jitter_deg, rot_jitter_deg),
            )
            new_quat = _quat_mul(base_quat, delta_quat)

            if isinstance(trans_attr.Get(), Gf.Vec3d):
                trans_attr.Set(Gf.Vec3d(*new_pos))
            else:
                trans_attr.Set(Gf.Vec3f(*new_pos))
            _set_quat_xform_op(prim, new_quat, precision)


def randomize_props_appearance(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    prop_rel_paths: Sequence[str] = ("Banana", "Strawberry", "Orange", "Starfruit", "RedBowl", "BlueBowl"),
    brightness_scale_range: tuple[float, float] = (0.85, 1.15),
    roughness_range: tuple[float, float] = (0.36, 0.62),
) -> None:
    """DR-4：对物体与容器做轻度亮度/粗糙度微扰，保持语义颜色与已有贴图不被破坏。"""
    stage = _get_stage()
    if stage is None:
        return

    for env_id in env_ids.tolist():
        for rel_path in prop_rel_paths:
            scale = random.uniform(*brightness_scale_range)
            roughness = float(random.uniform(*roughness_range))
            root_path = f"/World/envs/env_{env_id}/{rel_path}"

            for shader in _iter_shaders(stage, root_path):
                shader_path = str(shader.GetPath())
                # 对纯色材质或带 tint 的 MDL 材质做有界亮度缩放；若连着贴图则跳过 diffuseColor 本身。
                for color_name in ("diffuseColor", "diffuse_color_constant", "diffuse_tint"):
                    inp = shader.GetInput(color_name)
                    if not (inp and inp.GetAttr().IsValid()) or inp.HasConnectedSource():
                        continue
                    cache_key = f"{shader_path}:{color_name}"
                    if cache_key not in _BASE_COLOR_CACHE:
                        cur = inp.GetAttr().Get()
                        if cur is None:
                            continue
                        _BASE_COLOR_CACHE[cache_key] = (float(cur[0]), float(cur[1]), float(cur[2]))
                    base_rgb = _BASE_COLOR_CACHE[cache_key]
                    new_rgb = tuple(max(0.0, min(1.0, c * scale)) for c in base_rgb)
                    _set_vec3_attr(inp.GetAttr(), new_rgb)

                for rough_name in ("roughness", "reflection_roughness_constant"):
                    inp = shader.GetInput(rough_name)
                    if inp and inp.GetAttr().IsValid() and not inp.HasConnectedSource():
                        inp.GetAttr().Set(roughness)


# 物理 DR 摩擦/质量版本表（与 STRAWBERRY_PHYSICS_PROFILES 配套，方便随时回滚）
OBJECT_PHYSICS_DR_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    # v1（2026-12-21）：旧版低摩擦（静 0.48~0.65，动低至 0.36）
    "v1_stone_legacy": {
        "mass_scale_range": (0.85, 1.15),
        "static_friction_range": (0.48, 0.65),
        "dynamic_friction_ratio_range": (0.75, 0.90),
    },
    # v2（2026-12-23）：贴合真实水果 + 硅胶防滑指垫（静 0.80~1.05，动为静摩擦 0.85~0.95）
    "v2_realistic_fruit": {
        "mass_scale_range": (0.85, 1.15),
        "static_friction_range": (0.80, 1.05),
        "dynamic_friction_ratio_range": (0.85, 0.95),
    },
}
ACTIVE_OBJECT_PHYSICS_DR_PROFILE = "v2_realistic_fruit"
_ACTIVE_DR_PHYS = OBJECT_PHYSICS_DR_PROFILES[ACTIVE_OBJECT_PHYSICS_DR_PROFILE]


def randomize_rigid_object_physics(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    object_names: Sequence[str] = ("banana", "strawberry", "orange", "starfruit"),
    mass_scale_range: tuple[float, float] = _ACTIVE_DR_PHYS["mass_scale_range"],
    static_friction_range: tuple[float, float] = _ACTIVE_DR_PHYS["static_friction_range"],
    dynamic_friction_ratio_range: tuple[float, float] = _ACTIVE_DR_PHYS["dynamic_friction_ratio_range"],
) -> None:
    """DR-5：随机化抓取刚体的质量（±15%）与摩擦系数（默认走 ACTIVE_OBJECT_PHYSICS_DR_PROFILE）。"""
    if len(env_ids) == 0:
        return
    env_ids_cpu = env_ids.to(device="cpu", dtype=torch.int32)

    for obj_name in object_names:
        if obj_name not in env.scene.rigid_objects:
            continue
        asset = env.scene.rigid_objects[obj_name]
        view = asset.root_physx_view
        cache_key = id(view)

        # 1. 质量 + 同步缩放转动惯量（保持刚体动力学一致）
        if cache_key not in _BASE_MASS_CACHE:
            _BASE_MASS_CACHE[cache_key] = view.get_masses().clone()
            _BASE_INERTIA_CACHE[cache_key] = view.get_inertias().clone()

        masses = view.get_masses().clone()
        inertias = view.get_inertias().clone()
        base_masses = _BASE_MASS_CACHE[cache_key]
        base_inertias = _BASE_INERTIA_CACHE[cache_key]

        scales_1d = torch.empty((len(env_ids_cpu),), dtype=masses.dtype).uniform_(*mass_scale_range)
        mass_scale_view = scales_1d.view(-1, *([1] * (masses.ndim - 1)))
        inertia_scale_view = scales_1d.view(-1, *([1] * (inertias.ndim - 1)))
        masses[env_ids_cpu] = base_masses[env_ids_cpu] * mass_scale_view
        inertias[env_ids_cpu] = base_inertias[env_ids_cpu] * inertia_scale_view
        view.set_masses(masses, env_ids_cpu)
        view.set_inertias(inertias, env_ids_cpu)

        # 2. 静/动摩擦系数（保证 dynamic_friction <= static_friction）
        materials = view.get_material_properties().clone()
        static_f = torch.empty((len(env_ids_cpu),), dtype=materials.dtype).uniform_(*static_friction_range)
        ratio = torch.empty((len(env_ids_cpu),), dtype=materials.dtype).uniform_(*dynamic_friction_ratio_range)
        dynamic_f = static_f * ratio

        if materials.ndim == 3:
            num_shapes = materials.shape[1]
            materials[env_ids_cpu, :, 0] = static_f.view(-1, 1).expand(-1, num_shapes)
            materials[env_ids_cpu, :, 1] = dynamic_f.view(-1, 1).expand(-1, num_shapes)
        else:
            materials[env_ids_cpu, 0] = static_f
            materials[env_ids_cpu, 1] = dynamic_f
        view.set_material_properties(materials, env_ids_cpu)
