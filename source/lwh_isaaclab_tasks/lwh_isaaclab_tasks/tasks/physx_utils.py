"""按并行环境数量分档动态配置 PhysX GPU 缓冲池，兼顾低显存与防碰撞溢出。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysxGpuBufferPreset:
    """不同 num_envs 档位对应的 PhysX GPU 预分配上限。"""

    name: str
    max_envs: int | None
    gpu_max_rigid_contact_count: int
    gpu_max_rigid_patch_count: int
    gpu_found_lost_pairs_capacity: int
    gpu_found_lost_aggregate_pairs_capacity: int
    gpu_total_aggregate_pairs_capacity: int
    gpu_collision_stack_size: int
    gpu_heap_capacity: int
    gpu_temp_buffer_capacity: int
    gpu_max_soft_body_contacts: int = 2**12
    gpu_max_particle_contacts: int = 2**12


# 按 num_envs 从小到大匹配：
# - 1~4   envs：本机 6GB 显存友好（缓冲约 ~40 MiB，比默认省 ~1.8 GiB）
# - 5~16  envs：小批量并行（缓冲约 ~100 MiB，比默认省 ~1.7 GiB）
# - 17~64 envs：中批量并行（缓冲约 ~250 MiB，比默认省 ~1.5 GiB）
# - >64   envs：大批量并行（恢复 IsaacLab 默认量级，仅精简未使用的软体/粒子缓冲）
PHYSX_GPU_BUFFER_PRESETS: tuple[PhysxGpuBufferPreset, ...] = (
    PhysxGpuBufferPreset(
        name="tiny(1-4)",
        max_envs=4,
        gpu_max_rigid_contact_count=2**17,
        gpu_max_rigid_patch_count=2**15,
        gpu_found_lost_pairs_capacity=2**16,
        gpu_found_lost_aggregate_pairs_capacity=2**16,
        gpu_total_aggregate_pairs_capacity=2**16,
        gpu_collision_stack_size=2**22,  # 4 MiB
        gpu_heap_capacity=2**22,  # 4 MiB
        gpu_temp_buffer_capacity=2**20,  # 1 MiB
    ),
    PhysxGpuBufferPreset(
        name="small(5-16)",
        max_envs=16,
        gpu_max_rigid_contact_count=2**18,
        gpu_max_rigid_patch_count=2**16,
        gpu_found_lost_pairs_capacity=2**17,
        gpu_found_lost_aggregate_pairs_capacity=2**17,
        gpu_total_aggregate_pairs_capacity=2**17,
        gpu_collision_stack_size=2**23,  # 8 MiB
        gpu_heap_capacity=2**23,  # 8 MiB
        gpu_temp_buffer_capacity=2**21,  # 2 MiB
    ),
    PhysxGpuBufferPreset(
        name="medium(17-64)",
        max_envs=64,
        gpu_max_rigid_contact_count=2**19,
        gpu_max_rigid_patch_count=2**17,
        gpu_found_lost_pairs_capacity=2**18,
        gpu_found_lost_aggregate_pairs_capacity=2**18,
        gpu_total_aggregate_pairs_capacity=2**18,
        gpu_collision_stack_size=2**24,  # 16 MiB
        gpu_heap_capacity=2**24,  # 16 MiB
        gpu_temp_buffer_capacity=2**22,  # 4 MiB
    ),
    PhysxGpuBufferPreset(
        name="large(65+)",
        max_envs=None,
        gpu_max_rigid_contact_count=2**23,
        gpu_max_rigid_patch_count=5 * 2**15,
        gpu_found_lost_pairs_capacity=2**21,
        gpu_found_lost_aggregate_pairs_capacity=2**25,
        gpu_total_aggregate_pairs_capacity=2**21,
        gpu_collision_stack_size=2**26,  # 64 MiB
        gpu_heap_capacity=2**26,  # 64 MiB
        gpu_temp_buffer_capacity=2**24,  # 16 MiB
    ),
)


def select_physx_gpu_buffer_preset(num_envs: int) -> PhysxGpuBufferPreset:
    """根据实际并行环境数量选择对应的 PhysX GPU 缓冲档位。"""
    if num_envs < 1:
        raise ValueError(f"num_envs 必须为正整数，当前收到 {num_envs}")
    for preset in PHYSX_GPU_BUFFER_PRESETS:
        if preset.max_envs is None or num_envs <= preset.max_envs:
            return preset
    return PHYSX_GPU_BUFFER_PRESETS[-1]


def configure_physx_gpu_buffers(physx_cfg, num_envs: int) -> PhysxGpuBufferPreset:
    """将对应档位的 PhysX GPU 缓冲参数写入 sim.physx 配置。"""
    preset = select_physx_gpu_buffer_preset(num_envs)
    physx_cfg.gpu_max_rigid_contact_count = preset.gpu_max_rigid_contact_count
    physx_cfg.gpu_max_rigid_patch_count = preset.gpu_max_rigid_patch_count
    physx_cfg.gpu_found_lost_pairs_capacity = preset.gpu_found_lost_pairs_capacity
    physx_cfg.gpu_found_lost_aggregate_pairs_capacity = preset.gpu_found_lost_aggregate_pairs_capacity
    physx_cfg.gpu_total_aggregate_pairs_capacity = preset.gpu_total_aggregate_pairs_capacity
    physx_cfg.gpu_collision_stack_size = preset.gpu_collision_stack_size
    physx_cfg.gpu_heap_capacity = preset.gpu_heap_capacity
    physx_cfg.gpu_temp_buffer_capacity = preset.gpu_temp_buffer_capacity
    physx_cfg.gpu_max_soft_body_contacts = preset.gpu_max_soft_body_contacts
    physx_cfg.gpu_max_particle_contacts = preset.gpu_max_particle_contacts
    return preset
