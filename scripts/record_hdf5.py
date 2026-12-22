#!/usr/bin/env python3
"""将 SO101 IsaacLab 遥操作示教录制为 HDF5 数据集。"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import time
import traceback
from pathlib import Path
from typing import Any

from isaac_runtime import ensure_isaac_runtime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets/hdf5/lwh_so101_table.hdf5"
AUTO_PROMPT = "Pick up the strawberry and place it in the red bowl."

ensure_isaac_runtime()

from isaaclab.app import AppLauncher  # noqa: E402
from sim_helpers import (  # noqa: E402
    RateLimiter,
    add_teleop_args,
    configure_sim_env_cfg,
    configure_viewport_to_camera,
    create_teleop_device,
    require_prompt_arg,
    require_task_arg,
)


def next_available_output_path(path: Path) -> Path:
    """目标文件已存在时自动追加 _01/_02 后缀。"""
    if not path.exists():
        return path
    index = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{index:02d}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="录制 LWH IsaacLab 遥操作数据到 HDF5。")
    add_teleop_args(parser)
    parser.add_argument(
        "--target_object",
        choices=["banana", "strawberry", "orange", "starfruit"],
        help="指定在 Slot 0 和 Slot 2 间轮换的水果（仅 fruits 两槽位模式，默认 orange）。",
    )
    parser.add_argument("--auto_attempts", type=int, default=0, help="自动尝试抓草莓放红碗的局数。")
    parser.add_argument(
        "--auto_slot",
        choices=["alternate", "slot01", "slot02"],
        default="alternate",
        help="自动采集目标槽位；slot01/slot02 固定首/第三个工作槽，默认交替。",
    )
    parser.add_argument(
        "--only_target_object",
        action="store_true",
        help="自动采集时从场景中移除非目标水果，并仅对目标水果应用位姿与物理 DR。",
    )
    parser.add_argument("--physics_only", action="store_true", help="仅运行自动抓放的物理诊断。")
    parser.add_argument(
        "--no_stratified_pose",
        action="store_true",
        help="关闭自动采集的目标物体分层均匀铺点，回退为纯随机采样。",
    )
    parser.add_argument(
        "--prompt",
        "--task_description",
        dest="task_description",
        default=None,
        help="[必填] 写入每条 episode 的自然语言任务指令（如：\"Pick up the orange and place it in the red bowl.\"）。",
    )
    parser.add_argument(
        "--record_fps",
        type=float,
        default=30.0,
        help="目标录制采样频率（Hz，默认 30Hz，与相机刷新及推理频率严格对齐）。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="HDF5 输出路径；省略时按场景自动命名，未指定 --overwrite/--append 时已存在文件会自动顺延编号。",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 HDF5 文件。")
    parser.add_argument("--append", action="store_true", help="向已存在的 HDF5 文件追加 episode。")
    parser.add_argument("--compression", default="lzf", choices=["none", "lzf", "gzip"], help="数据集压缩方式。")
    parser.add_argument("--chunk_size", type=int, default=32, help="非图像数据集的 HDF5 chunk 长度。")
    parser.add_argument("--min_frames", type=int, default=1, help="保存 episode 所需的最少帧数。")
    AppLauncher.add_app_launcher_args(parser)

    args = parser.parse_args()
    if args.auto_attempts < 0 or (args.physics_only and not args.auto_attempts):
        parser.error("--auto_attempts 必须非负，且 --physics_only 需要启用自动抓放。")
    if args.physics_only and args.output is not None:
        parser.error("--physics_only 不生成 HDF5。")
    if args.headless and not args.auto_attempts:
        parser.error("HDF5 录制需要 GUI 窗口，请不要传入 --headless。")
    if args.overwrite and args.append:
        parser.error("--overwrite 和 --append 不能同时使用。")

    raw_task = args.task
    args.task = require_task_arg(parser, raw_task)
    if args.auto_attempts:
        if args.task != "Lwh-SO101-Fruits-v0" or args.no_dr or args.num_slots != 2:
            parser.error("自动抓放需要 fruits 场景、--num_slots 2 和槽位随机化。")
        if args.target_object not in (None, "strawberry") or args.task_description not in (None, AUTO_PROMPT):
            parser.error(f"当前自动抓放任务为 {AUTO_PROMPT!r}")
        args.target_object = "strawberry"
        args.task_description = AUTO_PROMPT
        args.teleop_device = "so101leader"
    elif args.only_target_object:
        parser.error("--only_target_object 仅适用于自动抓放采集。")
    if args.target_object is not None and (
        args.task != "Lwh-SO101-Fruits-v0" or args.num_slots != 2 or args.no_dr
    ):
        parser.error("--target_object 需要 fruits 场景、--num_slots 2 和槽位随机化。")
    task_alias = raw_task.strip().lower()
    args.task_description = require_prompt_arg(
        parser,
        args.task_description,
        purpose="写入每条 episode 的自然语言任务指令",
    )
    if args.record_fps <= 0:
        parser.error("--record_fps 必须大于 0。")
    if args.output is None:
        if args.auto_attempts:
            args.output = PROJECT_ROOT / "datasets/hdf5/auto_strawberry_red_bowl.hdf5"
        elif task_alias == "fruits" or args.task == "Lwh-SO101-Fruits-v0":
            args.output = PROJECT_ROOT / "datasets/hdf5/lwh_so101_fruits.hdf5"
        else:
            args.output = DEFAULT_OUTPUT
    args.requested_output = args.output.expanduser().resolve()
    args.output = (
        args.requested_output
        if (args.overwrite or args.append)
        else next_available_output_path(args.requested_output)
    )
    args.enable_cameras = not args.physics_only
    if args.rendering_mode is None and args.teleop_rendering_mode is not None:
        args.rendering_mode = args.teleop_rendering_mode
    return args


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lwh_isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from lwh_isaaclab_tasks.assets.so101_constants import SO101_JOINT_NAMES  # noqa: E402


def to_numpy(value: Any, *, squeeze_env: bool = False) -> np.ndarray:
    """将 tensor 或标量转为 numpy 数组。"""
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if squeeze_env and array.ndim > 0 and array.shape[0] == 1:
        array = array[0]
    return array


def to_rgb_uint8(image: torch.Tensor) -> np.ndarray:
    rgb = to_numpy(image, squeeze_env=True)[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


class HDF5TeleopRecorder:
    """内存缓冲 + 批量落盘的 HDF5 episode 写入器（录制期间零磁盘 I/O 卡顿）。"""

    def __init__(
        self,
        path: Path,
        *,
        task: str,
        task_description: str | None = None,
        fps: int,
        joint_names: list[str],
        camera_keys: list[str],
        training_camera_keys: list[str],
        visualization_camera_keys: list[str],
        action_dim: int,
        teleop_device: str,
        append: bool,
        overwrite: bool,
        compression: str,
        chunk_size: int,
        min_frames: int,
    ) -> None:
        if overwrite and path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)

        self.path = path
        self.task = task
        self.task_description = task_description or ""
        self.fps = fps
        self.joint_names = joint_names
        self.camera_keys = camera_keys
        self.training_camera_keys = training_camera_keys
        self.visualization_camera_keys = visualization_camera_keys
        self.action_dim = action_dim
        self.teleop_device = teleop_device
        self.compression = None if compression == "none" else compression
        self.chunk_size = chunk_size
        self.min_frames = min_frames
        self.append = append

        self._file = h5py.File(path, "a" if append else "w")
        self._data_group = self._file.require_group("data")
        self._episodes_group = self._file.require_group("episodes")
        self._metadata_group = self._file.require_group("metadata")

        self._pending_episode: dict[str, Any] | None = None
        self._frame_buffers: dict[str, list[Any]] = {}
        self._episode_index: int | None = None
        self._episode_frames = 0
        self._episode_started_at = 0.0

        self._write_metadata()
        self._next_episode_index = int(self._data_group.attrs.get("total", 0))

    @property
    def is_recording(self) -> bool:
        return self._pending_episode is not None

    @property
    def episode_index(self) -> int | None:
        return self._episode_index

    @property
    def episode_frames(self) -> int:
        return self._episode_frames

    def _write_metadata(self) -> None:
        meta = self._metadata_group
        meta.attrs["format"] = "lwh_isaaclab_hdf5_v1"
        meta.attrs["task"] = self.task
        if self.task_description:
            meta.attrs["task_description"] = self.task_description
        meta.attrs["fps"] = int(self.fps)
        meta.attrs["action_dim"] = int(self.action_dim)
        meta.attrs["teleop_device"] = self.teleop_device
        meta.attrs["created_unix_ns"] = int(time.time_ns())
        meta.attrs["camera_keys"] = json.dumps(self.camera_keys, ensure_ascii=False)
        meta.attrs["training_camera_keys"] = json.dumps(self.training_camera_keys, ensure_ascii=False)
        meta.attrs["visualization_camera_keys"] = json.dumps(self.visualization_camera_keys, ensure_ascii=False)
        meta.attrs["joint_names"] = json.dumps(self.joint_names, ensure_ascii=False)

        self._data_group.attrs["env_args"] = json.dumps(
            {
                "task": self.task,
                "task_description": self.task_description,
                "type": "lwh_isaaclab_hdf5_v1",
                "fps": int(self.fps),
                "camera_keys": self.camera_keys,
                "training_camera_keys": self.training_camera_keys,
                "visualization_camera_keys": self.visualization_camera_keys,
                "teleop_device": self.teleop_device,
            },
            ensure_ascii=False,
        )
        self._data_group.attrs.setdefault("total", 0)

    def _snapshot_nested(self, value: dict[str, Any]) -> dict[str, Any]:
        copied: dict[str, Any] = {}
        for key, nested in value.items():
            key = str(key)
            if isinstance(nested, dict):
                copied[key] = self._snapshot_nested(nested)
            else:
                copied[key] = to_numpy(nested).copy()
        return copied

    def begin_episode(
        self,
        initial_state: dict[str, Any],
        *,
        container_poses: dict[str, list[float]] | None = None,
    ) -> int:
        episode_index = self._next_episode_index
        self._pending_episode = {
            "episode_index": int(episode_index),
            "initial_state": self._snapshot_nested(initial_state),
            "container_poses": dict(container_poses) if container_poses else None,
            "started_unix_ns": int(time.time_ns()),
        }
        self._frame_buffers = {}
        self._episode_index = episode_index
        self._episode_frames = 0
        self._episode_started_at = time.perf_counter()
        return episode_index

    def append_frame(
        self, *, policy_observation: dict[str, torch.Tensor], action: torch.Tensor, env,
        timestamp: float | None = None,
    ) -> None:
        action_array = to_numpy(action, squeeze_env=True).astype(np.float32, copy=True)
        state_array = to_numpy(policy_observation["joint_pos"], squeeze_env=True).astype(np.float32, copy=True)

        frame: dict[str, Any] = {
            "observation/state": state_array,
            "action": action_array,
            "timestamp": np.float64(
                time.perf_counter() - self._episode_started_at if timestamp is None else timestamp
            ),
            "frame_index": np.int64(self._episode_frames),
            "episode_index": np.int64(self._episode_index),
            "task": self.task,
        }

        for term_name in ("joint_vel", "joint_pos_rel", "joint_vel_rel", "actions", "joint_pos_target", "ee_frame_state"):
            if term_name in policy_observation:
                frame[f"observation/{term_name}"] = to_numpy(
                    policy_observation[term_name], squeeze_env=True
                ).astype(np.float32, copy=True)

        for camera_key in self.camera_keys:
            frame[f"observation/images/{camera_key}"] = to_rgb_uint8(policy_observation[camera_key]).copy()

        robot = env.scene["robot"]
        frame["observation/env_state/robot_joint_position"] = to_numpy(
            robot.data.joint_pos, squeeze_env=True
        ).astype(np.float32, copy=True)
        frame["observation/env_state/robot_joint_velocity"] = to_numpy(
            robot.data.joint_vel, squeeze_env=True
        ).astype(np.float32, copy=True)

        for object_key, obj in env.scene.rigid_objects.items():
            frame[f"observation/env_state/{object_key}_root_pose"] = to_numpy(
                obj.data.root_state_w[:, :7], squeeze_env=True
            ).astype(np.float32, copy=True)
            frame[f"observation/env_state/{object_key}_root_velocity"] = to_numpy(
                obj.data.root_state_w[:, 7:], squeeze_env=True
            ).astype(np.float32, copy=True)

        for key, value in frame.items():
            self._frame_buffers.setdefault(key, []).append(value)
        self._episode_frames += 1

    def finish_episode(self, *, success: bool, outcome: str) -> dict[str, Any]:
        pending = self._pending_episode
        if pending is None:
            raise RuntimeError("当前没有正在录制的 episode。")
        episode_index = int(pending["episode_index"])
        num_frames = self._episode_frames
        valid = num_frames >= self.min_frames
        duration_s = float(time.perf_counter() - self._episode_started_at)

        group = self._data_group.create_group(f"demo_{episode_index}")
        self._episodes_group[f"{episode_index:06d}"] = group

        group.attrs["episode_index"] = episode_index
        group.attrs["task"] = self.task
        if self.task_description:
            group.attrs["task_description"] = self.task_description
        if pending["container_poses"]:
            group.attrs["container_poses"] = json.dumps(pending["container_poses"], ensure_ascii=False)
        group.attrs["teleop_device"] = self.teleop_device
        group.attrs["success"] = bool(success)
        group.attrs["valid"] = bool(valid)
        group.attrs["outcome"] = outcome
        group.attrs["num_samples"] = int(num_frames)
        group.attrs["started_unix_ns"] = int(pending["started_unix_ns"])
        group.attrs["ended_unix_ns"] = int(time.time_ns())
        group.attrs["duration_s"] = duration_s
        group.attrs["camera_keys"] = json.dumps(self.camera_keys, ensure_ascii=False)
        group.attrs["training_camera_keys"] = json.dumps(self.training_camera_keys, ensure_ascii=False)
        group.attrs["visualization_camera_keys"] = json.dumps(self.visualization_camera_keys, ensure_ascii=False)
        group.attrs["joint_names"] = json.dumps(self.joint_names, ensure_ascii=False)

        self._write_static_nested(group.require_group("initial_state"), pending["initial_state"])
        for key, values in self._frame_buffers.items():
            self._write_buffered_dataset(group, key, values)

        self._data_group.attrs["total"] = int(max(int(self._data_group.attrs.get("total", 0)), episode_index + 1))

        summary = {
            "episode_index": episode_index,
            "success": bool(success),
            "valid": bool(valid),
            "outcome": outcome,
            "num_samples": num_frames,
            "duration_s": duration_s,
        }
        self._pending_episode = None
        self._frame_buffers = {}
        self._episode_index = None
        self._episode_frames = 0
        self._next_episode_index = episode_index + 1
        self._file.flush()
        return summary

    def discard_episode(self, *, reason: str) -> dict[str, Any]:
        """废弃失败、中断或帧数不足的 episode（仅清内存，不写 HDF5 垃圾数据）。"""
        episode_index = self._episode_index
        frame_count = self._episode_frames
        self._pending_episode = None
        self._frame_buffers = {}
        self._episode_index = None
        self._episode_frames = 0
        return {"episode_index": episode_index, "num_samples": frame_count, "reason": reason}

    def close(self) -> None:
        remove_empty = (not self.append) and len(self._data_group.keys()) == 0
        self._file.flush()
        self._file.close()
        if remove_empty:
            self.path.unlink(missing_ok=True)

    def _write_buffered_dataset(self, root_group: h5py.Group, path: str, values: list[Any]) -> None:
        if not values:
            return
        parts = path.split("/")
        parent = root_group
        for part in parts[:-1]:
            parent = parent.require_group(part)
        name = parts[-1]

        if isinstance(values[0], str):
            parent.create_dataset(
                name,
                data=np.asarray(values, dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            return

        stacked = np.stack([to_numpy(v) for v in values], axis=0)
        sample_nbytes = int(stacked[0].nbytes) if stacked.ndim > 1 else int(stacked.dtype.itemsize)
        frame_chunk = max(1, min(self.chunk_size, stacked.shape[0], max(1, 4_000_000 // max(sample_nbytes, 1))))
        compression = self.compression if sample_nbytes >= 1024 else None
        parent.create_dataset(
            name,
            data=stacked,
            chunks=(frame_chunk, *stacked.shape[1:]),
            dtype=stacked.dtype,
            compression=compression,
        )

    def _write_static_nested(self, group: h5py.Group, value: dict[str, Any]) -> None:
        for key, nested in value.items():
            key = str(key)
            if isinstance(nested, dict):
                self._write_static_nested(group.require_group(key), nested)
            else:
                array = to_numpy(nested)
                compression = self.compression if array.size >= 256 else None
                group.create_dataset(key, data=array, compression=compression)


def build_env():
    if args_cli.num_envs != 1:
        raise ValueError("HDF5 录制只支持 --num_envs 1。")
    if args_cli.output != args_cli.requested_output:
        print(f"[录制] 目标文件已存在，自动顺延为：{args_cli.output}", flush=True)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.use_teleop_device(args_cli.teleop_device)
    configure_sim_env_cfg(
        env_cfg,
        camera_mode=args_cli.camera_mode,
        ground_mode=args_cli.ground_mode,
        render_interval=args_cli.teleop_render_interval,
        quality=args_cli.quality,
        antialiasing_mode=args_cli.teleop_antialiasing_mode,
        rendering_mode=args_cli.teleop_rendering_mode,
        enable_dr=not args_cli.no_dr,
        enable_visual_dr=args_cli.visual_dr and not args_cli.no_visual_dr,
        num_slots=args_cli.num_slots,
        target_object=args_cli.target_object,
    )

    if args_cli.auto_attempts and args_cli.auto_slot != "alternate":
        target_slot = 0 if args_cli.auto_slot == "slot01" else 2
        env_cfg.events.randomize_object_slots.params["target_slot_indices"] = (target_slot,)

    if args_cli.only_target_object:
        for object_name in ("banana", "orange", "starfruit"):
            delattr(env_cfg.scene, object_name)
        env_cfg.events.randomize_object_slots.params["object_names"] = ("strawberry",)
        env_cfg.events.dr_object_physics.params["object_names"] = ("strawberry",)

    if args_cli.physics_only:
        for camera in ("front", "wrist", "overview"):
            if hasattr(env_cfg.scene, camera):
                delattr(env_cfg.scene, camera)
                delattr(env_cfg.observations.policy, camera)
    return gym.make(args_cli.task, cfg=env_cfg).unwrapped


def _build_stratified_pose_offsets(
    num_samples: int,
    xy_jitter_m: float,
    yaw_jitter_rad: float,
) -> list[tuple[float, float, float]]:
    """Build exact-N stratified 2D XY grid + Latin-hypercube Yaw offsets to eliminate sampling holes."""
    if num_samples <= 0:
        return []
    rows = max(1, round(num_samples**0.5))
    base_cols, extra = divmod(num_samples, rows)
    xy_points: list[tuple[float, float]] = []
    for r in range(rows):
        cols = base_cols + (1 if r < extra else 0)
        x_lo = -xy_jitter_m + 2.0 * xy_jitter_m * (r / rows)
        x_hi = -xy_jitter_m + 2.0 * xy_jitter_m * ((r + 1) / rows)
        for c in range(cols):
            y_lo = -xy_jitter_m + 2.0 * xy_jitter_m * (c / cols)
            y_hi = -xy_jitter_m + 2.0 * xy_jitter_m * ((c + 1) / cols)
            xy_points.append((random.uniform(x_lo, x_hi), random.uniform(y_lo, y_hi)))

    yaws = [
        random.uniform(
            -yaw_jitter_rad + 2.0 * yaw_jitter_rad * (i / num_samples),
            -yaw_jitter_rad + 2.0 * yaw_jitter_rad * ((i + 1) / num_samples),
        )
        for i in range(num_samples)
    ]
    random.shuffle(yaws)
    offsets = [(dx, dy, yaw) for (dx, dy), yaw in zip(xy_points, yaws)]
    random.shuffle(offsets)
    return offsets


def _apply_target_pose_offset(
    env,
    fruit_asset,
    slot_centers_xy: list[tuple[float, float]],
    dx: float,
    dy: float,
    yaw_rad: float,
) -> int:
    """Override target fruit XY/Yaw inside its assigned slot before settling."""
    from lwh_isaaclab_tasks.tasks.dr_utils import _quat_from_euler_xyz_deg, _quat_mul

    origin = env.scene.env_origins[0]
    cur_rel_xy = fruit_asset.data.root_pos_w[0, :2] - origin[:2]
    slots_t = origin.new_tensor(slot_centers_xy)
    slot_idx = int(torch.linalg.vector_norm(slots_t - cur_rel_xy, dim=1).argmin())
    slot_x, slot_y = slot_centers_xy[slot_idx]

    env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
    root_state = fruit_asset.data.default_root_state[env_ids].clone()
    root_state[0, 0] = origin[0] + slot_x + dx
    root_state[0, 1] = origin[1] + slot_y + dy
    root_state[0, 2] = origin[2] + root_state[0, 2]
    base_q = tuple(float(v) for v in root_state[0, 3:7].tolist())
    new_q = _quat_mul(_quat_from_euler_xyz_deg(0.0, 0.0, math.degrees(yaw_rad)), base_q)
    root_state[0, 3:7] = torch.tensor(new_q, device=root_state.device, dtype=root_state.dtype)
    root_state[:, 7:] = 0.0
    fruit_asset.write_root_state_to_sim(root_state, env_ids=env_ids)
    return slot_idx


def run_auto_episode(
    env,
    controller,
    recorder,
    stride: int,
    pose_offset: tuple[float, float, float] | None = None,
) -> tuple[str, tuple[float, float, float] | None]:
    observations, _ = env.reset()
    applied_offset = None
    if pose_offset is not None:
        slot_params = env.cfg.events.randomize_object_slots.params
        _apply_target_pose_offset(
            env,
            controller.fruit,
            list(slot_params["slot_centers_xy"]),
            *pose_offset,
        )
        applied_offset = pose_offset
    hold = controller.robot.data.joint_pos.clone()
    for _ in range(20):
        observations, _, _, _, _ = env.step(hold)
    if recorder is not None:
        bowl = controller.bowl.init_state
        recorder.begin_episode(
            env.scene.get_state(is_relative=True),
            container_poses={"red_bowl": [*bowl.pos, *bowl.rot]},
        )

    for ticks, (_, action) in enumerate(controller.episode_actions()):
        if not simulation_app.is_running():
            return "interrupted", applied_offset
        if recorder is not None and ticks % stride == 0:
            recorder.append_frame(
                policy_observation=observations["policy"],
                action=action,
                env=env,
                timestamp=ticks * env.step_dt,
            )
        observations, _, _, _, _ = env.step(action)
    return controller.outcome, applied_offset


def record_automatically(env) -> None:
    from pick_place import StrawberryPickPlace

    controller = StrawberryPickPlace(env)
    control_hz = 1.0 / env.step_dt
    stride = max(1, round(control_hz / args_cli.record_fps))
    recorder = None
    if not args_cli.physics_only:
        camera_keys = [key for key in ("front", "wrist", "overview") if key in env.scene.keys()]
        recorder = HDF5TeleopRecorder(
            args_cli.output, task=args_cli.task, task_description=args_cli.task_description,
            fps=round(control_hz / stride), joint_names=list(controller.robot.joint_names),
            camera_keys=camera_keys, training_camera_keys=[key for key in camera_keys if key != "overview"],
            visualization_camera_keys=[key for key in camera_keys if key == "overview"],
            action_dim=6, teleop_device="scripted_ik", append=args_cli.append,
            overwrite=args_cli.overwrite, compression=args_cli.compression,
            chunk_size=args_cli.chunk_size, min_frames=args_cli.min_frames,
        )

    pose_plan: list[tuple[float, float, float]] = []
    if not args_cli.no_stratified_pose:
        slot_params = env.cfg.events.randomize_object_slots.params
        xy_jitter_m = float(slot_params.get("xy_jitter_m", 0.015))
        yaw_jitter_rad = float(slot_params.get("yaw_jitter_rad", 0.34906585))
        if args_cli.auto_slot == "alternate":
            half_a = (args_cli.auto_attempts + 1) // 2
            half_b = args_cli.auto_attempts - half_a
            plan_a = _build_stratified_pose_offsets(half_a, xy_jitter_m, yaw_jitter_rad)
            plan_b = _build_stratified_pose_offsets(half_b, xy_jitter_m, yaw_jitter_rad)
            for idx in range(max(len(plan_a), len(plan_b))):
                if idx < len(plan_a):
                    pose_plan.append(plan_a[idx])
                if idx < len(plan_b):
                    pose_plan.append(plan_b[idx])
        else:
            pose_plan = _build_stratified_pose_offsets(args_cli.auto_attempts, xy_jitter_m, yaw_jitter_rad)
        print(
            f"[自动抓放] 启用分层均匀铺点：N={len(pose_plan)}, "
            f"XY=±{xy_jitter_m * 1000:.1f}mm, Yaw=±{yaw_jitter_rad * 180.0 / 3.14159265:.1f}°",
            flush=True,
        )

    successful = 0
    recorded_offsets: list[tuple[float, float, float]] = []
    attempt = 0
    fill_stratified = recorder is not None and bool(pose_plan)
    pending_plan = list(pose_plan)
    max_attempts = (
        args_cli.auto_attempts + max(10, args_cli.auto_attempts // 3)
        if fill_stratified
        else args_cli.auto_attempts
    )
    try:
        with torch.inference_mode():
            while attempt < max_attempts:
                if fill_stratified and not pending_plan:
                    break
                attempt += 1
                if fill_stratified:
                    planned = pending_plan.pop(0)
                else:
                    planned = pose_plan[attempt - 1] if attempt - 1 < len(pose_plan) else None
                outcome, applied = run_auto_episode(env, controller, recorder, stride, pose_offset=planned)
                retried = bool(getattr(controller, "retried", False))
                keep = outcome == "success" and (not fill_stratified or not retried)
                if recorder is not None:
                    if keep and recorder.episode_frames >= recorder.min_frames:
                        recorder.finish_episode(success=True, outcome=outcome)
                    else:
                        if outcome == "success" and retried and fill_stratified:
                            outcome = "retried_discarded"
                        elif outcome == "success":
                            outcome = "too_few_frames"
                        recorder.discard_episode(reason=outcome)
                        keep = False
                if keep:
                    successful += 1
                    if applied is not None:
                        recorded_offsets.append(applied)
                elif fill_stratified and planned is not None and outcome != "interrupted":
                    pending_plan.append(planned)
                offset_msg = (
                    f" dx={applied[0]*1000:+.1f}mm dy={applied[1]*1000:+.1f}mm yaw={applied[2]*180/3.14159265:+.1f}°"
                    if applied is not None
                    else ""
                )
                retry_msg = " [RETRIED]" if retried else ""
                print(
                    f"[自动抓放] {successful}/{args_cli.auto_attempts} (try {attempt}) "
                    f"slot={controller.slot} {outcome}{retry_msg}{offset_msg}",
                    flush=True,
                )
                if outcome == "interrupted":
                    break
    finally:
        if recorder is not None:
            recorder.close()
    print(f"[自动抓放] 成功 {successful}/{attempt}", flush=True)
    if recorded_offsets:
        q_pp = sum(1 for dx, dy, _ in recorded_offsets if dx >= 0 and dy >= 0)
        q_pm = sum(1 for dx, dy, _ in recorded_offsets if dx >= 0 and dy < 0)
        q_mp = sum(1 for dx, dy, _ in recorded_offsets if dx < 0 and dy >= 0)
        q_mm = sum(1 for dx, dy, _ in recorded_offsets if dx < 0 and dy < 0)
        hotspot = sum(1 for dx, dy, _ in recorded_offsets if dx > 0.010 and abs(dy) < 0.005)
        print(
            f"[自动抓放] 分布校验：四象限(+X+Y/+X-Y/-X+Y/-X-Y)={q_pp}/{q_pm}/{q_mp}/{q_mm}，"
            f"+X边缘热点(dx>10mm,|dy|<5mm)={hotspot}条",
            flush=True,
        )


def main() -> None:
    env = build_env()
    if args_cli.auto_attempts:
        try:
            record_automatically(env)
        finally:
            env.close()
        return
    with torch.inference_mode():
        env.reset()
    configure_viewport_to_camera(env, "front", 640, 480)
    teleop = None
    recorder: HDF5TeleopRecorder | None = None
    pending_reset: str | None = None
    interrupted = False
    was_started = False
    finished_episodes: list[dict[str, Any]] = []
    control_steps = 0

    def request_reset(outcome: str) -> None:
        nonlocal pending_reset
        pending_reset = outcome

    def handle_sigint(_signum, _frame) -> None:
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, handle_sigint)
    try:
        with torch.inference_mode():
            observations, _ = env.reset()

        robot_joint_names = list(env.scene["robot"].joint_names)
        if robot_joint_names != list(SO101_JOINT_NAMES):
            raise ValueError(
                f"机器人关节顺序与 SO101_JOINT_NAMES 不一致：env={robot_joint_names} vs expected={SO101_JOINT_NAMES}"
            )

        teleop = create_teleop_device(env, args_cli)
        teleop.add_callback("R", lambda: request_reset("failure"))
        teleop.add_callback("N", lambda: request_reset("success"))
        teleop.display_controls()

        camera_keys = [key for key in ("front", "wrist", "overview") if key in env.scene.keys()]
        training_camera_keys = [key for key in camera_keys if key in ("front", "wrist")]
        visualization_camera_keys = [key for key in camera_keys if key not in training_camera_keys]

        control_hz = 1.0 / env.step_dt
        record_interval_steps = max(1, round(control_hz / args_cli.record_fps))
        effective_record_fps = round(control_hz / record_interval_steps)

        recorder = HDF5TeleopRecorder(
            args_cli.output,
            task=args_cli.task,
            task_description=args_cli.task_description,
            fps=effective_record_fps,
            joint_names=robot_joint_names,
            camera_keys=camera_keys,
            training_camera_keys=training_camera_keys,
            visualization_camera_keys=visualization_camera_keys,
            action_dim=int(env.action_manager.total_action_dim),
            teleop_device=args_cli.teleop_device,
            append=args_cli.append,
            overwrite=args_cli.overwrite,
            compression=args_cli.compression,
            chunk_size=args_cli.chunk_size,
            min_frames=args_cli.min_frames,
        )
        print(
            f"[录制] 已就绪：output={args_cli.output} device={args_cli.teleop_device} "
            f"cameras={camera_keys} training_cameras={training_camera_keys} "
            f"控制={control_hz:.1f}Hz 录制={effective_record_fps}Hz(每 {record_interval_steps} 物理步采 1 帧) "
            f"prompt={args_cli.task_description!r}",
            flush=True,
        )

        def snapshot_container_poses() -> dict[str, list[float]]:
            poses: dict[str, list[float]] = {}
            for name in ("red_bowl", "blue_bowl", "white_bowl", "green_bowl", "plate", "bowl"):
                cfg = getattr(env.scene.cfg, name, None)
                if cfg is not None and hasattr(cfg, "init_state"):
                    poses[name] = [float(v) for v in (*cfg.init_state.pos, *cfg.init_state.rot)]
            return poses

        rate_limiter = RateLimiter(simulation_app, control_hz)
        episode_control_steps = 0
        while simulation_app.is_running() and not interrupted:
            render_during_wait = False
            with torch.inference_mode():
                action = teleop.advance()
                if teleop.started and not was_started and not recorder.is_recording:
                    episode_index = recorder.begin_episode(
                        env.scene.get_state(is_relative=True),
                        container_poses=snapshot_container_poses(),
                    )
                    episode_control_steps = 0
                    print(f"[录制] 开始 episode {episode_index}", flush=True)
                was_started = teleop.started

                if pending_reset is not None or isinstance(action, dict):
                    outcome = pending_reset or "failure"
                    if recorder.is_recording:
                        if outcome == "success" and recorder.episode_frames >= recorder.min_frames:
                            summary = recorder.finish_episode(success=True, outcome=outcome)
                            finished_episodes.append(summary)
                            print(
                                f"[录制] 已保存 episode {summary['episode_index']}（{summary['num_samples']} 帧）",
                                flush=True,
                            )
                        else:
                            reason = "too_few_frames" if outcome == "success" else outcome
                            discarded = recorder.discard_episode(reason=reason)
                            print(
                                f"[录制] 已丢弃 episode {discarded['episode_index']}（{discarded['num_samples']} 帧，reason={reason}）",
                                flush=True,
                            )
                    observations, _ = env.reset()
                    teleop.reset()
                    episode_control_steps = 0
                    pending_reset = None
                    render_during_wait = True
                elif action is None:
                    env.sim.render()
                    render_during_wait = True
                else:
                    # 严格记录 (o_t, a_t)：先按录制频率采当前步前观测与本步动作，再推进仿真到 o_{t+1}。
                    if recorder.is_recording:
                        if episode_control_steps % record_interval_steps == 0:
                            recorder.append_frame(
                                policy_observation=observations["policy"],
                                action=action,
                                env=env,
                            )
                            if recorder.episode_frames == 1 or recorder.episode_frames % 30 == 0:
                                print(
                                    f"[录制] episode={recorder.episode_index} frame={recorder.episode_frames}",
                                    flush=True,
                                )
                        episode_control_steps += 1
                    observations, _, _, _, _ = env.step(action)
                    control_steps += 1

            rate_limiter.sleep(env, render_during_wait=render_during_wait)

        if recorder.is_recording:
            discarded = recorder.discard_episode(reason="interrupted")
            print(f"[录制] 已丢弃未完成 episode {discarded['episode_index']}", flush=True)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if teleop is not None:
            teleop.disconnect()
        if recorder is not None:
            if recorder.is_recording:
                recorder.discard_episode(reason="aborted")
            recorder.close()
        env.close()

    print(
        f"[录制] 已停止：output={args_cli.output} episodes={len(finished_episodes)} steps={control_steps}",
        flush=True,
    )


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        exit_code = 1
        print(traceback.format_exc(), flush=True)
    finally:
        simulation_app.close()
    raise SystemExit(exit_code)
