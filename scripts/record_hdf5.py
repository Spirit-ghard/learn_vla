#!/usr/bin/env python3
"""将 SO101 IsaacLab 遥操作示教录制为 HDF5 数据集。"""

from __future__ import annotations

import argparse
import json
import signal
import time
import traceback
from pathlib import Path
from typing import Any

from isaac_runtime import ensure_isaac_runtime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets/hdf5/lwh_so101_table.hdf5"

ensure_isaac_runtime()

from isaaclab.app import AppLauncher  # noqa: E402
from sim_helpers import (  # noqa: E402
    RateLimiter,
    add_teleop_args,
    configure_sim_env_cfg,
    create_teleop_device,
    resolve_task_name,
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
        "--prompt",
        "--task_description",
        dest="task_description",
        default=None,
        help="写入每条 episode 的自然语言任务指令（供 SmolVLA 训练使用，例如：\"Pick up the banana and place it in the red bowl.\"）。",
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
    if args.headless:
        parser.error("HDF5 录制需要 GUI 窗口，请不要传入 --headless。")
    if args.overwrite and args.append:
        parser.error("--overwrite 和 --append 不能同时使用。")

    task_alias = args.task.strip().lower()
    args.task = resolve_task_name(args.task)
    if args.task_description is not None:
        args.task_description = args.task_description.strip() or None
    if args.task_description is None and args.task == "Lwh-SO101-Table-v0":
        args.task_description = "Move the rod into the placement tray."
    if args.output is None:
        args.output = (
            PROJECT_ROOT / "datasets/hdf5/lwh_so101_fruits.hdf5"
            if task_alias == "fruits" or args.task == "Lwh-SO101-Fruits-v0"
            else DEFAULT_OUTPUT
        )
    args.requested_output = args.output.expanduser().resolve()
    args.output = (
        args.requested_output
        if (args.overwrite or args.append)
        else next_available_output_path(args.requested_output)
    )
    args.enable_cameras = True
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
    """在线 HDF5 episode 写入器。"""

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

        self._episode_group: h5py.Group | None = None
        self._episode_index: int | None = None
        self._episode_frames = 0
        self._episode_started_at = 0.0

        self._write_metadata()
        self._next_episode_index = int(self._data_group.attrs.get("total", 0))

    @property
    def is_recording(self) -> bool:
        return self._episode_group is not None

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

    def begin_episode(
        self,
        initial_state: dict[str, Any],
        *,
        container_poses: dict[str, list[float]] | None = None,
    ) -> int:
        episode_index = self._next_episode_index
        group = self._data_group.create_group(f"demo_{episode_index}")
        self._episodes_group[f"{episode_index:06d}"] = group

        group.attrs["episode_index"] = int(episode_index)
        group.attrs["task"] = self.task
        if self.task_description:
            group.attrs["task_description"] = self.task_description
        if container_poses:
            group.attrs["container_poses"] = json.dumps(container_poses, ensure_ascii=False)
        group.attrs["teleop_device"] = self.teleop_device
        group.attrs["success"] = False
        group.attrs["valid"] = False
        group.attrs["num_samples"] = 0
        group.attrs["started_unix_ns"] = int(time.time_ns())
        group.attrs["camera_keys"] = json.dumps(self.camera_keys, ensure_ascii=False)
        group.attrs["training_camera_keys"] = json.dumps(self.training_camera_keys, ensure_ascii=False)
        group.attrs["visualization_camera_keys"] = json.dumps(self.visualization_camera_keys, ensure_ascii=False)
        group.attrs["joint_names"] = json.dumps(self.joint_names, ensure_ascii=False)
        self._write_static_nested(group.require_group("initial_state"), initial_state)

        self._episode_group = group
        self._episode_index = episode_index
        self._episode_frames = 0
        self._episode_started_at = time.perf_counter()
        self._file.flush()
        return episode_index

    def append_frame(self, *, policy_observation: dict[str, torch.Tensor], action: torch.Tensor, env) -> None:
        action_array = to_numpy(action, squeeze_env=True).astype(np.float32, copy=False)
        state_array = to_numpy(policy_observation["joint_pos"], squeeze_env=True).astype(np.float32, copy=False)

        frame: dict[str, Any] = {
            "observation/state": state_array,
            "action": action_array,
            "timestamp": np.float64(time.perf_counter() - self._episode_started_at),
            "frame_index": np.int64(self._episode_frames),
            "episode_index": np.int64(self._episode_index),
            "task": self.task,
        }

        for term_name in ("joint_vel", "joint_pos_rel", "joint_vel_rel", "actions", "joint_pos_target", "ee_frame_state"):
            if term_name in policy_observation:
                frame[f"observation/{term_name}"] = to_numpy(
                    policy_observation[term_name], squeeze_env=True
                ).astype(np.float32, copy=False)

        for camera_key in self.camera_keys:
            frame[f"observation/images/{camera_key}"] = to_rgb_uint8(policy_observation[camera_key])

        robot = env.scene["robot"]
        frame["observation/env_state/robot_joint_position"] = to_numpy(
            robot.data.joint_pos, squeeze_env=True
        ).astype(np.float32, copy=False)
        frame["observation/env_state/robot_joint_velocity"] = to_numpy(
            robot.data.joint_vel, squeeze_env=True
        ).astype(np.float32, copy=False)

        for object_key, obj in env.scene.rigid_objects.items():
            frame[f"observation/env_state/{object_key}_root_pose"] = to_numpy(
                obj.data.root_state_w[:, :7], squeeze_env=True
            ).astype(np.float32, copy=False)
            frame[f"observation/env_state/{object_key}_root_velocity"] = to_numpy(
                obj.data.root_state_w[:, 7:], squeeze_env=True
            ).astype(np.float32, copy=False)

        for key, value in frame.items():
            self._append_dataset(key, value)
        self._episode_frames += 1

    def finish_episode(self, *, success: bool, outcome: str) -> dict[str, Any]:
        group = self._episode_group
        episode_index = self._episode_index
        valid = self._episode_frames >= self.min_frames

        group.attrs["success"] = bool(success)
        group.attrs["valid"] = bool(valid)
        group.attrs["outcome"] = outcome
        group.attrs["num_samples"] = int(self._episode_frames)
        group.attrs["ended_unix_ns"] = int(time.time_ns())
        group.attrs["duration_s"] = float(time.perf_counter() - self._episode_started_at)
        self._data_group.attrs["total"] = int(max(int(self._data_group.attrs.get("total", 0)), episode_index + 1))

        summary = {
            "episode_index": episode_index,
            "success": bool(success),
            "valid": bool(valid),
            "outcome": outcome,
            "num_samples": self._episode_frames,
        }
        self._episode_group = None
        self._episode_index = None
        self._episode_frames = 0
        self._next_episode_index = episode_index + 1
        self._file.flush()
        return summary

    def discard_episode(self, *, reason: str) -> dict[str, Any]:
        """废弃失败、中断或帧数不足的 episode。"""
        episode_index = self._episode_index
        frame_count = self._episode_frames
        self._episode_group = None
        self._episode_index = None
        self._episode_frames = 0

        link_name = f"{episode_index:06d}"
        demo_name = f"demo_{episode_index}"
        if link_name in self._episodes_group:
            del self._episodes_group[link_name]
        if demo_name in self._data_group:
            del self._data_group[demo_name]
        self._file.flush()
        return {"episode_index": episode_index, "num_samples": frame_count, "reason": reason}

    def close(self) -> None:
        remove_empty = (not self.append) and len(self._data_group.keys()) == 0
        self._file.flush()
        self._file.close()
        if remove_empty:
            self.path.unlink(missing_ok=True)

    def _append_dataset(self, path: str, value: Any) -> None:
        parts = path.split("/")
        parent = self._episode_group
        for part in parts[:-1]:
            parent = parent.require_group(part)
        name = parts[-1]

        if isinstance(value, str):
            if name not in parent:
                parent.create_dataset(
                    name,
                    shape=(0,),
                    maxshape=(None,),
                    chunks=(self.chunk_size,),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )
            dataset = parent[name]
            dataset.resize((dataset.shape[0] + 1,))
            dataset[-1] = value
            return

        array = to_numpy(value)
        if array.ndim > 0:
            array = np.ascontiguousarray(array)

        if name not in parent:
            frame_chunk = max(1, min(self.chunk_size, max(1, 4_000_000 // max(int(array.nbytes), 1))))
            compression = self.compression if array.nbytes >= 1024 else None
            parent.create_dataset(
                name,
                shape=(0, *array.shape),
                maxshape=(None, *array.shape),
                chunks=(frame_chunk, *array.shape),
                dtype=array.dtype,
                compression=compression,
            )

        dataset = parent[name]
        dataset.resize((dataset.shape[0] + 1, *dataset.shape[1:]))
        dataset[-1] = array

    def _write_static_nested(self, group: h5py.Group, value: dict[str, Any]) -> None:
        for key, nested in value.items():
            key = str(key)
            if isinstance(nested, dict):
                self._write_static_nested(group.require_group(key), nested)
            else:
                array = to_numpy(nested)
                compression = self.compression if array.size >= 256 else None
                group.create_dataset(key, data=array, compression=compression)


def main() -> None:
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
    )

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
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
        env.reset()
        teleop = create_teleop_device(env, args_cli)
        teleop.add_callback("R", lambda: request_reset("failure"))
        teleop.add_callback("N", lambda: request_reset("success"))
        teleop.display_controls()

        camera_keys = [key for key in ("front", "wrist", "overview") if key in env.scene.keys()]
        training_camera_keys = [key for key in camera_keys if key in ("front", "wrist")]
        visualization_camera_keys = [key for key in camera_keys if key not in training_camera_keys]

        recorder = HDF5TeleopRecorder(
            args_cli.output,
            task=args_cli.task,
            task_description=args_cli.task_description,
            fps=30,
            joint_names=list(env.scene["robot"].joint_names),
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
            f"prompt={args_cli.task_description!r}",
            flush=True,
        )
        if not args_cli.task_description:
            print(
                "[警告] 未传入 --prompt / --task_description！若用于 SmolVLA 多任务训练，请传具体英文指令，"
                "例如：--prompt \"Pick up the banana and place it in the red bowl.\"",
                flush=True,
            )

        def snapshot_container_poses() -> dict[str, list[float]]:
            poses: dict[str, list[float]] = {}
            for name in ("red_bowl", "blue_bowl", "white_bowl", "green_bowl", "plate", "bowl"):
                cfg = getattr(env.scene.cfg, name, None)
                if cfg is not None and hasattr(cfg, "init_state"):
                    poses[name] = [float(v) for v in (*cfg.init_state.pos, *cfg.init_state.rot)]
            return poses

        rate_limiter = RateLimiter(simulation_app, 60.0)
        while simulation_app.is_running() and not interrupted:
            render_during_wait = False
            with torch.inference_mode():
                action = teleop.advance()
                if teleop.started and not was_started and not recorder.is_recording:
                    episode_index = recorder.begin_episode(
                        env.scene.get_state(is_relative=True),
                        container_poses=snapshot_container_poses(),
                    )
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
                    env.reset()
                    teleop.reset()
                    pending_reset = None
                    render_during_wait = True
                elif action is None:
                    env.sim.render()
                    render_during_wait = True
                else:
                    observations, _, _, _, _ = env.step(action)
                    # 按 B 之前仍让仿真跟随真实 Leader，但这些同步帧不写入 episode。
                    if recorder.is_recording:
                        recorder.append_frame(policy_observation=observations["policy"], action=action, env=env)
                        control_steps += 1
                        if recorder.episode_frames == 1 or recorder.episode_frames % 60 == 0:
                            print(
                                f"[录制] episode={recorder.episode_index} frame={recorder.episode_frames}",
                                flush=True,
                            )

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
