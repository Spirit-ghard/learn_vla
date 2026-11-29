#!/usr/bin/env python3
"""将 scripts/record_hdf5.py 录制的 HDF5 数据转换为 LeRobotDataset v3。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_TASK_DESCRIPTION = "Move the rod into the placement tray."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将 HDF5 录制数据转换为 LeRobotDataset v3（请在 LeRobot 环境中运行）。"
    )
    parser.add_argument("--input", type=Path, required=True, help="输入 HDF5 文件。")
    parser.add_argument("--repo_id", default="lwh/so101_table", help="LeRobot 数据集 repo_id。")
    parser.add_argument("--output_dir", type=Path, default=None, help="输出目录，不填则使用 LeRobot 默认缓存目录。")
    parser.add_argument("--fps", type=int, default=None, help="目标帧率，默认读取 HDF5 metadata。")
    parser.add_argument("--robot_type", default=None, help="robot_type，默认读取 HDF5 metadata。")
    parser.add_argument("--task_description", default=DEFAULT_TASK_DESCRIPTION, help="写入帧中的任务描述文本。")
    parser.add_argument(
        "--camera_keys",
        default=None,
        help="逗号分隔的相机列表，默认读取 training_camera_keys（通常为 front,wrist，不含 overview）。",
    )
    parser.add_argument("--episodes", default="successful", choices=["successful", "all"], help="默认只转换成功的 episode。")
    parser.add_argument("--include_invalid", action="store_true", help="包含标记为 invalid 的 episode。")
    parser.add_argument("--skip_first_frames", type=int, default=5, help="每个 episode 开头跳过的帧数。")
    parser.add_argument("--action_key", default="action", help="作为 LeRobot action 的 HDF5 数据集路径。")
    parser.add_argument("--image_format", default="image", choices=["video", "image"], help="图像保存格式。")
    parser.add_argument("--image_writer_threads", type=int, default=4, help="图像写入线程数。")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 --output_dir。")
    parser.add_argument("--dry_run", action="store_true", help="仅检查 HDF5 结构并打印 features，不执行转换。")

    args = parser.parse_args()
    args.input = args.input.expanduser().resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.expanduser().resolve()
    return args


def read_metadata_list(h5_file: h5py.File, key: str) -> list[str]:
    metadata = h5_file.get("metadata")
    if metadata is None:
        return []
    if key in metadata:
        return [str(v) for v in metadata[key].asstr()[:].tolist()]
    if key in metadata.attrs:
        raw = metadata.attrs[key]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return [str(v) for v in json.loads(raw)]
    return []


def episode_sort_key(name: str) -> int:
    return int(name.rsplit("_", 1)[-1]) if name.startswith("demo_") else int(name)


def selected_episode_groups(h5_file: h5py.File, args: argparse.Namespace) -> list[tuple[str, h5py.Group]]:
    root = h5_file["data"] if "data" in h5_file else h5_file["episodes"]
    selected: list[tuple[str, h5py.Group]] = []
    for name in sorted(root.keys(), key=episode_sort_key):
        group = root[name]
        if args.episodes == "successful" and not bool(group.attrs.get("success", False)):
            continue
        if not args.include_invalid and not bool(group.attrs.get("valid", True)):
            continue
        num_samples = int(group.attrs.get("num_samples", group["action"].shape[0]))
        if num_samples <= args.skip_first_frames:
            continue
        selected.append((name, group))
    return selected


def read_camera_keys(h5_file: h5py.File, args: argparse.Namespace, first_episode: h5py.Group) -> list[str]:
    if args.camera_keys:
        return [key.strip() for key in args.camera_keys.split(",") if key.strip()]
    if training_keys := read_metadata_list(h5_file, "training_camera_keys"):
        return training_keys
    keys = read_metadata_list(h5_file, "camera_keys") or (
        sorted(first_episode["observation/images"].keys()) if "observation/images" in first_episode else []
    )
    policy_keys = [key for key in keys if key in ("front", "wrist")]
    return policy_keys or keys


def build_features(
    *,
    state_sample: np.ndarray,
    action_sample: np.ndarray,
    camera_samples: dict[str, np.ndarray],
    joint_names: list[str],
    use_videos: bool,
) -> dict[str, dict[str, Any]]:
    state_shape = tuple(state_sample.shape)
    action_shape = tuple(action_sample.shape)
    state_names = joint_names if len(joint_names) == state_shape[0] else [f"state_{i}" for i in range(state_shape[0])]
    action_names = joint_names if len(joint_names) == action_shape[0] else [f"action_{i}" for i in range(action_shape[0])]

    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": state_shape, "names": state_names},
        "action": {"dtype": "float32", "shape": action_shape, "names": action_names},
    }
    for camera_key, image in camera_samples.items():
        features[f"observation.images.{camera_key}"] = {
            "dtype": "video" if use_videos else "image",
            "shape": tuple(image.shape),
            "names": ["height", "width", "channels"],
        }
    return features


def inspect_hdf5(args: argparse.Namespace) -> dict[str, Any]:
    with h5py.File(args.input, "r") as h5_file:
        groups = selected_episode_groups(h5_file, args)
        if not groups:
            raise ValueError("没有符合条件的 episode 可供转换。")

        first_name, first_episode = groups[0]
        idx = args.skip_first_frames
        state_sample = np.asarray(first_episode["observation/state"][idx], dtype=np.float32)
        action_sample = np.asarray(first_episode[args.action_key][idx], dtype=np.float32)
        camera_keys = read_camera_keys(h5_file, args, first_episode)
        camera_samples = {
            key: np.asarray(first_episode[f"observation/images/{key}"][idx]) for key in camera_keys
        }
        joint_names = read_metadata_list(h5_file, "joint_names")

        meta_attrs = h5_file["metadata"].attrs if "metadata" in h5_file else {}
        fps = args.fps or int(meta_attrs.get("fps", 30))
        robot_type = args.robot_type or str(meta_attrs.get("robot_type", "so101_follower"))

        features = build_features(
            state_sample=state_sample,
            action_sample=action_sample,
            camera_samples=camera_samples,
            joint_names=joint_names,
            use_videos=(args.image_format == "video"),
        )
        episode_summaries = [
            {
                "name": name,
                "success": bool(group.attrs.get("success", False)),
                "valid": bool(group.attrs.get("valid", True)),
                "num_samples": int(group.attrs.get("num_samples", group["action"].shape[0])),
                "converted_frames": int(group.attrs.get("num_samples", group["action"].shape[0]))
                - args.skip_first_frames,
            }
            for name, group in groups
        ]
        return {
            "input": str(args.input),
            "first_episode": first_name,
            "repo_id": args.repo_id,
            "output_dir": str(args.output_dir) if args.output_dir is not None else None,
            "fps": fps,
            "robot_type": robot_type,
            "task_description": args.task_description,
            "camera_keys": camera_keys,
            "action_key": args.action_key,
            "skip_first_frames": args.skip_first_frames,
            "image_format": args.image_format,
            "features": features,
            "episodes": episode_summaries,
        }


def convert(args: argparse.Namespace, info: dict[str, Any]) -> dict[str, Any]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if args.output_dir is not None and args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"输出目录已存在：{args.output_dir}（如需覆盖请加 --overwrite）。")
        shutil.rmtree(args.output_dir)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(info["fps"]),
        features=info["features"],
        root=args.output_dir,
        robot_type=str(info["robot_type"]),
        use_videos=(args.image_format == "video"),
        image_writer_threads=args.image_writer_threads,
    )

    converted_episodes = 0
    converted_frames = 0
    try:
        with h5py.File(args.input, "r") as h5_file:
            for name, group in selected_episode_groups(h5_file, args):
                num_samples = int(group.attrs.get("num_samples", group["action"].shape[0]))
                action_dataset = group[args.action_key]
                for i in range(args.skip_first_frames, num_samples):
                    frame = {
                        "observation.state": np.asarray(group["observation/state"][i], dtype=np.float32),
                        "action": np.asarray(action_dataset[i], dtype=np.float32),
                        "task": args.task_description,
                    }
                    for camera_key in info["camera_keys"]:
                        frame[f"observation.images.{camera_key}"] = np.asarray(
                            group[f"observation/images/{camera_key}"][i]
                        )
                    dataset.add_frame(frame)
                    converted_frames += 1
                dataset.save_episode()
                converted_episodes += 1
                print(f"[转换] 已保存 {name}（{num_samples - args.skip_first_frames} 帧）", flush=True)
    finally:
        dataset.finalize()

    return {
        "status": "converted",
        "repo_id": args.repo_id,
        "root": str(dataset.root),
        "episodes": converted_episodes,
        "frames": converted_frames,
        "features": info["features"],
    }


def main() -> None:
    args = parse_args()
    info = inspect_hdf5(args)
    if args.dry_run:
        print(json.dumps({"status": "dry_run", **info}, indent=2, ensure_ascii=False), flush=True)
        return
    result = convert(args, info)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
