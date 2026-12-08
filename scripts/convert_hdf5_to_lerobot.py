#!/usr/bin/env python3
"""将 scripts/record_hdf5.py 录制的单个或多个 HDF5 数据合并转换为 LeRobotDataset v3。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_TABLE_TASK_DESCRIPTION = "Move the rod into the placement tray."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将一个或多个 HDF5 录制文件转换为 LeRobotDataset v3（请在 LeRobot 环境中运行）。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=None,
        help="[必填] 输入 HDF5 文件（可传多个文件合并为同一个多任务数据集，如 --input a.hdf5 b.hdf5）。",
    )
    parser.add_argument("--repo_id", default="lwh/so101_fruits", help="LeRobot 数据集 repo_id。")
    parser.add_argument("--output_dir", type=Path, default=None, help="输出目录，不填则使用 LeRobot 默认缓存目录。")
    parser.add_argument("--fps", type=int, default=None, help="目标帧率，默认读取 HDF5 metadata。")
    parser.add_argument("--robot_type", default=None, help="robot_type，默认读取 HDF5 metadata。")
    parser.add_argument(
        "--task_description",
        "--prompt",
        dest="task_description",
        default=None,
        help="可选：显式覆盖所有 episode 的语言指令；不填则自动读取每个 episode 录制时保存的 task_description。",
    )
    parser.add_argument(
        "--camera_keys",
        default=None,
        help="逗号分隔的相机列表，默认读取 training_camera_keys（通常为 front,wrist，不含 overview）。",
    )
    parser.add_argument("--episodes", default="successful", choices=["successful", "all"], help="默认只转换成功的 episode。")
    parser.add_argument("--include_invalid", action="store_true", help="包含标记为 invalid 的 episode。")
    parser.add_argument("--skip_first_frames", type=int, default=5, help="每个 episode 开头跳过的帧数。")
    parser.add_argument("--action_key", default="action", help="作为 LeRobot action 的 HDF5 数据集路径。")
    parser.add_argument("--image_format", default="video", choices=["video", "image"], help="图像保存格式（默认 video 省空间）。")
    parser.add_argument("--image_writer_threads", type=int, default=4, help="图像写入线程数。")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 --output_dir。")
    parser.add_argument("--dry_run", action="store_true", help="仅检查 HDF5 结构、每条指令统计与 features，不执行转换。")

    args = parser.parse_args()
    if not args.input:
        hdf5_dir = Path(__file__).resolve().parents[1] / "datasets/hdf5"
        existing = sorted(p.name for p in hdf5_dir.glob("*.hdf5")) if hdf5_dir.is_dir() else []
        existing_hint = (
            "\n当前 datasets/hdf5/ 中可用的 HDF5 文件：\n  - " + "\n  - ".join(existing[:10])
            if existing
            else ""
        )
        parser.error(
            "缺少必填参数 --input（至少传入一个 HDF5 文件，可传多个合并转换）。\n"
            "示例：--input datasets/hdf5/lwh_so101_fruits.hdf5"
            f"{existing_hint}"
        )
    args.input = [path.expanduser().resolve() for path in args.input]
    if args.output_dir is not None:
        args.output_dir = args.output_dir.expanduser().resolve()
    if args.task_description is not None:
        args.task_description = args.task_description.strip() or None
    return args


def _decode_attr(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    return str(value).strip()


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


def resolve_episode_task_description(
    h5_path: Path,
    h5_file: h5py.File,
    episode_name: str,
    group: h5py.Group,
    cli_override: str | None,
) -> str:
    """解析单条 episode 的自然语言指令（优先级：CLI 覆盖 > episode 属性 > 文件 metadata > 旧单杆默认值）。"""
    if cli_override:
        return cli_override
    if prompt := _decode_attr(group.attrs.get("task_description")):
        return prompt
    if "metadata" in h5_file:
        if prompt := _decode_attr(h5_file["metadata"].attrs.get("task_description")):
            return prompt
    gym_task = _decode_attr(group.attrs.get("task")) or (
        _decode_attr(h5_file["metadata"].attrs.get("task")) if "metadata" in h5_file else ""
    )
    if gym_task == "Lwh-SO101-Table-v0":
        return DEFAULT_TABLE_TASK_DESCRIPTION
    raise ValueError(
        f"文件 {h5_path.name} 的 {episode_name} 缺少 task_description 语言指令！"
        "请在录制时传入 --prompt，或在转换单文件时显式传入 --task_description。"
    )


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
    features: dict[str, dict[str, Any]] | None = None
    camera_keys: list[str] | None = None
    fps: int | None = None
    robot_type: str | None = None
    episode_summaries: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()

    for h5_path in args.input:
        if not h5_path.exists():
            raise FileNotFoundError(f"输入 HDF5 不存在：{h5_path}")
        with h5py.File(h5_path, "r") as h5_file:
            groups = selected_episode_groups(h5_file, args)
            if not groups:
                continue

            _, first_episode = groups[0]
            idx = args.skip_first_frames
            state_sample = np.asarray(first_episode["observation/state"][idx], dtype=np.float32)
            action_sample = np.asarray(first_episode[args.action_key][idx], dtype=np.float32)
            file_camera_keys = read_camera_keys(h5_file, args, first_episode)
            camera_samples = {
                key: np.asarray(first_episode[f"observation/images/{key}"][idx]) for key in file_camera_keys
            }
            joint_names = read_metadata_list(h5_file, "joint_names")
            meta_attrs = h5_file["metadata"].attrs if "metadata" in h5_file else {}
            file_fps = args.fps or int(meta_attrs.get("fps", 30))
            file_robot_type = args.robot_type or str(meta_attrs.get("robot_type", "so101_follower"))

            file_features = build_features(
                state_sample=state_sample,
                action_sample=action_sample,
                camera_samples=camera_samples,
                joint_names=joint_names,
                use_videos=(args.image_format == "video"),
            )

            if features is None:
                features = file_features
                camera_keys = file_camera_keys
                fps = file_fps
                robot_type = file_robot_type
            else:
                if file_camera_keys != camera_keys:
                    raise ValueError(f"相机列表不一致：{h5_path.name} 为 {file_camera_keys}，期望 {camera_keys}")
                if file_features != features:
                    raise ValueError(f"数据结构不一致：{h5_path.name} 的 features 与首个文件不匹配")
                if file_fps != fps:
                    raise ValueError(f"帧率不一致：{h5_path.name} 为 {file_fps}，期望 {fps}")

            for name, group in groups:
                prompt = resolve_episode_task_description(h5_path, h5_file, name, group, args.task_description)
                num_samples = int(group.attrs.get("num_samples", group["action"].shape[0]))
                task_counts[prompt] += 1
                episode_summaries.append(
                    {
                        "source_file": h5_path.name,
                        "name": name,
                        "task_description": prompt,
                        "success": bool(group.attrs.get("success", False)),
                        "valid": bool(group.attrs.get("valid", True)),
                        "num_samples": num_samples,
                        "converted_frames": num_samples - args.skip_first_frames,
                    }
                )

    if features is None or not episode_summaries:
        raise ValueError("没有符合条件的 episode 可供转换。")

    return {
        "inputs": [str(path) for path in args.input],
        "repo_id": args.repo_id,
        "output_dir": str(args.output_dir) if args.output_dir is not None else None,
        "fps": fps,
        "robot_type": robot_type,
        "camera_keys": camera_keys,
        "action_key": args.action_key,
        "skip_first_frames": args.skip_first_frames,
        "image_format": args.image_format,
        "total_episodes": len(episode_summaries),
        "task_counts": dict(task_counts),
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
        for h5_path in args.input:
            with h5py.File(h5_path, "r") as h5_file:
                for name, group in selected_episode_groups(h5_file, args):
                    prompt = resolve_episode_task_description(h5_path, h5_file, name, group, args.task_description)
                    num_samples = int(group.attrs.get("num_samples", group["action"].shape[0]))
                    action_dataset = group[args.action_key]
                    for i in range(args.skip_first_frames, num_samples):
                        frame = {
                            "observation.state": np.asarray(group["observation/state"][i], dtype=np.float32),
                            "action": np.asarray(action_dataset[i], dtype=np.float32),
                            "task": prompt,
                        }
                        for camera_key in info["camera_keys"]:
                            frame[f"observation.images.{camera_key}"] = np.asarray(
                                group[f"observation/images/{camera_key}"][i]
                            )
                        dataset.add_frame(frame)
                        converted_frames += 1
                    dataset.save_episode()
                    converted_episodes += 1
                    print(
                        f"[转换] 已保存 {h5_path.name}:{name}（{num_samples - args.skip_first_frames} 帧 | task={prompt!r}）",
                        flush=True,
                    )
    finally:
        dataset.finalize()

    return {
        "status": "converted",
        "repo_id": args.repo_id,
        "root": str(dataset.root),
        "episodes": converted_episodes,
        "frames": converted_frames,
        "task_counts": info["task_counts"],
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
