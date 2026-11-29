#!/usr/bin/env python3
"""查看、导入或标定 SO101 Leader/Follower 机械臂（兼容 LeRobot 标定格式）。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEROBOT_CACHE_ROOT = Path.home() / ".cache/huggingface/lerobot/calibration"
SO101_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def default_output(arm: str) -> Path:
    return PROJECT_ROOT / f"configs/so101_{arm}_calibration.json"


def default_id(arm: str) -> str:
    return f"so101_{arm}"


def lerobot_cache_path(arm: str, calibration_id: str | None) -> Path:
    subdir = "teleoperators/so_leader" if arm == "leader" else "robots/so_follower"
    return LEROBOT_CACHE_ROOT / subdir / f"{calibration_id or default_id(arm)}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 LeRobot 官方标定流程的 SO101 标定工具。")
    parser.add_argument("--arm", choices=["leader", "follower"], default="leader", help="要操作的机械臂。")
    parser.add_argument("--port", default="/dev/ttyACM0", help="标定时使用的串口。")
    parser.add_argument("--id", default=None, help="LeRobot 标定 ID，默认为 so101_leader 或 so101_follower。")
    parser.add_argument("--output", type=Path, default=None, help="项目内标定 JSON 保存路径。")
    parser.add_argument("--calibration", default=None, help="显式指定要查看的标定文件路径。")
    parser.add_argument("--inspect", action="store_true", help="查看当前解析到的标定文件与内容。")
    parser.add_argument("--calibrate", action="store_true", help="运行 LeRobot 标定并保存到 --output。")
    parser.add_argument("--import_from", type=Path, default=None, help="从已有标定 JSON 导入到 --output。")

    args = parser.parse_args()
    args.output = (args.output or default_output(args.arm)).expanduser().resolve()
    if args.import_from is not None:
        args.import_from = args.import_from.expanduser().resolve()
    if not (args.inspect or args.calibrate or args.import_from):
        args.inspect = True
    return args


def load_calibration(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = set(SO101_JOINT_NAMES).difference(data)
    if missing:
        raise ValueError(f"标定文件缺少关节字段：{sorted(missing)}")
    return data


def summarize_calibration(path: Path, data: dict[str, Any], *, arm: str) -> None:
    print(f"[标定] arm={arm} path={path}", flush=True)
    for joint_name in SO101_JOINT_NAMES:
        entry = data[joint_name]
        print(
            f"  {joint_name}: id={entry['id']} drive_mode={entry['drive_mode']} "
            f"homing_offset={entry['homing_offset']} range=[{entry['range_min']}, {entry['range_max']}]",
            flush=True,
        )


def resolve_calibration_path(arm: str, path: str | None, calibration_id: str | None, output: Path) -> Path:
    if path:
        return Path(path).expanduser()
    env_var = f"LWH_SO101_{arm.upper()}_CALIBRATION"
    if env_path := os.environ.get(env_var):
        return Path(env_path).expanduser()
    if output.is_file():
        return output
    return lerobot_cache_path(arm, calibration_id)


def inspect_calibration(args: argparse.Namespace) -> None:
    resolved = resolve_calibration_path(args.arm, args.calibration, args.id, args.output)
    if not resolved.is_file():
        print(f"[标定] 未找到标定文件：{resolved}（请运行 --calibrate 或 --import_from）", flush=True)
        return
    summarize_calibration(resolved, load_calibration(resolved), arm=args.arm)


def import_calibration(source: Path, output: Path, *, arm: str) -> None:
    data = load_calibration(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
    print(f"[标定] 已导入：{source} -> {output}", flush=True)


def run_lerobot_calibration(args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cal_id = args.id or default_id(args.arm)

    if args.arm == "leader":
        from lerobot.teleoperators.so_leader import SO101LeaderConfig
        from lerobot.teleoperators.utils import make_teleoperator_from_config

        device = make_teleoperator_from_config(
            SO101LeaderConfig(port=args.port, id=cal_id, calibration_dir=args.output.parent)
        )
    else:
        from lerobot.robots.so_follower import SO101FollowerConfig
        from lerobot.robots.utils import make_robot_from_config

        device = make_robot_from_config(
            SO101FollowerConfig(port=args.port, id=cal_id, calibration_dir=args.output.parent, cameras={})
        )

    print(f"[标定] 开始标定：arm={args.arm} port={args.port} id={cal_id} output={args.output}", flush=True)
    device.connect(calibrate=False)
    try:
        device.calibrate()
    finally:
        device.disconnect()

    saved = args.output.parent / f"{cal_id}.json"
    if saved != args.output:
        shutil.copy2(saved, args.output)
    summarize_calibration(args.output, load_calibration(args.output), arm=args.arm)


def main() -> None:
    args = parse_args()
    if args.inspect:
        inspect_calibration(args)
    if args.import_from is not None:
        import_calibration(args.import_from, args.output, arm=args.arm)
    if args.calibrate:
        run_lerobot_calibration(args)


if __name__ == "__main__":
    main()
