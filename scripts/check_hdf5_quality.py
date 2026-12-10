#!/usr/bin/env python3
"""自动质检录制好的 HDF5 数据集（只读，不写文件，默认仅在终端打印异常数据）。

检查项目：
1. 文件与结构对齐：fps、关节顺序（SO101_JOINT_NAMES）、各视角与状态/动作帧数完全一致；
2. 时间戳与丢帧：frame_index 连续性、timestamp 单调性、异常卡顿停顿、过短废片；
3. 图像健康度：分辨率/dtype、全黑/全白坏帧、机械臂运动期间的相机画面冻结检测；
4. 关节与动作健康度：NaN/Inf、单步异常大跳变、首尾过长发呆帧；
5. 物理黑匣子验收（若有 env_state 6D 位姿）：目标物体抬升高度、末帧落碗距离、物体异常弹飞速度。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SO101_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
KNOWN_FRUITS = ("orange", "banana", "strawberry", "starfruit", "cube")
KNOWN_CONTAINERS = ("red_bowl", "blue_bowl", "white_bowl", "green_bowl", "plate", "bowl")


def _discover_hdf5_files() -> list[Path]:
    hdf5_dir = PROJECT_ROOT / "datasets" / "hdf5"
    if not hdf5_dir.is_dir():
        return []
    return sorted(hdf5_dir.glob("*.hdf5"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="自动质检 HDF5 录制数据（默认只在终端打印异常 episode，不落盘）。"
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        type=Path,
        default=None,
        help="[必填] 待检测的 HDF5 文件路径或目录（支持一次传多个）。",
    )
    parser.add_argument("--expected_fps", type=int, default=30, help="期望录制帧率（默认 30）。")
    parser.add_argument("--min_frames", type=int, default=30, help="单条 episode 最小帧数阈值（默认 30）。")
    parser.add_argument(
        "--max_action_jump",
        type=float,
        default=0.35,
        help="单步关节动作跳变告警阈值（rad，默认 0.35）。",
    )
    parser.add_argument(
        "--min_lift_m",
        type=float,
        default=0.03,
        help="目标物体最小抬升高度阈值（米，默认 0.03）。",
    )
    parser.add_argument(
        "--bowl_radius_m",
        type=float,
        default=0.06,
        help="末帧目标物体距目标容器中心的水平距离告警阈值（米，默认 0.06）。",
    )
    parser.add_argument(
        "--max_object_speed",
        type=float,
        default=2.5,
        help="物体线速度异常弹飞告警阈值（m/s，默认 2.5）。",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="同时打印正常的 episode（默认只打印异常）。",
    )
    parser.add_argument("paths", nargs="*", type=Path, help="待检测文件，也可使用 --input")
    parser.add_argument("--task", choices=["fruits", "table"], default="fruits")
    parser.add_argument("--expected_init_pos", default="0.026,-1.664,1.492,1.016,-0.041,-0.019",
                        help="按关节顺序的六个逗号分隔弧度值；空字符串跳过场景对齐")
    args = parser.parse_args()
    args.input = (args.input or []) + args.paths
    try:
        args.expected_init_pos = ([float(v) for v in args.expected_init_pos.split(",")]
                                  if args.expected_init_pos and args.task != "table" else None)
    except ValueError:
        parser.error("--expected_init_pos 应为六个逗号分隔数值")
    if args.expected_init_pos is not None and len(args.expected_init_pos) != 6:
        parser.error("--expected_init_pos 必须包含六个关节值")

    if not args.input:
        existing = _discover_hdf5_files()
        hint_lines = ["缺少必填参数 --input（待质检的 HDF5 文件或目录）。"]
        if existing:
            hint_lines.append("当前 datasets/hdf5/ 中已有文件：")
            hint_lines.extend(f"  - {p.relative_to(PROJECT_ROOT)}" for p in existing[:15])
        hint_lines.append("示例：python3 scripts/check_hdf5_quality.py --input datasets/hdf5/demo.hdf5")
        parser.error("\n".join(hint_lines))

    resolved: list[Path] = []
    for raw_path in args.input:
        p = raw_path.expanduser().resolve()
        if p.is_dir():
            resolved.extend(sorted(p.glob("*.hdf5")))
        elif p.is_file():
            resolved.append(p)
        else:
            parser.error(f"路径不存在：{raw_path}")
    if not resolved:
        parser.error("未在指定路径中找到任何 .hdf5 文件。")
    args.files = resolved
    return args


def _decode_json_attr(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _match_target_name(prompt: str, candidates: tuple[str, ...]) -> str | None:
    low = prompt.lower().replace("_", " ")
    for name in candidates:
        readable = name.replace("_", " ")
        if readable in low or name in low:
            return name
    return None


def _check_camera_dataset(
    cam_name: str,
    ds: Any,
    expected_len: int,
    moving_mask: np.ndarray | None,
    fails: list[str],
    warns: list[str],
) -> None:
    if ds.ndim != 4 or ds.shape[0] != expected_len or ds.shape[-1] != 3:
        fails.append(f"相机 {cam_name} 形状异常：{ds.shape}（期望 ({expected_len}, H, W, 3)）")
        return
    if ds.dtype != np.uint8:
        warns.append(f"相机 {cam_name} dtype={ds.dtype}（期望 uint8）")

    # 抽样均值检查黑屏/白屏（逐帧读入内存成本低，单条 episode 一般几百帧）
    imgs = ds[...]
    means = imgs.mean(axis=(1, 2, 3))
    black_idx = np.where(means < 3.0)[0]
    white_idx = np.where(means > 252.0)[0]
    if len(black_idx) > 0:
        fails.append(f"相机 {cam_name} 存在 {len(black_idx)} 帧全黑坏帧（首帧={int(black_idx[0])}）")
    if len(white_idx) > 0:
        warns.append(f"相机 {cam_name} 存在 {len(white_idx)} 帧过曝全白帧（首帧={int(white_idx[0])}）")

    # 冻结帧检测：机械臂明显移动时，相邻两帧图像若完全一致则可能渲染卡死/丢帧
    if expected_len >= 2 and moving_mask is not None and int(moving_mask.sum()) >= 10:
        # 步长采样 1/16 像素先快速判定，避免大分辨率逐像素太慢
        sub = imgs[:, ::4, ::4, :]
        same_as_prev = np.all(sub[1:] == sub[:-1], axis=(1, 2, 3))
        frozen_while_moving = same_as_prev & moving_mask
        frozen_count = int(frozen_while_moving.sum())
        moving_count = int(moving_mask.sum())
        frozen_ratio = frozen_count / max(1, moving_count)

        # 计算最长连续冻结段
        max_run = 0
        cur_run = 0
        for flag in frozen_while_moving:
            if flag:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0

        if max_run >= 5 or frozen_ratio > 0.15:
            warns.append(
                f"相机 {cam_name} 疑似冻结/未刷新：机械臂移动时有 {frozen_count}/{moving_count} 帧({frozen_ratio*100:.1f}%)画面无变化，最长连续 {max_run} 帧"
            )


def check_episode(demo_name: str, grp: Any, args: argparse.Namespace) -> tuple[list[str], list[str]]:
    fails: list[str] = []
    warns: list[str] = []

    # 1. 基础必需数据集
    for req in ("observation/state", "action", "timestamp", "frame_index"):
        if req not in grp:
            fails.append(f"缺少必需数据集 {req}")
    if fails:
        return fails, warns

    state = np.asarray(grp["observation/state"][...], dtype=np.float32)
    action = np.asarray(grp["action"][...], dtype=np.float32)
    ts = np.asarray(grp["timestamp"][...], dtype=np.float64)
    fidx = np.asarray(grp["frame_index"][...], dtype=np.int64)

    n = int(state.shape[0])
    if action.shape[0] != n or ts.shape[0] != n or fidx.shape[0] != n:
        fails.append(
            f"核心序列长度不一致：state={state.shape[0]}, action={action.shape[0]}, timestamp={ts.shape[0]}, frame_index={fidx.shape[0]}"
        )
    if state.ndim != 2 or action.ndim != 2 or state.shape[1] != len(SO101_JOINT_NAMES) or action.shape[1] != len(SO101_JOINT_NAMES):
        fails.append(f"状态/动作维度异常：state={state.shape}, action={action.shape}（期望 N×{len(SO101_JOINT_NAMES)}）")

    if n < args.min_frames:
        warns.append(f"帧数过少：仅 {n} 帧（阈值 {args.min_frames}）")

    # 关节顺序与任务文本校验
    joint_names = _decode_json_attr(grp.attrs.get("joint_names"))
    if joint_names is not None and tuple(joint_names) != SO101_JOINT_NAMES:
        fails.append(f"关节顺序不匹配：{joint_names} != {list(SO101_JOINT_NAMES)}")

    prompt = str(grp.attrs.get("task_description") or grp.attrs.get("task") or "").strip()
    if not prompt:
        warns.append("task_description / task 指令为空")

    # 2. frame_index 与 timestamp 检测
    expected_fidx = np.arange(n, dtype=np.int64)
    if len(fidx) == n and not np.array_equal(fidx, expected_fidx):
        fails.append("frame_index 不连续（存在跳号或重复）")

    if len(ts) >= 2:
        dts = np.diff(ts)
        neg_cnt = int(np.sum(dts < 0.0))
        zero_cnt = int(np.sum(dts == 0.0))
        if neg_cnt > 0:
            fails.append(f"timestamp 出现 {neg_cnt} 处倒退（min_dt={dts.min():.4f}s）")
        if zero_cnt > 0:
            warns.append(f"timestamp 出现 {zero_cnt} 处重复（dt=0）")
        pos_dts = dts[dts > 0]
        if len(pos_dts) > 0:
            med_dt = float(np.median(pos_dts))
            max_dt = float(np.max(pos_dts))
            if max_dt > max(0.5, 4.0 * med_dt):
                worst_idx = int(np.argmax(dts)) + 1
                warns.append(
                    f"录制期间出现明显卡顿：第 {worst_idx} 帧间隔 {max_dt*1000:.0f}ms（中位间隔 {med_dt*1000:.1f}ms）"
                )
            wall_duration = float(ts[-1] - ts[0])
            if wall_duration > 0.2:
                wall_fps = (len(ts) - 1) / wall_duration
                if wall_fps > args.expected_fps * 1.3:
                    warns.append(
                        f"实际挂钟采样率 {wall_fps:.1f}Hz 远高于期望 {args.expected_fps}Hz（疑似未降采样却标成 {args.expected_fps}Hz）"
                    )

    # 3. 关节与动作异常检测
    if not np.all(np.isfinite(state)):
        fails.append("observation/state 包含 NaN 或 Inf")
    if not np.all(np.isfinite(action)):
        fails.append("action 包含 NaN 或 Inf")

    moving_mask: np.ndarray | None = None
    if n >= 2 and state.ndim == 2 and action.ndim == 2 and state.shape[0] == action.shape[0]:
        act_diff = np.abs(np.diff(action, axis=0))
        max_jump = float(np.max(act_diff))
        if max_jump > args.max_action_jump:
            flat_idx = int(np.argmax(act_diff))
            step_idx, joint_idx = divmod(flat_idx, act_diff.shape[1])
            jname = SO101_JOINT_NAMES[joint_idx] if joint_idx < len(SO101_JOINT_NAMES) else f"j{joint_idx}"
            warns.append(
                f"单步动作跳变过大：第 {step_idx + 1} 帧 {jname} 跳变 {max_jump:.3f} rad（阈值 {args.max_action_jump}）"
            )

        state_step = np.max(np.abs(np.diff(state, axis=0)), axis=1)
        moving_mask = state_step > 0.015
        idle_ratio = float(np.mean(state_step < 0.002))
        if idle_ratio > 0.45:
            warns.append(f"静止发呆帧占比过高：{idle_ratio*100:.1f}%（共 {n} 帧）")

    # 4. 多视角图像健康度检测
    images_grp = grp.get("observation/images")
    if images_grp is None or len(images_grp.keys()) == 0:
        fails.append("缺少 observation/images 相机数据")
    else:
        cam_keys = sorted(images_grp.keys())
        for req_cam in ("front", "wrist"):
            if req_cam not in cam_keys:
                warns.append(f"缺少训练相机 {req_cam}（当前仅有 {cam_keys}）")
        for cam_name in cam_keys:
            _check_camera_dataset(cam_name, images_grp[cam_name], n, moving_mask, fails, warns)

    # 5. 物理黑匣子验收（env_state 中的 6D 位姿与速度）
    env_state = grp.get("observation/env_state")
    if env_state is not None:
        target_fruit = _match_target_name(prompt, KNOWN_FRUITS)
        target_container = _match_target_name(prompt, KNOWN_CONTAINERS)
        container_poses = _decode_json_attr(grp.attrs.get("container_poses")) or {}

        for key in sorted(env_state.keys()):
            if key.endswith("_root_pose"):
                pose = np.asarray(env_state[key][...], dtype=np.float32)
                if pose.shape[0] != n:
                    fails.append(f"env_state/{key} 帧数不匹配：{pose.shape[0]} != {n}")
                elif not np.all(np.isfinite(pose)):
                    fails.append(f"env_state/{key} 包含 NaN/Inf")
            elif key.endswith("_root_velocity"):
                vel = np.asarray(env_state[key][...], dtype=np.float32)
                if vel.ndim == 2 and vel.shape[1] >= 3 and np.all(np.isfinite(vel)):
                    max_speed = float(np.max(np.linalg.norm(vel[:, :3], axis=1)))
                    if max_speed > args.max_object_speed:
                        obj_name = key.removesuffix("_root_velocity")
                        warns.append(
                            f"物体 {obj_name} 疑似被夹飞：峰值线速度 {max_speed:.2f} m/s（阈值 {args.max_object_speed}）"
                        )

        if target_fruit and f"{target_fruit}_root_pose" in env_state:
            fruit_pose = np.asarray(env_state[f"{target_fruit}_root_pose"][...], dtype=np.float32)
            if fruit_pose.ndim == 2 and fruit_pose.shape[0] == n and fruit_pose.shape[1] >= 3:
                lift_m = float(np.max(fruit_pose[:, 2]) - fruit_pose[0, 2])
                if lift_m < args.min_lift_m:
                    warns.append(
                        f"目标 {target_fruit} 最大抬升仅 {lift_m*100:.2f} cm（< {args.min_lift_m*100:.1f} cm，疑似穿模或未抓起）"
                    )
                if target_container and target_container in container_poses:
                    cpos = np.asarray(container_poses[target_container][:2], dtype=np.float32)
                    final_xy = fruit_pose[-1, :2]
                    dist_m = float(np.linalg.norm(final_xy - cpos))
                    if dist_m > args.bowl_radius_m:
                        warns.append(
                            f"末帧目标 {target_fruit} 距 {target_container} 中心 {dist_m*100:.1f} cm（> {args.bowl_radius_m*100:.1f} cm，疑似未入碗却按 N 保存）"
                        )

    return fails, warns


def check_initial_states(initial_states, args) -> list[str]:
    if not initial_states:
        return []
    names, states = zip(*initial_states)
    states = np.stack(states)
    mean = states.mean(axis=0)
    deviations = np.abs(states - mean).max(axis=1)
    mean_rounded = [round(float(x), 4) for x in mean]
    max_ep_idx = int(deviations.argmax())
    print(
        f"[第0帧起始姿态] 均值={mean_rounded} | "
        f"单条最大偏离={deviations[max_ep_idx]:.4f} rad ({names[max_ep_idx]})"
    )
    warnings = []
    for name, deviation in zip(names, deviations):
        if args.verbose or deviation > 0.30:
            print(f"  {name}: 相对均值最大单关节差={deviation:.4f} rad")
        if deviation > 0.30:
            warnings.append(f"{name} 起始姿态不一致：{deviation:.4f} rad > 0.30 rad")
    if args.expected_init_pos is not None:
        delta = np.abs(mean - args.expected_init_pos)
        joint = int(delta.argmax())
        print(f"[场景起始姿态对齐] 最大偏差={delta[joint]:.4f} rad ({SO101_JOINT_NAMES[joint]})")
        if delta[joint] > 0.30:
            warnings.append(f"!!! 场景起始姿态不匹配：{SO101_JOINT_NAMES[joint]} 差 {delta[joint]:.4f} rad !!!")
    return warnings


def check_file(path: Path, args: argparse.Namespace) -> tuple[int, int, int]:
    import h5py

    file_fails: list[str] = []
    file_warns: list[str] = []
    total_eps = 0
    fail_eps = 0
    warn_eps = 0

    with h5py.File(path, "r") as f:
        meta = f.get("metadata") or f.get("meta")
        if meta is None:
            file_warns.append("缺少 metadata 组")
        else:
            fps = meta.attrs.get("fps")
            if fps is not None and int(fps) != args.expected_fps:
                file_warns.append(f"metadata.fps={int(fps)} 与期望 {args.expected_fps} 不一致")
            jnames = _decode_json_attr(meta.attrs.get("joint_names"))
            if jnames is None and "joint_names" in meta:
                jnames = [str(v) for v in meta["joint_names"].asstr()[:].tolist()]
            if jnames is not None and tuple(jnames) != SO101_JOINT_NAMES:
                file_fails.append(f"metadata.joint_names 不匹配：{jnames}")

        data_grp = f.get("data")
        if data_grp is None:
            file_fails.append("缺少 data 组，不是有效的录制 HDF5 文件")
            demo_names: list[str] = []
        else:
            demo_names = sorted(
                data_grp.keys(),
                key=lambda s: (0, int(s.split("_")[1])) if s.startswith("demo_") and s.split("_")[1].isdigit() else (1, s),
            )

        if file_fails or file_warns:
            print(f"\n[文件级异常] {path}")
            for msg in file_fails:
                print(f"  [FAIL] {msg}")
            for msg in file_warns:
                print(f"  [WARN] {msg}")

        initial_states = []
        printed_header = bool(file_fails or file_warns)
        for demo_name in demo_names:
            total_eps += 1
            fails, warns = check_episode(demo_name, data_grp[demo_name], args)
            if not fails:
                initial_states.append((demo_name, np.asarray(data_grp[demo_name]["observation/state"][0])))
            if fails:
                fail_eps += 1
            elif warns:
                warn_eps += 1

            if fails or warns or args.verbose:
                if not printed_header:
                    print(f"\n[质检异常明细] {path}")
                    printed_header = True
                tag = "FAIL" if fails else ("WARN" if warns else "PASS")
                if tag == "PASS":
                    print(f"  [PASS] {demo_name}")
                else:
                    print(f"  [{tag}] {demo_name}")
                    for msg in fails:
                        print(f"    - FAIL: {msg}")
                    for msg in warns:
                        print(f"    - WARN: {msg}")

        initial_warns = check_initial_states(initial_states, args)
        file_warns.extend(initial_warns)
        for warning in initial_warns:
            print(f"[WARN] {warning}")

    if fail_eps == 0 and warn_eps == 0 and not file_fails and not file_warns:
        print(f"[质检通过] {path.name}：共 {total_eps} 条 episode，全部正常（0 FAIL / 0 WARN）")
    else:
        print(
            f"[质检汇总] {path.name}：共 {total_eps} 条 episode，"
            f"异常 {fail_eps + warn_eps} 条（{fail_eps} FAIL / {warn_eps} WARN），"
            f"正常 {total_eps - fail_eps - warn_eps} 条"
        )
    return total_eps, fail_eps + (1 if file_fails else 0), warn_eps


def main() -> int:
    args = parse_args()
    total_fails = 0
    for path in args.files:
        _, fail_cnt, _ = check_file(path, args)
        total_fails += fail_cnt
    return 1 if total_fails > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
