#!/usr/bin/env python3
"""10 秒训练-推理同一性门禁脚本（Train-Inference Parity Gate）。

在同进程内拉起临时 gRPC PolicyServer（复用 serve_lerobot_policy.py 全部真实代码路径），
从 LeRobotDataset 中均匀抽样 N 帧，对比：
  1. 真实 gRPC 链路输出（pickle + 分块传输 + prepare_policy_observation + preprocessor + policy + postprocessor）
  2. 离线原生 LeRobot 训练一致格式输出（dataset frame + rename_map + preprocessor + policy + postprocessor）
断言两者最大关节绝对误差 < --tolerance（默认 1e-3 rad），同时汇报模型相对数据集真值的 MAE。
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
from concurrent import futures
from pathlib import Path
from typing import Any

import grpc
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from serve_lerobot_policy import (  # noqa: E402
    configure_cloud_hf_env,
    create_policy_server,
    infer_checkpoint_contract,
    resolve_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证 gRPC 推理服务端与离线训练预处理的一致性。")
    parser.add_argument("--ckpt", type=Path, default=None, help="[必填] checkpoint 目录路径（包含 config.json）。")
    parser.add_argument("--dataset_root", type=Path, default=None, help="[必填] LeRobotDataset 本地根目录。")
    parser.add_argument("--dataset_repo_id", default=None, help="数据集 repo_id（默认取目录名 local/<name>）。")
    parser.add_argument("--video_backend", default="pyav", help="视频解码后端（Ubuntu 20.04 推荐 pyav）。")
    parser.add_argument("--device", default="cuda", help="推理设备（cuda / cpu）。")
    parser.add_argument("--num_samples", type=int, default=5, help="均匀抽样验证的帧数。")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="gRPC 与离线输出最大允许误差（rad）。")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子以对齐 Flow Matching / Diffusion 采样。")
    parser.add_argument("--policy_type", default=None, help="可选覆盖策略类型（默认从 config.json 自动读取）。")
    parser.add_argument("--rename_map", default=None, help="可选覆盖 JSON 相机映射（默认自动解析）。")
    args = parser.parse_args()
    if args.ckpt is None:
        parser.error(
            "缺少必填参数 --ckpt（待验证的模型 checkpoint 目录，需包含 config.json）。\n"
            "示例：--ckpt /root/gpufree-data/remote_infer_ckpt/smolvla_orange_red_bowl_20k"
        )
    if args.dataset_root is None:
        parser.error(
            "缺少必填参数 --dataset_root（对应的 LeRobotDataset 本地根目录）。\n"
            "示例：--dataset_root /root/gpufree-data/lwh_lerobot_data/so101_fruits_orange_red_bowl_1204_22eps"
        )
    args.ckpt = args.ckpt.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    if args.dataset_repo_id is None:
        args.dataset_repo_id = f"local/{args.dataset_root.name}"
    if args.rename_map is not None:
        args.rename_map = json.loads(args.rename_map)
    return args


def _chunk_bytes(payload: bytes, obs_cls, services_pb2, chunk_size: int = 2 * 1024 * 1024):
    buf = io.BytesIO(payload)
    total = len(payload)
    sent = 0
    while sent < total:
        if sent + chunk_size >= total:
            state = services_pb2.TRANSFER_END
        elif sent == 0:
            state = services_pb2.TRANSFER_BEGIN
        else:
            state = services_pb2.TRANSFER_MIDDLE
        data = buf.read(min(chunk_size, total - sent))
        sent += len(data)
        yield obs_cls(transfer_state=state, data=data)


def _tensor_image_to_uint8_hwc(img_tensor) -> np.ndarray:
    arr = img_tensor.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0 + 1e-6:
            arr = np.round(arr * 255.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def main() -> None:
    configure_cloud_hf_env()
    args = parse_args()

    import torch
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.transport import services_pb2, services_pb2_grpc

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[Parity] CUDA 不可用，自动回退到 CPU。", flush=True)
        device = "cpu"

    dataset = LeRobotDataset(
        repo_id=args.dataset_repo_id,
        root=args.dataset_root,
        video_backend=args.video_backend,
    )
    meta_features = dataset.meta.features
    state_names = list(meta_features["observation.state"]["names"])
    camera_keys = [
        key.removeprefix("observation.images.")
        for key, feat in meta_features.items()
        if key.startswith("observation.images.") and feat.get("dtype") in ("image", "video")
    ]
    sample0 = dataset[0]
    first_img_uint8 = _tensor_image_to_uint8_hwc(sample0[f"observation.images.{camera_keys[0]}"])

    lerobot_features: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_names),),
            "names": [f"{n}.pos" if not n.endswith(".pos") else n for n in state_names],
        }
    }
    for cam in camera_keys:
        lerobot_features[f"observation.images.{cam}"] = {
            "dtype": "image",
            "shape": tuple(first_img_uint8.shape),
            "names": ["height", "width", "channels"],
        }

    resolved_path, _ = resolve_checkpoint(
        requested=str(args.ckpt),
        ckpt_dir=args.ckpt.parent,
        fixed_policy_path=args.ckpt,
    )
    contract = infer_checkpoint_contract(
        resolved_path=resolved_path,
        lerobot_features=lerobot_features,
        requested_policy_type=args.policy_type,
        requested_rename_map=args.rename_map,
    )
    print(f"[Parity] 权威契约：{json.dumps(contract, ensure_ascii=False)}", flush=True)

    # 1. 拉起临时同进程 gRPC PolicyServer（使用自由端口，不影响线上服务）。
    server_cfg = PolicyServerConfig(host="127.0.0.1", port=0, fps=int(dataset.fps), obs_queue_timeout=5.0)
    policy_server = create_policy_server(server_cfg, ckpt_dir=args.ckpt.parent, fixed_policy_path=args.ckpt)
    grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, grpc_server)
    bound_port = grpc_server.add_insecure_port("127.0.0.1:0")
    grpc_server.start()

    channel = grpc.insecure_channel(
        f"127.0.0.1:{bound_port}",
        options=[
            ("grpc.max_receive_message_length", 16 * 1024 * 1024),
            ("grpc.max_send_message_length", 16 * 1024 * 1024),
        ],
    )
    stub = services_pb2_grpc.AsyncInferenceStub(channel)

    try:
        stub.Ready(services_pb2.Empty(), timeout=10.0)
        wire_setup = {
            "policy_type": args.policy_type,
            "pretrained_name_or_path": str(args.ckpt),
            "lerobot_features": lerobot_features,
            "actions_per_chunk": None,
            "device": device,
            "rename_map": args.rename_map,
        }
        stub.SendPolicyInstructions(
            services_pb2.PolicySetup(data=pickle.dumps(wire_setup, protocol=pickle.HIGHEST_PROTOCOL)),
            timeout=180.0,
        )

        # 为随机采样型策略（如 SmolVLA Flow Matching / Diffusion）注入逐次固定随机种子。
        orig_get_chunk = policy_server._get_action_chunk
        active_seed = {"value": args.seed}

        def seeded_get_chunk(obs):
            torch.manual_seed(active_seed["value"])
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(active_seed["value"])
            return orig_get_chunk(obs)

        policy_server._get_action_chunk = seeded_get_chunk

        total_frames = len(dataset)
        indices = np.linspace(0, max(total_frames - 1, 0), num=min(args.num_samples, total_frames), dtype=int).tolist()
        rename_map = contract["rename_map"]

        parity_max_diffs: list[float] = []
        parity_maes: list[float] = []
        gt_maes: list[float] = []

        for sample_idx, frame_idx in enumerate(indices):
            item = dataset[int(frame_idx)]
            step_seed = args.seed + sample_idx
            active_seed["value"] = step_seed

            # (A) 构造客户端实际发送的 raw_observation（uint8 HWC 图像 + 关节字典 + task）
            state_vec = item["observation.state"].detach().cpu().numpy().astype(np.float32)
            raw_obs: dict[str, Any] = {
                name: float(val)
                for name, val in zip(lerobot_features["observation.state"]["names"], state_vec, strict=True)
            }
            for cam in camera_keys:
                raw_obs[cam] = _tensor_image_to_uint8_hwc(item[f"observation.images.{cam}"])
            task_text = item.get("task", "")
            if isinstance(task_text, str) and task_text.strip():
                raw_obs["task"] = task_text.strip()

            stub.Ready(services_pb2.Empty(), timeout=10.0)
            timed_obs = {
                "timestamp": float(sample_idx + 1),
                "timestep": 0,
                "must_go": True,
                "observation": raw_obs,
            }
            payload = pickle.dumps(timed_obs, protocol=pickle.HIGHEST_PROTOCOL)
            stub.SendObservations(
                _chunk_bytes(payload, services_pb2.Observation, services_pb2),
                timeout=30.0,
            )
            resp = stub.GetActions(services_pb2.Empty(), timeout=60.0)
            grpc_actions = pickle.loads(resp.data)
            grpc_chunk = np.asarray([a["action"] for a in grpc_actions], dtype=np.float32)

            # (B) 离线直接按训练格式构造 batch 跑同一 policy + preprocessor + postprocessor
            offline_obs: dict[str, Any] = {
                "observation.state": item["observation.state"].unsqueeze(0).to(dtype=torch.float32),
            }
            for cam in camera_keys:
                src_key = f"observation.images.{cam}"
                dst_key = rename_map.get(src_key, src_key)
                offline_obs[dst_key] = item[src_key].unsqueeze(0).to(dtype=torch.float32)
            if "task" in raw_obs:
                offline_obs["task"] = raw_obs["task"]

            with torch.inference_mode():
                offline_obs = policy_server.preprocessor(offline_obs)
                torch.manual_seed(step_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(step_seed)
                offline_raw = orig_get_chunk(offline_obs)
                if offline_raw.ndim == 2:
                    offline_raw = offline_raw.unsqueeze(0)
                offline_steps = []
                for i in range(offline_raw.shape[1]):
                    out = policy_server.postprocessor(offline_raw[:, i, :])
                    if isinstance(out, dict) and "action" in out:
                        out = out["action"]
                    offline_steps.append(out)
                offline_chunk = torch.stack(offline_steps, dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)

            diff = np.abs(grpc_chunk - offline_chunk)
            max_diff = float(diff.max())
            mae_diff = float(diff.mean())
            gt_action = item["action"].detach().cpu().numpy().astype(np.float32)
            gt_mae = float(np.abs(grpc_chunk[0] - gt_action).mean())

            parity_max_diffs.append(max_diff)
            parity_maes.append(mae_diff)
            gt_maes.append(gt_mae)
            print(
                f"  frame={frame_idx:5d} | gRPC vs Offline: max_diff={max_diff:.6f} rad, mae={mae_diff:.6f} rad "
                f"| Step-0 vs GT MAE={gt_mae:.4f} rad | chunk_shape={tuple(grpc_chunk.shape)}",
                flush=True,
            )

        worst_diff = max(parity_max_diffs)
        avg_parity_mae = float(np.mean(parity_maes))
        avg_gt_mae = float(np.mean(gt_maes))
        passed = worst_diff <= args.tolerance
        status = "PASS" if passed else "FAIL"
        print(
            f"[Parity] {status}: worst_max_diff={worst_diff:.6f} rad (limit={args.tolerance:.6f}), "
            f"avg_parity_mae={avg_parity_mae:.6f} rad, avg_step0_gt_mae={avg_gt_mae:.4f} rad",
            flush=True,
        )
        if not passed:
            raise SystemExit(1)
    finally:
        channel.close()
        policy_server.stop()
        grpc_server.stop(grace=0.5).wait(timeout=2.0)


if __name__ == "__main__":
    main()
