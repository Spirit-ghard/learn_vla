#!/usr/bin/env python3
"""远端（或本机）LeRobot 官方异步策略推理服务端。

支持两种权重选择方式：
1. 按客户端传入的简短 --id 在 --ckpt_dir（云端默认 /root/gpufree-data/remote_infer_ckpt）中查找；
2. 服务端启动时直接传 --policy_path 固定使用某个 checkpoint（忽略客户端 --id）。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
from collections.abc import Iterator
from concurrent import futures
from pathlib import Path

import grpc


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
CLOUD_CKPT_DIR = Path("/root/gpufree-data/remote_infer_ckpt")
CLOUD_HF_CACHE_DIR = Path("/root/gpufree-data/hf_cache")
LOCAL_CKPT_DIR = SCRIPT_DIR / "checkpoints"
DEFAULT_CKPT_DIR = CLOUD_CKPT_DIR if CLOUD_CKPT_DIR.exists() else LOCAL_CKPT_DIR
SMOLVLA_DEFAULT_RENAME_MAP = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def configure_cloud_hf_env() -> None:
    """在云端存在离线 HF 缓存时自动清理代理并启用离线缓存。"""
    if not CLOUD_HF_CACHE_DIR.is_dir():
        return
    for key in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(key, None)
    os.environ.setdefault("HF_HOME", str(CLOUD_HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(CLOUD_HF_CACHE_DIR / "hub"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="通过 gRPC 提供 LeRobot 异步策略推理。")
    parser.add_argument("--host", default="127.0.0.1", help="服务监听地址。")
    parser.add_argument("--port", type=int, default=8080, help="服务端口。")
    parser.add_argument("--fps", type=int, default=30, help="动作块时间戳使用的策略频率。")
    parser.add_argument(
        "--ckpt_dir",
        type=Path,
        default=DEFAULT_CKPT_DIR,
        help="按客户端 --id 查找权重的目录（云端默认 /root/gpufree-data/remote_infer_ckpt）。",
    )
    parser.add_argument(
        "--policy_path",
        type=Path,
        default=None,
        help="可选：服务端直接固定使用该路径的 checkpoint（设置后忽略客户端传入的 --id）。",
    )
    parser.add_argument("--inference_latency", type=float, default=0.0, help="可选最小推理周期（秒）。")
    parser.add_argument("--obs_queue_timeout", type=float, default=2.0, help="GetActions 等待新观测超时（秒）。")
    args = parser.parse_args()
    args.ckpt_dir = args.ckpt_dir.expanduser().resolve()
    if args.policy_path is not None:
        args.policy_path = args.policy_path.expanduser().resolve()
    return args


def list_available_ckpt_ids(ckpt_dir: Path) -> list[str]:
    """列出 ckpt_dir 下可用的 checkpoint ID（包含 config.json 的目录）。"""
    if not ckpt_dir.is_dir():
        return []
    return sorted(
        entry.name.removesuffix(".ckpt")
        for entry in ckpt_dir.iterdir()
        if entry.is_dir() and (entry / "config.json").is_file()
    )


def resolve_checkpoint(
    *,
    requested: str,
    ckpt_dir: Path,
    fixed_policy_path: Path | None,
) -> tuple[str, str | None]:
    """解析最终 checkpoint 路径，并从 config.json 自动读取策略类型。"""
    if fixed_policy_path is not None:
        resolved = fixed_policy_path
    else:
        candidates = [
            ckpt_dir / requested,
            ckpt_dir / f"{requested}.ckpt",
            Path(requested).expanduser(),
        ]
        resolved = next((p for p in candidates if p.exists()), None)
        if resolved is None:
            # 形如 HuggingFace repo_id（org/model）则原样交给 LeRobot 处理。
            if "/" in requested and not requested.startswith((".", "/", "~")):
                return requested, None
            available = list_available_ckpt_ids(ckpt_dir)
            raise FileNotFoundError(
                f"在 {ckpt_dir} 中找不到模型 id={requested!r}；当前可用 ID：{available}"
            )

    policy_type = None
    config_file = resolved / "config.json"
    if config_file.is_file():
        policy_type = json.loads(config_file.read_text(encoding="utf-8")).get("type")
    return str(resolved), policy_type


def receive_bytes_in_chunks(request_iterator: Iterator) -> bytes:
    """读取 LeRobot 官方 Observation 分块。"""
    from lerobot.transport import services_pb2

    buffer = io.BytesIO()
    for item in request_iterator:
        if item.transfer_state == services_pb2.TRANSFER_BEGIN:
            buffer.seek(0)
            buffer.truncate(0)
        buffer.write(item.data)
        if item.transfer_state == services_pb2.TRANSFER_END:
            return buffer.getvalue()
    raise ValueError("观测流在 TRANSFER_END 之前结束。")


def prepare_smolvla_observation(
    raw_observation: dict,
    *,
    lerobot_features: dict[str, dict],
    rename_map: dict[str, str],
) -> dict:
    """按训练一致的格式构造 SmolVLA 观测：保留原始分辨率，不填充 empty_cameras。"""
    import numpy as np
    import torch

    state_names = lerobot_features["observation.state"]["names"]
    state_values = [float(raw_observation[name]) for name in state_names]
    observation: dict = {
        "observation.state": torch.tensor([state_values], dtype=torch.float32),
    }

    for src_key, feature in lerobot_features.items():
        if feature.get("dtype") not in ("image", "video"):
            continue
        short_key = src_key.removeprefix("observation.images.")
        raw_img = raw_observation.get(short_key)
        if raw_img is None:
            raw_img = raw_observation.get(src_key)
        if raw_img is None:
            continue
        arr = np.asarray(raw_img)
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            arr = np.transpose(arr[..., :3], (2, 0, 1))
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=torch.float32)
        if tensor.max().item() > 1.0:
            tensor = tensor / 255.0
        dst_key = rename_map.get(src_key, src_key)
        observation[dst_key] = tensor.unsqueeze(0)

    if "task" in raw_observation:
        observation["task"] = raw_observation["task"]
    return observation


def create_policy_server(config, *, ckpt_dir: Path, fixed_policy_path: Path | None):
    """包装官方 PolicyServer，支持服务端按 ID / 固定路径解析 checkpoint 及跨版本传输。"""
    import torch
    import lerobot.async_inference.policy_server as policy_server_module
    from lerobot.async_inference.helpers import RemotePolicyConfig, TimedObservation
    from lerobot.async_inference.policy_server import PolicyServer
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks

    # 本机 LeRobot 0.5.1 fork 的本地 checkpoint 补丁漏导入 Path。
    if not hasattr(policy_server_module, "Path"):
        policy_server_module.Path = Path

    class Adapter(PolicyServer):
        def _predict_action_chunk(self, observation_t: TimedObservation):
            if getattr(self, "policy_type", None) != "smolvla":
                return super()._predict_action_chunk(observation_t)

            observation = prepare_smolvla_observation(
                observation_t.get_observation(),
                lerobot_features=self.lerobot_features,
                rename_map=dict(self.rename_map or {}),
            )
            observation = self.preprocessor(observation)
            self.last_processed_obs = observation_t
            action_tensor = self._get_action_chunk(observation)
            _, chunk_size, _ = action_tensor.shape
            processed_actions = [
                self.postprocessor(action_tensor[:, i, :]) for i in range(chunk_size)
            ]
            action_tensor = torch.stack(processed_actions, dim=1).squeeze(0).detach().cpu()
            return self._time_action_chunk(
                observation_t.get_timestamp(),
                list(action_tensor),
                observation_t.get_timestep(),
            )
        def SendPolicyInstructions(self, request, context):  # noqa: N802
            wire_config = pickle.loads(request.data)  # nosec B301: trusted client only.
            requested = str(wire_config["pretrained_name_or_path"])
            resolved_path, detected_type = resolve_checkpoint(
                requested=requested,
                ckpt_dir=ckpt_dir,
                fixed_policy_path=fixed_policy_path,
            )
            wire_config["pretrained_name_or_path"] = resolved_path
            if detected_type:
                wire_config["policy_type"] = detected_type
            if wire_config.get("policy_type") == "smolvla" and not wire_config.get("rename_map"):
                wire_config["rename_map"] = dict(SMOLVLA_DEFAULT_RENAME_MAP)

            print(
                f"[策略服务端] 加载模型：请求={requested} -> 实际路径={resolved_path} "
                f"类型={wire_config['policy_type']} 设备={wire_config['device']}",
                flush=True,
            )
            official_config = RemotePolicyConfig(**wire_config)
            official_request = services_pb2.PolicySetup(
                data=pickle.dumps(official_config, protocol=pickle.HIGHEST_PROTOCOL)
            )
            return super().SendPolicyInstructions(official_request, context)

        def SendObservations(self, request_iterator, context):  # noqa: N802
            wire_obs = pickle.loads(receive_bytes_in_chunks(request_iterator))  # nosec B301
            official_obs = TimedObservation(
                timestamp=float(wire_obs["timestamp"]),
                timestep=int(wire_obs["timestep"]),
                observation=wire_obs["observation"],
                must_go=bool(wire_obs["must_go"]),
            )
            payload = pickle.dumps(official_obs, protocol=pickle.HIGHEST_PROTOCOL)
            official_iterator = send_bytes_in_chunks(
                payload,
                services_pb2.Observation,
                log_prefix="[Isaac 客户端] 观测",
                silent=True,
            )
            return super().SendObservations(official_iterator, context)

        def GetActions(self, request, context):  # noqa: N802
            response = super().GetActions(request, context)
            if not response.data:
                return services_pb2.Actions()
            official_actions = pickle.loads(response.data)  # nosec B301: local policy output.
            wire_actions = [
                {
                    "timestamp": float(action.get_timestamp()),
                    "timestep": int(action.get_timestep()),
                    # 普通 list 避免 LeRobot NumPy 2.x 与 Isaac NumPy 1.x 的 pickle 路径不兼容。
                    "action": action.get_action().detach().float().cpu().tolist(),
                }
                for action in official_actions
            ]
            return services_pb2.Actions(data=pickle.dumps(wire_actions, protocol=pickle.HIGHEST_PROTOCOL))

    return Adapter(config)


def main() -> None:
    configure_cloud_hf_env()
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.transport import services_pb2_grpc

    args = parse_args()
    config = PolicyServerConfig(
        host=args.host,
        port=args.port,
        fps=args.fps,
        inference_latency=args.inference_latency,
        obs_queue_timeout=args.obs_queue_timeout,
    )
    policy_server = create_policy_server(
        config,
        ckpt_dir=args.ckpt_dir,
        fixed_policy_path=args.policy_path,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    bound_port = server.add_insecure_port(f"{config.host}:{config.port}")
    if bound_port == 0:
        raise RuntimeError(f"无法将 gRPC 服务绑定到 {config.host}:{config.port}。")

    if args.policy_path is not None:
        ckpt_info = f"固定权重={args.policy_path}"
    else:
        available = list_available_ckpt_ids(args.ckpt_dir)
        ckpt_info = f"权重目录={args.ckpt_dir} 可用ID={available}"

    print(
        f"[策略服务端] 已启动：监听地址={config.host}:{bound_port} 策略频率={config.fps}Hz {ckpt_info}",
        flush=True,
    )
    server.start()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("\n[策略服务端] 收到停止请求", flush=True)
    finally:
        policy_server.stop()
        server.stop(grace=1.0).wait(timeout=2.0)
        print("[策略服务端] 已停止", flush=True)


if __name__ == "__main__":
    main()
