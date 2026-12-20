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
import pickle
import time
import warnings
from collections.abc import Iterator
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
CLOUD_CKPT_DIR = Path("/root/gpufree-data/remote_infer_ckpt")
LOCAL_CKPT_DIR = SCRIPT_DIR / "checkpoints"
try:
    DEFAULT_CKPT_DIR = CLOUD_CKPT_DIR if CLOUD_CKPT_DIR.exists() else LOCAL_CKPT_DIR
except PermissionError:
    DEFAULT_CKPT_DIR = LOCAL_CKPT_DIR
LANGUAGE_CONDITIONED_POLICIES = frozenset({"smolvla", "pi0", "pi05", "groot", "xvla"})


def decode_observation(observation: dict) -> dict:
    decoded = dict(observation)
    for key, value in observation.items():
        if isinstance(value, dict) and "__jpeg__" in value:
            with Image.open(io.BytesIO(value["__jpeg__"])) as image:
                decoded[key] = np.array(image.convert("RGB"), dtype=np.uint8)
    return decoded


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
    parser.add_argument("--obs_queue_timeout", type=float, default=0.25, help="GetActions 等待新观测超时（秒，缩短以避免 reset 后 2s 阻塞）。")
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


def _load_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_model_image_keys(config_data: dict) -> list[str]:
    input_features = config_data.get("input_features") or {}
    image_keys: list[str] = []
    for key, spec in input_features.items():
        feat_type = str(spec.get("type", "")).upper() if isinstance(spec, dict) else ""
        if feat_type in ("VISUAL", "IMAGE", "VIDEO") or key.startswith("observation.images."):
            image_keys.append(key)
    return image_keys


def _detect_requires_task_prompt(policy_type: str | None, preprocessor_data: dict | None) -> bool:
    if policy_type and policy_type.lower() in LANGUAGE_CONDITIONED_POLICIES:
        return True
    if not isinstance(preprocessor_data, dict):
        return False
    raw_text = json.dumps(preprocessor_data, ensure_ascii=False).lower()
    return "tokenizer" in raw_text


def infer_checkpoint_contract(
    *,
    resolved_path: str,
    lerobot_features: dict[str, dict],
    requested_policy_type: str | None = None,
    requested_actions_per_chunk: int | None = None,
    requested_rename_map: dict[str, str] | None = None,
) -> dict:
    """从 checkpoint 的 config.json / train_config.json / policy_preprocessor.json 自动解析权威推理契约。"""
    ckpt_dir = Path(resolved_path)
    config_data = _load_json_if_exists(ckpt_dir / "config.json") or {}
    train_config_data = (
        _load_json_if_exists(ckpt_dir / "train_config.json")
        or _load_json_if_exists(ckpt_dir.parent / "train_config.json")
        or {}
    )
    preprocessor_data = _load_json_if_exists(ckpt_dir / "policy_preprocessor.json")

    # 1. 权威策略类型：优先读 checkpoint/config.json，并与客户端显式传参强校验。
    detected_type = config_data.get("type")
    if requested_policy_type and detected_type and requested_policy_type != detected_type:
        raise ValueError(
            f"客户端指定 --policy_type={requested_policy_type!r} 与权重 config.json 中的 type={detected_type!r} 冲突！"
        )
    policy_type = detected_type or requested_policy_type
    if not policy_type:
        raise ValueError(f"无法确定策略类型：{resolved_path} 缺少 config.json['type'] 且客户端未传 --policy_type。")

    # 2. 动作块长度：客户端未显式指定时直接读取训练权重配置（n_action_steps / chunk_size）。
    model_chunk = config_data.get("n_action_steps") or config_data.get("chunk_size")
    if requested_actions_per_chunk is not None and int(requested_actions_per_chunk) > 0:
        actions_per_chunk = int(requested_actions_per_chunk)
    elif model_chunk is not None and int(model_chunk) > 0:
        actions_per_chunk = int(model_chunk)
    else:
        actions_per_chunk = 50

    # 3. 校验 observation.state 维度契约。
    input_features = config_data.get("input_features") or {}
    state_spec = input_features.get("observation.state")
    client_state_names = (lerobot_features.get("observation.state") or {}).get("names") or []
    if isinstance(state_spec, dict) and state_spec.get("shape") and client_state_names:
        expected_state_dim = int(state_spec["shape"][0])
        if len(client_state_names) != expected_state_dim:
            raise ValueError(
                f"状态维度不匹配：客户端提供 {len(client_state_names)} 维 ({client_state_names})，"
                f"但权重 config.json 期望 {expected_state_dim} 维。"
            )

    # 4. 权威相机键映射（优先级：客户端显式 --rename_map > train_config.json > 自动匹配 config.json）。
    client_image_keys = [
        key for key, feat in lerobot_features.items() if feat.get("dtype") in ("image", "video")
    ]
    model_image_keys = _extract_model_image_keys(config_data)
    empty_cameras = int(config_data.get("empty_cameras") or 0)

    rename_map: dict[str, str]
    rename_source: str
    if requested_rename_map:
        rename_map = dict(requested_rename_map)
        rename_source = "client"
    elif isinstance(train_config_data.get("rename_map"), dict) and train_config_data["rename_map"]:
        rename_map = {str(k): str(v) for k, v in train_config_data["rename_map"].items()}
        rename_source = "train_config.json"
    elif model_image_keys and all(key in model_image_keys for key in client_image_keys):
        rename_map = {}
        rename_source = "direct_match"
    elif model_image_keys:
        active_model_keys = (
            model_image_keys[: len(model_image_keys) - empty_cameras]
            if 0 < empty_cameras < len(model_image_keys)
            else model_image_keys
        )
        if len(client_image_keys) != len(active_model_keys):
            raise ValueError(
                f"相机数量不匹配：客户端提供 {len(client_image_keys)} 路 ({client_image_keys})，"
                f"但权重期望 {len(active_model_keys)} 路实拍相机 (总相机={model_image_keys}, empty_cameras={empty_cameras})。"
            )
        rename_map = dict(zip(client_image_keys, active_model_keys))
        rename_source = "auto_matched_config"
    else:
        rename_map = {}
        rename_source = "none"

    # 校验映射后的每个目标相机键都在模型 input_features 中存在。
    if model_image_keys:
        for src_key in client_image_keys:
            dst_key = rename_map.get(src_key, src_key)
            if dst_key not in model_image_keys:
                raise ValueError(
                    f"相机键映射与权重不匹配：{src_key!r} -> {dst_key!r} 不在权重 input_features={model_image_keys} 中。"
                )

    requires_task_prompt = _detect_requires_task_prompt(policy_type, preprocessor_data)
    return {
        "policy_type": policy_type,
        "actions_per_chunk": actions_per_chunk,
        "rename_map": rename_map,
        "rename_source": rename_source,
        "client_image_keys": client_image_keys,
        "model_image_keys": model_image_keys,
        "empty_cameras": empty_cameras,
        "requires_task_prompt": requires_task_prompt,
    }


def prepare_policy_observation(
    raw_observation: dict,
    *,
    lerobot_features: dict[str, dict],
    rename_map: dict[str, str],
    requires_task_prompt: bool = False,
) -> dict:
    """面向所有 LeRobot 策略的统一观测构造器（与 LeRobotDataset 训练格式严格一致）。

    规则：
    1. observation.state 严格按 lerobot_features['observation.state']['names'] 顺序抽取；
    2. 仅读取客户端实传的真实相机图像，保留原始分辨率并转为 (1, 3, H, W) float32 in [0, 1]；
    3. 绝不非等比压扁成 256x256，也绝不为 empty_cameras 伪造全黑零张量；
    4. 若当前策略需要语言指令且 task 为空，立刻 Fail-Fast 报错拦截。
    """
    import numpy as np
    import torch

    state_names = lerobot_features["observation.state"]["names"]
    missing_joints = [name for name in state_names if name not in raw_observation]
    if missing_joints:
        raise KeyError(f"观测缺少关节状态键：{missing_joints}")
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
            raise KeyError(f"观测缺少必需相机图像：{short_key!r} (或 {src_key!r})")
        arr = np.asarray(raw_img)
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            arr = np.transpose(arr[..., :3], (2, 0, 1))
        elif arr.ndim != 3 or arr.shape[0] not in (1, 3):
            raise ValueError(f"相机 {short_key!r} 图像形状非法：{arr.shape}")
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=torch.float32)
        if tensor.numel() > 0 and tensor.max().item() > 1.0:
            tensor = tensor / 255.0
        dst_key = rename_map.get(src_key, src_key)
        observation[dst_key] = tensor.unsqueeze(0)

    raw_task = raw_observation.get("task")
    task_str = raw_task.strip() if isinstance(raw_task, str) else ""
    if requires_task_prompt and not task_str:
        raise ValueError("当前策略需要非空任务指令（--prompt），但收到的观测中 task 为空！")
    if task_str:
        observation["task"] = task_str
    return observation


def _extract_postprocessed_action(output):
    if isinstance(output, dict) and "action" in output:
        return output["action"]
    return output


def configure_runtime(policy, options):
    """Apply optional runtime settings after checkpoint loading."""
    import torch
    if options.get("num_steps") is not None:
        if options["num_steps"] < 1:
            raise ValueError("num_steps must be positive")
        policy.config.num_steps = options["num_steps"]
    if options.get("rtc_enabled", False):
        from lerobot.configs.types import RTCAttentionSchedule
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        if policy.config.type != "smolvla" or policy.config.adapt_to_pi_aloha:
            raise ValueError("RTC requires SmolVLA without adapt_to_pi_aloha")
        policy.config.rtc_config = RTCConfig(
            enabled=True,
            execution_horizon=options.get("rtc_execution_horizon", 10),
            max_guidance_weight=options.get("rtc_max_guidance_weight", 10.0),
            prefix_attention_schedule=RTCAttentionSchedule(options.get("rtc_prefix_attention_schedule", "LINEAR")),
        )
        policy.init_rtc_processor()
    eager = policy.predict_action_chunk
    if not options.get("compile_model", False):
        return eager
    try:
        compiled = torch.compile(eager)
    except Exception as exc:
        warnings.warn(f"Compilation unavailable; using eager: {exc}")
        return eager

    def predict(*args, **kwargs):
        nonlocal compiled
        if compiled is None:
            return eager(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except Exception as exc:
            warnings.warn(f"Compiled inference failed; using eager: {exc}")
            compiled = None
            return eager(*args, **kwargs)
    return predict


def rtc_prefix(cache, metadata):
    """Never use wire joint angles as normalized RTC guidance."""
    if cache is None or metadata.get("prev_chunk_id") != cache[0]:
        return None
    offset = int(metadata.get("prev_chunk_consumed_steps", -1))
    if not 0 <= offset < cache[1].shape[1]:
        return None
    return cache[1][:, offset:].clone()


def create_policy_server(config, *, ckpt_dir: Path, fixed_policy_path: Path | None):
    """包装官方 PolicyServer，统一所有模型的契约解析、训练一致预处理与跨版本传输。"""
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
        def __init__(self, server_config) -> None:
            super().__init__(server_config)
            self._checkpoint_contract: dict = {}
            self._normalized_cache = None
            self._chunk_id = 0

        def _predict_action_chunk(self, observation_t: TimedObservation):
            """所有策略统一走与训练一致的观测构造 + preprocessor/postprocessor 链路。"""
            observation = prepare_policy_observation(
                observation_t.get_observation(),
                lerobot_features=self.lerobot_features,
                rename_map=dict(self.rename_map or {}),
                requires_task_prompt=bool(self._checkpoint_contract.get("requires_task_prompt", False)),
            )
            observation = self.preprocessor(observation)
            self.last_processed_obs = observation_t
            metadata = getattr(observation_t, "rtc_metadata", {})
            kwargs = {}
            if self._runtime_options.get("rtc_enabled", False):
                prefix = rtc_prefix(self._normalized_cache, metadata)
                if prefix is not None:
                    kwargs = dict(prev_chunk_left_over=prefix,
                                  inference_delay=max(1, int(metadata.get("inference_delay", 1))),
                                  execution_horizon=int(metadata.get("execution_horizon", 10)))
            device = torch.device(self.device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            action_tensor = self._runtime_predict(observation, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_ms = (time.perf_counter() - started) * 1000
            if action_tensor.ndim == 2:
                action_tensor = action_tensor.unsqueeze(0)
            action_tensor = action_tensor[:, :self.actions_per_chunk]
            self._chunk_id += 1
            self._normalized_cache = (self._chunk_id, action_tensor.detach().clone())
            if action_tensor.ndim == 2:
                action_tensor = action_tensor.unsqueeze(0)
            _, chunk_size, _ = action_tensor.shape
            processed_actions = [
                _extract_postprocessed_action(self.postprocessor(action_tensor[:, i, :]))
                for i in range(chunk_size)
            ]
            action_tensor = torch.stack(processed_actions, dim=1).squeeze(0).detach().cpu()
            timed_actions = self._time_action_chunk(
                observation_t.get_timestamp(),
                list(action_tensor),
                observation_t.get_timestep(),
            )

            for action in timed_actions:
                action.wire_metadata = dict(server_infer_ms=infer_ms,
                    obs_timestep=observation_t.get_timestep(), chunk_id=self._chunk_id,
                    request_id=metadata.get("request_id"))
            return timed_actions

        def Ready(self, request, context):  # noqa: N802
            self._normalized_cache = None
            return super().Ready(request, context)

        def SendPolicyInstructions(self, request, context):  # noqa: N802
            wire_config = pickle.loads(request.data)  # nosec B301: trusted client only.
            requested = str(wire_config["pretrained_name_or_path"])
            resolved_path, _ = resolve_checkpoint(
                requested=requested,
                ckpt_dir=ckpt_dir,
                fixed_policy_path=fixed_policy_path,
            )
            contract = infer_checkpoint_contract(
                resolved_path=resolved_path,
                lerobot_features=wire_config["lerobot_features"],
                requested_policy_type=wire_config.get("policy_type"),
                requested_actions_per_chunk=wire_config.get("actions_per_chunk"),
                requested_rename_map=wire_config.get("rename_map"),
            )
            self._checkpoint_contract = contract
            wire_config["pretrained_name_or_path"] = resolved_path
            wire_config["policy_type"] = contract["policy_type"]
            wire_config["actions_per_chunk"] = contract["actions_per_chunk"]
            wire_config["rename_map"] = dict(contract["rename_map"])

            print(
                f"[策略服务端] 已加载权威契约：请求={requested} -> 路径={resolved_path} "
                f"类型={contract['policy_type']} 设备={wire_config['device']} "
                f"每块动作数={contract['actions_per_chunk']} "
                f"相机映射({contract['rename_source']})={contract['rename_map']} "
                f"需语言指令={contract['requires_task_prompt']}",
                flush=True,
            )
            keys = ("rtc_enabled", "rtc_execution_horizon", "rtc_max_guidance_weight",
                    "rtc_prefix_attention_schedule", "num_steps", "compile_model")
            self._runtime_options = {key: wire_config.pop(key) for key in keys if key in wire_config}
            official_config = RemotePolicyConfig(**wire_config)
            official_request = services_pb2.PolicySetup(
                data=pickle.dumps(official_config, protocol=pickle.HIGHEST_PROTOCOL)
            )
            response = super().SendPolicyInstructions(official_request, context)
            self._runtime_predict = configure_runtime(self.policy, self._runtime_options)
            self._normalized_cache = None
            return response

        def SendObservations(self, request_iterator, context):  # noqa: N802
            wire_obs = pickle.loads(receive_bytes_in_chunks(request_iterator))  # nosec B301
            official_obs = TimedObservation(
                timestamp=float(wire_obs["timestamp"]),
                timestep=int(wire_obs["timestep"]),
                observation=decode_observation(wire_obs["observation"]),
                must_go=bool(wire_obs["must_go"]),
            )
            official_obs.rtc_metadata = {k: v for k, v in wire_obs.items() if k != "observation"}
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
            if not getattr(response, "data", None):
                return services_pb2.Actions()
            official_actions = pickle.loads(response.data)  # nosec B301: local policy output.
            wire_actions = [
                {
                    **getattr(action, "wire_metadata", {}),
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
        print(
            f"[策略服务端] 已启动：监听地址={config.host}:{bound_port} 策略频率={config.fps}Hz 固定权重={args.policy_path}",
            flush=True,
        )
    else:
        available = list_available_ckpt_ids(args.ckpt_dir)
        print(
            f"[策略服务端] 已启动：监听地址={config.host}:{bound_port} 策略频率={config.fps}Hz\n"
            f"  权重目录：{args.ckpt_dir}\n"
            f"  当前可选 --id（共 {len(available)} 个）："
            + ("\n    - " + "\n    - ".join(available) if available else "（暂无，请先挂载 checkpoint）"),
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
