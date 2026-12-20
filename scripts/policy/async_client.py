"""IsaacLab adapter for LeRobot's official asynchronous inference protocol."""

from __future__ import annotations

import io
import json
import pickle
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Any

import grpc
import numpy as np
import torch
from PIL import Image

from .transport import services_pb2, services_pb2_grpc


CHUNK_SIZE = 2 * 1024 * 1024
MAX_MESSAGE_SIZE = 4 * 1024 * 1024

AGGREGATE_FUNCTIONS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "weighted_average": lambda old, new: 0.3 * old + 0.7 * new,
    "latest_only": lambda old, new: new,
    "average": lambda old, new: 0.5 * old + 0.5 * new,
    "conservative": lambda old, new: 0.7 * old + 0.3 * new,
}


@dataclass
class AsyncPolicyClientConfig:
    image_compression: str = "none"
    jpeg_quality: int = 90


def encode_observation(observation: dict, compression: str, quality: int) -> dict:
    if compression == "none":
        return observation
    encoded = dict(observation)
    for key, value in observation.items():
        if isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 3 and value.shape[2] == 3:
            buffer = io.BytesIO()
            Image.fromarray(value).save(buffer, format="JPEG", quality=quality)
            encoded[key] = {"__jpeg__": buffer.getvalue()}
    return encoded


@dataclass
class TimedAction:
    """LeRobot TimedAction 在 Isaac Python 进程中的轻量表示。"""

    timestamp: float
    timestep: int
    action: torch.Tensor


def grpc_channel_options(initial_backoff: str = "0.1s") -> list[tuple[str, Any]]:
    """与 LeRobot 官方 transport 使用相同的 gRPC 重试配置。"""
    service_config = {
        "methodConfig": [
            {
                "name": [{}],
                "retryPolicy": {
                    "maxAttempts": 5,
                    "initialBackoff": initial_backoff,
                    "maxBackoff": "2s",
                    "backoffMultiplier": 2,
                    "retryableStatusCodes": ["UNAVAILABLE", "DEADLINE_EXCEEDED"],
                },
            }
        ]
    }
    return [
        ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
        ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
        ("grpc.enable_retries", 1),
        ("grpc.service_config", json.dumps(service_config)),
    ]


def send_bytes_in_chunks(payload: bytes) -> Iterator[services_pb2.Observation]:
    """按 LeRobot 官方 2 MiB 分块规则发送双相机观测。"""
    buffer = io.BytesIO(payload)
    total = len(payload)
    sent = 0
    while sent < total:
        if sent + CHUNK_SIZE >= total:
            transfer_state = services_pb2.TRANSFER_END
        elif sent == 0:
            transfer_state = services_pb2.TRANSFER_BEGIN
        else:
            transfer_state = services_pb2.TRANSFER_MIDDLE
        data = buffer.read(min(CHUNK_SIZE, total - sent))
        sent += len(data)
        yield services_pb2.Observation(transfer_state=transfer_state, data=data)


class IsaacLabAsyncPolicyClient:
    """复用 LeRobot RobotClient 的握手、action queue 和 chunk 聚合语义。"""

    def __init__(
        self,
        *,
        server_address: str,
        policy_path: str,
        policy_device: str,
        chunk_size_threshold: float,
        aggregate_fn_name: str,
        timeout_s: float,
        joint_names: list[str],
        image_shape: tuple[int, int, int],
        camera_keys: list[str] | None = None,
        policy_type: str | None = None,
        actions_per_chunk: int | None = None,
        rename_map: dict[str, str] | None = None,
        rtc_enabled: bool = False,
        rtc_execution_horizon: int = 10,
        rtc_max_guidance_weight: float = 10.0,
        rtc_prefix_attention_schedule: str = "LINEAR",
        num_steps: int | None = None,
        compile_model: bool = False,
        fps: float = 30.0,
        image_compression: str = "none",
        jpeg_quality: int = 90,
    ) -> None:
        if image_compression not in ("none", "jpeg") or not 1 <= jpeg_quality <= 100:
            raise ValueError("Invalid image compression or JPEG quality")
        self.image_compression = image_compression
        self.jpeg_quality = jpeg_quality
        self.rtc_enabled = rtc_enabled
        self.rtc_execution_horizon = rtc_execution_horizon
        self.fps = fps
        self._chunk_id = None
        self._chunk_start = 0
        self._request_id = 0
        self._request_times = {}
        self._samples = {key: [] for key in ("upload_ms", "server_infer_ms", "rtt_ms", "discarded_frames")}
        self.timeout_s = timeout_s
        self.actions_per_chunk = actions_per_chunk
        self.chunk_size_threshold = chunk_size_threshold
        aggregate_fn_name = "latest_only" if rtc_enabled else aggregate_fn_name
        self.aggregate_fn_name = aggregate_fn_name
        self.aggregate_fn = AGGREGATE_FUNCTIONS.get(aggregate_fn_name)
        if aggregate_fn_name != "crossfade" and self.aggregate_fn is None:
            raise ValueError(f"Unknown aggregation: {aggregate_fn_name}")
        self.camera_keys = list(camera_keys or ("front", "wrist"))

        self.action_queue: Queue[TimedAction] = Queue()
        self.action_queue_lock = threading.Lock()
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        self.action_chunk_size = -1

        self.must_go = threading.Event()
        self.must_go.set()
        self.shutdown_event = threading.Event()
        self.observation_queue: Queue[dict[str, Any]] = Queue(maxsize=1)
        self.observation_pending = threading.Event()
        self.chunk_request_pending = threading.Event()
        self.chunk_request_started_at = 0.0
        self.minimum_action_timestamp = 0.0

        self.receiver_thread: threading.Thread | None = None
        self.sender_thread: threading.Thread | None = None

        self.received_chunks = 0
        self.sent_observations = 0
        self.dropped_observations = 0
        self.last_error: str | None = None

        self.metrics_lock = threading.Lock()
        self.latest_upload_ms = 0.0
        self.total_upload_ms = 0.0
        self.minimum_upload_ms = float("inf")
        self.maximum_upload_ms = 0.0
        self.latest_chunk_latency_ms = 0.0
        self.total_chunk_latency_ms = 0.0
        self.minimum_chunk_latency_ms = float("inf")
        self.maximum_chunk_latency_ms = 0.0

        lerobot_features: dict[str, dict[str, Any]] = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(joint_names),),
                "names": [f"{name}.pos" for name in joint_names],
            }
        }
        for cam_key in self.camera_keys:
            lerobot_features[f"observation.images.{cam_key}"] = {
                "dtype": "image",
                "shape": image_shape,
                "names": ["height", "width", "channels"],
            }

        self.policy_setup = {
            "rtc_enabled": rtc_enabled,
            "rtc_execution_horizon": rtc_execution_horizon,
            "rtc_max_guidance_weight": rtc_max_guidance_weight,
            "rtc_prefix_attention_schedule": rtc_prefix_attention_schedule,
            "num_steps": num_steps,
            "compile_model": compile_model,
            "policy_type": policy_type,
            "pretrained_name_or_path": policy_path,
            "lerobot_features": lerobot_features,
            "actions_per_chunk": actions_per_chunk,
            "device": policy_device,
            "rename_map": dict(rename_map) if rename_map else None,
        }

        self.channel = grpc.insecure_channel(
            server_address,
            options=grpc_channel_options(initial_backoff="0.0333s"),
        )
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)

    @property
    def running(self) -> bool:
        return not self.shutdown_event.is_set()

    def start(self) -> None:
        """执行官方 Ready/SendPolicyInstructions 握手并启动收发线程。"""
        self.stub.Ready(services_pb2.Empty(), timeout=self.timeout_s)
        request = services_pb2.PolicySetup(
            data=pickle.dumps(self.policy_setup, protocol=pickle.HIGHEST_PROTOCOL)
        )
        self.stub.SendPolicyInstructions(request, timeout=max(self.timeout_s, 120.0))
        self.shutdown_event.clear()

        self.receiver_thread = threading.Thread(
            target=self._receive_actions_loop,
            name="lerobot-action-receiver",
            daemon=True,
        )
        self.sender_thread = threading.Thread(
            target=self._send_observations_loop,
            name="lerobot-observation-sender",
            daemon=True,
        )
        self.receiver_thread.start()
        self.sender_thread.start()

    def stop(self) -> None:
        self.shutdown_event.set()
        self.channel.close()
        if self.sender_thread is not None:
            self.sender_thread.join(timeout=2.0)
        if self.receiver_thread is not None:
            self.receiver_thread.join(timeout=2.0)

    def reset(self) -> None:
        """清空本地队列；调用 Ready 清空服务端观测队列但不重载模型。"""
        self.minimum_action_timestamp = time.time()
        with self.action_queue_lock:
            self.action_queue = Queue()
        with self.latest_action_lock:
            self.latest_action = -1
        while not self.observation_queue.empty():
            try:
                self.observation_queue.get_nowait()
            except Empty:
                break
        self.action_chunk_size = -1
        self.observation_pending.clear()
        self.chunk_request_pending.clear()
        self.must_go.set()
        self.stub.Ready(services_pb2.Empty(), timeout=self.timeout_s)

    def queue_size(self) -> int:
        with self.action_queue_lock:
            return self.action_queue.qsize()

    def ready_to_send_observation(self) -> bool:
        """队列降到阈值后请求下一段 action chunk。"""
        if self.observation_pending.is_set():
            return False
        if self.chunk_request_pending.is_set():
            if time.perf_counter() - self.chunk_request_started_at <= self.timeout_s:
                return False
            self.chunk_request_pending.clear()
            self.last_error = f"动作块请求超过 {self.timeout_s:.1f} 秒，正在重试。"
        if self.action_chunk_size < 1:
            return self.sent_observations == 0
        with self.action_queue_lock:
            return self.action_queue.qsize() / self.action_chunk_size <= self.chunk_size_threshold

    def send_observation(self, raw_observation: dict[str, Any]) -> None:
        """将最新观测交给上传线程，避免网络传输阻塞仿真主循环。"""
        with self.latest_action_lock:
            latest_action = self.latest_action
        must_go = self.must_go.is_set()

        timed_observation = {
            "timestamp": time.time(),
            "timestep": latest_action + 1,
            "must_go": must_go,
            "observation": raw_observation,
        }
        self._request_id += 1
        timed_observation["request_id"] = self._request_id
        if self.rtc_enabled:
            timed_observation.update(self._rtc_metadata())
            if "prev_chunk_consumed_steps" in timed_observation:
                timed_observation["timestep"] = timed_observation.pop("rtc_timestep")
        self.observation_pending.set()
        self.chunk_request_pending.set()
        self.chunk_request_started_at = time.perf_counter()

        try:
            self.observation_queue.put_nowait(timed_observation)
        except Full:
            self.observation_queue.get_nowait()
            self.observation_queue.put_nowait(timed_observation)
            self.dropped_observations += 1

        if must_go:
            self.must_go.clear()

    def _send_observations_loop(self) -> None:
        while self.running:
            try:
                timed_observation = self.observation_queue.get(timeout=0.1)
            except Empty:
                continue

            upload_started = time.perf_counter()
            with self.metrics_lock:
                self._request_times[timed_observation["request_id"]] = upload_started
            try:
                timed_observation["observation"] = encode_observation(
                    timed_observation["observation"], self.image_compression, self.jpeg_quality)
                payload = pickle.dumps(timed_observation, protocol=pickle.HIGHEST_PROTOCOL)
                self.stub.SendObservations(send_bytes_in_chunks(payload), timeout=self.timeout_s)
                upload_ms = (time.perf_counter() - upload_started) * 1000.0
                with self.metrics_lock:
                    self._samples["upload_ms"].append(upload_ms)
                    self.latest_upload_ms = upload_ms
                    self.total_upload_ms += upload_ms
                    self.minimum_upload_ms = min(self.minimum_upload_ms, upload_ms)
                    self.maximum_upload_ms = max(self.maximum_upload_ms, upload_ms)
                self.sent_observations += 1
                self.last_error = None
            except grpc.RpcError as exc:
                self.last_error = f"{exc.code().name}: {exc.details()}"
                self.chunk_request_pending.clear()
                if timed_observation["must_go"]:
                    self.must_go.set()
            finally:
                if self.observation_queue.empty():
                    self.observation_pending.clear()

    def _receive_actions_loop(self) -> None:
        while self.running:
            try:
                response = self.stub.GetActions(
                    services_pb2.Empty(),
                    timeout=max(self.timeout_s, 3.0),
                )
                if not response.data:
                    continue
                payload = pickle.loads(response.data)  # nosec B301: trusted policy server only.
                incoming_actions = [
                    TimedAction(
                        timestamp=float(item["timestamp"]),
                        timestep=int(item["timestep"]),
                        action=torch.as_tensor(np.asarray(item["action"], dtype=np.float32)),
                    )
                    for item in payload
                ]
                # 丢弃 reset 之前发出的旧 chunk。
                if not incoming_actions or incoming_actions[0].timestamp < self.minimum_action_timestamp:
                    continue

                chunk_latency_ms = max(0.0, (time.time() - incoming_actions[0].timestamp) * 1000.0)
                with self.metrics_lock:
                    self.latest_chunk_latency_ms = chunk_latency_ms
                    self.total_chunk_latency_ms += chunk_latency_ms
                    self.minimum_chunk_latency_ms = min(self.minimum_chunk_latency_ms, chunk_latency_ms)
                    self.maximum_chunk_latency_ms = max(self.maximum_chunk_latency_ms, chunk_latency_ms)

                with self.metrics_lock:
                    started = self._request_times.pop(payload[0].get("request_id"), None)
                    if started is not None:
                        self._samples["rtt_ms"].append((time.perf_counter() - started) * 1000)
                    if "server_infer_ms" in payload[0]:
                        self._samples["server_infer_ms"].append(payload[0]["server_infer_ms"])
                self._aggregate_action_queues(incoming_actions, payload[0].get("chunk_id"), payload[0].get("obs_timestep"))
                self.action_chunk_size = max(self.action_chunk_size, len(incoming_actions))
                self.received_chunks += 1
                self.last_error = None
                self.chunk_request_pending.clear()
                self.must_go.set()
            except grpc.RpcError as exc:
                if not self.running:
                    break
                if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                    continue
                self.last_error = f"{exc.code().name}: {exc.details()}"
                time.sleep(0.1)

    def latency_metrics(self) -> dict[str, float]:
        """返回远程传输和 action chunk 的累计延迟指标。"""
        with self.metrics_lock:
            return {
                "latest_upload_ms": self.latest_upload_ms,
                "average_upload_ms": self.total_upload_ms / max(self.sent_observations, 1),
                "minimum_upload_ms": 0.0 if self.sent_observations == 0 else self.minimum_upload_ms,
                "maximum_upload_ms": self.maximum_upload_ms,
                "latest_chunk_latency_ms": self.latest_chunk_latency_ms,
                "average_chunk_latency_ms": self.total_chunk_latency_ms / max(self.received_chunks, 1),
                "minimum_chunk_latency_ms": 0.0 if self.received_chunks == 0 else self.minimum_chunk_latency_ms,
                "maximum_chunk_latency_ms": self.maximum_chunk_latency_ms,
            }

    def _aggregate_action_queues(self, incoming_actions: list[TimedAction], chunk_id=None, obs_timestep=None) -> None:
        """逐 timestep 聚合重叠 chunk。"""
        # Lock consumption through replacement so a concurrently popped action cannot reappear.
        with self.action_queue_lock, self.latest_action_lock:
            current = {item.timestep: item.action for item in self.action_queue.queue}
            future_queue = Queue()
            discarded = max(0, self.latest_action + 1 - (incoming_actions[0].timestep if obs_timestep is None else obs_timestep))
            overlap_idx = 0
            for item in incoming_actions:
                if item.timestep <= self.latest_action:
                    continue
                if item.timestep in current:
                    if self.aggregate_fn_name == "crossfade":
                        weight = min(1.0, (overlap_idx + 1) / 9.0)
                        item.action = (1 - weight) * current[item.timestep] + weight * item.action
                    else:
                        item.action = self.aggregate_fn(current[item.timestep], item.action)
                    overlap_idx += 1
                future_queue.put(item)
            if future_queue.empty():
                # Ignore fully stale/late chunks so they neither wipe remaining actions nor corrupt RTC state.
                return
            self.action_queue = future_queue
            self._chunk_id = chunk_id
            self._chunk_start = incoming_actions[0].timestep
        with self.metrics_lock:
            self._samples["discarded_frames"].append(discarded)

    def _rtc_metadata(self) -> dict:
        with self.action_queue_lock:
            remaining = list(self.action_queue.queue)
            if not remaining or self._chunk_id is None:
                return {}
            metadata = dict(rtc_timestep=remaining[0].timestep, prev_chunk_id=self._chunk_id,
                            prev_chunk_consumed_steps=remaining[0].timestep - self._chunk_start,
                            prev_chunk_left_over=[item.action.tolist() for item in remaining],
                            execution_horizon=self.rtc_execution_horizon)
        with self.metrics_lock:
            samples = self._samples["rtt_ms"]
            avg_rtt_s = float(np.mean(samples)) / 1000 if samples else 0
            frames = self._samples["discarded_frames"][-5:]
            delay = float(np.mean(frames)) if frames else avg_rtt_s * self.fps
        metadata["inference_delay"] = max(1, round(delay))
        return metadata

    def get_latency_summary(self) -> dict:
        with self.metrics_lock:
            result = {}
            for key, values in self._samples.items():
                result[f"avg_{key}"] = float(np.mean(values)) if values else 0.0
                result[f"p95_{key}"] = float(np.percentile(values, 95)) if values else 0.0
                result[f"count_{key}"] = len(values)
            result.update(total_chunks=self.received_chunks, dropped_observations=self.dropped_observations)
            return result

    def pop_action(self) -> torch.Tensor | None:
        with self.action_queue_lock:
            if self.action_queue.empty():
                return None
            timed_action = self.action_queue.get_nowait()
            with self.latest_action_lock:
                self.latest_action = timed_action.timestep
        return timed_action.action
