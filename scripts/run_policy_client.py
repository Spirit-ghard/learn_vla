#!/usr/bin/env python3
"""在 IsaacLab SO101 任务中异步评估 LeRobot 策略。"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import traceback
import weakref
from pathlib import Path
from typing import Any

from isaac_runtime import ensure_isaac_runtime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE_CONFIG_PATH = PROJECT_ROOT / "configs/remote_policy_server_config.py"
DEFAULT_POLICY_CAMERAS = ("front", "wrist")

ensure_isaac_runtime()

from isaaclab.app import AppLauncher  # noqa: E402
from sim_helpers import (  # noqa: E402
    configure_sim_env_cfg,
    configure_viewport_to_camera,
    require_prompt_arg,
    require_task_arg,
)


def load_remote_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    config = runpy.run_path(str(path))
    if config.get("password"):
        path.chmod(0o600)
    return config


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--remote_config", default=str(DEFAULT_REMOTE_CONFIG_PATH))
    config_args, _ = config_parser.parse_known_args()
    remote_config_path = Path(config_args.remote_config).expanduser().resolve()
    remote_config = load_remote_config(remote_config_path)
    remote_enabled = bool(remote_config.get("enabled", False))

    parser = argparse.ArgumentParser(description="在 IsaacLab 中运行 LeRobot 异步策略推理（模型参数由服务端权重自动解析）。")
    parser.add_argument("--remote_config", default=str(remote_config_path), help="远程 SSH 与策略服务配置文件。")
    parser.add_argument("--local_policy_server", action="store_true", help="忽略远程配置，直接连接 --server_address。")
    parser.add_argument(
        "--task",
        default=None,
        help="[必填] 场景短 ID（fruits / table）或完整 Gym 任务名。",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="并行仿真环境数量。")
    parser.add_argument("--server_address", default="127.0.0.1:8080", help="LeRobot 异步 gRPC 服务地址（HOST:PORT）。")
    parser.add_argument("--ssh_host", default=remote_config.get("host") if remote_enabled else None, help="SSH 服务器地址。")
    parser.add_argument("--ssh_port", type=int, default=remote_config.get("port", 22), help="SSH 服务器端口。")
    parser.add_argument("--ssh_user", default=remote_config.get("user", "root"), help="SSH 登录用户。")
    parser.add_argument("--ssh_local_port", type=int, default=remote_config.get("local_port", 18080), help="本地隧道端口。")
    parser.add_argument("--ssh_remote_port", type=int, default=remote_config.get("remote_port", 8080), help="远端服务端口。")
    parser.add_argument("--ssh_connect_timeout_s", type=float, default=60.0, help="SSH 隧道建立超时时间（秒）。")
    parser.add_argument(
        "--id",
        dest="policy_id",
        default=remote_config.get("policy_id") if remote_enabled else None,
        help="远端/本地权重目录中的模型 ID（必填，除非传 --policy_path 或在 remote_config 中配置）。",
    )
    parser.add_argument(
        "--policy_path",
        default=None,
        help="可选：显式指定完整 checkpoint 路径（设置后覆盖 --id）。",
    )
    parser.add_argument(
        "--policy_type",
        default=None,
        help="可选覆盖（如 smolvla / act / pi0 / diffusion）：留空时自动从权重 config.json 读取。",
    )
    parser.add_argument("--policy_device", default=remote_config.get("policy_device", "cuda"), help="服务端推理设备。")
    parser.add_argument(
        "--actions_per_chunk",
        type=int,
        default=None,
        help="可选覆盖（如 25 / 50 / 60）：留空时自动使用权重训练时的长度，传入正整数即可手动覆盖。",
    )
    parser.add_argument("--image_compression", choices=("none", "jpeg"), default="jpeg")
    parser.add_argument("--jpeg_quality", type=int, default=90)
    parser.add_argument("--rtc", action="store_true", default=True)
    parser.add_argument("--no_rtc", dest="rtc", action="store_false")
    parser.add_argument("--rtc_execution_horizon", type=int, default=8)
    parser.add_argument("--rtc_max_guidance_weight", type=float, default=4.0)
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--compile_model", action="store_true")
    parser.add_argument("--chunk_size_threshold", type=float, default=0.72, help="队列低于该比例时预取下一块。")
    parser.add_argument(
        "--aggregate_fn_name",
        default=None,
        choices=["crossfade", "weighted_average", "latest_only", "average", "conservative"],
        help="重叠动作块的融合方式（留空时 RTC 默认 latest_only，非 RTC 默认 crossfade）。",
    )
    parser.add_argument("--policy_hz", type=float, default=30.0, help="动作队列消费频率（默认 30Hz，与录制频率一致）。")
    parser.add_argument("--timeout_s", type=float, default=5.0, help="gRPC 请求超时时间（秒）。")
    parser.add_argument("--camera_mode", default="dual", choices=["dual", "triple"], help="默认双相机 front+wrist；triple 额外保留 overview。")
    parser.add_argument("--ground_mode", default="off", choices=["off", "on"], help="是否启用大地面。")
    parser.add_argument("--render_interval", type=int, default=2, help="每次渲染对应的物理步数。")
    parser.add_argument("--max_action_delta", type=float, default=0.25, help="单步最大关节目标变化（rad），0 表示关闭。")
    parser.add_argument("--action_ema", type=float, default=0.0, help="可选机械臂关节一阶 EMA 平滑系数 (0,1]，如 0.7（0 表示关闭；夹爪保持原速）。")
    parser.add_argument(
        "--task_description",
        "--prompt",
        dest="task_description",
        default=None,
        help="[必填] 发送给策略的英文任务指令（需与训练一致）。",
    )
    parser.add_argument(
        "--rename_map",
        default=None,
        help="可选覆盖：JSON 格式相机键映射；留空时由服务端从权重 train_config.json / config.json 自动解析。",
    )
    parser.add_argument("--no_dr", action="store_true", help="关闭仿真 reset 域随机化（用于无 DR 对照验收）。")
    parser.add_argument("--no_visual_dr", action="store_true")
    parser.add_argument("--visual_dr", action="store_true", help="启用光照、桌面和物体材质外观 DR，默认关闭。")
    parser.add_argument("--num_slots", type=int, choices=(2, 4), default=4)
    parser.add_argument("--target_object", choices=("banana", "strawberry", "orange", "starfruit"), default=None)
    parser.add_argument("--rendering_mode", choices=("performance", "balanced", "quality"), default=None)
    parser.add_argument("--max_steps", type=int, default=0, help="最大仿真步数，0 表示持续运行。")
    parser.add_argument("--log_interval", type=int, default=60, help="状态日志间隔（仿真步）。")
    AppLauncher.add_app_launcher_args(parser)

    args = parser.parse_args()
    args.task = require_task_arg(parser, args.task)
    args.task_description = require_prompt_arg(
        parser,
        args.task_description,
        purpose="发送给策略的英文任务指令，需与训练数据一致",
    )
    args.ssh_password = remote_config.get("password") if remote_enabled else None
    if args.local_policy_server:
        args.ssh_host = None
        args.ssh_password = None
    if args.num_envs != 1:
        parser.error("异步策略客户端目前只支持 --num_envs 1。")
    args.policy_target = args.policy_path or args.policy_id
    if not args.policy_target:
        local_ckpt_dir = PROJECT_ROOT / "scripts/remote_infer/checkpoints"
        local_ids = (
            sorted(p.name for p in local_ckpt_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
            if local_ckpt_dir.is_dir()
            else []
        )
        local_hint = f"\n本地 scripts/remote_infer/checkpoints/ 中检测到：{', '.join(local_ids)}" if local_ids else ""
        parser.error(
            "缺少必填参数 --id <模型ID> 或 --policy_path <权重路径>（未指定要加载的模型权重）。\n"
            "用法示例：\n"
            "  - 指定远端/目录中的模型 ID：--id smolvla_orange_red_bowl_20k\n"
            "  - 或直接指定完整权重路径：--policy_path /path/to/pretrained_model\n"
            "提示：远端权重通常位于 /root/gpufree-data/remote_infer_ckpt/<模型ID>；\n"
            "      也可在 configs/remote_policy_server_config.py 中配置 policy_id。"
            f"{local_hint}"
        )
    if args.rename_map is not None:
        parsed_rename_map = json.loads(args.rename_map)
        if not isinstance(parsed_rename_map, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in parsed_rename_map.items()
        ):
            parser.error("--rename_map 必须是字符串到字符串的 JSON 对象。")
        args.rename_map = parsed_rename_map
    args.enable_cameras = True
    return args


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import omni.appwindow  # noqa: E402
import torch  # noqa: E402

import lwh_isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from lwh_isaaclab_tasks.assets.so101_constants import SO101_JOINT_NAMES  # noqa: E402
from policy.async_client import IsaacLabAsyncPolicyClient  # noqa: E402


def port_is_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


class ManagedSshTunnel:
    """在客户端进程内维护 SSH 本地端口转发。"""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        user: str,
        password: str | None,
        local_port: int,
        remote_port: int,
        connect_timeout_s: float,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.local_port = local_port
        self.remote_port = remote_port
        self.connect_timeout_s = connect_timeout_s
        self.process: subprocess.Popen | None = None
        self.process_group = bool(password)

    def start(self) -> None:
        if self.password and shutil.which("sshpass") is None:
            raise RuntimeError("自动密码认证需要安装 sshpass。")
        if port_is_open("127.0.0.1", self.local_port):
            raise RuntimeError(f"本地端口 {self.local_port} 已被占用，请关闭旧隧道或修改 local_port。")

        ssh_command = [
            "ssh",
            "-N",
            "-p",
            str(self.port),
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-L",
            f"{self.local_port}:127.0.0.1:{self.remote_port}",
            f"{self.user}@{self.host}",
        ]
        password_path: str | None = None
        if self.password:
            password_fd, password_path = tempfile.mkstemp(prefix="lwh_ssh_", text=True)
            os.fchmod(password_fd, 0o600)
            with os.fdopen(password_fd, "w", encoding="utf-8") as password_file:
                password_file.write(f"{self.password}\n")
            command = ["sshpass", "-f", password_path, *ssh_command]
        else:
            command = ssh_command

        print(
            f"[远程连接] 正在建立 SSH 隧道：{self.user}@{self.host}:{self.port} "
            f"(本地 {self.local_port} -> 远端 {self.remote_port})",
            flush=True,
        )
        try:
            self.process = subprocess.Popen(command, start_new_session=self.process_group)
            deadline = time.perf_counter() + self.connect_timeout_s
            while time.perf_counter() < deadline:
                if (return_code := self.process.poll()) is not None:
                    raise RuntimeError(f"SSH 隧道尚未就绪便退出，返回码={return_code}。")
                if port_is_open("127.0.0.1", self.local_port):
                    print(f"[远程连接] SSH 隧道已建立：本地端口={self.local_port}", flush=True)
                    return
                time.sleep(0.1)
            self.stop()
            raise TimeoutError(f"SSH 隧道在 {self.connect_timeout_s:.1f} 秒内未能建立。")
        finally:
            if password_path is not None:
                Path(password_path).unlink(missing_ok=True)

    def _child_pids(self) -> list[int]:
        if self.process is None:
            return []
        pids: list[int] = []
        for child_file in Path(f"/proc/{self.process.pid}/task").glob("*/children"):
            try:
                pids.extend(int(token) for token in child_file.read_text().split())
            except OSError:
                continue
        return pids

    def stop(self) -> None:
        if self.process is None:
            return
        child_pids = self._child_pids()
        # sshpass 会把 ssh 放入独立 session，需要同时回收其子进程以释放本地转发端口。
        for pid in [*child_pids, self.process.pid]:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            self.process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            for pid in [*self._child_pids(), *child_pids, self.process.pid]:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.process.wait(timeout=1.0)
        self.process = None
        print("[远程连接] SSH 隧道已关闭", flush=True)


class PolicyKeyboard:
    """通过 Omniverse/Carb 键盘事件控制策略开始和场景重置。"""

    def __init__(self) -> None:
        self.start_requested = False
        self.reset_reason: str | None = None
        appwindow = omni.appwindow.get_default_app_window()
        self.input = carb.input.acquire_input_interface()
        self.keyboard = appwindow.get_keyboard()
        self.keyboard_sub = self.input.subscribe_to_keyboard_events(
            self.keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj.on_keyboard_event(event, *args),
        )

    def close(self) -> None:
        if self.keyboard_sub is not None:
            self.input.unsubscribe_to_keyboard_events(self.keyboard, self.keyboard_sub)
            self.keyboard_sub = None

    def consume_start(self) -> bool:
        requested = self.start_requested
        self.start_requested = False
        return requested

    def consume_reset(self) -> str | None:
        reason = self.reset_reason
        self.reset_reason = None
        return reason

    def on_keyboard_event(self, event, *args, **kwargs) -> None:
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return
        key_name = event.input.name
        if key_name == "B":
            self.start_requested = True
        elif key_name == "R":
            self.start_requested = False
            self.reset_reason = "失败"
        elif key_name == "N":
            self.start_requested = False
            self.reset_reason = "成功"

    def display_controls(self) -> None:
        print(
            "\n".join(
                [
                    "策略控制按键",
                    "  B：开始策略推理",
                    "  R：停止推理并重置（失败）",
                    "  N：停止推理并重置（成功）",
                    "  Ctrl+C：退出",
                ]
            ),
            flush=True,
        )


def to_uint8_image(image: torch.Tensor) -> np.ndarray:
    array = image[0].detach().cpu().numpy()[..., :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def raw_policy_observation(
    observations: dict[str, Any],
    task: str,
    camera_keys: tuple[str, ...] = DEFAULT_POLICY_CAMERAS,
) -> dict[str, Any]:
    """构造发送给 LeRobot PolicyServer 的硬件观测字典（默认外部 front + 腕部 wrist 相机）。"""
    policy_obs = observations["policy"]
    state = policy_obs["joint_pos"][0].detach().cpu().numpy().astype(np.float32)
    raw: dict[str, Any] = {f"{name}.pos": float(value) for name, value in zip(SO101_JOINT_NAMES, state, strict=True)}
    for cam_key in camera_keys:
        raw[cam_key] = to_uint8_image(policy_obs[cam_key])
    raw["task"] = task
    return raw


def warn_start_joint_deviation(observations, env) -> None:
    robot = env.scene["robot"]
    delta = (observations["policy"]["joint_pos"] - robot.data.default_joint_pos).abs()
    flat_index = int(delta.argmax().item())
    difference = float(delta.flatten()[flat_index].item())
    if difference > 0.30:
        joint = robot.joint_names[flat_index % delta.shape[-1]]
        print(f"[起始姿态警告] {joint} 偏差 {difference:.3f} rad > 0.30 rad；继续执行", flush=True)


def hold_current_joint_action(observations: dict[str, Any], device: str) -> torch.Tensor:
    return observations["policy"]["joint_pos"].detach().to(device=device, dtype=torch.float32).clone()


def clamp_action(
    action: torch.Tensor,
    *,
    device: str,
    previous_action: torch.Tensor,
    max_delta: float,
    action_ema: float = 0.0,
) -> torch.Tensor:
    action = action.reshape(1, -1).to(device=device, dtype=torch.float32)
    if 0.0 < action_ema < 1.0 and action.shape[1] > 1:
        action = action.clone()
        action[:, :-1] = action_ema * action[:, :-1] + (1.0 - action_ema) * previous_action[:, :-1]
    if max_delta > 0:
        action = previous_action + torch.clamp(action - previous_action, min=-max_delta, max=max_delta)
    return action


def main() -> None:
    env = None
    client: IsaacLabAsyncPolicyClient | None = None
    keyboard: PolicyKeyboard | None = None
    tunnel: ManagedSshTunnel | None = None
    interrupted = False

    def handle_sigint(_signum, _frame) -> None:
        nonlocal interrupted
        interrupted = True
        print("\n[策略客户端] 收到退出请求", flush=True)

    previous_handler = signal.signal(signal.SIGINT, handle_sigint)
    control_steps = 0
    queue_underflows = 0

    try:
        server_address = args_cli.server_address
        if args_cli.ssh_host:
            tunnel = ManagedSshTunnel(
                host=args_cli.ssh_host,
                port=args_cli.ssh_port,
                user=args_cli.ssh_user,
                password=args_cli.ssh_password,
                local_port=args_cli.ssh_local_port,
                remote_port=args_cli.ssh_remote_port,
                connect_timeout_s=args_cli.ssh_connect_timeout_s,
            )
            tunnel.start()
            server_address = f"127.0.0.1:{args_cli.ssh_local_port}"

        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
        env_cfg.use_teleop_device("so101leader")
        configure_sim_env_cfg(
            env_cfg,
            camera_mode=args_cli.camera_mode,
            ground_mode=args_cli.ground_mode,
            render_interval=args_cli.render_interval,
            enable_dr=not args_cli.no_dr,
            enable_visual_dr=args_cli.visual_dr and not args_cli.no_visual_dr,
            num_slots=args_cli.num_slots,
            target_object=args_cli.target_object,
            rendering_mode=args_cli.rendering_mode,
        )

        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        robot_joint_names = list(env.scene["robot"].joint_names)
        if robot_joint_names != list(SO101_JOINT_NAMES):
            raise ValueError(
                f"机器人关节顺序与 SO101_JOINT_NAMES 不一致：env={robot_joint_names} vs expected={SO101_JOINT_NAMES}"
            )

        with torch.inference_mode():
            observations, _ = env.reset()
        configure_viewport_to_camera(env, "front", 640, 480)
        active_cameras = tuple(key for key in DEFAULT_POLICY_CAMERAS if key in observations["policy"])
        if not active_cameras:
            raise RuntimeError(f"当前仿真观测中未找到任何策略相机：{DEFAULT_POLICY_CAMERAS}")
        first_cam = to_uint8_image(observations["policy"][active_cameras[0]])

        client = IsaacLabAsyncPolicyClient(
            server_address=server_address,
            policy_type=args_cli.policy_type,
            policy_path=args_cli.policy_target,
            policy_device=args_cli.policy_device,
            actions_per_chunk=args_cli.actions_per_chunk,
            chunk_size_threshold=args_cli.chunk_size_threshold,
            aggregate_fn_name=args_cli.aggregate_fn_name or ("latest_only" if args_cli.rtc else "crossfade"),
            image_compression=args_cli.image_compression,
                jpeg_quality=args_cli.jpeg_quality,
                rtc_enabled=args_cli.rtc,
            rtc_execution_horizon=args_cli.rtc_execution_horizon,
            rtc_max_guidance_weight=args_cli.rtc_max_guidance_weight,
            num_steps=args_cli.num_steps,
            compile_model=args_cli.compile_model,
            timeout_s=args_cli.timeout_s,
            joint_names=robot_joint_names,
            image_shape=tuple(first_cam.shape),
            camera_keys=list(active_cameras),
            rename_map=args_cli.rename_map,
            fps=args_cli.policy_hz,
        )
        print("[策略客户端] 正在加载策略模型（由服务端从 checkpoint 自动解析模型契约）", flush=True)
        client.start()

        control_hz = 1.0 / env.step_dt
        policy_interval_steps = max(1, round(control_hz / args_cli.policy_hz))
        keyboard = PolicyKeyboard()
        keyboard.display_controls()

        last_action = hold_current_joint_action(observations, env.device)
        policy_active = False
        start_pending = False
        expected_chunk_count = 0
        first_chunk_deadline = 0.0
        episode_steps = 0
        episode_started_at = time.perf_counter()

        print(
            f"[策略客户端] 已就绪，等待按 B 开始：任务={args_cli.task} "
            f"模型={args_cli.policy_target} 指令={args_cli.task_description!r} "
            f"相机={list(active_cameras)} 服务地址={server_address} "
            f"控制频率={control_hz:.1f}Hz 策略频率={control_hz / policy_interval_steps:.1f}Hz "
            f"每块动作数={args_cli.actions_per_chunk or 'auto'} 预取阈值={args_cli.chunk_size_threshold:.2f} "
            f"单步限幅={args_cli.max_action_delta:.2f}rad",
            flush=True,
        )

        while simulation_app.is_running() and not interrupted:
            tick_started = time.perf_counter()
            if args_cli.max_steps and control_steps >= args_cli.max_steps:
                break

            reset_reason = keyboard.consume_reset()
            start_requested = keyboard.consume_start()
            if reset_reason is not None:
                with torch.inference_mode():
                    observations, _ = env.reset()
                client.reset()
                last_action = hold_current_joint_action(observations, env.device)
                policy_active = False
                start_pending = False
                episode_steps = 0
                print(f"[策略客户端] 场景已重置：结果={reset_reason}，等待再次按 B", flush=True)

            if start_requested and not policy_active and not start_pending:
                warn_start_joint_deviation(observations, env)
                client.reset()
                expected_chunk_count = client.received_chunks + 1
                client.send_observation(
                    raw_policy_observation(observations, args_cli.task_description, active_cameras)
                )
                first_chunk_deadline = time.perf_counter() + max(args_cli.timeout_s, 10.0)
                start_pending = True
                print("[策略客户端] 已发送观测，正在等待首个动作块", flush=True)

            if not policy_active:
                if start_pending and client.received_chunks >= expected_chunk_count:
                    policy_active = True
                    start_pending = False
                    episode_steps = 0
                    episode_started_at = time.perf_counter()
                    print(f"[策略客户端] 策略已开始：初始队列={client.queue_size()}", flush=True)
                elif start_pending and time.perf_counter() >= first_chunk_deadline:
                    raise TimeoutError(
                        f"等待策略服务端首个动作块超时：{client.last_error or '服务端未返回明确错误'}"
                    )
                else:
                    env.sim.render()
                    time.sleep(1.0 / 60.0)
                    continue

            if control_steps % policy_interval_steps == 0:
                next_action = client.pop_action()
                if next_action is None:
                    queue_underflows += 1
                else:
                    last_action = clamp_action(
                        next_action,
                        device=env.device,
                        previous_action=last_action,
                        max_delta=args_cli.max_action_delta,
                        action_ema=args_cli.action_ema,
                    )

                if client.ready_to_send_observation():
                    client.send_observation(
                        raw_policy_observation(observations, args_cli.task_description, active_cameras)
                    )

            with torch.inference_mode():
                observations, _, terminated, truncated, _ = env.step(last_action)
            control_steps += 1
            episode_steps += 1

            if args_cli.log_interval and control_steps % args_cli.log_interval == 0:
                wall_hz = episode_steps / max(time.perf_counter() - episode_started_at, 1.0e-6)
                latency = client.latency_metrics()
                print(
                    f"[策略客户端] 步数={control_steps} 循环={wall_hz:.1f}Hz "
                    f"动作块={client.received_chunks} 队列={client.queue_size()} "
                    f"已发观测={client.sent_observations} 丢弃={client.dropped_observations} "
                    f"上传={latency['latest_upload_ms']:.1f}ms "
                    f"动作延迟={latency['latest_chunk_latency_ms']:.1f}ms "
                    f"欠载={queue_underflows} 错误={client.last_error or '无'}",
                    flush=True,
                )

            if bool(torch.any(torch.logical_or(terminated, truncated))):
                with torch.inference_mode():
                    observations, _ = env.reset()
                client.reset()
                last_action = hold_current_joint_action(observations, env.device)
                policy_active = False
                start_pending = False
                episode_steps = 0
                print(f"[策略客户端] 环境结束并已重置：累计步数={control_steps}，等待再次按 B", flush=True)

            time.sleep(max(0.0, 1.0 / control_hz - (time.perf_counter() - tick_started)))
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if keyboard is not None:
            keyboard.close()
        if client is not None:
            client.stop()
        if env is not None:
            env.close()
        if tunnel is not None:
            tunnel.stop()

    latency = client.latency_metrics() if client is not None else {}
    print(
        f"[策略客户端] 已停止：步数={control_steps} "
        f"动作块={client.received_chunks if client else 0} 队列欠载={queue_underflows} "
        f"平均上传={latency.get('average_upload_ms', 0.0):.1f}ms "
        f"平均动作延迟={latency.get('average_chunk_latency_ms', 0.0):.1f}ms",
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
