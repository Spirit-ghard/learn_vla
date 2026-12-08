#!/usr/bin/env python3
"""持续运行已注册的 LWH IsaacLab 场景，用于查看仿真环境。"""

from __future__ import annotations

import argparse
import signal
import traceback

from isaac_runtime import ensure_isaac_runtime

ensure_isaac_runtime()

from isaaclab.app import AppLauncher  # noqa: E402
from sim_helpers import RateLimiter, require_task_arg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 LWH IsaacLab 仿真场景。")
    parser.add_argument(
        "--id",
        "--task",
        dest="task",
        default=None,
        help="[必填] 场景短 ID（fruits=多物体水果碗盘场景 / table=原单杆场景）或完整 Gym 任务名。",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="仿真环境数量。")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.task = require_task_arg(parser, args.task)
    args.enable_cameras = True
    return args


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import lwh_isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_teleop_device("keyboard")
    env_cfg.recorders = None

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    interrupted = False

    def handle_sigint(_signum, _frame) -> None:
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, handle_sigint)
    try:
        env.reset()
        action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            dtype=torch.float32,
            device=env.device,
        )
        rate_limiter = RateLimiter(simulation_app, 1.0 / env.step_dt)
        print(
            f"[仿真] 已启动：task={args_cli.task} num_envs={env.num_envs} "
            f"control_hz={1.0 / env.step_dt:.1f}",
            flush=True,
        )
        while simulation_app.is_running() and not interrupted:
            with torch.inference_mode():
                env.step(action)
            rate_limiter.sleep(env, render_during_wait=True)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        env.close()

    print("[仿真] 已停止", flush=True)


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
