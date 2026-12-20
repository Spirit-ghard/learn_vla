#!/usr/bin/env python3
"""SO101 IsaacLab 遥操作入口（支持键盘与真实 Leader 臂；传入 --record 转入录制）。"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import traceback
from pathlib import Path

from isaac_runtime import ensure_isaac_runtime

# `--record` 直接复用 record_hdf5.py，避免两份脚本重复维护录制参数。
if "--record" in sys.argv[1:]:
    record_script = Path(__file__).resolve().with_name("record_hdf5.py")
    forwarded = [arg for arg in sys.argv[1:] if arg != "--record"]
    os.execv(sys.executable, [sys.executable, str(record_script), *forwarded])

ensure_isaac_runtime()

from isaaclab.app import AppLauncher  # noqa: E402
from sim_helpers import (  # noqa: E402
    RateLimiter,
    add_teleop_args,
    configure_sim_env_cfg,
    configure_viewport_to_camera,
    create_teleop_device,
    require_task_arg,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用键盘或 SO101 Leader 遥操作仿真机械臂。")
    add_teleop_args(parser)
    parser.add_argument("--record", action="store_true", help="将本次遥操作转为 HDF5 录制会话。")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.headless:
        parser.error("遥操作需要 GUI 窗口，请不要传入 --headless。")
    args.task = require_task_arg(parser, args.task)
    args.enable_cameras = True
    if args.rendering_mode is None and args.teleop_rendering_mode is not None:
        args.rendering_mode = args.teleop_rendering_mode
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
    env_cfg.use_teleop_device(args_cli.teleop_device)
    configure_sim_env_cfg(
        env_cfg,
        camera_mode=args_cli.camera_mode,
        ground_mode=args_cli.ground_mode,
        render_interval=args_cli.teleop_render_interval,
        quality=args_cli.quality,
        antialiasing_mode=args_cli.teleop_antialiasing_mode,
        rendering_mode=args_cli.teleop_rendering_mode,
        enable_dr=not args_cli.no_dr,
        enable_visual_dr=args_cli.visual_dr and not args_cli.no_visual_dr,
        num_slots=args_cli.num_slots,
    )

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    teleop = create_teleop_device(env, args_cli)

    pending_reset: str | None = None
    interrupted = False

    def request_reset(outcome: str) -> None:
        nonlocal pending_reset
        pending_reset = outcome

    def handle_sigint(_signum, _frame) -> None:
        nonlocal interrupted
        interrupted = True

    teleop.add_callback("R", lambda: request_reset("failure"))
    teleop.add_callback("N", lambda: request_reset("success"))
    teleop.display_controls()

    previous_handler = signal.signal(signal.SIGINT, handle_sigint)
    control_steps = 0
    reset_count = 0
    was_started = False
    rate_limiter = RateLimiter(simulation_app, 60.0)

    try:
        env.reset()
        configure_viewport_to_camera(env, "front", 640, 480)
        teleop.reset()
        print(
            f"[遥操作] 已就绪：task={args_cli.task} device={args_cli.teleop_device} "
            f"camera_mode={args_cli.camera_mode} control_hz=60.0",
            flush=True,
        )

        while simulation_app.is_running() and not interrupted:
            render_during_wait = False
            with torch.inference_mode():
                action = teleop.advance()
                if teleop.started and not was_started:
                    print("[遥操作] 开始控制", flush=True)
                was_started = teleop.started

                if pending_reset is not None or isinstance(action, dict):
                    outcome = pending_reset or "unspecified"
                    env.reset()
                    teleop.reset()
                    reset_count += 1
                    pending_reset = None
                    render_during_wait = True
                    print(f"[遥操作] 已重置：outcome={outcome} count={reset_count}", flush=True)
                elif action is None:
                    # 按 B 之前仍需渲染，Omniverse 才能持续派发键盘事件。
                    env.sim.render()
                    render_during_wait = True
                else:
                    env.step(action)
                    control_steps += 1

            rate_limiter.sleep(env, render_during_wait=render_during_wait)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        teleop.disconnect()
        env.close()

    print(f"[遥操作] 已停止：steps={control_steps} resets={reset_count}", flush=True)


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
