"""IsaacLab 仿真脚本共用的环境配置、限速器与遥操作设备构造工具。"""

from __future__ import annotations

import argparse
import time

TASK_ALIASES: dict[str, str] = {
    "fruits": "Lwh-SO101-Fruits-v0",
    "table": "Lwh-SO101-Table-v0",
}

TASK_DESCRIPTIONS: dict[str, str] = {
    "fruits": "多物体水果碗盘场景（Lwh-SO101-Fruits-v0）",
    "table": "原单杆场景（Lwh-SO101-Table-v0）",
}


def configure_viewport_to_camera(env, camera_name: str = "front", width: int = 640, height: int = 480) -> bool:
    """将 GUI 主 viewport 对齐到场景相机；headless 或 API 不可用时安全跳过。"""
    try:
        camera = env.scene[camera_name]
        prim_path = str(camera.cfg.prim_path).replace("{ENV_REGEX_NS}", "/World/envs/env_0")
        import omni.kit.viewport.utility as viewport_utility
        window = viewport_utility.get_active_viewport_window()
        if window is None:
            return False
        api = window.viewport_api
        api.camera_path = prim_path
        if hasattr(api, "resolution"):
            api.resolution = (width, height)
        if hasattr(api, "resolution_scale"):
            api.resolution_scale = 1.0
        if hasattr(api, "fill_frame"):
            api.fill_frame = False
        print(f"[Viewport] camera={prim_path} resolution={getattr(api, 'resolution', None)} fill_frame={getattr(api, 'fill_frame', None)}", flush=True)
        return True
    except Exception as exc:
        print(f"[Viewport] skipped: {exc}", flush=True)
        return False


def resolve_task_name(task_or_alias: str) -> str:
    """将简短场景 ID（如 table / fruits）解析为完整的 Gym 任务名。"""
    return TASK_ALIASES.get(task_or_alias.strip().lower(), task_or_alias)


def format_task_choices() -> str:
    """格式化可选仿真场景列表，用于缺参报错提示。"""
    lines = [f"  - {alias:<8} -> {TASK_DESCRIPTIONS.get(alias, full_name)}" for alias, full_name in TASK_ALIASES.items()]
    return "\n".join(lines)


def require_task_arg(parser: argparse.ArgumentParser, raw_task: str | None) -> str:
    """校验必填参数 --task，缺失时打印可选场景列表与示例。"""
    if raw_task is None or not raw_task.strip():
        parser.error(
            "缺少必填参数 --task（仿真场景）。\n"
            "可选场景短 ID：\n"
            f"{format_task_choices()}\n"
            "也可以直接传入完整 Gym 任务名。示例：--task fruits"
        )
    return resolve_task_name(raw_task)


def require_prompt_arg(parser: argparse.ArgumentParser, raw_prompt: str | None, *, purpose: str) -> str:
    """校验必填参数 --prompt / --task_description，缺失时给出各场景示例。"""
    if raw_prompt is None or not raw_prompt.strip():
        parser.error(
            f"缺少必填参数 --prompt（{purpose}）。\n"
            "常用示例：\n"
            '  - fruits 场景：--prompt "Pick up the orange and place it in the red bowl."\n'
            '  - table  场景：--prompt "Move the rod into the placement tray."'
        )
    return raw_prompt.strip()


class RateLimiter:
    """按固定频率限制主循环速率，等待期间按需刷新窗口渲染。"""

    def __init__(self, simulation_app, hz: float) -> None:
        self._app = simulation_app
        self._period = 1.0 / hz
        self._next_step = time.perf_counter()

    def reset(self) -> None:
        self._next_step = time.perf_counter()

    def sleep(self, env=None, *, render_during_wait: bool = False) -> None:
        self._next_step += self._period
        while self._app.is_running():
            remaining = self._next_step - time.perf_counter()
            if remaining <= 0.0:
                break
            time.sleep(min(remaining, 0.005 if render_during_wait else self._period))
            if render_during_wait and env is not None:
                env.sim.render()

        if self._next_step < time.perf_counter() - self._period:
            self._next_step = time.perf_counter()


def configure_sim_env_cfg(
    env_cfg,
    *,
    camera_mode: str,
    ground_mode: str = "off",
    render_interval: int = 2,
    quality: bool = False,
    antialiasing_mode: str | None = None,
    rendering_mode: str | None = None,
    disable_timeout: bool = True,
    enable_dr: bool = True,
    enable_visual_dr: bool = False,
    num_slots: int = 4,
    target_object: str | None = None,
) -> None:
    """按运行参数统一裁剪相机、地面、渲染间隔和超时配置。"""
    cameras_to_remove = {
        "front": ("wrist", "overview"),
        "dual": ("overview",),
        "triple": (),
    }[camera_mode]
    for name in cameras_to_remove:
        delattr(env_cfg.scene, name)
        delattr(env_cfg.observations.policy, name)

    if ground_mode == "off":
        delattr(env_cfg.scene, "ground")

    env_cfg.recorders = None
    env_cfg.sim.render_interval = render_interval * max(1, int(getattr(env_cfg, "decimation", 1)))

    if quality:
        env_cfg.sim.render.antialiasing_mode = "FXAA"
        env_cfg.sim.render.rendering_mode = "quality"
    else:
        if antialiasing_mode is not None:
            env_cfg.sim.render.antialiasing_mode = antialiasing_mode
        if rendering_mode is not None:
            env_cfg.sim.render.rendering_mode = rendering_mode

    if disable_timeout:
        env_cfg.terminations.time_out = None

    if not enable_dr and hasattr(env_cfg, "set_domain_randomization"):
        env_cfg.set_domain_randomization(False)
    else:
        if hasattr(env_cfg, "set_visual_dr"):
            env_cfg.set_visual_dr(enable_visual_dr)
        if hasattr(env_cfg, "set_num_slots"):
            if target_object is None:
                env_cfg.set_num_slots(num_slots)
            else:
                env_cfg.set_num_slots(num_slots, target_object=target_object)

    if hasattr(env_cfg, "sync_physx_gpu_buffers"):
        env_cfg.sync_physx_gpu_buffers()
    else:
        from lwh_isaaclab_tasks.tasks.physx_utils import configure_physx_gpu_buffers

        configure_physx_gpu_buffers(env_cfg.sim.physx, env_cfg.scene.num_envs)


def add_teleop_args(parser: argparse.ArgumentParser) -> None:
    """为 teleop.py 和 record_hdf5.py 添加共用的仿真与遥操作参数。"""
    parser.add_argument(
        "--id",
        "--task",
        dest="task",
        default=None,
        help="[必填] 场景短 ID（fruits=多物体水果碗盘场景 / table=原单杆场景）或完整 Gym 任务名。",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="仿真环境数量。")
    parser.add_argument(
        "--teleop_device",
        default="so101leader",
        choices=["keyboard", "so101leader"],
        help="遥操作输入设备（so101leader 读取真实 Leader 臂，仅驱动仿真）。",
    )
    parser.add_argument(
        "--camera_mode",
        default="dual",
        choices=["front", "dual", "triple"],
        help="相机模式：front=单前视，dual=front+wrist，triple=额外保留 overview 观察视角。",
    )
    parser.add_argument("--ground_mode", default="off", choices=["off", "on"], help="是否启用大地面。")
    parser.add_argument("--teleop_render_interval", type=int, default=2, help="每次渲染对应的物理步数。")
    parser.add_argument("--teleop_antialiasing_mode", default=None, choices=["Off", "TAA", "FXAA", "DLSS"])
    parser.add_argument("--teleop_rendering_mode", default=None, choices=["performance", "balanced", "quality"])
    parser.add_argument("--quality", action="store_true", help="使用 FXAA 与 quality 渲染预设。")
    parser.add_argument(
        "--no_dr",
        action="store_true",
        help="关闭全部 reset 随机化（含物体位姿与 5 项 Sim2Real DR，每次重置为完全固定的默认场景）。",
    )
    parser.add_argument(
        "--no_visual_dr",
        action="store_true",
        help="兼容参数，关闭光照/桌面/物体材质外观 DR。",
    )
    parser.add_argument(
        "--visual_dr",
        action="store_true",
        help="启用光照、桌面和物体材质外观 DR，默认关闭。",
    )
    parser.add_argument(
        "--num_slots",
        type=int,
        default=4,
        choices=[2, 4],
        help="槽位随机模式（仅 fruits 场景生效）：4=全 4 槽位拉丁方阵均衡；2=Slot 0 与 Slot 2 严格 1:1 互换并保留其余 3 个水果。",
    )
    parser.add_argument("--leader_port", default="/dev/ttyACM1", help="SO101 Leader 串口（默认 /dev/ttyACM1）。")
    parser.add_argument("--leader_calibration", default=None, help="SO101 Leader 标定 JSON 路径。")
    parser.add_argument("--leader_id", default=None, help="LeRobot 缓存中的 Leader 标定 ID。")
    parser.add_argument("--leader_start_immediately", action="store_true", help="启动后立即进入激活状态。")
    parser.add_argument("--leader_keep_torque", action="store_true", help="连接时不关闭 Leader 电机扭矩。")
    parser.add_argument("--leader_skip_handshake", action="store_true", help="跳过 Leader 电机 ping 自检。")


def create_teleop_device(env, args: argparse.Namespace):
    """根据命令行参数创建键盘或真实 SO101 Leader 遥操作设备。"""
    from devices import SO101Keyboard, SO101LeaderArm, resolve_leader_calibration_path

    if args.teleop_device == "keyboard":
        return SO101Keyboard(env)

    calibration_path = resolve_leader_calibration_path(args.leader_calibration, args.leader_id)
    teleop = SO101LeaderArm(
        env,
        port=args.leader_port,
        calibration_path=calibration_path,
        start_immediately=args.leader_start_immediately,
        disable_torque_on_connect=not args.leader_keep_torque,
        handshake=not args.leader_skip_handshake,
    )
    print(
        f"[Leader] 已连接：port={args.leader_port} calibration={calibration_path} "
        f"torque_disabled={not args.leader_keep_torque}",
        flush=True,
    )
    return teleop
