"""Pure-Python bootstrap for the pinned Isaac Sim runtime."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS_ROOT = PROJECT_ROOT / "source/lwh_isaaclab_tasks/lwh_isaaclab_tasks/assets"
RUNTIME_MARKER = "LWH_ISAAC_RUNTIME_READY"


def _without_robot_paths(value: str | None) -> list[str]:
    """移除宿主 shell 注入的 ROS/真实机器人路径，保持仿真进程隔离。"""
    if not value:
        return []
    return [
        entry
        for entry in value.split(os.pathsep)
        if entry and "soarm_ros" not in entry and not entry.startswith("/opt/ros/")
    ]


def _existing_paths(paths: list[Path]) -> list[str]:
    return [str(path) for path in paths if path.exists()]


def _resolve_target_python() -> Path:
    """优先使用当前已激活 Python；旧系统 Python 下尝试常见 Isaac conda 环境。"""
    configured = os.environ.get("LWH_ISAAC_PYTHON")
    if configured:
        return Path(configured).expanduser().resolve()
    if sys.version_info >= (3, 10):
        return Path(sys.executable).resolve()

    candidates = [
        Path.home() / "anaconda3/envs/isaac/bin/python",
        Path.home() / "miniconda3/envs/isaac/bin/python",
        Path.home() / "anaconda3/envs/lwh_isaac/bin/python",
        Path.home() / "miniconda3/envs/lwh_isaac/bin/python",
    ]
    if python310 := shutil.which("python3.10"):
        candidates.append(Path(python310))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return Path(sys.executable).resolve()


def _resolve_isaac_root() -> Path:
    """按优先级查找 Isaac Sim 根目录。"""
    candidates = [
        Path(os.environ[name]).expanduser()
        for name in ("LWH_ISAAC_SIM_ROOT", "ISAAC_PATH")
        if os.environ.get(name)
    ]
    candidates.extend(
        [
            PROJECT_ROOT / "dependencies/IsaacLab/_isaac_sim",
            Path.home() / ".local/share/ov/pkg/isaac-sim-4.5.0",
            Path.home() / ".local/share/ov/pkg/isaac-sim",
        ]
    )

    for candidate in candidates:
        root = candidate.resolve()
        if (root / "kit").exists() and (root / "apps").exists():
            return root

    searched = "\n".join(f"- {candidate}" for candidate in candidates)
    raise RuntimeError(
        "Isaac Sim root was not found. Set LWH_ISAAC_SIM_ROOT or ISAAC_PATH.\n"
        f"Searched:\n{searched}"
    )


def _build_runtime_environment() -> tuple[Path, dict[str, str]]:
    isaac_root = _resolve_isaac_root()
    target_python = _resolve_target_python()

    python_paths = [
        PROJECT_ROOT / "source/lwh_isaaclab_tasks",
        PROJECT_ROOT / "dependencies/IsaacLab/source/isaaclab",
        PROJECT_ROOT / "dependencies/IsaacLab/source/isaaclab_tasks",
        PROJECT_ROOT / "dependencies/IsaacLab/source/isaaclab_assets",
        isaac_root / "python_packages",
        isaac_root / "exts/isaacsim.simulation_app",
        isaac_root / "extsDeprecated/omni.isaac.kit",
        isaac_root / "kit/kernel/py",
        isaac_root / "kit/plugins/bindings-python",
        isaac_root / "exts/isaacsim.robot_motion.lula/pip_prebundle",
        isaac_root / "exts/isaacsim.asset.exporter.urdf/pip_prebundle",
        isaac_root / "exts/omni.isaac.core_archive/pip_prebundle",
        isaac_root / "exts/omni.isaac.ml_archive/pip_prebundle",
        isaac_root / "exts/omni.pip.compute/pip_prebundle",
        isaac_root / "exts/omni.pip.cloud/pip_prebundle",
        *sorted(isaac_root.glob("extscache/omni.kit.pip_archive-*/pip_prebundle")),
    ]

    library_paths = [
        isaac_root,
        isaac_root / "exts/omni.usd.schema.isaac/plugins/IsaacSensorSchema/lib",
        isaac_root / "exts/omni.usd.schema.isaac/plugins/RangeSensorSchema/lib",
        isaac_root / "exts/isaacsim.robot_motion.lula/pip_prebundle",
        isaac_root / "exts/isaacsim.asset.exporter.urdf/pip_prebundle",
        isaac_root / "kit",
        isaac_root / "kit/kernel/plugins",
        isaac_root / "kit/libs/iray",
        isaac_root / "kit/plugins",
        isaac_root / "kit/plugins/bindings-python",
        isaac_root / "kit/plugins/carb_gfx",
        isaac_root / "kit/plugins/rtx",
        isaac_root / "kit/plugins/gpu.foundation",
    ]

    env = os.environ.copy()
    env["CARB_APP_PATH"] = str(isaac_root / "kit")
    env["EXP_PATH"] = str(isaac_root / "apps")
    env["ISAAC_PATH"] = str(isaac_root)
    env["PYTHONPATH"] = os.pathsep.join(
        _existing_paths(python_paths) + _without_robot_paths(os.environ.get("PYTHONPATH"))
    )
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        _existing_paths(library_paths) + _without_robot_paths(os.environ.get("LD_LIBRARY_PATH"))
    )
    env["PATH"] = os.pathsep.join([str(target_python.parent), os.environ.get("PATH", "")])
    env["CONDA_PREFIX"] = str(target_python.parent.parent)
    env["CONDA_DEFAULT_ENV"] = target_python.parent.parent.name
    env["LWH_SIM_ASSETS_ROOT"] = os.environ.get("LWH_SIM_ASSETS_ROOT", str(DEFAULT_ASSETS_ROOT))
    env[RUNTIME_MARKER] = "1"
    return target_python, env


def ensure_isaac_runtime() -> None:
    """配置运行环境并用目标解释器重新执行当前 Python 入口。"""
    target_python, env = _build_runtime_environment()
    if os.environ.get(RUNTIME_MARKER) == "1" and Path(sys.executable).resolve() == target_python:
        return

    script_path = Path(sys.argv[0]).resolve()
    os.execve(target_python, [str(target_python), str(script_path), *sys.argv[1:]], env)
