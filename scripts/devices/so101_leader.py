"""读取真实 SO101 Leader 关节角，仅驱动仿真中的 Follower。"""

from __future__ import annotations

import json
import os
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import carb
import omni.appwindow
import scservo_sdk as scs

from lwh_isaaclab_tasks.assets.so101_constants import SO101_JOINT_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEADER_CALIBRATION = PROJECT_ROOT / "configs/so101_leader_calibration.json"
LEROBOT_LEADER_CACHE_ROOT = Path.home() / ".cache/huggingface/lerobot/calibration/teleoperators/so_leader"

PRESENT_POSITION_ADDR = 56
PRESENT_POSITION_LEN = 2
TORQUE_ENABLE_ADDR = 40
LOCK_ADDR = 55
STS3215_MODEL_NUMBER = 777
DEFAULT_BAUDRATE = 1_000_000


@dataclass(frozen=True)
class LeaderMotorCalibration:
    """LeRobot 兼容的 SO101 Leader 电机标定条目。"""

    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


class SO101LeaderBus:
    """Feetech STS3215 串口封装，仅用于读取 Leader 关节位置。"""

    def __init__(
        self,
        port: str,
        calibration_path: Path,
        *,
        baudrate: int = DEFAULT_BAUDRATE,
        disable_torque_on_connect: bool = True,
        handshake: bool = True,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.disable_torque_on_connect = disable_torque_on_connect
        self.handshake = handshake
        self.calibration = self._load_calibration(calibration_path)
        self._connected = False

        self._port_handler = scs.PortHandler(self.port)
        self._packet_handler = scs.PacketHandler(0)
        self._sync_reader = scs.GroupSyncRead(
            self._port_handler,
            self._packet_handler,
            PRESENT_POSITION_ADDR,
            PRESENT_POSITION_LEN,
        )

    @staticmethod
    def _load_calibration(path: Path) -> dict[str, LeaderMotorCalibration]:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            name: LeaderMotorCalibration(
                id=int(data[name]["id"]),
                drive_mode=int(data[name]["drive_mode"]),
                homing_offset=int(data[name]["homing_offset"]),
                range_min=int(data[name]["range_min"]),
                range_max=int(data[name]["range_max"]),
            )
            for name in SO101_JOINT_NAMES
        }

    def connect(self) -> None:
        if not self._port_handler.openPort():
            raise ConnectionError(f"无法打开 SO101 Leader 串口：{self.port}")
        if not self._port_handler.setBaudRate(self.baudrate):
            self._port_handler.closePort()
            raise ConnectionError(f"无法设置串口波特率 {self.baudrate}：{self.port}")

        if self.handshake:
            self._ping_expected_motors()

        self._sync_reader.clearParam()
        for joint_name in SO101_JOINT_NAMES:
            self._sync_reader.addParam(self.calibration[joint_name].id)

        if self.disable_torque_on_connect:
            # 只关闭 Leader 电机扭矩，让用户手扶示教。
            self.disable_torque()
        self._connected = True

    def disconnect(self) -> None:
        if not self._connected:
            return
        try:
            if self.disable_torque_on_connect:
                self.disable_torque()
        finally:
            self._sync_reader.clearParam()
            self._port_handler.closePort()
            self._connected = False

    def _ping_expected_motors(self) -> None:
        errors: list[str] = []
        for joint_name in SO101_JOINT_NAMES:
            motor_id = self.calibration[joint_name].id
            model, comm, error = self._packet_handler.ping(self._port_handler, motor_id)
            if comm != scs.COMM_SUCCESS or error != 0:
                errors.append(f"{joint_name}(id={motor_id} 未响应)")
            elif model != STS3215_MODEL_NUMBER:
                errors.append(f"{joint_name}(id={motor_id}, model={model})")
        if errors:
            raise ConnectionError("SO101 Leader 电机自检失败：" + ", ".join(errors))

    def disable_torque(self) -> None:
        for joint_name in SO101_JOINT_NAMES:
            motor_id = self.calibration[joint_name].id
            self._packet_handler.write1ByteTxRx(self._port_handler, motor_id, TORQUE_ENABLE_ADDR, 0)
            self._packet_handler.write1ByteTxRx(self._port_handler, motor_id, LOCK_ADDR, 0)

    def read_normalized_positions(self) -> dict[str, float]:
        comm = self._sync_reader.txRxPacket()
        if comm != scs.COMM_SUCCESS:
            raise ConnectionError("SO101 Leader 同步读取失败：" + self._packet_handler.getTxRxResult(comm))
        return {
            name: self._normalize(
                name,
                int(self._sync_reader.getData(self.calibration[name].id, PRESENT_POSITION_ADDR, PRESENT_POSITION_LEN)),
            )
            for name in SO101_JOINT_NAMES
        }

    def _normalize(self, joint_name: str, raw_position: int) -> float:
        cal = self.calibration[joint_name]
        bounded = min(cal.range_max, max(cal.range_min, raw_position))
        ratio = (bounded - cal.range_min) / (cal.range_max - cal.range_min)
        if joint_name == "gripper":
            value = ratio * 100.0
            return 100.0 - value if cal.drive_mode else value
        value = ratio * 200.0 - 100.0
        return -value if cal.drive_mode else value


class SO101LeaderArm:
    """读取真实 Leader 手臂并驱动 IsaacLab 仿真机械臂的遥操作设备。"""

    device_type = "so101leader"

    def __init__(
        self,
        env,
        *,
        port: str,
        calibration_path: Path,
        start_immediately: bool = False,
        disable_torque_on_connect: bool = True,
        handshake: bool = True,
    ) -> None:
        self.env = env
        self._started = start_immediately
        self._reset_state = False
        self._callbacks: dict[str, Callable[[], None]] = {}

        self.bus = SO101LeaderBus(
            port,
            calibration_path,
            disable_torque_on_connect=disable_torque_on_connect,
            handshake=handshake,
        )
        self.bus.connect()

        appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

    @property
    def started(self) -> bool:
        return self._started

    def add_callback(self, key: str, func: Callable[[], None]) -> None:
        self._callbacks[key.upper()] = func

    def reset(self) -> None:
        self._reset_state = False

    def advance(self):
        """持续读取 Leader；B 只切换 episode 状态，不触发首次位置跳变。"""
        if self._reset_state:
            self._reset_state = False
            return {"reset": True, "started": self._started, self.device_type: True}

        action = {
            "reset": False,
            "started": self._started,
            self.device_type: True,
            "joint_state": self.bus.read_normalized_positions(),
        }
        return self.env.cfg.preprocess_device_action(action, self)

    def display_controls(self) -> None:
        print(
            "\n".join(
                [
                    "SO101 真实 Leader 遥操作按键",
                    "  Leader 关节位置会自动同步到仿真",
                    "  B: 开始当前 episode 控制/录制",
                    "  R: 重置场景（标记失败）",
                    "  N: 重置场景（标记成功）",
                    "  Ctrl+C: 退出",
                ]
            ),
            flush=True,
        )

    def disconnect(self) -> None:
        if self._keyboard_sub is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
            self._keyboard_sub = None
        self.bus.disconnect()

    def _on_keyboard_event(self, event, *args, **kwargs) -> None:
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return
        key_name = event.input.name
        if key_name == "B":
            self._started = True
            self._reset_state = False
        elif key_name in ("R", "N"):
            self._started = False
            self._reset_state = True
            if callback := self._callbacks.get(key_name):
                callback()


def resolve_leader_calibration_path(path: str | None, leader_id: str | None = None) -> Path:
    """按参数 > 环境变量 > 项目配置 > LeRobot 缓存的顺序查找 Leader 标定文件。"""
    if path:
        return Path(path).expanduser()
    if env_path := os.environ.get("LWH_SO101_LEADER_CALIBRATION"):
        return Path(env_path).expanduser()
    if DEFAULT_LEADER_CALIBRATION.is_file():
        return DEFAULT_LEADER_CALIBRATION
    return LEROBOT_LEADER_CACHE_ROOT / f"{leader_id or 'so101_leader'}.json"
