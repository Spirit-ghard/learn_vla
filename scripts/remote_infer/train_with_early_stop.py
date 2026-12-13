#!/usr/bin/env python3
"""LeRobot 训练早停与延时自动关机包装器。

特点：
1. 零侵入透传任意 `lerobot-train` 参数（用 `--` 分隔包装器参数与训练命令）。
2. 基于滑动窗口平均 loss 判断平台期，适应 SmolVLA / Flow Matching 噪声波动。
3. 早停时自动避开 checkpoint 写入瞬间，优雅终止训练进程，防止损坏权重。
4. 正常完成或早停后，在 Python 内倒计时 `--shutdown_delay_min` 分钟再执行关机命令
   （兼容 Docker/gpufree 容器中无 `sudo` 或 `shutdown` 不支持 `+10` 参数的环境）。
"""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from typing import Sequence

LOSS_LINE_RE = re.compile(
    r"\bstep[:=]\s*(?P<step>[0-9.]+[KkMm]?)\b.*?\bloss[:=]\s*(?P<loss>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)
CKPT_START_RE = re.compile(r"Checkpoint policy after step\b")
CONTAINER_SHUTDOWN_ENV_KEYS = ("SHUTDOWN_KEY", "AUTO_SHUTDOWN", "CUS_URL", "RUN_NAME", "NS")


def parse_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" not in argv:
        raise SystemExit(
            "用法：python3 scripts/remote_infer/train_with_early_stop.py [早停/关机参数] -- <训练命令...>\n"
            "示例：python3 scripts/remote_infer/train_with_early_stop.py --min_steps 2000 --patience 4 "
            "--shutdown_delay_min 10 -- /root/gpufree-data/lerobot05/bin/lerobot-train ..."
        )
    split_idx = argv.index("--")
    wrapper_argv = list(argv[:split_idx])
    train_cmd = list(argv[split_idx + 1 :])
    if not train_cmd:
        raise SystemExit("错误：`--` 之后缺少训练命令。")

    parser = argparse.ArgumentParser(description="为 lerobot-train 提供滑动窗口早停与延时关机。")
    parser.add_argument("--min_steps", type=int, default=2000, help="早停生效前的最小训练步数（默认 2000）。")
    parser.add_argument("--window_logs", type=int, default=5, help="每个统计窗口包含的 log 次数（默认 5，配合 log_freq=100 即 500 步）。")
    parser.add_argument("--patience", type=int, default=2, help="连续多少个窗口无明显下降后触发早停（默认 2，即 1000 步）。")
    parser.add_argument("--min_delta", type=float, default=0.002, help="判定为有效下降的最小绝对 loss 降幅（默认 0.002）。")
    parser.add_argument("--min_rel_delta", type=float, default=0.0, help="可选：最小相对降幅比例（如 0.02 表示 2%%，默认 0 关闭）。")
    parser.add_argument("--log_freq", type=int, default=None, help="训练 log_freq；留空时自动从训练命令中解析，默认 100。")
    parser.add_argument(
        "--no_keep_best_only",
        dest="keep_best_only",
        action="store_false",
        default=True,
        help="关闭自动清理旧 checkpoint（默认开启：训练中保留 best+latest，结束时仅保留最优 1 个 checkpoint）。",
    )
    parser.add_argument("--shutdown_delay_min", type=float, default=10.0, help="结束/早停后延时关机分钟数（默认 10；设 <=0 则不关机）。")
    parser.add_argument("--shutdown_cmd", default=None, help="自定义关机命令；留空时自动适配当前系统/容器。")
    parser.add_argument("--shutdown_on_error", action="store_true", help="训练异常报错退出时也执行延时关机（默认关闭，防误关机）。")
    parser.add_argument("--dry_run_shutdown", action="store_true", help="仅打印将要执行的关机命令，不真正关机（调试用）。")
    return parser.parse_args(wrapper_argv), train_cmd


def extract_int_flag(cmd: Sequence[str], flag: str, default: int) -> int:
    prefix = f"{flag}="
    for idx, token in enumerate(cmd):
        if token.startswith(prefix):
            return int(token[len(prefix) :])
        if token == flag and idx + 1 < len(cmd):
            return int(cmd[idx + 1])
    return default


def extract_str_flag(cmd: Sequence[str], flag: str) -> str | None:
    prefix = f"{flag}="
    for idx, token in enumerate(cmd):
        if token.startswith(prefix):
            return token[len(prefix) :]
        if token == flag and idx + 1 < len(cmd):
            return cmd[idx + 1]
    return None


def prune_checkpoints(output_dir: str | None, best_step: int, *, current_step: int | None = None, final: bool = False) -> None:
    """训练中保留 best + latest（防误删刚写入的 ckpt），结束时只保留最优 1 个。"""
    if not output_dir:
        return
    ckpt_root = Path(output_dir) / "checkpoints"
    if not ckpt_root.is_dir():
        return

    step_dirs: list[tuple[int, Path]] = []
    for entry in ckpt_root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or not entry.name.isdigit():
            continue
        if (entry / "pretrained_model").is_dir():
            step_dirs.append((int(entry.name), entry))
    if not step_dirs:
        return

    step_dirs.sort(key=lambda item: item[0])
    latest_step, latest_path = step_dirs[-1]
    if best_step > 0:
        best_step_val, best_path = min(step_dirs, key=lambda item: abs(item[0] - best_step))
    else:
        best_step_val, best_path = latest_step, latest_path

    keep = {best_path} if final else {best_path, latest_path}
    removed: list[str] = []
    if len(step_dirs) > 1:
        now = time.time()
        for step_val, path in step_dirs:
            if path in keep:
                continue
            if not final and current_step is not None and step_val > current_step:
                continue
            if not final and (now - path.stat().st_mtime) < 10.0:
                continue
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path.name)

    if final:
        last_link = ckpt_root / "last"
        try:
            if last_link.is_symlink() or last_link.exists():
                last_link.unlink()
            last_link.symlink_to(best_path.name)
        except OSError:
            pass

    if removed:
        tag = "最终清理" if final else "滚动清理"
        print(
            f"[CkptPrune] {tag}：已删除旧权重 {removed}，保留 {[p.name for p in sorted(keep)]}（best≈{best_step_val}）",
            flush=True,
        )


def resolve_shutdown_cmd(explicit_cmd: str | None) -> list[str]:
    if explicit_cmd:
        return shlex.split(explicit_cmd)
    is_root = os.geteuid() == 0
    local_shutdown = shutil.which("shutdown")
    # gpufree 等云容器自带 /usr/local/sbin/shutdown（不接受 +10/-h 参数）
    if local_shutdown == "/usr/local/sbin/shutdown":
        return [local_shutdown]
    base = [local_shutdown or "shutdown", "-h", "now"]
    if not is_root and shutil.which("sudo"):
        return ["sudo", *base]
    return base


class WindowEarlyStopper:
    """按固定 log 窗口均值判断早停，过滤 Flow Matching 单步波动。"""

    def __init__(self, min_steps: int, window_logs: int, patience: int, min_delta: float, min_rel_delta: float) -> None:
        self.min_steps = min_steps
        self.window_logs = max(1, window_logs)
        self.patience = max(1, patience)
        self.min_delta = min_delta
        self.min_rel_delta = min_rel_delta
        self._buf: deque[float] = deque(maxlen=self.window_logs)
        self.best_loss: float | None = None
        self.best_step: int = 0
        self.bad_windows: int = 0

    def update(self, step: int, loss: float) -> tuple[bool, str | None]:
        self._buf.append(loss)
        if len(self._buf) < self.window_logs:
            return False, None

        avg_loss = sum(self._buf) / len(self._buf)
        self._buf.clear()

        if step < self.min_steps:
            if self.best_loss is None or avg_loss < self.best_loss:
                self.best_loss, self.best_step = avg_loss, step
            return False, f"[EarlyStop] step={step} 窗口均值={avg_loss:.4f}（未到 min_steps={self.min_steps}，仅记录）"

        if self.best_loss is None:
            self.best_loss, self.best_step = avg_loss, step
            return False, f"[EarlyStop] step={step} 初始化基准窗口均值={avg_loss:.4f}"

        abs_drop = self.best_loss - avg_loss
        rel_drop = abs_drop / max(abs(self.best_loss), 1e-8)
        improved = abs_drop >= self.min_delta and rel_drop >= self.min_rel_delta

        if improved:
            self.best_loss, self.best_step = avg_loss, step
            self.bad_windows = 0
            return False, f"[EarlyStop] step={step} 窗口均值={avg_loss:.4f}（新低，下降 {abs_drop:.4f} / {rel_drop*100:.1f}%）"

        self.bad_windows += 1
        msg = (
            f"[EarlyStop] step={step} 窗口均值={avg_loss:.4f} 未显著优于 best={self.best_loss:.4f}@{self.best_step} "
            f"(下降 {abs_drop:.4f}) | 连续无改善 {self.bad_windows}/{self.patience}"
        )
        return self.bad_windows >= self.patience, msg


def terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=20)
        return
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
        return
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def build_shutdown_env() -> dict[str, str]:
    """SSH/tmux 会话常丢失容器 PID 1 的平台关机变量（如 SHUTDOWN_KEY），自动补齐。"""
    env = dict(os.environ)
    if all(k in env for k in CONTAINER_SHUTDOWN_ENV_KEYS):
        return env
    try:
        with open("/proc/1/environ", "rb") as f:
            raw = f.read()
        for item in raw.split(b"\x00"):
            if b"=" not in item:
                continue
            k, v = item.decode("utf-8", errors="ignore").split("=", 1)
            if k in CONTAINER_SHUTDOWN_ENV_KEYS and k not in env and v:
                env[k] = v
    except OSError:
        pass
    return env


def run_delayed_shutdown(delay_min: float, explicit_cmd: str | None, dry_run: bool) -> None:
    if delay_min <= 0:
        return
    cmd = resolve_shutdown_cmd(explicit_cmd)
    shutdown_env = build_shutdown_env()
    total_sec = int(round(delay_min * 60))
    print(f"\n[AutoShutdown] 将在 {delay_min:g} 分钟（{total_sec} 秒）后执行关机命令：{' '.join(cmd)}", flush=True)
    if cmd and cmd[0] == "/usr/local/sbin/shutdown":
        key_state = "已就绪" if "SHUTDOWN_KEY" in shutdown_env else "缺失（请检查平台配置）"
        print(f"[AutoShutdown] 容器平台关机密钥状态：{key_state}", flush=True)
    print("[AutoShutdown] 期间按 Ctrl+C 可随时取消关机。", flush=True)

    if dry_run:
        print(f"[AutoShutdown][DRY-RUN] 跳过等待与真实关机，命令预览：{' '.join(cmd)}", flush=True)
        return

    try:
        remaining = total_sec
        while remaining > 0:
            sleep_chunk = min(60, remaining)
            time.sleep(sleep_chunk)
            remaining -= sleep_chunk
            if remaining > 0:
                print(f"[AutoShutdown] 距离关机还剩 {remaining} 秒...", flush=True)
    except KeyboardInterrupt:
        print("\n[AutoShutdown] 已手动取消关机。", flush=True)
        return

    print(f"[AutoShutdown] 倒计时结束，正在执行：{' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=shutdown_env, check=False)


def main(argv: Sequence[str] | None = None) -> int:
    args, train_cmd = parse_args(sys.argv[1:] if argv is None else argv)
    log_freq = args.log_freq or extract_int_flag(train_cmd, "--log_freq", default=100)
    output_dir = extract_str_flag(train_cmd, "--output_dir")
    stopper = WindowEarlyStopper(
        min_steps=args.min_steps,
        window_logs=args.window_logs,
        patience=args.patience,
        min_delta=args.min_delta,
        min_rel_delta=args.min_rel_delta,
    )

    print(
        f"[EarlyStop] 启动监控：min_steps={args.min_steps}, window={args.window_logs}x{log_freq}步, "
        f"patience={args.patience}, min_delta={args.min_delta}, keep_best_only={args.keep_best_only}, "
        f"shutdown_delay={args.shutdown_delay_min:g}min",
        flush=True,
    )
    proc = subprocess.Popen(
        train_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    log_count = 0
    early_stopped = False
    saving_ckpt = False
    user_interrupted = False

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            sys.stdout.write(raw_line)
            sys.stdout.flush()

            # tqdm 进度条与 INFO 日志可能在同一行以 \r 拼接，拆分逐段匹配
            for segment in raw_line.replace("\r", "\n").splitlines():
                if CKPT_START_RE.search(segment):
                    saving_ckpt = True
                match = LOSS_LINE_RE.search(segment)
                if not match:
                    continue
                saving_ckpt = False
                log_count += 1
                step = log_count * log_freq
                loss = float(match.group("loss"))
                should_stop, status_msg = stopper.update(step, loss)
                if status_msg:
                    print(status_msg, flush=True)
                    if args.keep_best_only:
                        prune_checkpoints(output_dir, stopper.best_step, current_step=step, final=False)
                if should_stop:
                    early_stopped = True
                    print(
                        f"\n[EarlyStop] 触发早停！当前 step≈{step}，最佳窗口均值={stopper.best_loss:.4f}@{stopper.best_step}。",
                        flush=True,
                    )
                    if saving_ckpt:
                        print("[EarlyStop] 检测到正在保存 checkpoint，等待 15 秒确保写完...", flush=True)
                        time.sleep(15)
                    terminate_process(proc)
                    break
            if early_stopped:
                break
    except KeyboardInterrupt:
        user_interrupted = True
        print("\n[EarlyStop] 收到手动中断，正在停止训练（不触发自动关机）...", flush=True)
        terminate_process(proc)

    retcode = proc.wait()
    if user_interrupted:
        return 130

    if early_stopped:
        print("[EarlyStop] 训练已提前优雅结束。", flush=True)
        if args.keep_best_only:
            prune_checkpoints(output_dir, stopper.best_step, final=True)
        run_delayed_shutdown(args.shutdown_delay_min, args.shutdown_cmd, args.dry_run_shutdown)
        return 0

    if retcode == 0:
        print("[EarlyStop] 训练已按计划步数正常完成。", flush=True)
        if args.keep_best_only:
            prune_checkpoints(output_dir, stopper.best_step, final=True)
        run_delayed_shutdown(args.shutdown_delay_min, args.shutdown_cmd, args.dry_run_shutdown)
        return 0

    print(f"[EarlyStop] 训练异常退出（exit_code={retcode}）。", flush=True)
    if args.shutdown_on_error:
        run_delayed_shutdown(args.shutdown_delay_min, args.shutdown_cmd, args.dry_run_shutdown)
    else:
        print("[EarlyStop] 为防误关机，异常退出默认不执行关机（如需关机请加 --shutdown_on_error）。", flush=True)
    return retcode


if __name__ == "__main__":
    raise SystemExit(main())
