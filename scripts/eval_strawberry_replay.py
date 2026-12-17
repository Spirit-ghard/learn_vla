"""Evaluate RGB-conditioned retrieval of SO101 strawberry demonstrations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from isaac_runtime import ensure_isaac_runtime

ensure_isaac_runtime()

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, type=Path, help="HDF5 source recorded in the same two-slot scene.")
parser.add_argument("--out", required=True, type=Path, help="Output JSON, with a sibling MP4.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--visual-correction", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import h5py
import lwh_isaaclab_tasks
import numpy as np
import torch
from PIL import Image, ImageDraw
from isaaclab_tasks.utils import parse_env_cfg
from lwh_isaaclab_tasks.tasks.so101_fruits.so101_fruits_env_cfg import GRASP_SLOT_CENTERS_XY
from sim_helpers import configure_sim_env_cfg

# Calibrated front-camera crops cover the two task slots. The red bowl is outside both.
CROPS = {0: (425, 145, 520, 225), 2: (290, 220, 375, 288)}


def locate(rgb):
    detections = []
    for slot, (left, top, right, bottom) in CROPS.items():
        r, g, b = rgb[top:bottom, left:right].astype(np.float32).transpose(2, 0, 1)
        rows, cols = np.where((r > 75) & (r > 1.55*g) & (r > 1.55*b) & (r-g > 40) & (r-b > 40))
        if len(rows) >= 35:
            detections.append((len(rows), slot, np.array([left + cols.mean(), top + rows.mean()])))
    if not detections:
        raise RuntimeError("Strawberry red mask empty in both calibrated crops")
    _, slot, pixel = max(detections, key=lambda item: item[0])
    return slot, pixel


def load_demos():
    examples = {0: [], 2: []}
    with h5py.File(args.input, "r") as dataset:
        for demo in dataset["data"].values():
            slot, pixel = locate(demo["observation/images/front"][5])
            pose = demo["observation/env_state/strawberry_root_pose"][:]
            lift = int(np.flatnonzero(pose[5:, 2] - pose[5, 2] > 0.03)[0])
            examples[slot].append((demo.name.rsplit("/", 1)[-1], pixel, pose[5, :2], demo["action"][5:], lift))
    return examples


def make_calibration(examples):
    pixel = np.stack([row[1] for row in examples])
    xy = np.stack([row[2] for row in examples])
    features = np.column_stack([pixel, np.ones(len(pixel))])
    return np.linalg.lstsq(features, xy, rcond=None)[0][:2]


def apply_approach_correction(robot, tip, positions, delta):
    # Linearized tool translation from current robot state, keeping wrist roll fixed.
    joint = robot.root_physx_view.get_jacobians()[0, tip-1, :3, :4]
    eye = torch.eye(3, device=joint.device)
    update = joint.T @ torch.linalg.solve(joint @ joint.T + 0.01**2 * eye, delta)
    positions[:, :4] += update.clamp(-0.16, 0.16)
    return positions


def run_episode(env, obs, examples, calibrations, episode, video):
    fruit = env.scene["strawberry"]
    robot = env.scene["robot"]
    tip = robot.body_names.index("gripper")
    rgb = obs["policy"]["front"][0].cpu().numpy()
    slot, pixel = locate(rgb)
    demo, ref, _, trajectory, lift_frame = min(examples[slot], key=lambda row: np.linalg.norm(row[1] - pixel))
    xy = calibrations[slot].T @ (pixel-ref)
    offset = torch.tensor([*xy, 0.0], device=env.device, dtype=torch.float32)
    initial_pose = fruit.data.root_pos_w[0] - env.scene.env_origins[0]
    initial_z = float(initial_pose[2])
    # Ground truth is only used to score localization and the physical outcome.
    slot_centers = initial_pose.new_tensor(GRASP_SLOT_CENTERS_XY)
    actual_slot = int(torch.linalg.vector_norm(slot_centers - initial_pose[:2], dim=1).argmin())
    bowl = fruit.data.root_pos_w.new_tensor(env.scene.cfg.red_bowl.init_state.pos)
    start = robot.data.joint_pos.clone()
    start_time = time.perf_counter()
    max_lift = 0.0
    settled = 0
    for tick in range(len(trajectory) + 30):
        t = time.perf_counter()
        i = min(tick, len(trajectory)-1)
        action = torch.tensor(trajectory[i:i+1], device=env.device)
        if args.visual_correction:
            gain = min(1.0, max(0.0, (tick-20)/15), max(0.0, (lift_frame+26-tick)/13))
            action = apply_approach_correction(robot, tip, action, offset * gain)
        if tick < 10:
            action = start.lerp(action, (tick+1)/10)
        for _ in range(2):
            obs, _, _, _, _ = env.step(action)
        xyz = fruit.data.root_pos_w[0] - env.scene.env_origins[0]
        distance = float(torch.linalg.vector_norm(xyz[:2] - bowl[:2]))
        max_lift = max(max_lift, float(xyz[2]) - initial_z)
        in_bowl = distance < 0.044 and 0.032 < float(xyz[2]) < 0.085 and max_lift > 0.03
        settled = settled + 1 if in_bowl else 0
        panels = [obs["policy"][key][0].cpu().numpy() for key in ("front","wrist")]
        frame = Image.fromarray(np.concatenate(panels, axis=1))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((6, 6, 475, 31), fill="black")
        draw.text((12, 12), f"EP {episode:02d} | Slot {slot} | {demo} | d={distance*100:.1f}cm", fill="white")
        video.write(frame.tobytes())
        time.sleep(max(0, 1/30 - (time.perf_counter()-t)))
        if settled >= 10:
            break
    return {"episode": episode, "slot": actual_slot, "detected_slot": slot, "demo": demo, "success": settled >= 10,
            "lift_m": max_lift, "final_m": distance, "steps": tick+1,
            "wall_s": time.perf_counter()-start_time}


def main():
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    examples = load_demos()
    calibrations = {slot: make_calibration(items) for slot, items in examples.items()}
    print("RGB-selected demos", {slot: len(items) for slot, items in examples.items()}, flush=True)
    task = "Lwh-SO101-Fruits-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = args.seed
    cfg.use_teleop_device("so101leader")
    configure_sim_env_cfg(cfg, camera_mode="dual", enable_visual_dr=False)
    cfg.set_num_slots(2, target_object="strawberry")
    env = gym.make(task, cfg=cfg).unwrapped
    video_cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "1280x480", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out.with_suffix(".mp4"))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with subprocess.Popen(video_cmd, stdin=subprocess.PIPE) as encoder, torch.inference_mode():
            results = []
            for episode in range(args.episodes):
                obs, _ = env.reset()
                for _ in range(5):
                    obs, _, _, _, _ = env.step(obs["policy"]["joint_pos"].clone())
                result = run_episode(env, obs, examples, calibrations, episode, encoder.stdin)
                results.append(result)
                print(result, flush=True)
            encoder.stdin.close()
            if encoder.wait(timeout=20):
                raise RuntimeError("video encoder failed")
            if args.episodes % 2 == 0:
                for slot in (0, 2):
                    assert sum(item["slot"] == slot for item in results) == args.episodes // 2
            args.out.write_text(json.dumps(results, indent=2) + "\n")
            print("SUCCESS", sum(result["success"] for result in results), len(results), flush=True)
    finally:
        env.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    raise
finally:
    app.close()
