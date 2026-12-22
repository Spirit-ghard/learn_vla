# Project Knowledge Base (`lwh_robot_learning`)

> Auto-loaded workspace knowledge base maintained via `.agents/skills/summary/SKILL.md` (`/summary`).  
> Last Updated: 2026-12-23

## 1. Project Overview & Roadmap (`ROADMAP.md`)

- **Goal**: Build a Sim-to-Real multi-object tabletop manipulation pipeline on the **SO101** robot arm, targeting real-world 4-axis generalization (ID / OOD-Spatial / OOD-Visual / OOD-Instruction) under **≤ 2 × RTX 4090 (48 GB)** cloud compute.
- **Core Strategy**: Sim-First → Real; human collects only **80 seed episodes** (`2 objects × 2 containers × 20`), then cloud 4090 handles training, inference visual erasure, offline DR re-rendering, and headless RL.
- **4-Stage Ablation Matrix** (no new ACT experiments; SmolVLA ~450M is the baseline):
  - **Exp 1 (Baseline)**: `SmolVLA` trained on 80 multi-task sim episodes, raw inference (no erasure).
  - **Exp 2 (+Inference Erasure Trick)**: Same Exp 1 weights (zero retraining) + cloud `paint_study` (`scripts/remote_infer/paint_study`, git submodule) erasing irrelevant objects/shadows on `front` only (`wrist` passes through untouched).
  - **Exp 3 (+Lightweight Sim2Real DR → Real SO101)**: 5-item `reset` DR (`tasks/dr_utils.py`) + offline 1-to-N kinematic re-rendering (3–5× visual expansion) → zero-shot + 20–40 real SO101 co-training episodes.
  - **Exp 4 (+Cloud Headless True RL)**: Frozen `SmolVLA` (30 Hz) + lightweight 5–10 Hz **Residual SAC** adapter (`±0.05–0.08 rad` clip) trained on cloud headless parallel IsaacLab (`num_envs = 8–16`, 0/1 sparse container reward).
- **Current Milestone**:
  - **Step 1 (Done & E2E Verified)**: Multi-object `fruits` scene finalized (4 fruits: `banana`, `strawberry`, `orange`, procedural 5-ribbed `starfruit`; 2 smooth 1:1 `8.8×4.2 cm` PP plastic bowls: `red_bowl`, `blue_bowl`), real-aligned `front`/`wrist` cameras, 5-item `reset` DR, tiered PhysX VRAM optimization, multi-task language prompt recording (`record_hdf5.py`), multi-HDF5 merger (`convert_hdf5_to_lerobot.py`), and **full E2E real-Leader HDF5 → LeRobotDataset v3 (video) → remote RTX 4090 `SmolVLA` training smoke test** (`10` steps, loss `1.861 → 0.967`) all verified green.
  - **Next Immediate Step**: Dual-slot `strawberry → red_bowl` (`Slot 0 + Slot 2`, 120 uniform stratified eps, `20,671` frames) trained to `006500` (`2.52 ep`, window loss `0.0140`; continuing to `3.49 ep / 0.0113` overfit `Slot 2`). Introduced versioned physics/friction profiles (`STRAWBERRY_PHYSICS_PROFILES` & `OBJECT_PHYSICS_DR_PROFILES`: `v1_stone_legacy` vs `v2_realistic_fruit` with `mass=0.020`, `static/dynamic=0.95/0.85`, DR `0.80–1.05`). Zero-retrain A/B eval of `006500` jumped from `33/50 (66.0%)` (`v1`) to **`38/50 (76.0%)`** (`v2`, `Slot 2` `+20%` to `19/25`; valid 46 eps excluding 4 tunnel-collision episodes = **`38/46 = 82.6%`**, symmetric `19/23` per slot; see `待阅读/2026-12-23_slot02_uniform120_eval_and_physics_v2_report.md`). Next: proceed to Stage 2b — add `orange` on overlapping `Slot 0 + Slot 2` (with versioned orange physics) to verify language prompt conditioning & zero-shot `Slot 1` interpolation, or run a clean 50-ep `v2` confirmation first.

## 2. Environments, Hardware & Remote Server

- **Local Machine**: Ubuntu 20.04, i7-12700H, 23 GiB RAM, **NVIDIA RTX 3060 Laptop 6 GB VRAM**, `/` disk ~27 GB free (watch HDF5 disk usage; prefer `--image_format video` for LeRobot datasets).
- **Conda Environments**:
  - `isaac` (`~/anaconda3/envs/isaac`, Python 3.10): IsaacLab 0.41.3 (`/home/a/.local/share/ov/pkg/IsaacLab`) + Isaac Sim 4.5.0 (`/home/a/.local/share/ov/pkg/isaac-sim-4.5.0`). Runs simulation, teleop, HDF5 recording, and policy client.
  - `lerobot05` (`~/anaconda3/envs/lerobot05`, Python 3.12): LeRobot 0.5.1 (`SmolVLAConfig` uses `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `chunk_size=50`, `resize_imgs_with_padding=(512, 512)`, `tokenizer_max_length=48`). Runs calibration, web HDF5 viewer, dataset conversion, and local policy server.
- **Remote GPU Server**:
  - Repo path: `/root/gpufree-data/lwh_robot_learning`
  - Python env: `/root/gpufree-data/lerobot05/bin/python` (`torch 2.7.1+cu126`, `lerobot 0.5.1`, `transformers==5.3.0`, `tokenizers==0.22.2`, `num2words==0.5.14`, `scipy==1.18.1`, `av 15.1.0`)
  - Persistent HF cache: `/root/gpufree-data/hf_cache` (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` + `lerobot/smolvla_base` pre-cached for offline `HF_HUB_OFFLINE=1` training)
  - Remote `lerobot_05` verified fixes already applied: `modeling_smolvla.py` `get_safe_dtype` import (`device_utils`), `smolvlm_with_expert.py` `_resolve_local_hf_snapshot` respecting `HF_HOME` / `/root/gpufree-data/hf_cache/hub`; always pass `--dataset.video_backend=pyav` (remote `torchcodec` has torch ABI mismatch) and `--rename_map` + `--policy.empty_cameras=1` for 2-camera `smolvla_base` fine-tuning.
  - Checkpoints dir: `/root/gpufree-data/remote_infer_ckpt/` (folder name = client `--id`, e.g. `act_so101_table_30k`)
  - Connection credentials live ONLY in gitignored `configs/remote_policy_server_config.py` (mode `600`). Never commit or log secrets.
- **Git Remote**: `git@github.com:Spirit-ghard/learn_vla.git`, single active branch `main`. Note `scripts/remote_infer/paint_study` is a git submodule (run `git submodule update --init --recursive` when needed).

## 3. Repository Architecture & Gym Tasks

### Registered IsaacLab Tasks (`source/lwh_isaaclab_tasks/lwh_isaaclab_tasks/tasks/`)
Two independent tasks coexist, selectable via short aliases (`scripts/sim_helpers.py:TASK_ALIASES`):

| Short ID | Gym Task ID | Config File | Scene Contents | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `table` (default) | `Lwh-SO101-Table-v0` | `tasks/so101_table/so101_table_env_cfg.py` | Original yellow capsule rod (`banana` key) + 5-wall placement box | Keeps original `front` (`(0.0, -0.30289, 0.67961)`) & `wrist` poses so legacy `act_so101_table_30k` remains 100% compatible |
| `fruits` | `Lwh-SO101-Fruits-v0` | `tasks/so101_fruits/so101_fruits_env_cfg.py` | 4 graspable fruits (`banana` front-left, `strawberry` back-left, `orange`, procedural 5-ribbed `starfruit`) + 2 smooth 1:1 `8.8×4.2 cm` PP plastic bowls (`red_bowl`, `blue_bowl` using `lwh_isaac_assets/plastic_bowl/plastic_bowl.usd`) + matte charcoal table + 5-item `reset` DR | Aligned `front` `(0.0, -0.21717, 0.68679)` and real-aligned `wrist` `(-0.01191, 0.0662, -0.02179)` / `(-46.181, -9.993, -4.197)` deg |

### Shared Task & Asset Modules
- `tasks/mdp.py`: IsaacLab 0.41-compatible `reset_scene_to_default` wrapper + `is_object_in_zone(...)` 0/1 sparse success detector.
- `tasks/physx_utils.py`: Tiered dynamic PhysX GPU buffer sizing (`tiny(1-4)`, `small(5-16)`, `medium(17-64)`, `large(65+)`), synced via `env_cfg.sync_physx_gpu_buffers()` and `configure_sim_env_cfg()`.
- `tasks/dr_utils.py`: 5-item lightweight `reset` DR (lighting `DomeLight` + `SunLight`, matte charcoal table color/roughness without textures, camera local pose jitter, prop brightness/roughness jitter, rigid object mass/friction randomization). Caches base values to prevent drift; toggle off via `--no_dr`.
- `assets/props.py`: Spawners for Z-up `UsdPreviewSurface` props in `lwh_isaac_assets/` — dynamic rigid meshes use `convexHull` + high friction; static containers (`plate`, `bowl`) use exact triangle mesh collision (`approximation="none"`) so objects settle inside the concavity. Note: `lwh_isaac_assets/cube` has a red texture, so `blue_cube` intentionally uses a pure-blue `CuboidCfg` for contrast against `strawberry` and `bowl`.

### Key Scripts (`scripts/`)
- `run_env.py`: Scene preview (`--id table|fruits`).
- `teleop.py`: Teleop (`--id table|fruits`, `--teleop_device so101leader|keyboard`, `--camera_mode dual|triple`, `--no_dr`).
- `record_hdf5.py`: HDF5 teleop recorder (`--id fruits`, `--prompt "..."` / `--task_description`, `--camera_mode triple|dual`, `--append`, `--no_dr`). Records per-episode `task_description`, static `container_poses` (`plate`/`bowl`), and dynamic 6D `root_state_w` for every rigid object in `env.scene.rigid_objects`.
- `view_hdf5_web.py`: Web QA viewer on `http://127.0.0.1:7860` (`lerobot05` env).
- `convert_hdf5_to_lerobot.py`: Merges 1 or multiple HDF5 files (`--input f1.hdf5 f2.hdf5 ...`) into a single multi-task LeRobotDataset v3 (`--image_format video`, excludes `overview` by default, auto-reads per-episode `task_description`, refuses unlabeled non-rod files).
- `run_policy_client.py`: Async gRPC client (`--id <ckpt_name>` selects remote checkpoint; `--task table|fruits` selects scene). Manages SSH tunnel cleanly.
- `remote_infer/serve_lerobot_policy.py`: Cloud/local gRPC policy server (auto-resolves `--id` under `/root/gpufree-data/remote_infer_ckpt` or fixed `--policy_path`).
- `启动指令.md`: Modular copy-paste CLI cheatsheet for all workflows (including the 4×20 SmolVLA collection & merge commands).

## 4. Verified Pitfalls, Quirks & Performance Tricks

1. **6 GB VRAM PhysX Buffer Trick (Saves ~1.5–1.8 GiB, Zero Quality/Physics Loss)**:
   - IsaacLab's default `PhysxCfg` allocates ~1.8 GiB of GPU buffers sized for thousands of RL envs (`gpu_found_lost_aggregate_pairs_capacity=2**25`, etc.).
   - `tasks/physx_utils.py` automatically shrinks buffers for `num_envs <= 4` (`4088 MiB → 2168–2598 MiB` with all 3 cameras ON, zero overflow warnings) and scales back up for cloud parallel RL.
   - Note: `parse_env_cfg()` overrides `scene.num_envs` *after* `__post_init__()`, so `configure_sim_env_cfg()` and `use_teleop_device()` re-call `sync_physx_gpu_buffers()`.
2. **IsaacLab 0.41 API Quirks**:
   - `isaaclab.envs.mdp.reset_scene_to_default` does NOT accept `reset_joint_targets` — always use `tasks/mdp.py`'s wrapper.
   - `RigidObjectData` uses `root_state_w` (`[:, :7]` pose, `[:, 7:]` vel), NOT `root_pose_w` / `root_vel_w`.
   - `simulation_app.close()` exits C++ immediately and swallows uncaught Python tracebacks — always catch & print `traceback.format_exc()` before `simulation_app.close()`.
   - When calling `env.reset()` and `env.step()` in a loop, keep both inside `with torch.inference_mode():` (calling `env.reset()` outside after stepping inside throws `Inplace update to inference tensor outside InferenceMode`).
3. **Ubuntu 20.04 Video Backend (`lerobot05`)**:
   - Encoding MP4 videos (`--image_format video`) works via SVT-AV1/PyAV, but reading back with default `torchcodec` fails on Ubuntu 20.04 due to missing FFmpeg 5–8 `.so` libs. Always pass `video_backend="pyav"` (CLI: `--dataset.video_backend=pyav`) when loading video datasets on Ubuntu 20.04.
4. **Layout & Occlusion Note**:
   - Under `front` top-down camera, the yellow SO101 arm occupies `x ≈ [0.30, 0.40]` at zero pose. Keeping graspable objects on the left (`x ∈ [0.14, 0.25]`) and containers on the right (`x ∈ [0.49, 0.53]`) avoids occlusion (`blue_cube` at `x=0.25` can slightly clip the elbow at `+0.02` jitter — shift left ~2 cm if collecting `blue_cube` tasks).
5. **Hardware Check**:
   - Default SO101 Leader serial port: **`/dev/ttyACM1`** (`scripts/sim_helpers.py --leader_port` defaults to `/dev/ttyACM1`). Check serial arm: `ls -la /dev/ttyACM* /dev/ttyUSB*` or `lerobot-find-port`; fix permission with `sudo chmod 666 /dev/ttyACM1`.
   - Preview real USB wrist camera without VRAM overhead: `v4l2-ctl --list-devices` + `ffplay -f v4l2 -video_size 640x480 -framerate 30 /dev/videoX`.

## 5. User Preferences & Guardrails

- **Communication**: Concise Chinese replies with clickable `file://` links; provide copy-pasteable commands without unnecessary complexity, and ALWAYS include `cd /home/a/lwh_code/lwh_robot_learning` (or `cd /root/gpufree-data/lwh_robot_learning` on remote) at the start so the user can paste and run directly from any directory.
- **Evaluation Reporting**: Include the corresponding playable evaluation videos in the chat whenever delivering an evaluation report. Always group/split evaluation videos so successful episodes are together (`_success.mp4`) and failed episodes are together (`_fail.mp4`), and list failed episode timestamps when relevant. Use plain Chinese labels that identify the model and test conditions. Keep evaluations and videos outside the Git repository by default. When the user asks for a report in the repository, save the report under `待阅读/` and keep `ROADMAP.md` concise. Commit videos only when explicitly requested.
- **Evaluation episode gate**: Start each new evaluation with a 15-episode pilot using the standard inference settings. Continue to the 50-episode acceptance run only when the pilot success rate is high enough to justify it. Record the pilot and acceptance results separately, with per-task/slot counts when applicable. Never describe a 15-episode pilot as the 50-episode acceptance result.
- **Code Style**: Clean, readable, minimal defensive bloat; always verify physics/scripts/tests before declaring work finished. Always version physical/friction parameter adjustments as named profiles (e.g., `STRAWBERRY_PHYSICS_PROFILES`, `OBJECT_PHYSICS_DR_PROFILES`) so prior settings remain 1-line rollbackable instead of overwriting values in place.
- **Safety**: Never delete/overwrite existing `datasets/` or `checkpoints/` (local or cloud `/root/gpufree-data/`); never commit `configs/remote_policy_server_config.py` or expose credentials.
- **Training Default**: Always default `--save_freq=500` for `lerobot-train` commands (note: watch `/root/gpufree-data` disk space on long 20k runs). Every model's training command/script MUST support sliding-window early stopping (default `--patience 2`) + auto-pruning to keep only the best checkpoint + delayed auto-shutdown (default 10 min) via `scripts/remote_infer/train_with_early_stop.py`. When the user opens the remote server for training, directly launch the training job on the remote server inside a `tmux` session (with live log tee'd to `/root/gpufree-data/logs/`) and verify GPU utilization and initial steps. For every newly launched run, including a continuation from a checkpoint, give the user the exact copy-pasteable `tail -f` command for that run's log in the startup update.
- **Fast single-slot data workflow**: For the user's accelerated single-slot collection, train from its converted local LeRobot v3 dataset under `datasets/lerobot/<dataset_name>` using the recorded task prompt and `video_backend=pyav`. Transfer the converted LeRobot dataset to `/root/gpufree-data/lwh_lerobot_data/<dataset_name>` and train against that remote root. Keep the original HDF5 as the local source archive. Before training, verify episode/frame/task metadata and camera/state/action schemas against the converted dataset, then use the standard remote training wrapper, 500-step checkpoint cadence, and live log under `/root/gpufree-data/logs/`.
- **No Cheating / End-to-End Policy Only**: Strictly forbid replacing, supplementing, or "passing" acceptance with non-learning workarounds—including hardcoded pixel crops/color thresholds, open-loop demo trajectory replay, or simulator privileged state (ground-truth poses, physics Jacobians). Every acceptance result MUST come from the trained VLA/policy acting purely from its own observations.
- **Inference Baseline, Pre-check Route & Exclusive GPU**: Before pursuing continuous async latency optimizations, first verify intrinsic model quality via a **non-async / synchronous zero-lag pre-check** (diagnostic only, NEVER counted as final acceptance). Continuous closed-loop policy evaluations and acceptance MUST use the verified low-latency golden baseline (**OptA**: `--image_compression jpeg --rtc --rtc_max_guidance_weight 4.0 --rtc_execution_horizon 8 --chunk_size_threshold 0.72 --num_steps 5`, plus `--compile_model` once verified) without pauses. NEVER run training and closed-loop inference evaluation concurrently on the same GPU.
- **Training & Eval Reporting Completeness**: Every training/evaluation report MUST record complete loss values (start/mid/end loss and effective epochs/steps for every stage, including unfrozen continuations), closed-loop `Touched / Lifted / Success`, actual control Hz, `avg / p95` RTT, and empty-queue steps. Do not abandon an under-trained run or change agreed experimental rules without explicit user confirmation.
- **Multi-Server Code Parity & Low-Loss Early Pilot**: Because the user switches across multiple remote GPU servers depending on availability, ALWAYS verify remote repo/script parity against local expected code (especially `serve_lerobot_policy.py` and `train_with_early_stop.py`) before running training or inference on any server, syncing any drift first. Training does not need to run all the way to max steps before testing: once loss drops to a low plateau, stop/pause training (ensuring exclusive GPU) and run a short pilot eval (15 episodes) first before deciding whether to continue training or run full acceptance.
