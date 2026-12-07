# 远端训练与推理 (`scripts/remote_infer/`)

本目录存放运行在**远端 GPU 服务器**上的常用云端训练指令、同一性校验门禁与 gRPC 策略推理服务端，与本机 `scripts/` 下的 IsaacLab 仿真/遥操作/客户端脚本完全隔离。

> **架构约定（训练-推理同一性）**：
> - 硬件默认：双相机 `front + wrist`、6 关节顺序 `SO101_JOINT_NAMES`、30 Hz 采样与推理；
> - 任务必传：录制与推理均强制显式传 `--prompt`，严禁静默沿用旧任务默认指令；
> - 模型自描述：`serve_lerobot_policy.py` 自动从 checkpoint 的 `config.json` / `train_config.json` 解析 `policy_type`、`actions_per_chunk`、`rename_map` 与预处理契约，**所有模型（SmolVLA / ACT / Pi0 / Diffusion）统一保留原分辨率、绝不伪造 `empty_cameras` 黑图**。

## 云端 SmolVLA 训练（RTX 4090）

> 离线预训练缓存已常驻 `/root/gpufree-data/hf_cache`（含 `lerobot/smolvla_base` 与 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`），训练时使用 `HF_HUB_OFFLINE=1` 与 `--dataset.video_backend=pyav`。

### 1. 前台直接训练（单任务 22 eps：`orange → red_bowl`）

```bash
cd /root/gpufree-data/lwh_robot_learning

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy \
  HF_HOME=/root/gpufree-data/hf_cache \
  HUGGINGFACE_HUB_CACHE=/root/gpufree-data/hf_cache/hub \
  HF_HUB_OFFLINE=1 \
  /root/gpufree-data/lerobot05/bin/lerobot-train \
    --policy.path=/root/gpufree-data/hf_cache/smolvla_base \
    --policy.empty_cameras=1 \
    --policy.push_to_hub=false \
    --policy.device=cuda \
    --dataset.repo_id=local/so101_fruits_orange_red_bowl_1204_22eps \
    --dataset.root=/root/gpufree-data/lwh_lerobot_data/so101_fruits_orange_red_bowl_1204_22eps \
    --dataset.video_backend=pyav \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
    --batch_size=32 \
    --num_workers=4 \
    --steps=20000 \
    --log_freq=100 \
    --save_freq=1000 \
    --eval_freq=0 \
    --wandb.enable=false \
    --output_dir=/root/gpufree-data/outputs/smolvla_orange_red_bowl_20k \
    --job_name=smolvla_orange_red_bowl_20k
```

### 2. 后台持久训练（推荐，断开 SSH 不中断）

```bash
cd /root/gpufree-data/lwh_robot_learning
mkdir -p /root/gpufree-data/logs

nohup env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy \
  HF_HOME=/root/gpufree-data/hf_cache \
  HUGGINGFACE_HUB_CACHE=/root/gpufree-data/hf_cache/hub \
  HF_HUB_OFFLINE=1 \
  /root/gpufree-data/lerobot05/bin/lerobot-train \
    --policy.path=/root/gpufree-data/hf_cache/smolvla_base \
    --policy.empty_cameras=1 \
    --policy.push_to_hub=false \
    --policy.device=cuda \
    --dataset.repo_id=local/so101_fruits_orange_red_bowl_1204_22eps \
    --dataset.root=/root/gpufree-data/lwh_lerobot_data/so101_fruits_orange_red_bowl_1204_22eps \
    --dataset.video_backend=pyav \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
    --batch_size=32 \
    --num_workers=4 \
    --steps=20000 \
    --log_freq=100 \
    --save_freq=1000 \
    --eval_freq=0 \
    --wandb.enable=false \
    --output_dir=/root/gpufree-data/outputs/smolvla_orange_red_bowl_20k \
    --job_name=smolvla_orange_red_bowl_20k \
  > /root/gpufree-data/logs/smolvla_orange_red_bowl_20k.log 2>&1 &

# 查看实时日志
tail -f /root/gpufree-data/logs/smolvla_orange_red_bowl_20k.log
```

### 3. 训练完成后挂载权重用于远端推理

```bash
ln -sfn \
  /root/gpufree-data/outputs/smolvla_orange_red_bowl_20k/checkpoints/last/pretrained_model \
  /root/gpufree-data/remote_infer_ckpt/smolvla_orange_red_bowl_20k
```


## 二、10 秒训练-推理同一性门禁（`verify_infer_parity.py`）

每次训完新权重或切换新模型，先在云端跑 10 秒自动门禁，断言「真实 gRPC 推理输出」与「离线训练格式输出」误差 `< 1e-3 rad`：

```bash
cd /root/gpufree-data/lwh_robot_learning
/root/gpufree-data/lerobot05/bin/python scripts/remote_infer/verify_infer_parity.py \
  --ckpt /root/gpufree-data/remote_infer_ckpt/smolvla_orange_red_bowl_20k \
  --dataset_root /root/gpufree-data/lwh_lerobot_data/so101_fruits_orange_red_bowl_1204_22eps \
  --num_samples 5
```

---

## 三、权重目录约定与启动推理服务端

将训练好的 LeRobot checkpoint 目录放入云端 `/root/gpufree-data/remote_infer_ckpt/`（支持目录或软链接），目录名即客户端 `--id`：

```text
/root/gpufree-data/remote_infer_ckpt/
├── act_so101_table_30k/          # 含 config.json, model.safetensors 等
└── smolvla_fruits_80ep_20k/
```

```bash
cd /root/gpufree-data/lwh_robot_learning

# 方式 1（推荐）：按客户端传入的 --id 自动查找权重并解析全部模型契约
/root/gpufree-data/lerobot05/bin/python scripts/remote_infer/serve_lerobot_policy.py

# 方式 2：服务端直接固定某个权重路径（忽略客户端传入的 --id）
/root/gpufree-data/lerobot05/bin/python scripts/remote_infer/serve_lerobot_policy.py \
  --policy_path /root/gpufree-data/remote_infer_ckpt/smolvla_orange_red_bowl_20k
```
