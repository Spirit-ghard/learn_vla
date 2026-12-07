# 远端训练与推理 (`scripts/remote_infer/`)

本目录存放运行在**远端 GPU 服务器**上的统一策略训练脚本、同一性校验门禁与 gRPC 策略推理服务端，与本机 `scripts/` 下的 IsaacLab 仿真/遥操作/客户端脚本完全隔离。

> **架构约定（训练-推理同一性）**：
> - 硬件默认：双相机 `front + wrist`、6 关节顺序 `SO101_JOINT_NAMES`、30 Hz 采样与推理；
> - 任务必传：录制与推理均强制显式传 `--prompt`，严禁静默沿用旧任务默认指令；
> - 模型自描述：`serve_lerobot_policy.py` 自动从 checkpoint 的 `config.json` / `train_config.json` 解析 `policy_type`、`actions_per_chunk`、`rename_map` 与预处理契约，**所有模型（SmolVLA / ACT / Pi0 / Diffusion）统一保留原分辨率、绝不伪造 `empty_cameras` 黑图**。

## 一、云端一行训练（`train_policy.sh`，RTX 4090）

> 已内置代理清理、`HF_HUB_OFFLINE=1` 离线缓存（`/root/gpufree-data/hf_cache`）、`pyav` 解码、后台 `nohup` 日志以及训完自动软链到 `/root/gpufree-data/remote_infer_ckpt/<name>`。

```bash
cd /root/gpufree-data/lwh_robot_learning

# 1. 训练 SmolVLA（默认 20000 步、batch_size=32、后台运行、自动挂载权重）
bash scripts/remote_infer/train_policy.sh \
  --dataset so101_fruits_orange_red_bowl_1204_22eps \
  --name smolvla_orange_red_bowl_20k

# 2. 同一份数据切换训练 ACT（只需换 --policy act，零多余模板参数）
bash scripts/remote_infer/train_policy.sh \
  --policy act \
  --dataset so101_fruits_orange_red_bowl_1204_22eps \
  --name act_orange_red_bowl_30k \
  --steps 30000

# 3. 仅预览展开后的完整命令（不执行）
bash scripts/remote_infer/train_policy.sh --dataset so101_fruits_80ep --name smolvla_80ep --dry_run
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

将训练好的 LeRobot checkpoint 目录放入云端 `/root/gpufree-data/remote_infer_ckpt/`（支持目录或软链接，使用 `train_policy.sh` 默认会自动创建），目录名即客户端 `--id`：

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
