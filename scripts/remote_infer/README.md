# 远端推理服务端 (`scripts/remote_infer/`)

本目录仅存放运行在**远端 GPU 服务器**上的策略推理代码，与本机 `scripts/` 下的 IsaacLab 仿真/遥操作/客户端脚本完全隔离。

## 权重目录约定

将训练好的 LeRobot checkpoint 目录放入云端 `/root/gpufree-data/remote_infer_ckpt/`（支持目录或软链接），目录名即模型 ID（可带或不带 `.ckpt` 后缀），例如：

```text
/root/gpufree-data/remote_infer_ckpt/
├── act_so101_table_30k/          # 含 config.json, model.safetensors 等
└── smolvla_fruits_50k/
```

## 启动方式

```bash
cd /root/gpufree-data/lwh_robot_learning

# 方式 1（推荐）：按本机客户端传入的 --id 自动查找权重与策略类型
/root/gpufree-data/lerobot05/bin/python scripts/remote_infer/serve_lerobot_policy.py

# 方式 2：服务端直接固定某个权重路径（忽略客户端传入的 --id）
/root/gpufree-data/lerobot05/bin/python scripts/remote_infer/serve_lerobot_policy.py \
  --policy_path /root/gpufree-data/remote_infer_ckpt/act_so101_table_30k
```
