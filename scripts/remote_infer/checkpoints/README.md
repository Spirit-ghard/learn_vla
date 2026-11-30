# Checkpoints 记录与下载说明

由于模型权重文件超过 GitHub 单文件 100 MB 限制，本目录仅通过 Git 记录各版本 checkpoint 的训练备注、超参数与命名规范；权重压缩包统一托管在仓库 **GitHub Releases** 中，下载解压到本目录即可直接推理。

## 命名规范

推荐统一格式：`<模型>_<任务>_<数据规模>_<训练步数>`，例如：
- Release Tag：`ckpt-act-so101_table-30k`
- 压缩包：`act_so101_table_21ep_30k.tar.gz`

---

## 已有 Checkpoint 清单

| 标识 / Tag | 模型架构 | 对应任务 | 数据集 | 训练步数 / 轮次 | 关键超参 | 权重大小 | 发布位置 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ckpt-act-so101_table-30k` | **ACT** (`resnet18`, `chunk_size=100`, VAE) | `Lwh-SO101-Table-v0`（桌面抓取棍子入框） | `so101_table_test1_21episodes`（21 episodes, 30 FPS, `front+wrist` 双视角 640×480） | **30,000 steps** | `batch_size=32`, `lr=1e-5`, `amp=True`, `seed=1000` | ~198 MB | GitHub Release `ckpt-act-so101_table-30k` |

---

## 使用方式

从 GitHub Releases 下载对应压缩包并解压到云端 `/root/gpufree-data/remote_infer_ckpt/<模型ID>`（或本机 `checkpoints/`）：

```bash
tar xzf act_so101_table_21ep_30k.tar.gz -C /root/gpufree-data/remote_infer_ckpt/
mv /root/gpufree-data/remote_infer_ckpt/act_so101_table_030000 \
   /root/gpufree-data/remote_infer_ckpt/act_so101_table_30k
```

远端服务器启动推理服务：

```bash
/root/gpufree-data/lerobot05/bin/python scripts/remote_infer/serve_lerobot_policy.py
```

本机按简短 ID 连接推理：

```bash
python3 scripts/run_policy_client.py --id act_so101_table_30k
```
