# 项目后续演进计划（SO101 Sim-to-Real VLA + RL）

本文档记录在完成基础 `ACT` 异步推理闭环后的下一阶段研发、采集与实验规划。

---

## 一、核心目标与推进原则

1. **推进原则（Sim First, Then Real）**：**先采集仿真数据，把场景、模型、视觉擦除与 RL 整套流程在仿真里全部跑通并验证提分效果，后续再接入真机（Real）做 Sim2Real 迁移与实机评测。**
2. **最终指标**：以 **真实 SO101 机械臂（Real-World）** 上的泛化成功率为最终衡量标准，而非仅在干净仿真中刷分。
3. **实验范式**：采用论文式递进消融结构（**Baseline → +SmolVLA → +擦除无关图像 → +Sim2Real 合成/DR → +在线 RL**），不靠堆砌海量人工采集数据，而是通过方法叠加清晰展示成功率提升。
4. **算力与部署分工**：全流程控制在 **≤ 2 × RTX 4090（48 GB 显存）** 以内；**本机**运行 IsaacLab 仿真/采集/客户端（仅传简短 `--id`），**云端 GPU 服务器**运行模型训练与 `remote_infer/serve_lerobot_policy.py` 推理服务（权重统一管理在 `/root/gpufree-data/remote_infer_ckpt`）。

---

## 二、当下第一步：替换多物体仿真场景 & 仿真采集计划

当下最简单直接的任务是：**先用 `lwh_isaac_assets/` 中的「香蕉 + 草莓 + 橘子 + 方块 + 浅盘/矮碗」替换掉原来的单棍子场景**，不等待真机硬件即可立刻开展采集与 `SmolVLA` 实验。

### 1. 道具资产清单（已整理至 `lwh_isaac_assets/`）

| 物体 / 容器 | 仿真资产路径 | 模型原始尺寸（宽 × 高 × 深） | 后续真机采购规格建议 |
| :--- | :--- | :--- | :--- |
| **香蕉** (`banana`) | `lwh_isaac_assets/banana/banana.usd` | 19.7 × 7.4 × 3.9 cm（仿真可缩至 ~14 cm） | 仿真哑光泡沫香蕉（长 13–16 cm，粗 2.5–3 cm） |
| **草莓** (`strawberry`) | `lwh_isaac_assets/strawberry/strawberry.usd` | 4.5 × 4.6 × 4.5 cm | 仿真哑光泡沫/软胶大草莓（4.5–5.5 cm） |
| **橘子** (`orange`) | `lwh_isaac_assets/orange/orange.usd` | 5.5 × 4.4 × 5.3 cm | 迷你仿真砂糖橘（**直径 4.5–5.5 cm，哑光防滑**） |
| **方块** (`cube`) | `lwh_isaac_assets/cube/cube.usd` | 3.0 × 3.0 × 3.0 cm | 3.0–3.5 cm 哑光蓝色/绿色原木块（可多备色块用于叠放） |
| **浅盘** (`plate`) | `lwh_isaac_assets/plate/plate.usd` | 20.3 × 3.7 × 20.3 cm | 哑光白/浅灰浅盘（直径 15–18 cm，高 ≤ 2.5 cm） |
| **矮碗** (`bowl`) | `lwh_isaac_assets/bowl/bowl.usd` | 16.1 × 5.5 × 16.1 cm | 浅口塑料碗（口径 13–16 cm，高 ≤ 5 cm，如宜家 KALAS） |

### 2. 第一轮仿真数据采集计划（目标：明晚完成）

- **场景设定**：桌面同时摆放 4 个物体（`banana` / `strawberry` / `orange` / `cube`）+ 目标容器（默认 `plate`，后续可扩展双容器 `plate` + `bowl`），每次 `reset` 随机化各物体在工作区内的 XY 位置与偏航角（避开碰撞重叠）。
- **采集数量与耗时预估**：
  - 每个目标物体采集 **15–20 条**高质量成功演示，共 **60–80 条**（每条约 10–15 秒，总录制 + 质检耗时约 30–45 分钟，明晚即可完成）。
  - 对应语言指令模板（按物体分 HDF5 文件录制，转换 LeRobotDataset 时合并为一个多任务数据集）：
    - `"Pick up the banana and place it on the plate."`（15–20 条）
    - `"Pick up the strawberry and place it on the plate."`（15–20 条）
    - `"Pick up the orange and place it on the plate."`（15–20 条）
    - `"Pick up the cube and place it on the plate."`（15–20 条）
- **录制与质检约定**：
  - 使用真实 SO101 Leader 遥操作录制：`python3 scripts/record_hdf5.py --camera_mode triple --output datasets/hdf5/fruits_<物体>.hdf5`；
  - 录制后用 `scripts/view_hdf5_web.py` 快速剔除失败/卡顿轨迹；
  - 用 `scripts/convert_hdf5_to_lerobot.py`（仅保留 `front + wrist` 训练视角，30 FPS）转换为 LeRobotDataset v3 并传到云端服务器。

---

## 三、重点措施与论文级递进消融设计

### 重点措施：擦除无关图像方案（Irrelevant Visual Erasure / Background & Distractor Masking）

> **核心动机**：VLA 在视觉泛化与 Sim-to-Real 迁移中最大的掉点来源之一是**过拟合桌面背景、光照纹理与非目标干扰物**。

- **方案思路**：
  - 在训练数据预处理与在线推理前，对 `front` / `wrist` 图像中与当前任务无关的背景区域（桌面杂物、墙面、非目标物体等）进行**擦除或掩码处理**（仅保留 **机械臂 + 语言指令指定的目标物体 + 目标容器**，其余像素统一置灰/置黑或做随机背景替换）。
  - **仿真验证阶段**：既可用 IsaacLab 语义分割掩码快速验证上限，也可用开放词汇分割（如 Grounded-SAM / SAM2 / FastSAM）构建与真机完全一致的端到端擦除管线。
  - **核心收益**：
    1. **数据效率倍增**：同样 60–80 条数据，策略无需花费容量记忆无关背景，多物体指令跟随更稳；
    2. **天然打通 Sim2Real**：当无关背景被统一擦除后，仿真渲染图与真实相机图的外观差异大幅缩小，为后续接入真机奠定极强泛化基础。

### 递进消融实验矩阵

| 实验编号 | 方案配置 | 核心验证目标 | 算力需求 |
| :--- | :--- | :--- | :--- |
| **Exp 0 (Baseline)** | `ACT` + 60–80 条多物体仿真数据 | 作为基线，检验无语言条件的小策略在多物体同框时的局限性 | 单张 4090 |
| **Exp 1 (+措施 1：换带 L 的 VLA)** | **`SmolVLA` (~450M)** + 同等 60–80 条仿真数据 | 验证 VLM 预训练先验与语言指令区分能力（明晚采集完后立刻开训） | 单张 4090 全参微调（~12–16 GB） |
| **Exp 2 (+措施 2：擦除无关图像)** | **`SmolVLA` + 无关图像/背景擦除方案** | **重点消融**：量化擦除无关背景与非目标区域对多物体成功率、抗干扰与换背景 OOD 的提升幅度 | 单张 4090 |
| **Exp 3 (+措施 3：Sim2Real 合成与 DR)** | Exp 2 + IsaacLab 自动轨迹合成（Mimic 思路，200–300 条）+ 视觉/物理 DR | 扩展大范围空间覆盖与动力学鲁棒性，为真机迁移做准备 | 单张 4090 |
| **Exp 4 (+措施 4：VLA + 在线 RL)** | Exp 3 + 仿真并行在线探索（0/1 稀疏结果奖励：**Iterative RFT → Flow-GRPO / Residual SAC**） | 提升 OOD-Spatial 成功率与末端精度，涌现**抓歪后自主二次调整/失败恢复**行为 | 双张 4090 解耦（卡 0 跑仿真 rollout，卡 1 跑更新） |
| **Exp 5 (真机迁移与可选对照)** | 接入真实 SO101（Zero-shot + 少量真机 Co-training），可选对比 `pi0.5` (LoRA) | 在真机 4 维评测集（ID / OOD-Spatial / OOD-Visual / OOD-Instruction）上完整复现递进提分曲线 | 1–2 × 4090 |

---

## 四、关键技术路线细节

1. **模型选择（LeRobot 0.5.1 原生支持）**：
   - 主力模型用 **`SmolVLA`（~450M）**：单 4090 训练快、推理延迟低、易做消融，且支持双 4090 在线 RL；
   - 后续按需用 **`pi0.5`（LoRA）** 作为大模型纯 SFT 对照上限。
2. **Sim2Real 策略（参考 Seeed reBot × NVIDIA Isaac，适配 ≤ 2×4090）**：
   - 结合 **擦除无关图像 + 视觉/物理 DR + IsaacLab 轨迹合成（Mimic 思路）+ 后续少量真机 Co-training**，避免在 4090 上引入过重的离线视频生成开销。
3. **VLA + RL 落地方案（借鉴 SimpleVLA-RL，适配 2×4090）**：
   - GPU 0 运行 IsaacLab 并行环境（`num_envs = 8~16`，0/1 稀疏成功奖励）采样 rollout，GPU 1 专注策略更新；
   - 先跑通 **Iterative RFT**（筛选成功与恢复轨迹持续迭代微调，天然适配 Flow Matching），再进阶 **Flow-GRPO**（引入失败轨迹负优势）或 **冻结 VLA + Residual SAC**。

---

## 五、近期执行清单（按顺序推进）

- [ ] **Step 1（立即执行）：替换水果 + 方块仿真场景**
  - [ ] 将 `lwh_isaac_assets/`（香蕉、草莓、橘子、方块、盘子）接入 `so101_table_env_cfg.py`，加入随机位置/朝向与 0/1 成功判定
- [ ] **Step 2（明晚完成）：仿真数据采集与质检**
  - [ ] 采集 4 物体 × 15–20 条 = 60–80 条多物体仿真示教，用 `view_hdf5_web.py` 检查并转成 LeRobotDataset v3
- [ ] **Step 3：训练 `SmolVLA` Baseline（Exp 1）**
  - [ ] 在云端 4090 上跑通 `SmolVLA` 训练，将权重放入 `/root/gpufree-data/remote_infer_ckpt/`，本机 `--id` 闭环评测仿真成功率
- [ ] **Step 4（重点）：落地「擦除无关图像」方案（Exp 2）**
  - [ ] 实现图像前景保留 / 无关背景与干扰物擦除管线，重新训练并对比 Exp 1 vs Exp 2 在标准场景与换背景/加干扰物 OOD 场景下的成功率
- [ ] **Step 5：叠加仿真合成 / DR（Exp 3）与 VLA + 在线 RL（Exp 4）**
  - [ ] 补齐 OOD 空间泛化与失败恢复能力，形成完整仿真消融表格
- [ ] **Step 6：接入真机 SO101（Exp 5）**
  - [ ] 采购对应实物、对齐相机与关节标定，将全套消融迁移到真实 SO101 上评测并补充少量真机 Co-training 对比
