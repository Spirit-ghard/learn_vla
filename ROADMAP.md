# 项目后续演进计划（SO101 Sim-to-Real VLA + RL）

> **总路线一览**：`Exp 0（链路过拟合验收）` → `Exp 1（SmolVLA 基线）` → `Exp 2a / 2b（推理擦除对照：ID vs 杂乱 OOD）` → `Exp 3a / 3b（DR 重渲染 + 真机迁移）` → `Exp 4（云端挂机真 RL：冻结 SmolVLA + Residual SAC）`

## 总览：全部实验对照总表与路线分支

| 实验编号 | 所属阶段 | 训练数据与方法 | 推理端配置 | 评测场景（对照项） | 核心验证目标与路线决策 | 算力需求 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Exp 0** | 管线验收 | `--no_dr` 录 10–15 条单任务，快速微调 `SmolVLA`（5k–10k 步） | 原图直接推理（无擦除） | 仿真固定桌面（`--no_dr`） | **先验链路**：验证“采集 → 转换 → 训练 → 推理部署”闭环 100% 跑通、物理不穿模，通过后再正式录 80 条 | 单张 4090 |
| **Exp 1 (Baseline)** | 阶段一 | 80 条正式数据（4 水果 + 2 碗，2×2×20），`SmolVLA` (~450M) 正常训练 | 原图直接推理（无擦除） | ① 仿真标准桌面（ID）<br>② 仿真杂乱桌面（OOD-Clutter，堆陌生杂物） | 建立纯 `SmolVLA` 基线，量化标准桌面成功率与强杂物干扰下的掉点幅度 | 单张 4090（~12–16 GB） |
| **Exp 2a (+零重训擦除)** | 阶段二 | **复用 Exp 1 同一权重**（不重训） | 云端开启 `paint_study` 擦除 `front`，透传 `wrist` | ① 仿真标准桌面（ID）<br>② 仿真杂乱桌面（OOD-Clutter） | **零重训即插即用对照**：① 测 ID 上是否因“没见过空桌面”产生分布偏移掉点；② 测 OOD 杂乱桌面能否大幅救分 | 单张 4090 |
| **Exp 2b (+同分布擦除)** | 阶段二（分支） | **0 人工重录**：用 Exp 1 的 80 条 HDF5 位姿回放，仿真隐藏无关物体重渲染“干净桌面”数据再训 `SmolVLA` | 云端开启 `paint_study` 擦除 `front`，透传 `wrist` | ① 仿真标准桌面（ID）<br>② 仿真杂乱桌面（OOD-Clutter） | **消除分布偏移对照**：若 Exp 2a 在 ID 掉点，验证“训练看干净桌面 + 推理擦成干净桌面”对齐分布后的真正上限 | 单张 4090 |
| **Exp 3a (+轻量 DR 扩增)** | 阶段三 | 5 项 `reset` DR + 1 变 N 离线运动学重渲染扩增（3–5×）训练 `SmolVLA` | 搭配 Exp 2 最优擦除策略 | ① 仿真 ID / 视觉 OOD / 杂乱 OOD<br>② **真实 SO101 Zero-shot** | 低显存缩小视觉/几何/物理 Sim2Real Gap，验证真机零样本迁移摸底成绩 | 单张 4090 |
| **Exp 3b (+真机 Co-train)** | 阶段三 | 在 Exp 3a 基础上混入 **20–40 条真实 SO101 轨迹**混合微调 | 搭配 Exp 2 最优擦除策略 | **真实 SO101**（ID / 空间 OOD / 杂乱 OOD / 指令 OOD） | 消除真实镜头畸变与夹爪形变等残余 Gap，打通真机稳定闭环（目标 60%–80%+） | 单张 4090 |
| **Exp 4 (+云端挂机真 RL)** | 阶段四 | **冻结 SmolVLA** + 云端无头并行仿真挂机训练 **5–10 Hz Residual SAC 外挂** | `SmolVLA` + 轻量 Residual 外挂（增量 < 0.5 GB） | 仿真全桌面边缘死角 → **迁移真实 SO101** | 同时吃成功与失败样本突破模仿上限、攻克抓歪自救；稳定后可选 PLD 蒸馏回单模型 | 1–2 × 4090 |

> **路线决策提示**：
> - **主线**：`Exp 0 通过` → `Exp 1` → `Exp 2a` → `Exp 3a/3b` → `Exp 4`；
> - **Exp 2 分支判断**：若 `Exp 2a` 在标准桌面（ID）掉点明显，走 **`Exp 2b`**（仿真隐藏干扰物重渲染对齐分布）后再进阶段三；若 `Exp 2a` 在 ID 持平/上涨且 OOD 大涨，可直接沿用进阶段三。

---

## 一、核心目标与推进原则

1. **推进原则（少人工、重算力、Sim-First → Real）**：人只录最初 80 条种子示教，其余扩增、视觉擦除与 RL 自进化全部交给云端 RTX 4090 自动完成；先跑通多物体场景、`SmolVLA`、推理擦除与轻量 DR 打通真机，再用云端无头仿真挂机跑真 RL 突破上限并迁回真机。
2. **最终指标**：以 **真实 SO101 机械臂（Real-World）** 上的 4 维泛化成功率（ID / OOD-Spatial / OOD-Visual / OOD-Instruction）为最终衡量标准。
3. **算力与部署分工**：全流程控制在 **≤ 2 × RTX 4090（48 GB 显存）** 以内；**本机**仅负责最初采集、轻量客户端与真机验收；**云端 GPU 服务器**承担模型训练、`paint_study` 在线视觉擦除、无头 IsaacLab 并行仿真与 RL 挂机训练（权重统一管理在 `/root/gpufree-data/remote_infer_ckpt`）。

---

## 二、阶段划分说明（对应顶部总表）

后续不再新增 `ACT` 实验，直接以 `SmolVLA` 为基线，按顶部总表的 **Exp 0 → Exp 1 → Exp 2a/2b → Exp 3a/3b → Exp 4** 顺序递进消融，每一阶段只引入单一核心变量，确保每项增益（或副作用）都可量化归因。

---

## 三、场景搭建与第一轮采集方案（支撑 Exp 1 & Exp 2）

### 1. 道具资产清单（已整理至 `lwh_isaac_assets/`）

| 物体 / 容器 | 仿真资产路径 | 模型原始尺寸（宽 × 高 × 深） | 后续真机采购规格建议 |
| :--- | :--- | :--- | :--- |
| **香蕉** (`banana`) | `lwh_isaac_assets/banana/banana.usd` | 19.7 × 7.4 × 3.9 cm（仿真可缩至 ~14 cm） | 仿真哑光泡沫香蕉（长 13–16 cm，粗 2.5–3 cm） |
| **草莓** (`strawberry`) | `lwh_isaac_assets/strawberry/strawberry.usd` | 4.5 × 4.6 × 4.5 cm | 仿真哑光泡沫/软胶大草莓（4.5–5.5 cm） |
| **橘子** (`orange`) | `lwh_isaac_assets/orange/orange.usd` | 5.5 × 4.4 × 5.3 cm | 迷你仿真砂糖橘（**直径 4.5–5.5 cm，哑光防滑**） |
| **方块** (`cube`) | `lwh_isaac_assets/cube/cube.usd` | 3.0 × 3.0 × 3.0 cm | 3.0–3.5 cm 哑光蓝色/绿色原木块 |
| **浅盘** (`plate`) | `lwh_isaac_assets/plate/plate.usd` | 20.3 × 3.7 × 20.3 cm | 哑光白/浅灰浅盘（直径 15–18 cm，高 ≤ 2.5 cm） |
| **矮碗** (`bowl`) | `lwh_isaac_assets/bowl/bowl.usd` | 16.1 × 5.5 × 16.1 cm | 浅口塑料碗（口径 13–16 cm，高 ≤ 5 cm，如宜家 KALAS） |

> **双容器选型建议**：优先使用 **`plate`（浅盘） + `bowl`（矮碗）**（或高对比度的双色碗，如白碗 + 红碗），形态与语义差异越大，VLM grounding 与 SmolVLA 区分越稳。

### 2. 第一轮采集计划（4 物体 + 2 容器，先采 2×2×20 = 80 条）

- **场景设定**：桌面每次同框摆放 **4 个待抓物体**（`banana` / `strawberry` / `orange` / `cube`）+ **2 个放置容器**（`plate` + `bowl` 或双色碗）。
- **采集分配（共 80 条，正常训练，不做离线擦除）**：
  - `"Pick up the banana and place it on the plate."` —— **20 条**
  - `"Pick up the banana and place it in the bowl."` —— **20 条**
  - `"Pick up the <obj2> and place it on the plate."` —— **20 条**
  - `"Pick up the <obj2> and place it in the bowl."` —— **20 条**
  - 剩余 2 种物体作为常驻随机干扰物（每次 `reset` 同样随机位移），每个抓取原语与放置原语共享 40 条示范。
- **采集约束**：
  1. 第一轮物体做 **XY 位置（`±0.04~0.06 m`，防重叠）+ 绕 Z 轴姿态（Yaw）轻微扰动**，两容器在各自目标区小幅扰动 `±0.02~0.03 m`；
  2. 正式录制前先对齐真机 `front`/`wrist` 相机大致视角，并用 SO101 Leader 实测物理抓取与摩擦参数，确保不打滑；
  3. 录制优先使用 `--camera_mode triple`（多录一路 `overview` 全景便于 `view_hdf5_web.py` 排查与挑废片；若本机显存或帧率吃紧，可随时回退到 `--camera_mode dual` 仅录 `front + wrist`，需要全景视频时再靠 6D 位姿回放补渲染），同时把每帧的机器人关节角与全部 6 个道具 6D 位姿写入 HDF5；转换 LeRobotDataset v3 时仅保留 `front + wrist`（30 FPS）。

---

## 四、Exp 2 实施细节：纯推理端 `paint_study` 视觉擦除

> 通过 Git Submodule 复用 [paint_study](https://github.com/Spirit-ghard/paint_study.git)（位于 `scripts/remote_infer/paint_study`，`paint.py` 中的 `VisualPreprocessor`：首帧百炼 Qwen3.5 grounding + SAM2.1-tiny 分割 + 阴影估计 + `big-lama.pt` 逼真桌面补全；后续帧仅跑常驻 SAM2.1-tiny 视频跟踪 + `motion_guard` + 背景合成）。

1. **对照实验设计（Exp 1 vs Exp 2a vs Exp 2b × 标准 ID / 杂乱 OOD）**：
   - **Exp 2a（零重训直接擦）**：由于 `big-lama.pt` 补全的是自然真实感桌面而非纯黑掩码，直接复用 **Exp 1 同一份 `SmolVLA` 权重**，分别在**标准桌面（ID：4 水果 + 2 碗）**和**杂乱桌面（OOD-Clutter：额外摆放大量陌生杂物）**上开关擦除做严格对照；
   - **Exp 2b（同分布擦除分支，按需）**：若 Exp 2a 在标准桌面（ID）因“训练从未见过干净桌面”出现分布偏移掉点，则直接用 Exp 1 的 80 条 HDF5 6D 位姿在仿真中**隐藏无关物体重渲染出干净桌面训练集**（0 人工重录、无 LaMa 瑕疵）重训 `SmolVLA`，再配合推理端擦除，验证训练-推理同分布后的上限。
2. **双相机策略**：仅擦除固定视角的 **`front`** 相机；随夹爪运动的 **`wrist`** 相机直接透传原图（避免破坏固定背景假设触发 `SceneChangedError`）。
3. **云端异步加速（机械臂 30Hz 零卡顿）**：
   - 部署在云端 4090 的 `scripts/remote_infer/serve_lerobot_policy.py`，不占本机 6GB 显存；
   - 改造 `paint.py` 使 `Sam2VideoModel (bf16)` 与 `big-lama.pt` 服务启动时常驻显存，新 episode 仅重置 `Sam2VideoInferenceSession`；
   - 按 `B` 启动 episode 首帧时执行 1 次 `initialize()`（调 1 次百炼 API + LaMa）；运行期间**仅在客户端上传 `SendObservations`（每 ~0.7s / ~1.4Hz）时调用 1 次 `process_frame()`**（4090 跑 640×480 约 15–25 ms），总耗时完全隐藏在本地 ~1.3s 的异步动作队列中。

---

## 五、Exp 3 实施细节：Sim2Real 轻量级 DR 方案（不引入 Cosmos 等重算力模型）

**核心目标**：在不重新人工录制、不引入高显存视频生成模型的前提下，通过 **可开关的 IsaacLab 引擎内 DR + 1 变 N 离线运动学重渲染**，用极低显存与时间成本强化仿真泛化能力并打通真实 SO101。

### 1. 实施节奏：默认每次 `reset` 启用 DR + 离线 1 变 N 重渲染扩增
在场景配置中把 DR 封装为 `EventTerm`（仅在 `reset` 时修改已有 USD/PhysX 属性，不在 60Hz `step()` 中做重操作；同时保留关闭开关方便对照测试）：
- **前置准备（先对齐真机相机）**：在开展正式采集与相机外参微扰之前，**先确认真机上的 `front` / `wrist` 相机实际安装视角与画面范围**，先把仿真相机基准位姿与真机对齐；
- **每次 `reset` 即触发 DR**：录制每条 episode 时自动随机光照、黑色桌面色差/粗糙度、物体/容器轻度材质微扰、相机微小外参偏移以及物体质量与摩擦，让原始 80 条数据本身就具备丰富多样性；同时把每帧的机器人关节角 + 全部 6 个道具（4 物体 + 2 容器）6D 位姿完整写入 HDF5；
- **离线 1 变 N 运动学重渲染扩增**：基于同一批 80 条 HDF5，**关节角、action 与物体运动轨迹完全不变**，跳过物理仿真直接按帧写回位姿、每轮重新触发视觉 DR 并 `sim.render()` 重拍 `front + wrist`（可选顺带重排未抓取的 2 个干扰物位置），0 人工重录即可扩充 3–5× 视觉多样性数据。

### 2. 具体 DR 清单与性能控制（适配本机 RTX 3060 6GB）

| 优先级 | DR 项 | 具体修改内容与范围 | 性能/显存开销 |
| :--- | :--- | :--- | :--- |
| **P0** | **1. 光照强度、色温与阴影方向** | 预置 `DomeLight`（强度 `400~1800`、色温 RGB `0.82~1.0`）+ 1 盏 `DistantLight`（随机方向与强度，制造真实方向阴影） | 几乎为 0（FPS 影响 < 5%） |
| **P0** | **2. 哑光中深灰桌面微调（不用贴图）** | 桌面基准设为**哑光中深灰（对应现实炭灰卡纸）**，与白盘/红碗/4 物体/机械臂均有高对比度且不反光；`reset` 时仅微调灰度（RGB `0.14~0.28`，含轻微色偏）与 `roughness (0.65~0.95)`，不加载贴图 | 为 0（无贴图显存开销） |
| **P1** | **3. 相机位姿微扰（先对齐真机）** | 先按真机实拍画面对齐 `front`/`wrist` 基准位姿，再在 `reset` 时做小幅偏移（位置 `±1.0~1.5 cm`、姿态 `±2°~3°`） | 为 0（纯 Transform） |
| **P1** | **4. 物体 & 容器轻度材质微扰** | 保持语义颜色不变，微调亮度（`0.8~1.2×`）与 `roughness (0.30~0.85)`，模拟不同相机曝光与材质反光 | 极低 |
| **P1** | **5. 物体物理参数随机化** | 每次 `reset` 随机物体质量（`±30%`）与静/动摩擦系数（`0.5~1.3`） | 为 0（PhysX 标量属性） |
| **P2（暂不改）** | **6. 机器人本体重力与 PD** | 现阶段保持默认稳健配置不折腾；仅当真机实测出现明显下垂或慢半拍时，再开启重力并做 `stiffness`/`damping (±15%)` 对齐 | 为 0（PhysX 标量属性） |
| **P2** | **7. 训练侧 2D 相机增强** | 在 LeRobot 训练管线开启轻度 `ColorJitter` 与高斯噪点，模拟真实 USB 摄像头白平衡与噪点 | 仿真端 0 开销 |

> **避坑（防 6GB 显存卡顿/OOM）**：① 所有灯光在启动时预置，**禁止在 `reset` 时动态创建/删除 USD Prim 或加载 4K HDRI/重型贴图**；② 保持现有 RTX Real-Time 渲染模式，只用 `DomeLight + 1 盏 DistantLight`，不加多盏复杂面光源或 Path Tracing。

### 3. 空间扩增（按需）与真机迁移 Co-training
1. **空间范围扩增（按需）**：若需从 `±5 cm` 扩到全桌面，再按 Mimic 思路对种子轨迹做物体位姿平移 + IK 重生成并筛选物理成功样本；
2. **Zero-shot 真机摸底**：将 DR 扩增训出的 `SmolVLA` + 云端 `paint_study` 推理擦除部署到真实 SO101（`front` 擦除把真机杂乱桌面拉回干净分布，与 DR 形成双重增益）；
3. **少量真机 Co-training（20–40 条）**：补录每任务 5–10 条真实 SO101 轨迹与仿真 DR 数据混合微调，消除真实镜头畸变与夹爪形变等残余 Gap，稳定真机基础成功率到 **60%–80%+**。

---

## 六、Exp 4 实施细节：云端全自动挂机真 RL（冻结 SmolVLA + Residual SAC 外挂）

**核心思想（用 GPU 挂机时间换人工体力）**：不魔改 `SmolVLA` 内部的 Flow Matching（放弃高改造成本的 Flow-GRPO），也不用人工守着真机折腾几小时；直接在**云端 RTX 4090 的无头 IsaacLab 并行仿真（`--headless`, `num_envs = 8~16`）**里全自动挂机跑真正的强化学习。**初目标直接带着轻量外挂一起推理部署**（额外显存 < 0.5 GB、额外延迟 1–2 ms）；等带着外挂在仿真与真机上效果彻底稳定后，再视需要考虑蒸馏回单模型。

### 1. 为什么选「冻结 SmolVLA + 轻量 Residual SAC 外挂」？
- **真 RL（同时吃成功 + 失败样本）**：相比纯 Iterative RFT（仅过滤成功轨迹做 SFT，本质是数据扩充），**Residual SAC** 拥有 Actor + Critic（Q 函数），成功（`r=1`）和失败（`r=0`）样本都利用，能主动把边缘失败死角往正确方向修正。
- **工程轻量、显存友好**：完全不改 `SmolVLA` 内部去噪架构，优先复用 `SmolVLA` 已提取的视觉+语言特征（外挂为纯小 MLP：推理 < 0.1 GB、训练 ~0.5–1 GB；即便单独配轻量视觉编码器，训练也仅 ~2–4 GB）。单张 RTX 4090 (24 GB) 即可同时跑下 **8 并行无头仿真（~10–12 GB）+ 冻结 SmolVLA（~2 GB）+ Residual SAC 训练（~1–3 GB）**。

### 2. 实施路线
1. **主目标（云端挂机训好并直接带外挂部署）**：
   - **环境设置**：在云端 4090 部署 `--headless` 无头 IsaacLab，开启 Exp 3 的 5 项 DR，并**进一步拉大物体位置/朝向随机范围**（覆盖全桌面边缘死角），使用 0/1 自动成功判定（物体落入目标容器 = 1，否则 = 0）；
   - **双频率残差架构**：
     - 冻结 Exp 3 训好的 `SmolVLA`（30 Hz 输出基础动作 $a_{\text{base}}$，保留全部语言与宏观抓取能力）；
     - 外挂轻量 **Residual Actor + Ensemble Critics（SAC）**，以 **5–10 Hz** 决策（将单集 RL 步数压缩至 ~75–150 步，大幅加速 0/1 稀疏奖励收敛），输入 `(视觉/语言特征, 6D 关节状态, 任务编码, a_base)`，输出硬限幅微调残差：
       $$a_{\text{exec}} = a_{\text{base}} + \text{clip}(\Delta a_{\text{RL}}, -\epsilon, +\epsilon), \quad \epsilon \approx 0.05 \sim 0.08\text{ rad}$$
   - **Off-Policy 高效挂机训练**：Replay Buffer 放在 CPU 内存（50% 原有成功示范池 + 50% 并行仿真在线探索池）+ 高 UTD Ratio + Critic LayerNorm，无人值守挂机通宵；训完后直接以 **「SmolVLA + Residual 外挂」** 组合部署到仿真与真实 SO101 验收（仅需在推理服务端多加载几 MB 外挂权重）。
2. **后续可选优化（确认效果完全没问题后再考虑）**：
   - **PLD 蒸馏回单模型**：若希望去掉外挂、回归单一模型部署，可用训强的「SmolVLA + Residual 外挂」在仿真自动采集 400–600 条高成功率与自救轨迹，微调回单个 `SmolVLA` 后再卸载外挂；
   - **真机在线微调**：由于 Residual SAC 样本效率高且带 `±0.05 rad` 安全限幅，同一套外挂代码也可按需无缝切到真实 SO101 上配合 Leader 接管（LeRobot HIL-SERL）继续精调。

---

## 七、近期执行清单（按顺序推进）

- ✅ **Step 1（已完成）：对齐真机相机 + 搭建 4 物体 + 2 容器 + 5 项 DR 场景**
  - ✅ 多物体场景已定型：`so101_fruits_env_cfg.py`（`--id fruits`）已接入 4 水果（`banana`、`strawberry`、`orange`、`starfruit` 五棱杨桃）+ 2 纯色光滑 PP 塑料碗（1:1 实拍口径 8.8 cm × 底径 4.5 cm × 高 4.2 cm，红碗 `red_bowl` + 蓝碗 `blue_bowl`）、真机对齐 `front`/`wrist` 视角、4 物体基础 XY/Yaw 随机化、`mdp.is_object_in_zone` 0/1 判定，以及 `record_hdf5.py` 多任务英文 `--prompt` + 全刚体逐帧 6D 位姿与容器位姿录制
  - ✅ 桌面已改为哑光中深灰（对应现实炭灰卡纸），并在 `so101_fruits_env_cfg.py` + `tasks/dr_utils.py` 接入 5 项可开关 `reset` DR（光照阴影、桌面色差/粗糙度、相机微扰、物体/容器材质微扰、物体质量/摩擦）
  - ✅ 已用真实 SO101 Leader 实测抓握杨桃并平稳放入红碗（末帧距碗心 1.1 cm），同时完成「HDF5 录制 → 多任务 LeRobotDataset v3（video）转换 → 云端 RTX 4090 `SmolVLA`（`lerobot/smolvla_base`）训练与 checkpoint 落盘」全链路端到端冒烟验证（10 步 loss `1.861 → 0.967`，依赖与离线权重缓存 `/root/gpufree-data/hf_cache` 均已就绪）
- ✅ **Step 1.5（已完成，2026-12-10）：Exp 0 固定场景（`--no_dr`）全链路过拟合门禁验收**
  - ✅ 录得 13 条干净橘子→红碗示教（1,876 帧，AV1 视频仅 16 MB），RTX 4090 微调 `SmolVLA` 5k 步（60.6 min，最终 `train/loss = 0.0242`），`verify_infer_parity.py` 门禁 **PASS**（gRPC vs 离线推理误差 `0.000000 rad`，Step-0 GT MAE `0.0168 rad`）
  - ✅ 本机 10 局 `--no_dr` 无头闭环实测 **`10 / 10 (100%)`**（详见 `待阅读/2026-12-10_Exp0_橘子抓放固定场景验收报告.md`），并在零重训前提下完成“起始姿态对齐 + 低频淡入淡出 chunk 切换”对比验证，单局从 `6.0 s` 缩短至 `3.5 s`、视觉突变尖峰下降 `78%`
- ⬜ **Step 2（下一步）：仿真数据正式采集与质检（80 条）**
  - ⬜ 采集 2 目标物体 × 2 容器（红碗 / 蓝碗）× 20 条 = 80 条（其余 2 物体作为同框随机干扰物），用 `view_hdf5_web.py` 质检并直接合并转为多任务 LeRobotDataset v3（video 格式）
- ⬜ **Step 3：跑通 Exp 1（`SmolVLA` Baseline，无擦除推理）**
  - ✅ 云端 `/root/gpufree-data/lerobot05` 已补齐 `SmolVLA` 依赖（`transformers==5.3.0`、`num2words`、`scipy`）、修复 `lerobot_05` 两处加载 bug 并预缓存 `SmolVLM2-500M-Video-Instruct` + `lerobot/smolvla_base`，单条实录数据已在 RTX 4090 上验证训练全流程跑通
  - ⬜ 待 80 条正式数据上传后在云端 4090 完整训练 `SmolVLA`（20k steps），权重放入 `/root/gpufree-data/remote_infer_ckpt/`，本机 `--id` 评测标准桌面与加干扰物桌面的基线成功率
- ⬜ **Step 4：落地 Exp 2（云端推理端接入 `paint_study` 擦除 Trick）**
  - ⬜ 改造 `paint.py` 使 SAM2 / Big-LaMa 常驻显存，接入 `scripts/remote_infer/serve_lerobot_policy.py`（仅异步 chunk 请求时擦除 `front`，透传 `wrist`）
  - ⬜ 使用**同一 Exp 1 权重**直接对照「无擦除 vs 有擦除」在 ID 与强干扰 OOD 上的成功率及延迟
- ⬜ **Step 5：落地 Exp 3（离线 1 变 N 运动学 DR 重渲染扩增 + 迁移真机）**
  - ⬜ 编写 HDF5 运动学 DR 重渲染回放脚本（关节角/action 不变，换光照/黑桌/材质/相机微扰重拍，0 人工成本扩增 3–5× 数据），重新训练 `SmolVLA`
  - ⬜ 采购对应实物、核验真机相机与标定，完成真实 SO101 Zero-shot 与少量真机 Co-training 评测，打通仿真与现实闭环
- ⬜ **Step 6：落地 Exp 4（云端挂机真 RL：冻结 SmolVLA + Residual SAC 外挂）**
  - ⬜ 在云端 4090 部署 `--headless` 无头 IsaacLab 并行环境（8–16 envs，0/1 自动成功判定）
  - ⬜ 搭建 **冻结 SmolVLA + 5–10 Hz Residual SAC** 全自动挂机训练，直接带着外挂在仿真与真实 SO101 上验收提分（效果彻底稳定后再按需考虑 PLD 蒸馏回单模型）

---

## 八、阶段推进踩坑与解决记录（进度日志）

> 按时间顺序记录全链路排查出的关键问题、实测根因与已验证解法，作为项目进度表与避坑索引。

### 1. 2026-12-06 | `SmolVLA` 推理预处理失配（MAE 劣化 5.1×）
- **现象**：20k 权重离线拟合极好（`0.0094 rad`），但实机/仿真闭环抓取率极低。
- **根因**：旧服务端把 `480×640` 压成 `256×256`、塞入全黑 `camera3 (mask=True)`、默认传错英文 prompt，且客户端 `max_action_delta=0.05` 截断了 36.7% 人类动作步。
- **解决**：重构模型无关的 `serve_lerobot_policy.py` 与 `run_policy_client.py`（从 checkpoint 自动解析权威契约）并新增 10 秒门禁 `verify_infer_parity.py`，推理误差降至 **`0.000000 rad`**。

### 2. 2026-12-09 | 水果穿模、打滑与香蕉/杨桃碰撞空隙（`e7db301`）
- **现象**：草莓夹取穿模，香蕉/橘子双侧合爪直接穿过去抓不起来，香蕉内弧与杨桃五棱碰撞线框镂空。
- **根因**：`props.py` 先在空父 Xform 上调 `define_collision_properties()` 导致子 Mesh 未吃到 `contact_offset=0.002` 且触发 PhysX fallback 警告；夹爪无高摩擦材质且 `effort_limit_sim=0.5` 对 30–45 g 轻水果过猛；60 Hz 无子步易单步穿透。
- **解决**：碰撞属性直接挂到 `UsdGeom.Mesh` 子节点；`banana` / `starfruit` 启用 `convexDecomposition`；`so101.py` 解除夹爪 instanceable 并绑定高摩擦材质（`1.2/1.0`, `combine=max`）、`effort_limit_sim=0.25`、`solver 16/8`；升级 120 Hz 物理步频（`dt=1/120, decimation=2`，显存零增长）。实测彻底告别穿模与滑脱。

### 3. 2026-12-10 | 远端代理报错与 WandB 国内机房 `403`
- **现象**：云端 `.bashrc` 默认导出了指向空 `7897` 端口的 `ALL_PROXY=socks5://...` 导致 `httpx` 崩溃；开启 WandB 直连 `api.wandb.ai` 返回 `403 Forbidden`，且仅设环境变量 `WANDB_MODE=offline` 仍报错。
- **根因**：LeRobot `wandb_utils.py` 会把未显式传入 `--wandb.mode` 的情况硬覆盖为 `"online"`。
- **解决**：清理远端 `.bashrc` 默认坏代理并预置 `HF_HOME` / `HF_HUB_OFFLINE=1`；训练统一显式传 `--wandb.enable=true --wandb.mode=offline`（训完本机 `wandb sync`），默认 `--save_freq=500`。

### 4. 2026-12-11 | Exp 0 机械臂推理“一抖一抖”与前半段挣扎（核心 2 大发现）
- **现象**：Exp 0 虽然 10/10 成功，但录像显示**前半段（接近橘子）明显一抖一抖**，而后半段（抓起→放下）非常丝滑；且实测人类录制的 13 条 HDF5 全程极其平顺（反向折返率仅 `0.19%`）。
- **定位到的 2 个核心根因**：
  1. **起始姿态未对齐（主因，占 70%–80%）**：真实 SO101 Leader 录制时的自然折叠起始姿态为 `[0.026, -1.664, +1.492, +1.016, -0.041, -0.019]` rad（13 条高度一致，`std ≤ 0.05`），但仿真 `so101.py` 的 `env.reset()` 默认初始化在全 `0.0` 直立零位——**开局即偏差近 100°（严重 OOD）**，前 ~75 帧（2.5 秒）机械臂都在猛甩、被 `max_action_delta` 截断并反复拉扯纠偏，直到靠近橘子才回到训练分布内。
  2. **Chunk 切换过频 + 接缝硬跳（次因，占 20%–30%）**：默认 `chunk_size_threshold=0.65` 每走 18 步（~0.6 s）就切一次 chunk（一局切 `10–11` 次），且 `weighted_average` 在接缝瞬间从旧轨迹硬跳 70% 到新轨迹，叠加 Flow Matching 采样噪声造成周期性顿挫。（注：直接给手臂/夹爪加不同系数的因果 EMA 会导致手臂滞后 ~40 ms 提前合爪，反而将成功率拉低至 `7/10`。）
- **实测验证结果（零重训、同一 `005000` 权重，10 局 `--no_dr`）**：
  - 对齐真实起始姿态 + 降频切换（`chunk_size_threshold=0.25`）+ 接缝 8 步线性淡入淡出（cross-fade）：
  - 成功率保持 **`10 / 10 (100%)`**，单局平均耗时从 **`6.0 s (181 步)` → `3.5 s (105 步)`（快 42%）**，每局 chunk 切换从 `11 次` → **`3 次`**，帧间视觉突变均值 `0.225 → 0.144`、最大突变尖峰 `2.174 → 0.479`（**暴降 78%**）。
  - **待合入项**：将 `so101_fruits` 默认初始姿态对齐到真实 Leader 休息姿态（统一仿真 reset / 录制 / 推理 / 真机起手式），并在 `async_client.py` / `run_policy_client.py` 接入 chunk 切换线性淡入淡出与低频默认阈值；顺手修复 `verify_infer_parity.py:151` 的 `port=0` 校验问题。
