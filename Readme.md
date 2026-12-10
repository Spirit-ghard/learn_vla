# learn_vla（SO101 Sim-to-Real VLA + RL）

面向 SO101 机械臂的 IsaacLab 仿真采集、LeRobot 0.5 训练与云端异步策略推理仓库（主任务：`fruits` 多水果抓放，当前基线模型：`SmolVLA`，详见 [ROADMAP.md](ROADMAP.md)）。

---

## 一、全仓库文件地图（共 18 个核心 Python 文件）

| 层级 | 文件路径 | 一句话职责 |
| :--- | :--- | :--- |
| **① 仿真与物理** | `source/.../assets/so101_constants.py` | 6 维关节顺序与限位常量（全仓单一真理源） |
| | `source/.../assets/so101.py` | SO101 机械臂 USD 生成、夹爪高摩擦材质、`0.25 N·m` 限力与 `16/8` 求解迭代 |
| | `source/.../assets/props.py` | 水果/碗刚体工厂：Mesh 下沉碰撞、凸分解、阻尼与高摩擦材质 |
| | `source/.../tasks/so101_fruits/so101_fruits_env_cfg.py` | 主任务总装：4 水果 + 2 碗 + 3 相机、`120Hz/60Hz`、观测契约与 `--no_dr` 开关 |
| | `source/.../tasks/dr_utils.py` | 5 项轻量 reset 域随机化（光照、桌面、相机微扰、材质、质量/摩擦） |
| | `source/.../tasks/physx_utils.py` | 按 `num_envs` 动态分档配 PhysX GPU 缓冲，防 6GB 显存溢出 |
| | `source/.../tasks/mdp.py` | 末端位姿观测项与落碗 0/1 成功判定原语 |
| **② 遥操与录制** | `scripts/devices/so101_leader.py` / `so101_keyboard.py` | 真实 SO101 Leader 串口读取 / 键盘 IK 控制 |
| | `scripts/calibrate_so101.py` | 标定 Leader 关节零位，生成 `configs/so101_leader_calibration.json` |
| | `scripts/sim_helpers.py` / `scripts/isaac_runtime.py` | 公共底座：CLI 必填校验、相机裁剪、30Hz 渲染换算、`RateLimiter` |
| | `scripts/teleop.py` | 纯遥操作入口（调物理手感，不写盘） |
| | `scripts/record_hdf5.py` | 正式录制：内存暂存防卡顿、`(o_t, a_t)` 因果录制、存全物体 6D 位姿 |
| | `scripts/view_hdf5_web.py` | 网页可视化回放 HDF5，质检与挑废片 |
| **③ 格式转换** | `scripts/convert_hdf5_to_lerobot.py` | HDF5 → `LeRobotDataset v3`（30 FPS MP4 + Parquet，仅留 `front+wrist`） |
| **④ 云端推理** | `scripts/remote_infer/serve_lerobot_policy.py` | 云端 4090 gRPC 服务端：自动解析权重契约 + 统一预处理 + 动作块推理 |
| | `scripts/remote_infer/verify_infer_parity.py` | 离线推理 vs 服务端推理的零误差门禁验证脚本 |
| **⑤ 本地客户端** | `scripts/policy/async_client.py` + `transport/` | 抽离出的轻量 gRPC 异步客户端与本地 30Hz 动作队列（解耦 LeRobot 依赖） |
| | `scripts/run_policy_client.py` | 本机闭环总入口：SSH 隧道、`B/R/N` 控制、发观测、取动作限幅执行 |

---

## 二、远程服务器推理（标准流程）

### 关键路径与配置文件速查

| 用途 | 路径 | 说明 |
| :--- | :--- | :--- |
| **云端可选权重目录（查 `--id`）** | `/root/gpufree-data/remote_infer_ckpt/` | 云端 `ls -1` 查看全部可用 `--id`；`serve_lerobot_policy.py` 启动时也会逐行打印 |
| **远程 SSH 密码与连接配置（本机）** | `configs/remote_policy_server_config.py` | 私有文件已 `.gitignore`（模板见 `remote_policy_server_config.example.py`），重建实例时改 `host / port / password` |
| **Leader 机械臂标定文件（本机）** | `configs/so101_leader_calibration.json` | 真实 SO101 Leader 遥操与录制自动读取的 6 关节标定 |
| **云端预训练离线缓存** | `/root/gpufree-data/hf_cache` | 预存 `smolvla_base` / `SmolVLM2`，由云端 `/root/.bashrc` 导出环境变量 |
| **云端训练输出与离线 WandB** | `/root/gpufree-data/outputs/<job_name>/` | `checkpoints/` 存权重，`wandb/offline-run-*` 存离线训练曲线日志 |

### 1. 云端启动 Policy Server（Python 3.12 `lerobot05` 环境）

服务端默认自动扫描 `/root/gpufree-data/remote_infer_ckpt` 下的权重目录，并从权重内的 `config.json` / `train_config.json` 自动解析策略类型、chunk 长度与相机映射：

```bash
# 方式 1：按客户端传入的 --id 自动查找权重（推荐）
/root/gpufree-data/lerobot05/bin/python \
  /root/gpufree-data/lwh_robot_learning/scripts/remote_infer/serve_lerobot_policy.py

# 方式 2：服务端直接固定指定权重路径（忽略客户端 --id）
/root/gpufree-data/lerobot05/bin/python \
  /root/gpufree-data/lwh_robot_learning/scripts/remote_infer/serve_lerobot_policy.py \
  --policy_path /root/gpufree-data/remote_infer_ckpt/smolvla_orange_red_bowl_20k
```

看到 `[策略服务端] 已启动` 后保持终端运行。

### 2. 本机配置远程连接

远程连接信息保存在本机私有文件 `configs/remote_policy_server_config.py`（已加入 `.gitignore`，不会推送到远端仓库；模板见 `configs/remote_policy_server_config.example.py`）。服务器实例重建时更新其中的 `host`、`port`、`password` 即可。

### 3. 本机启动 IsaacLab 推理客户端（Python 3.10 `isaac` 环境）

`--task`、`--id`（或 `--policy_path`）、`--prompt` 均为**显式必填参数**（漏填会自动打印可选列表与示例）；`--policy_type`、`--actions_per_chunk`、`--rename_map` 留空即可由服务端自动解析：

```bash
conda activate isaac
cd ~/lwh_code/learn_vla

python3 scripts/run_policy_client.py \
  --task fruits \
  --id smolvla_orange_red_bowl_20k \
  --prompt "Pick up the orange and place it in the red bowl."
```

出现 `[策略客户端] 已就绪，等待按 B 开始` 后操作 Isaac Sim 窗口：

```text
B：发送当前观测，收到首个 action chunk 后开始执行策略
R：停止当前策略并重置场景，标记为失败
N：停止当前策略并重置场景，标记为成功
Ctrl+C：退出客户端，同时自动关闭其创建的 SSH 隧道
```

R/N 后不会自动继续推理，需要再次按 B。运行期间仅控制 IsaacLab 仿真机器人，不连接真实 follower。

---

## 三、运行流程与数据契约

`serve_lerobot_policy.py` 运行在云端 LeRobot Python 3.12 环境中，负责加载 checkpoint 并执行模型推理。客户端首次握手时发送权重 ID 与观测特征契约，服务端自动读取 checkpoint 的 `config.json` / `train_config.json`，并通过统一入口 `prepare_policy_observation()` 保证训练与推理预处理 100% 一致（保原分辨率、按 `SO101_JOINT_NAMES` 顺序、绝不伪造 `empty_cameras`）。

`run_policy_client.py` 运行在本机 IsaacLab Python 3.10 环境中，负责：

1. 创建指定任务（如 `fruits`：`120 Hz` 物理、`decimation=2` 即 `60 Hz` 控制、`30 Hz` 相机渲染）并校验 A8 关节顺序。
2. 读取 6D 关节状态、`front + wrist` 两路原始 RGB 图像及英文 `task` 指令。
3. 通过轻量 gRPC 异步发送观测给云端 PolicyServer（`overview` 仅用于本地观察，不发送给模型）。
4. 异步接收动作块并写入本地队列，以 `30 Hz` 取出并经 `clamp_action` 限幅驱动仿真机械臂。

策略推理与动作执行完全解耦：云端计算下一段动作块时，本机持续消费本地队列已有动作，不阻塞仿真主循环。

---

## 四、服务端参数（`serve_lerobot_policy.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | 服务监听地址。远程服务器保持回环地址，配合客户端 SSH 隧道访问，切勿裸露公网。 |
| `--port` | `8080` | gRPC 服务端口，需与客户端 `--ssh_remote_port` 一致。 |
| `--fps` | `30` | action chunk 的时间基准，与数据集及策略执行频率保持一致。 |
| `--ckpt_dir` | `/root/gpufree-data/remote_infer_ckpt`（云端）或 `scripts/remote_infer/checkpoints/`（本机） | 服务端按客户端 `--id` 查找权重的目录。 |
| `--policy_path` | 未设置 | 可选；服务端直接固定使用该路径的 checkpoint，设置后忽略客户端 `--id`。 |
| `--inference_latency` | `0` | 可选最小推理周期（秒）；正常保持 `0`，由真实推理耗时决定。 |
| `--obs_queue_timeout` | `2` | 服务端等待新 observation 的超时时间（秒）。 |

---

## 五、客户端参数（`run_policy_client.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--task` | **必填** | 任务别名或完整 Gym ID（如 `fruits`、`table`）。 |
| `--id` | **与 `--policy_path` 二选一必填** | 简短模型 ID，服务端自动在 `--ckpt_dir` 下匹配权重。 |
| `--policy_path` | 未设置 | 可选；显式指定服务端上的 checkpoint 路径，设置后覆盖 `--id`。 |
| `--prompt` | **必填** | 英文任务指令（需与训练一致，如 `"Pick up the orange and place it in the red bowl."`）。 |
| `--policy_type` | 自动解析 | 可选覆盖；留空时由服务端从 `config.json` 自动读取并强校验。 |
| `--actions_per_chunk` | 自动解析 | 可选覆盖；留空时由服务端从权重 `n_action_steps` / `chunk_size` 自动读取。 |
| `--rename_map` | 自动解析 | 可选覆盖；JSON 格式相机键映射，留空时由服务端从 `train_config.json` / `config.json` 自动匹配。 |
| `--policy_device` | `cuda` | 服务端加载模型的设备（云端 4090 保持 `cuda`）。 |
| `--chunk_size_threshold` | `0.65` | 本地动作队列余量低于该比例时异步预取下一动作块。 |
| `--aggregate_fn_name` | `weighted_average` | 融合新旧动作块重叠 timestep 的聚合函数。 |
| `--policy_hz` | `30` | 本地动作队列消费频率，应与录制/训练 FPS 一致。 |
| `--camera_mode` | `dual` | `dual` 仅启用 `front+wrist`；`triple` 额外保留 `overview` 供窗口观察（不发给模型）。 |
| `--render_interval` | `2` | 控制步维度的渲染间隔（经 `decimation` 自动换算，确保 `table` 与 `fruits` 均为 `30 Hz` 渲染）。 |
| `--no_dr` | 关闭 | 关闭全部 reset 随机化（含水果位姿与 5 项 Sim2Real DR，每次重置为完全固定的默认场景）。 |
| `--max_action_delta` | `0.05` | 单次策略动作允许的最大关节角增量（rad）；设为 `0` 关闭限幅。 |
| `--remote_config` | `configs/remote_policy_server_config.py` | 远程服务器 SSH 与默认配置路径。 |
| `--ssh_host` / `--ssh_port` / `--ssh_user` | 读自 `remote_config` | 可在命令行临时覆盖远程 SSH 连接参数。 |
| `--timeout_s` | `5` | gRPC 请求超时时间（秒）；远程网络偏慢时可适当调大。 |
| `--max_steps` | `0` | 最大仿真步数；`0` 表示持续运行直至退出。 |

---

## 六、推荐默认配置与一致性校验

### 1. 推荐运行口径
录制、转换、训练与推理统一对齐 **`30 FPS`**，默认推荐：

```text
policy_hz=30
chunk_size_threshold=0.65
aggregate_fn_name=weighted_average
render_interval=2          # fruits (120Hz/decimation=2) 自动换算为 4 物理步 = 30Hz 渲染
max_action_delta=0.05
```

`--policy_type`、`--actions_per_chunk`、`--rename_map` 无需手填，交给服务端直接从 checkpoint 自动解析，避免手工参数与训练权重漂移。

### 2. 云端训练-推理零误差门禁（部署前建议跑一次）

```bash
/root/gpufree-data/lerobot05/bin/python \
  /root/gpufree-data/lwh_robot_learning/scripts/remote_infer/verify_infer_parity.py \
  --ckpt /root/gpufree-data/remote_infer_ckpt/smolvla_orange_red_bowl_20k \
  --dataset_root /root/gpufree-data/lwh_lerobot_data/so101_fruits_orange_red_bowl_1204_22eps
```
