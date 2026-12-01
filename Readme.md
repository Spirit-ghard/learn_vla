# 使用方式

## 远程服务器推理（推荐）

终端一在远程服务器上启动 Policy Server（默认自动扫描 `/root/gpufree-data/remote_infer_ckpt` 下的权重目录，也可用 `--policy_path` 直接固定指定某个权重）：

```bash
# 方式 1：按客户端传入的 --id 自动在 remote_infer_ckpt 下查找（推荐）
/root/gpufree-data/lerobot05/bin/python \
  /root/gpufree-data/lwh_robot_learning/scripts/remote_infer/serve_lerobot_policy.py

# 方式 2：服务端直接固定指定权重路径（忽略客户端 --id）
/root/gpufree-data/lerobot05/bin/python \
  /root/gpufree-data/lwh_robot_learning/scripts/remote_infer/serve_lerobot_policy.py \
  --policy_path /root/gpufree-data/remote_infer_ckpt/act_so101_table_30k
```

看到 `[策略服务端] 已启动` 后保持终端运行。

远程连接配置保存在本机文件：

```text
configs/remote_policy_server_config.py
```

服务器实例变化时直接修改其中的 `host`、`port` 和 `password`，并可通过 `policy_id` 设置默认模型 ID。配置文件权限会自动设为 `600`，并已加入 `.gitignore`，不会推送到远端仓库。

终端二在本机启动 Isaac Sim。客户端只需传简短 `--id`（不填则使用配置里的默认 `policy_id`），并自动建立和回收 SSH 隧道：

```bash
conda activate isaac
cd /home/a/lwh_code/lwh_robot_learning

python3 scripts/run_policy_client.py --id act_so101_table_30k
```

出现 `[策略客户端] 已就绪，等待按 B 开始` 后操作 Isaac Sim 窗口：

```text
B：发送当前观测，收到首个 action chunk 后开始执行策略
R：停止当前策略并重置场景，标记为失败
N：停止当前策略并重置场景，标记为成功
Ctrl+C：退出客户端，同时关闭其创建的 SSH 隧道
```

R/N 后不会自动继续推理，需要再次按 B。`--policy_path` 是服务器上的路径。运行期间只
控制 IsaacLab 仿真机器人，不访问真实 follower。

## 本机推理

终端一启动 LeRobot 异步策略服务端：

```bash
conda activate lerobot05
cd /home/a/lwh_code/lwh_robot_learning

python3 scripts/remote_infer/serve_lerobot_policy.py \
  --host 127.0.0.1 \
  --port 8080 \
  --fps 30
```

终端二启动 IsaacLab 仿真客户端：

```bash
conda activate isaac
cd /home/a/lwh_code/lwh_robot_learning

python3 scripts/run_policy_client.py \
  --local_policy_server \
  --task Lwh-SO101-Table-v0 \
  --server_address 127.0.0.1:8080 \
  --policy_path checkpoints/act_so101_table_030000 \
  --policy_type act \
  --policy_device cpu \
  --actions_per_chunk 30 \
  --chunk_size_threshold 0.5
```

上面的本机命令默认使用 CPU 推理，避免 Isaac Sim 和 ACT 争用 6GB 显存。确认显存充足时可改为：

```bash
--policy_device cuda
```

## 运行流程

`serve_lerobot_policy.py` 运行在 LeRobot Python 3.12 环境中，负责加载 checkpoint
并执行模型推理。服务端启动时不会立即加载模型，IsaacLab 客户端连接后会通过首次
握手把策略类型、checkpoint 路径、推理设备和 action chunk 大小发送给服务端。

`run_policy_client.py` 运行在 Isaac Python 3.10 环境中，负责：

1. 创建 `Lwh-SO101-Table-v0` 仿真环境。
2. 读取 6D 关节状态和 `front+wrist` 两路相机图像。
3. 将 observation 发送给 LeRobot PolicyServer。
4. 异步接收一段 action chunk 并放入本地队列。
5. 以 30 Hz 从队列取动作，同时保持 IsaacLab 物理环境持续 step。

策略推理和动作执行相互解耦。PolicyServer 计算下一段动作时，IsaacLab 会继续执行
本地队列中已有的动作，不会像旧同步实现一样等待每一次模型推理。客户端完成连接和
模型加载后停在等待状态，只有按 B 才发送观测并开始执行动作。

## 服务端参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 服务监听地址。本机使用保持不变；远程服务器推荐使用回环地址 + SSH 隧道。 |
| `--port` | `8080` | gRPC 服务端口，必须与客户端转发端口一致。 |
| `--fps` | `30` | action chunk 的时间基准，应与数据集和策略执行频率一致。 |
| `--ckpt_dir` | `/root/gpufree-data/remote_infer_ckpt`（云端）或 `checkpoints/`（本机） | 服务端按客户端 `--id` 查找权重的目录。 |
| `--policy_path` | 未设置 | 可选；服务端直接固定使用该路径的 checkpoint，设置后忽略客户端 `--id`。 |
| `--inference_latency` | `0` | 强制设置的最小推理周期。正常使用保持 `0`，由真实推理耗时决定。 |
| `--obs_queue_timeout` | `2` | 服务端等待新 observation 的超时时间，单位为秒。 |

客户端可通过 `--id <模型ID>` 让服务端在 `--ckpt_dir` 下自动匹配权重并读取 `config.json` 中的策略类型；也可以在服务端启动时直接传 `--policy_path` 固定权重。

## 客户端参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--task` | `Lwh-SO101-Table-v0` | 要运行的 IsaacLab Gym task id。 |
| `--remote_config` | `configs/remote_policy_server_config.py` | 远程服务器、密码和 checkpoint 配置文件。 |
| `--local_policy_server` | 关闭 | 忽略远程配置，直接连接 `--server_address`。 |
| `--server_address` | `127.0.0.1:8080` | PolicyServer 地址，格式必须是 `HOST:PORT`，不能填写 `http://`。 |
| `--ssh_host` | 未设置 | SSH 服务器 IP；设置后由客户端自动建立隧道，并忽略 `--server_address`。 |
| `--ssh_port` | `22` | SSH 映射端口；云平台重建实例后通常只需修改这一项。 |
| `--ssh_user` | `root` | SSH 登录用户。 |
| `--ssh_local_port` | `18080` | 客户端内部使用的本地转发端口；被占用时可换一个。 |
| `--ssh_remote_port` | `8080` | 服务器回环地址上的 PolicyServer 端口。 |
| `--id` | `act_so101_table_30k` | 简短模型 ID，服务端会在 `--ckpt_dir`（云端默认 `remote_infer_ckpt`）中查找对应权重；无需在本机填写云端绝对路径。 |
| `--policy_path` | 未设置 | 可选；显式指定 checkpoint 路径，设置后覆盖 `--id`。 |
| `--policy_type` | `act` | LeRobot 策略类型，当前 checkpoint 使用 ACT。 |
| `--policy_device` | `cuda` | PolicyServer 加载模型的设备。使用服务器 GPU 时保持 `cuda`；本机显存不足时改为 `cpu`。 |
| `--actions_per_chunk` | `60` | 每次推理返回的动作数量，即当前配置下约 2 秒动作。 |
| `--chunk_size_threshold` | `0.65` | action queue 剩余比例低于该值时预取下一段。 |
| `--aggregate_fn_name` | `weighted_average` | 融合新旧 action chunk 中相同 timestep 的动作。默认更偏向新动作。 |
| `--policy_hz` | `30` | 本地 action queue 的消费频率，应与训练数据 FPS 保持一致。 |
| `--camera_mode` | `dual` | `dual` 使用 front+wrist；`triple` 额外保留 overview 供观察，但 overview 不发送给模型。 |
| `--render_interval` | `2` | 60 Hz physics 下每两步更新一次渲染和相机，即约 30 Hz。 |
| `--max_action_delta` | `0.05` | 每次策略动作允许的最大关节目标变化，单位为 rad；设为 `0` 可关闭限制。 |
| `--timeout_s` | `5` | gRPC 请求超时时间，单位为秒。远程网络较慢时可适当增大。 |
| `--max_steps` | `0` | 最大仿真步数。`0` 表示持续运行，直到关闭窗口或按 `Ctrl+C`。 |

## 推荐配置

当前数据集和 ACT checkpoint 使用 `30 FPS`，推荐先保持：

```text
policy_hz=30
actions_per_chunk=60
chunk_size_threshold=0.65
aggregate_fn_name=weighted_average
render_interval=2
```

这套远程配置表示客户端每秒执行 30 个策略动作，每次推理生成约 2 秒动作，并在队列
剩余约 1.3 秒时发送最新 observation。观测上传和 action 接收都不阻塞 IsaacLab 主循环，
同一时刻最多保留一条在途观测。

## 远程服务器

远程部署时，PolicyServer 放在服务器，IsaacLab 和相机 observation 留在本机。
客户端通过 SSH 本地端口转发访问服务器回环地址。隧道由 `run_policy_client.py` 自动
创建和回收，不要把使用 pickle 序列化的 gRPC 服务直接暴露到公网。

远程模式需要修改的内容都在 `configs/remote_policy_server_config.py`：

```text
host        服务器 IP
port        云平台当前映射的 SSH 端口
password    SSH 密码
policy_id   默认请求的模型 ID（对应云端 remote_infer_ckpt/<policy_id>）
```

无论本机还是远程模式，客户端只发送：

```text
observation.state
observation.images.front
observation.images.wrist
```

`overview` 只用于 Isaac Sim 窗口观察，不参与训练或策略推理。本流程只控制 IsaacLab
中的仿真 SO101，不会连接或控制真实 follower。

---

## 显存与性能优化 Trick（适配 6 GB 笔记本显卡）

在 6 GB 显存（如 RTX 3060 Laptop）上同时开多路 RTX 相机运行 IsaacLab 极易触发显存告警或掉帧。项目内已集成以下无损优化（不影响画质、相机视角与物理精度）：

### 1. 按 `num_envs` 分档动态对齐 PhysX GPU 缓冲池（直省 ~1.5–1.8 GiB）
- **原因**：IsaacLab 的默认 `PhysxCfg` 按**数千个并行 RL 环境**一次性预分配超大 GPU 碰撞/接触缓冲（例如 `gpu_found_lost_aggregate_pairs_capacity = 2**25`、`gpu_max_rigid_contact_count = 2**23`、`gpu_heap_capacity = 2**26`）。在单环境（`num_envs = 1`）采数据或策略推理时，99.9% 的预留空间全程为空，却白白吃掉约 **1.8 GiB 显存**。
- **实现**：封装在 [physx_utils.py](source/lwh_isaaclab_tasks/lwh_isaaclab_tasks/tasks/physx_utils.py)，并在任务配置 `__post_init__` 与 `sim_helpers.configure_sim_env_cfg()` 中自动按实际 `num_envs` 分档生效：
  - `tiny(1-4)`：接触/碰撞对缩至 `2**17` / `2**16`，堆栈 `4 MiB`（相对单桌面几百个接触点仍有百倍余量）；
  - `small(5-16)` / `medium(17-64)`：按云端小/中批量无头并行仿真逐档放大，兼顾显存与防溢出；
  - `large(65+)`：自动恢复 IsaacLab 原默认大缓冲量级，不影响大规模并行 RL。
- **RTX 3060 6GB 实测对比（`triple` 三路 640×480 相机全开，无头模式）**：
  - 优化前：Isaac 进程 **`4088 MiB`**（加上桌面/IDE 总占用逼近 `5.6~5.9 / 6.1 GiB`）
  - 优化后：Isaac 进程 **`2168~2598 MiB`**（**立省 ~1.5–1.8 GiB**，步进速度从 `35.7 FPS` 提升至 `37.5 FPS`，全程零 PhysX 缓冲溢出告警）

### 2. 低显存 5 项 Reset 域随机化（DR）
- 封装在 [dr_utils.py](source/lwh_isaaclab_tasks/lwh_isaaclab_tasks/tasks/dr_utils.py)，仅在 episode `reset` 时修改已有 USD / PhysX 标量属性（`DomeLight` + 单盏 `DistantLight`、哑光中深灰桌面无贴图调色、相机局部 Transform 微扰、材质亮度/粗糙度微扰、刚体质量与摩擦），**不在 60 Hz `step()` 中做重操作，不动态创建/删除 Prim，不加载 4K HDRI/贴图**。
- 首次读取基准值并缓存，避免多次 `reset` 累积漂移；可通过 `--no_dr` 一键关闭做消融对照。

### 3. 渲染间隔与相机通道裁剪
- 遥操作、录制与推理默认 `render_interval = 2`（60 Hz 物理步进、30 Hz 相机渲染，与 30 FPS 数据集和策略频率一致）。
- 训练与推理仅使用 `front + wrist`；录制时若显存或帧率吃紧，可从 `--camera_mode triple` 切回 `--camera_mode dual`（省去 `overview` 传感器渲染，约再省 ~100 MiB 且步进帧率提升约 20%）。
