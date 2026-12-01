# GPU 图片擦除与在线视觉预处理

输入 RGB 图片和任务 prompt，保留任务对象，擦除无关物体及其阴影。云端百炼负责理解与定位，本地 GPU 负责分割、背景补全和视频跟踪。

**全部运行逻辑集中在 `paint.py`。** 按文件里的编号分区顺序阅读即可：配置 → 理解/分割 → 阴影/mask → 背景/合成 → 首帧编排 → 在线会话 → CLI。[WORKFLOW.md](WORKFLOW.md) 用贯穿案例解释每一步为什么做，并给出对应代码、数字推演和中间结果图。

## 仓库结构

```text
paint.py                 全部算法、Python 接口和命令行
run.sh                   环境设置与启动
requirements.txt         Python 依赖
api_config.local.json    本机私有 API 配置
input.png                示例图片
models/                  SAM2 和 LaMa 必要权重
.deps/                   本机 Python 依赖
.gpu-runtime/lib/        本机 GPU 运行库
docs/assets/workflow/    Workflow 配图、视频和原始证据
results/cache/           保留的一份最新验证缓存
results/output.png       与该缓存对应的首帧结果
```

项目文档只保留本文件和 `WORKFLOW.md`。旧模块、旧本地 Qwen 权重、历史测试目录已清理；Workflow 素材独立保存，不依赖历史结果目录。

## 1. 单图运行

本机依赖、权重和 API 配置已准备好：

```bash
cd /home/sdcdk/lwh_code/paint_study
./run.sh --image input.png \
  --prompt "抓取红苹果和柠檬，保留它们，移除其他水果及其阴影" \
  --output results/output.png
```

默认 CUDA 设备为 `cuda:0`。完整阶段结果保存在 `<输出目录>/runs/<时间戳>/`；可用 `--stages-dir` 指定新的或空的目录。输入和最终输出必须位于阶段目录之外，输出不能覆盖输入。

## 2. 视频/图片序列：首帧准备，后续复用

```bash
# observation.mp4 替换成真实视频路径；输出目录需为新的或空的。
./run.sh online --video observation.mp4 \
  --prompt "我要抓取橙子" --output-dir results/episode_001

# 或按文件名顺序读取相机图片；建议 000000.png、000001.png……
./run.sh online --frames-dir camera_frames \
  --prompt "我要抓取橙子" --output-dir results/episode_002

# 相同场景恢复已有缓存，跳过 VLM、LaMa 和完整阴影估计。
./run.sh online --video observation.mp4 \
  --cache results/cache --output-dir results/replay_001
```

`results/cache` 对应示例图中的红苹果和柠檬，不能用于另一张桌面或另一个任务。新场景先重新初始化，随后复用该场景自己的 `<输出目录>/cache/`。

常用参数：`--max-frames 100` 限制输入帧数；`--save-every 5` 每 5 帧保存快照；`--save-every 0` 不保存逐帧快照。`--precision auto` 默认在支持的 GPU 上使用 BF16 视频跟踪，也可选 `float32` 或 `bfloat16`。首帧算法精度不受该参数影响。

```bash
./run.sh --help
./run.sh online --help
```

## 3. 接入相机与 VLA

输入输出都是原尺寸 RGB `uint8` 的 H×W×3 数组；OpenCV 的 BGR 图需先转 RGB。下面的相机变量由你的采集代码提供。

```python
from paint import VisualPreprocessor, process

# 单张 RGB 数组，默认只返回结果，不写文件。
result = process(rgb, "我要抓取橙子")

# 连续帧：在同一个实例中初始化一次，按采集顺序处理。
with VisualPreprocessor() as visual:
    visual.initialize(first_rgb, prompt, cache_dir="results/my_scene_cache")
    for current_rgb, capture_seconds in camera_frames:
        clean_rgb = visual.process_frame(current_rgb, timestamp=capture_seconds)
        # 将 clean_rgb、对应时刻的机器人 state 和 prompt 交给 VLA。
```

初始化结束后先采集最新帧。`process_frame()` 无 API 请求、无背景重建、无文件写出。可选 `protect_mask=` 接收外部当前机器人 bool mask。`load_cache()` 可以恢复磁盘缓存；`invalidate()` 标记场景失效，之后需重新初始化。

当前在线假设是固定相机、静态干扰物和相对稳定光照。保留目标由视频模型跟踪，可以移动；杂物换位置或相机移动需要重新准备。变化保护不是通用机器人识别，移动目标的阴影在旧擦除区中可能被裁掉。本项目只输出视觉观测，不实现 VLA 或动作块调度。

历史样例在 1272×1591、两个保留对象、RTX 5060 Laptop 上，在线 p50 约 151 ms、p95 约 154 ms，不含 VLA、解码和保存；不是实拍机器人性能保证。合并前后首帧及连续 10 帧输出已逐像素对照一致。图示、测量口径和失败案例均保留在 Workflow。

## 4. 配置与迁移

`api_config.local.json` 包含 `api_key`、`model`、`base_url`；默认视觉模型 `qwen3.5-35b-a3b`。密钥也可通过 `DASHSCOPE_API_KEY` 提供；模型和地址支持环境变量 `DASHSCOPE_MODEL` / `DASHSCOPE_BASE_URL` 及命令行 `--model` / `--base-url` 覆盖，优先级见 Workflow。私有配置与运行结果已忽略提交。

迁移时，调整 `run.sh` 中 Python 解释器路径，安装适配显卡的 CUDA PyTorch，再安装项目依赖。本机路径如下：

```bash
/home/sdcdk/miniconda3/envs/robot_spatial/bin/python -m pip install --target .deps -r requirements.txt
```

缺失模型时恢复：

```bash
PYTHONPATH=.deps /home/sdcdk/miniconda3/envs/robot_spatial/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("facebook/sam2.1-hiera-tiny",
                  revision="de431c4043854a71d8101e17995dfe596bf101a5",
                  local_dir="models/sam2.1-tiny",
                  allow_patterns=["*.json", "*.safetensors"])
PY
curl -L --fail -o models/big-lama.pt \
  https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
```

`.deps`、`.gpu-runtime` 和这两个权重目录是当前机器能运行的依赖，已保留。没有保留本地 VLM 或额外测试脚本。
