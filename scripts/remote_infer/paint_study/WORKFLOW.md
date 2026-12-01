# 项目完整 Workflow：从图片与任务指令，到首帧擦除，再到在线视觉观测

这份文档沿着“保住红苹果、擦掉橙子”的故事，把问题、设计理由、代码、数字算例和结果图连起来，再扩展到六水果实图和在线会话。更新日期：2026-11-27。

## 0. 先建立整体地图

```mermaid
flowchart TB
    subgraph INIT[首帧：慢处理，只在初始化时执行]
        I[图片 + prompt] --> R[读取原尺寸 RGB]
        R --> V[上传缩略图给 VLM<br/>盘点物体、定位、决定 keep]
        V --> S[SAM2 图像分割<br/>框变成物体像素掩码]
        S --> H[桌面亮度分析<br/>估计阴影及归属]
        H --> M[任务掩码<br/>all_objects / keep / erase]
        M --> L[LaMa 生成空桌候选]
        L --> B[桌面颜色约束<br/>得到最终背景]
        B --> P[paint 合成首帧结果]
        M --> P
    end
    P --> O[单图模式到此完成]
    B --> C[在线模式缓存首帧产品]
    M --> C
    S --> C
    C --> T[初始化常驻 SAM2 视频跟踪]
    subgraph LIVE[后续每帧：快速路径]
        F[当前相机 RGB 帧] --> T
        F --> G[变化保护<br/>筛选新前景]
        T --> K[当前保护区域]
        G --> K
        K --> Q[当前帧 + 缓存背景合成]
        F --> Q
        C --> Q
        Q --> A[当前干净 RGB<br/>交给 VLA 的图像输入]
    end
```

### 0.1 本项目到底负责什么

| 问题 | 当前实现 |
|---|---|
| 用户提供什么 | 单张图片或连续 RGB 帧，加一条任务 prompt；API 配置与模型属于运行环境 |
| 谁决定保留什么 | 云端百炼 VLM；本地没有用关键词表代替视觉理解 |
| 谁给出像素轮廓 | 首帧用图像 SAM2；后续用常驻 SAM2 视频模型更新保留对象 |
| 谁识别阴影 | 首帧本地桌面明暗启发式；没有额外的阴影神经网络 |
| 谁生成桌面 | 首帧本地 CUDA LaMa，再以原图可见桌面约束颜色 |
| 最终输出什么 | 与当前输入同尺寸的 RGB uint8 图像；可选保存阶段文件 |
| 是否控制机械臂 | 否。本项目不输出动作，不实现 VLA、50 步动作块或 RTC 调度 |
| 当前在线条件 | 固定相机、静态干扰物、相对稳定照明；保留目标允许移动 |

**单图和首帧会跑完整链路；后续帧不会重新调用 VLM、完整阴影拟合或 LaMa。** 在线复用的是背景与静态擦除范围，不是重复使用第一张最终图片。

### 0.2 本文示例和证据怎么对应

首帧实图采用同一次实际运行：`抓取红苹果和柠檬，保留它们，移除其他水果及其阴影`。原图宽 1272、高 1591，检测到 6 个物体，保留 2 个。

为看清数学，第 6～7 节另用简化桌面：红苹果保留、橙子擦除，右下方有投影，远处有深色木结。本体 mask 由已知几何图形提供，用来单独验证阴影与保护区逻辑，不经过 VLM/SAM2。其他几何、缩放和 RGB 单像素算例也会标为教学示意；它们不代表真实识别准确率。

后面的在线例子来自已保存的**合成移动序列**，不是实拍相机数据。案例切换处会明确说明。它验证代码的数据流与部分运动条件，不代表真实机器人泛化能力。

图片与 JSON 已复制到 `docs/assets/workflow/`，不再依赖清理后可能消失的 `results/` 目录。代码块通过脚本从当前源码提取；“原样摘录”可能只截取函数的一段，依赖原文件上下文，不能一律当独立脚本运行。文中的“调用示例”才是接口用法。

阅读顺序：**1～3 启动与数据 → 4～10 完成首帧 → 11～15 完成在线帧 → 16～19 运行、计时、边界和排错。**

### 0.3 沿着一个问题读完算法

始终追问：**怎样去掉橙子等杂物，又不伤到需要抓取的红苹果？** VLM 先判断任务相关性，SAM2 再把框变成轮廓；阴影算法找暗区、排除远处木结并判断归属；保护区清理防止苹果影子误盖橙子；LaMa 与桌面外观场生成背景；最终按 mask 合成。在线阶段继续追问：苹果移动后，怎样保护它现在的位置？

下面按“遇到的问题 → 为什么这样设计 → 实际代码 → 数字推演 → 结果图 → 下一步用途”展开。每个阈值都要结合坐标系和场景假设理解。

## 1. 从一份代码进入，按处理顺序阅读

**先想一个问题：为什么直接运行 Python 和 run.sh 可能表现不同？**

Python 要找到 .deps，CUDA 要找到本地运行库，所以脚本先设路径再启动。online 只是运行模式，不是每帧另开进程。后续必须复用同一个 VisualPreprocessor 实例，才能复用视频记忆。


**输入：** 图片路径和 prompt，或者视频/图片序列路径和 prompt。

```bash
# 单图：完整运行一次，默认保存阶段结果。
./run.sh --image input.png   --prompt "抓取红苹果和柠檬，保留它们，移除其他水果及其阴影"   --output results/output.png

# 两阶段：替换成实际视频路径，首帧准备，后续复用。
./run.sh online --video observation.mp4   --prompt "抓取红苹果和柠檬，保留它们，移除其他水果及其阴影"   --output-dir results/episode_001
```

**对应操作：** 启动脚本只设置依赖、驱动库路径并运行 paint.py。统一 main() 根据是否带 online 首参数选择单图或在线模式。

实现位置：[run.sh · 启动脚本](run.sh#L1)，第 1～9 行原样摘录。

```bash
#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$project_dir/.gpu-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$project_dir/.deps:$project_dir${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=8
exec /home/sdcdk/miniconda3/envs/robot_spatial/bin/python "$project_dir/paint.py" "$@"
```

**这一步的结果：** Python 进入统一的 `paint.py`，由同一个命令行入口选择模式。此时尚未修改图像，也没有做分割。

| paint.py 内的分区 | 核心函数 / 类 | 输入 → 输出 |
|---|---|---|
| 1. 配置与校验 | api_config / check_image / check_mask | 配置与数组 → 合法输入 |
| 2. 场景理解与本体分割 | ground_scene / segment_objects | 图片和任务 → 实例框、keep、本体 mask |
| 3. 阴影与任务掩码 | estimate_shadows / build_task_masks | 本体 mask → 阴影、all_objects/keep/erase |
| 4. 背景与合成 | build_background / match_table_appearance / paint | 原图和 mask → 背景、RGB 输出 |
| 5. 首帧编排与归档 | prepare_scene / process / _save_stages | 图片和 prompt → 首帧产品及可选文件 |
| 6. 在线会话 | VisualPreprocessor / _StreamingTracker | 首帧缓存、当前帧 → 当前干净 RGB |
| 统一命令行 | main / _image_cli / _online_cli | 相同 run.sh 命令 → 对应处理模式 |

`run.sh` 不会切换调用者的工作目录；相对输入/输出路径按启动命令时的目录解释。权重和私有配置则锚定在项目目录。

**交给下一步：** 命令行参数和可用的 Python/CUDA 环境。

## 2. 读取原图，先统一数据格式

**先想一个问题：苹果在左下，保护区却贴到别处，会发生什么？**

方向、通道和尺寸是全流程共用的尺子。EXIF 没转正就可能让坐标错位；RGB=(200,40,30) 主要是红色，同一数组按 BGR 解释却主要是蓝色。这里先统一方向和 RGB，后面的函数不会自动猜测或补救上游约定不一致。


**为什么做：** 相机和文件可能带 EXIF 方向，图片格式也不同。后面的 mask 必须和同一张、同一方向的 RGB 对齐。

**输入：** `input.png` 或其他支持的图片文件。

实现位置：[paint.py · _image_cli](paint.py#L1132)，第 1132～1132 行原样摘录。

```python
image = np.array(ImageOps.exif_transpose(Image.open(args.image)).convert("RGB"))
```

**这一步的结果：** `image` 是形状为 `(1591, 1272, 3)` 的 RGB `uint8` 数组。后文所有“原图”都指这张完成方向校正和 RGB 转换的图；输入文件不被覆盖。

OpenCV 解码通常提供 BGR，机器人集成时要先转 RGB。所有后续在线帧需要保持相同分辨率和相机几何。

[查看本次实际原尺寸输入](docs/assets/workflow/first_frame/00_input.png)

![步骤 2 的结果：方向校正后的原尺寸 RGB](docs/assets/workflow/first_frame/00_input.png)

### 2.1 接下来会反复出现的几个数据类型

| 名称 | 类型 / 形状 | 意义 |
|---|---|---|
| `image / result / background` | RGB uint8，H×W×3 | 输入、输出和对齐后的背景 |
| `scene["objects"]` | 长度 N 的字典列表 | 每个实例的名称、归一化框和 keep |
| `objects` | bool，N×H×W | SAM2 输出的每个物体本体 |
| `shadow_masks` | bool，N×H×W | 阴影的原始估计，每个实例一个通道 |
| `workspace` | bool，H×W | VLM 给出的桌面矩形范围 |
| `all_objects / keep / erase` | bool，H×W | 背景生成排除区、保护区、擦除区 |

保存为二值 PNG 时，白色 255 表示 True，黑色 0 表示 False。算法使用 bool 数组，不从叠加预览 JPEG 反推 mask。

**交给下一步：** 原尺寸 RGB 和用户 prompt。

## 3. 配置 API，并单独制作云端缩略图

**先想一个问题：只为知道橙子大概在哪里，有必要上传每个原始像素吗？**

1272×1591 缩到 512×640，比例约 0.402。一颗原来宽 100 像素的水果变成约 40 像素，仍可用于粗定位；原来仅 10 像素的小目标却可能只剩 4 像素，识别会更困难。缩图是速度与细节的取舍。程序只缩上传副本，本地原图仍保留，不能把“画面范围完整”理解为“细节没有损失”。


### 3.1 API 配置结果

默认云端模型为 `qwen3.5-35b-a3b`，本地只加载 SAM2 与 LaMa。私有配置 `api_config.local.json` 的结构如下，密钥只展示占位符：

```json
{
  "api_key": "填写你的百炼 API Key",
  "model": "qwen3.5-35b-a3b",
  "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
}
```

| 配置 | 优先级 |
|---|---|
| 密钥 | `DASHSCOPE_API_KEY` → 本机 JSON |
| 模型 | `--model` → `DASHSCOPE_MODEL` → 本机 JSON → 默认值 |
| Base URL | `--base-url` → `DASHSCOPE_BASE_URL` → 本机 JSON → 默认值 |

`api_config()` 校验字段和地址，再把地址补成 `/chat/completions`。配置文件存在时，其 JSON 和字段类型仍必须合法。实际密钥不进入本文、阶段结果或缓存。

实现位置：[paint.py · api_config](paint.py#L82)，第 82～94 行原样摘录。

```python
key = (os.environ.get("DASHSCOPE_API_KEY") or settings.get("api_key", "")).strip()
if not key:
    raise ValueError("请在 api_config.local.json 填写 api_key，或设置 DASHSCOPE_API_KEY")
model = (model or os.environ.get("DASHSCOPE_MODEL") or settings.get("model") or DEFAULT_MODEL).strip()
base_url = (base_url or os.environ.get("DASHSCOPE_BASE_URL") or settings.get("base_url") or DEFAULT_BASE_URL).strip().rstrip("/")
url = urlsplit(base_url)
if (url.scheme not in ("http", "https") or not url.netloc or url.username or url.password
        or url.query or url.fragment):
    raise ValueError("DASHSCOPE_BASE_URL 必须是有效的兼容接口地址，不含账号、查询参数或片段")
if not model:
    raise ValueError("DASHSCOPE_MODEL must be nonempty")
endpoint = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
return key, model, endpoint
```

### 3.2 云端图片如何缩小

**为什么做：** VLM 只负责场景理解与粗定位，单独缩小上传图以减少输入开销；后面的分割和补全仍从原尺寸 RGB 开始。

实现位置：[paint.py · _image_data_url](paint.py#L100)，第 100～105 行原样摘录。

```python
def _image_data_url(image):
    picture = Image.fromarray(image)
    picture.thumbnail((640, 640), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
```

![左边是原图，右边是实际上传 JPEG 的显示预览；画面范围相同，像素数量不同。](docs/assets/workflow/figures/01_input_api.jpg)

**结果解读：** 左边是原图，右边是实际上传 JPEG 的显示预览；画面范围相同，像素数量不同。

**这一步的结果：** 实际发送图为 512×640 的 JPEG，质量参数 85，再编码为 Base64 Data URL。不是裁切局部，也没有提前擦除或分割内容。Base64 是传输编码；缩小和 JPEG 压缩才会损失细节。

缩放策略为 `min(1, 640/W, 640/H)`，保持比例，小图不放大。注意：SAM2 后续仍有自己的 1024×1024 输入变换，不能把所有阶段都理解为在 640 图上计算。

[实际发给 VLM 的 JPEG 字节对应图片](docs/assets/workflow/first_frame/01_api_input.jpg)

**交给下一步：** 缩略图 Data URL、固定指令和用户 prompt；原尺寸 RGB 仍在本地保留。

## 4. 一次 VLM 请求：盘点、定位、决定保留对象

**先想一个问题：只输出“保留红苹果”，怎么知道哪里该擦？**

只找到目标只能产生保护对象，无法定位橙子和其他杂物。所以模型必须盘点完整场景，再逐个给出 keep。名称、框和 keep 分别对应“是什么、在哪里、是否相关”；JSON 格式正确不保证这三个语义都正确。

归一化坐标也只是共享相对位置：x=500 在上传图和原图中都表示中点，恢复时乘各自尺寸；它没有提升原始定位精度。在宽 1272 的原图中，归一化值差 1 大约对应 1.272 像素。


### 4.1 模型实际被要求做什么

只找目标不足以知道该擦除什么。因此固定指令要求列出所有可见物体，再对每个实例决定 keep。下面是当前源码中的固定指令：

实现位置：[paint.py · GROUNDING_PROMPT](paint.py#L37)，第 37～41 行原样摘录。

```python
GROUNDING_PROMPT = """完整盘点桌面：逐一输出图中所有物体，包含目标和所有无关物体，不能只输出目标。任务只决定k，不得改变物体列表。
只输出JSON：{"o":[["名称",x1,y1,x2,y2,k]],"w":[0,0,1000,1000],"m":[]}。
o每行固定6项：简短名称、紧贴物体本体且不含阴影的归一化xyxy坐标(0~1000)、保留标记k。k只能为0或1：任务目标/目的地/必要夹爪障碍=1，无关物体=0。w是桌面矩形。m是任务要求但不存在的物体名称。不要解释。
任务：
"""
```

调用时追加用户 prompt。在线首帧还会追加“可见机器人本体、机械臂、夹爪也要列出并保留”的要求；没有机器人入镜时，不把它当缺失目标。

实现位置：[paint.py · ground_scene](paint.py#L212)，第 212～225 行原样摘录。

```python
def ground_scene(image, prompt, *, model=None, base_url=None, artifacts=None, preserve_robot=False):
    key, model, endpoint = api_config(model, base_url)
    image_url = _image_data_url(image)
    text = GROUNDING_PROMPT + prompt
    if preserve_robot:
        text += ("\n额外视觉保护：图中如果可见机器人本体、机械臂或夹爪，也必须逐一列出并设k=1。"
                 "机器人尚未入镜时，不要把它写入缺失目标m。")
    with requests.Session() as session:
        value = _ask(session, endpoint, key, model, image_url, text, 1024)
    scene = decode_scene(value)
    if artifacts is not None:
        artifacts["api_input_jpeg"] = base64.b64decode(image_url.split(",", 1)[1])
        artifacts["api_response"] = {key: value[key] for key in ("o", "w", "m")}
    return scene
```

### 4.2 请求参数和返回结果

`_ask()` 的请求体如下；这是真实模型推理，不是把中文和固定标签做字符串匹配。

实现位置：[paint.py · _ask](paint.py#L173)，第 173～181 行原样摘录。

```python
payload = {
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_url}},
        {"type": "text", "text": text}]}],
    "response_format": {"type": "json_object"},
    "enable_thinking": False, "stream": False,
    "temperature": 0, "max_tokens": max_tokens,
}
```

实现位置：[paint.py · _ask](paint.py#L183)，第 183～185 行原样摘录。

```python
response = session.post(endpoint, json=payload,
    headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    timeout=(10, 90), allow_redirects=False)
```

正常每个首帧一次请求；无自动重试和自动换模型。1024 是输出 token 上限，不表示每次生成满。读取超时 90 秒也不表示一次正常请求要等 90 秒。

**这一步的实际输出：**

```json
{
  "o": [
    ["红苹果", 72, 493, 310, 680, 1],
    ["柠檬", 554, 706, 850, 884, 1],
    ["青苹果", 168, 139, 436, 359, 0],
    ["橙子", 564, 128, 850, 368, 0],
    ["梨", 696, 424, 916, 641, 0],
    ["猕猴桃", 176, 742, 418, 905, 0]
  ],
  "w": [0, 0, 1000, 1000],
  "m": []
}
```

`o` 每一行是 `[名称,x1,y1,x2,y2,k]`。坐标归一化到 0～1000，`k=1` 保留、`k=0` 擦除；`w` 是桌面矩形，`m` 是缺失目标列表。例中只有红苹果、柠檬为 1，其他四个水果为 0。

`decode_scene()` 将紧凑字段展开，`parse_scene()` 再检查数量、名称、坐标、布尔 keep 和缺失目标：

实现位置：[paint.py · decode_scene](paint.py#L158)，第 158～169 行原样摘录。

```python
def decode_scene(value):
    """Expand the compact API response; the rest of the pipeline stays unchanged."""
    if not isinstance(value, dict) or not isinstance(value.get("o"), list):
        raise ValueError("VLM must return the complete object list o")
    objects = []
    for row in value["o"]:
        if (not isinstance(row, list) or len(row) != 6
                or type(row[5]) is not int or row[5] not in (0, 1)):
            raise ValueError("VLM object rows must contain name, four coordinates, and a 0/1 keep flag")
        objects.append({"label": row[0], "bbox": row[1:5], "keep": bool(row[5])})
    return parse_scene(json.dumps({"objects": objects, "workspace_bbox": value.get("w"),
                                   "missing_targets": value.get("m")}, ensure_ascii=False))
```

| 检查项 | 条件 / 后果 |
|---|---|
| 实例数 | 1～64；否则报错 |
| 名称 | 非空字符串 |
| 紧凑保留标记 | 必须是整数 0/1，不能是字符串或布尔冒充 |
| 框 | 四个有限数值，范围 0～1000，宽高为正 |
| 缺失目标 `m` | 非空则报错，不猜测一个对象继续处理 |
| API 返回 | 鉴权失败、限流、截断、无效 JSON 都终止 |

这些检查保证结构有效，不保证模型的对象语义、完整性和位置一定正确。

### 4.3 框怎样恢复到原图

实现位置：[paint.py · pixel_box](paint.py#L228)，第 228～233 行原样摘录。

```python
def pixel_box(box, shape):
    _check_box(box)
    h, w = shape[:2]
    a = np.asarray(box, dtype=float) * [w / 1000, h / 1000, w / 1000, h / 1000]
    return [int(np.floor(a[0])), int(np.floor(a[1])),
            min(w, int(np.ceil(a[2]))), min(h, int(np.ceil(a[3])))]
```

![绿框是保留实例，红框是待擦除实例，蓝框是工作区。框只描述大致位置，还不是轮廓。](docs/assets/workflow/figures/02_detections.jpg)

**结果解读：** 绿框是保留实例，红框是待擦除实例，蓝框是工作区。框只描述大致位置，还不是轮廓。

例如本例红苹果 `[72,493,310,680]` 恢复成原图 `[91,784,395,1082]`：x 乘原图宽/1000，y 乘原图高/1000，左上向下取整、右下向上取整。

**交给下一步：** `scene`，其中包含全部 6 个物体的框与 keep。实例编号、中文标签和原图像素框见下面的实际记录。

[展开后的 scene.json](docs/assets/workflow/first_frame/scene.json)

## 5. SAM2 把矩形框变成物体轮廓

**先想一个问题：框已经有了，为什么还要分割？**

圆形水果的外接矩形四角是桌面。下面用一个 100×100 的框精确数像素，说明直接擦框会多处理多少区域；这是几何示意，不是 SAM2 准确率测试。

![框内 10000 像素，本体 7860 像素，额外桌面 2140 像素。](docs/assets/workflow/explain/06_bbox_vs_mask.png)

**怎么看：** 框内 10000 像素，本体 7860 像素，额外桌面 2140 像素。


SAM2 把框当提示，从当前图像找轮廓。RGB/255、减均值再除标准差是模型的输入约定，不是图像擦除。横纵缩放比例不同，框也要分别变换。先将连续 logits 插值回原图，再用 >0 判定前景，避免过早把边界中间值丢掉。


**为什么做：** 矩形里还包含桌面，直接擦矩形会改变过多区域。SAM2 根据原图和每个框生成精细本体掩码。

**输入：** 原尺寸 RGB、`scene` 中的全部物体框、本地 SAM2 权重。目标与非目标都要分割。

实现位置：[paint.py · segment_objects](paint.py#L236)，第 236～267 行原样摘录。

```python
def segment_objects(image, scene, model_path, device="cuda:0"):
    from transformers import Sam2Model

    device = require_cuda(device)
    model = Sam2Model.from_pretrained(str(model_path)).to(device).eval()
    inputs = outputs = None
    try:
        boxes = [pixel_box(item["bbox"], image.shape) for item in scene["objects"]]
        # SAM2's documented preprocessing: square resize, ImageNet normalization,
        # and independent x/y box scaling. Native torch avoids a torchvision
        # binary dependency on the existing custom CUDA PyTorch environment.
        h, w = image.shape[:2]
        side = model.config.image_size
        pixels = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float().to(device) / 255
        pixels = functional.interpolate(pixels, (side, side), mode="bilinear",
                                         align_corners=False, antialias=True)
        mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        scaled_boxes = torch.tensor([boxes], dtype=torch.float32, device=device)
        scaled_boxes *= scaled_boxes.new_tensor([side / w, side / h, side / w, side / h])
        inputs = {"pixel_values": (pixels - mean) / std, "input_boxes": scaled_boxes}
        with torch.inference_mode():
            outputs = model(**inputs, multimask_output=False)
        logits = functional.interpolate(outputs.pred_masks[0].float(), (h, w),
                                         mode="bilinear", align_corners=False)
        result = (logits[:, 0] > 0).cpu().numpy()
        if result.shape != (len(boxes), *image.shape[:2]) or any(not m.any() for m in result):
            raise ValueError("Segmentation failed to produce a nonempty mask for each object")
        return result
    finally:
        del outputs, inputs, model
        _release_cuda()
```

![彩色图展示不同实例；中间是全部物体本体并集；右边只看红苹果。阴影不在本体分割任务之内。](docs/assets/workflow/figures/03_segmentation.jpg)

**结果解读：** 彩色图展示不同实例；中间是全部物体本体并集；右边只看红苹果。阴影不在本体分割任务之内。

**这一步的结果：** bool 数组 `(6,1591,1272)`。模型内部把图片缩成 1024×1024、分别缩放横纵框坐标，推理后再把 logits 恢复到原图尺寸并用 `>0` 二值化。任一实例空掩码会报错。

`Sam2Model` 不决定任务目标，也不直接接收 prompt；这些决定来自上一步 VLM。图中实例顺序与 `scene["objects"]` 一致。

**交给下一步：** 原图坐标下的 `objects`。此时只知道物体本体，还不知道桌面上的投影。

## 6. 从桌面明暗推断阴影，而不是让 VLM 画阴影

### 6.0 一个能逐像素核对的桌面

设单一主光照让阴影朝右下方，正常桌面亮度大致从左上 220 下降到右下 140。苹果保留、橙子擦除，远处有深色木结。问题有两个：木结该不该算阴影？紧贴橙子的苹果影子尾巴属于谁？

本节数值来自当前 estimate_shadows() 对可控合成图的真实执行。已知正常亮度仅用作核对；程序只收到 RGB、本体 mask 和 ROI，没有收到人工设定的投影方向。

![已知光照与算法拟合分别显示。暗区候选含木结，筛选后木结被去掉；这不是实拍实验。](docs/assets/workflow/explain/01_controlled_shadow_steps.png)

**怎么看：** 已知光照与算法拟合分别显示。暗区候选含木结，筛选后木结被去掉；这不是实拍实验。

### 6.1 缩放、模糊和挖掉水果：先排除什么干扰

木纹细碎、水果边缘混色，直接采样会污染桌面亮度。工作图先缩小，再用 sigma=2 高斯平滑，降低细纹与噪声影响。真实图 1272×1591 → 640×800，像素数约为原来的 1/4；这不等于实测加速必然达到 4 倍。

foreground 是全部物体本体并集。膨胀 5 个工作图像素后取反，与桌面 ROI 相交，得到 visible。它减少边缘污染风险，不保证绝对干净；mask 漏掉较宽区域时仍会混入水果。真实图这 5 个工作像素约相当于 10 个原图像素。

对应实现：[paint.py · estimate_shadows](paint.py#L281)，第 281～297 行。

```python
h, w = image.shape[:2]
sw = min(640, w)
sh = max(8, round(h * sw / w))
size = (sw, sh)
rgb = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
rgb = cv2.GaussianBlur(rgb, (0, 0), 2)
masks = np.stack([cv2.resize(m.astype(np.uint8), size,
                  interpolation=cv2.INTER_NEAREST).astype(bool) for m in object_masks])
roi = cv2.resize(workspace.astype(np.uint8), size,
                 interpolation=cv2.INTER_NEAREST).astype(bool)
foreground = np.any(masks, axis=0)
visible = roi & ~expand(foreground, 5)
if visible.sum() < 100:
    raise ValueError("Not enough visible tabletop to estimate shadows")
yy, xx = np.mgrid[-1:1:complex(sh), -1:1:complex(sw)]
design = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], axis=-1)
luma = np.maximum(rgb @ np.array([0.2126, 0.7152, 0.0722]), 1)
```

design 的六个通道是 1、x、y、x²、xy、y²，给曲面准备基函数。luma 是固定 RGB 加权的亮度近似，并非校准后的物理光强；限制至少为 1，是为了避免后面 log(0)。

**处理后得到：** 平滑工作图、可用桌面样本和亮度图。真实六水果图的对应中间结果如下，和教学图不是同一数据：

![真实图片的桌面采样和亮度结果](docs/assets/workflow/figures/04_shadow_brightness.jpg)

### 6.2 24×24 格子里为什么取 80% 分位数

假设一格有 288 个像素为 150，另 288 个为 220，一半被阴影盖住：

- 均值是 185，把阴影混进了正常桌面的估计。
- 80% 分位数为 **220**。这个理想两值例子并不是 218；有真实噪声时才可能取到附近数值。

每格有效像素少于 50 就跳过，避免近乎被水果盖死的格子代表桌面；可用格少于 12 则报错，避免采样太少硬拟合六个系数。

对应实现：[paint.py · estimate_shadows](paint.py#L299)，第 299～309 行。

```python
rows, values = [], []
for y in range(0, sh, 24):
    for x in range(0, sw, 24):
        valid = visible[y:y + 24, x:x + 24]
        if valid.sum() < 50:
            continue
        rows.append(design[y:y + 24, x:x + 24][valid].mean(axis=0))
        values.append(np.log(np.quantile(luma[y:y + 24, x:x + 24][valid], 0.8)))
if len(rows) < 12:
    raise ValueError("Too little distributed tabletop for automatic shadow estimation")
a, b = np.array(rows), np.array(values)
```

![同一格一半亮、一半暗，均值 185 与 80% 分位数 220 的差异。](docs/assets/workflow/explain/05_quantile.png)

**怎么看：** 同一格一半亮、一半暗，均值 185 与 80% 分位数 220 的差异。

为什么取 log？若阴影让亮度乘以 0.7，对数后就加上 log(0.7)，便于拟合平滑趋势。但这只是建模选择，不代表所有物理照明都完全符合模型。一个格子几乎全被影子盖住时，分位数照样偏暗，下一步仍需鲁棒处理。

**结果：** 每格产生一条基函数平均向量，与较亮亮度的对数配对，而不是把所有原图像素直接求均值。

### 6.3 二次曲面与偏心权重：怎样减少全阴影格的拖累

常数只能表示一样亮；平面能表示斜坡；二次项还能表达一定弯曲。六个参数比任意逐像素曲面更受限，较不容易把局部影子照单全收，但不能保证完全不过拟合。

第 1 轮 weights=1，是普通最小二乘。随后 error=样本对数亮度-预测值。偏亮样本用 0.8、偏暗用 0.2，还要除以误差幅度的下限 0.035。

对应实现：[paint.py · estimate_shadows](paint.py#L310)，第 310～317 行。

```python
weights = np.ones(len(b))
for _ in range(12):
    root = np.sqrt(weights)
    coef = np.linalg.lstsq(a * root[:, None], b * root, rcond=None)[0]
    error = b - a @ coef
    # Asymmetric robust fit favors illuminated table over shadow-darkened cells.
    weights = np.where(error >= 0, 0.8, 0.2) / np.maximum(np.abs(error), 0.035)
predicted = np.exp(design @ coef)
```

当前预测 200 时，可实际算出：

| 样本 | error | 完整公式的权重 |
|---|---:|---:|
| 正常亮桌面 220 | log(220/200)=0.0953 | 0.8/0.0953=8.394 |
| 阴影格 150 | log(150/200)=-0.2877 | 0.2/0.2877=0.695 |

所以实际权重不是固定 0.8/0.2。大残差进一步降权，0.035 防止除以很小的数；代码固定迭代 12 轮，没有做收敛检查，也不能说曲面完全不会被阴影拉低。

![实际权重既不对称，也随对数误差幅度变化。曲线标出上述两个样本。](docs/assets/workflow/explain/11_irls_weights.png)

**怎么看：** 实际权重既不对称，也随对数误差幅度变化。曲线标出上述两个样本。

exp 将拟合结果还原到亮度尺度，得到每个位置的 predicted，近似回答“这里正常应该多亮”。

### 6.4 为什么按比例找暗处，而不是统一灰度阈值

| 位置 | 实际亮度 | 正常预测 | 比值 |
|---|---:|---:|---:|
| 苹果影子 | 150 | 220 | 0.682 |
| 橙子影子 | 95 | 140 | 0.679 |
| 正常暗桌面 | 140 | 140 | 1.000 |

固定阈值 120 会漏掉苹果影子；提高到 160 又会把正常暗桌面报成阴影。比值在这个例子中更合理。

对应实现：[paint.py · estimate_shadows](paint.py#L318)，第 318～319 行。

```python
ratio = luma / np.maximum(predicted, 1)
candidate = (ratio < 0.85) & roi & ~foreground
```

**结果只是候选。** 木结也会明显偏暗，所以也能进入。0.85 是经验阈值，不是语义分类器：浅阴影可能漏掉，深色木纹可能混进来。

### 6.5 闭运算、面积和邻近：怎样去掉远处木结

闭运算先膨胀再腐蚀，用 7×7 椭圆核填小洞、连小缝，不是任何断裂都能接上。之后要求面积至少 20 个工作图像素，且连通块与物体邻域相交。

640 宽工作图的 nearby 半径是 max(6,round(640×0.025))=16。注意不是要求每个阴影像素都离水果小于 16；整块中有一部分靠近水果，就可以整块留下。

对应实现：[paint.py · estimate_shadows](paint.py#L320)，第 320～328 行。

```python
candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
count, components, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
nearby = expand(foreground, max(6, round(sw * 0.025)))
selected = np.zeros((sh, sw), bool)
for label in range(1, count):
    part = components == label
    if stats[label, cv2.CC_STAT_AREA] >= 20 and np.any(part & nearby):
        selected |= part
```

可控图中，木结有 **1081 个像素**进入暗区候选，过滤后在木结区域留下 **0 个**。它是因为不挨着水果而消失，不是算法认识木结。木结若在水果旁边，或通过暗纹连到水果附近，就可能混入。

### 6.6 先就近分配，再推断共同方向

尾巴像素 P=(227, 175) 到苹果约 **30.81** 像素，到橙子 **5.00** 像素。最近物体会先把它判给橙子。代码并不直接把这个初分当最终答案，而是由每个物体中心指向其初分阴影中心，估计共同投影方向。

对应实现：[paint.py · estimate_shadows](paint.py#L333)，第 333～343 行。

```python
labels = np.zeros((sh, sw), np.int16)
for i, mask in enumerate(masks, 1):
    labels[mask] = i
distance, indices = distance_transform_edt(labels == 0, return_indices=True)
nearest = labels[tuple(indices)]
directions = []
for i, mask in enumerate(masks, 1):
    sy, sx = np.nonzero(selected & (nearest == i))
    oy, ox = np.nonzero(mask)
    if len(sx) >= 30:
        vector = np.array([sx.mean() - ox.mean(), sy.mean() - oy.mean()])
```

对应实现：[paint.py · estimate_shadows](paint.py#L344)，第 344～349 行。

```python
        length = np.linalg.norm(vector)
        if length > 3:
            directions.append(vector / length)
if directions:
    direction = np.median(directions, axis=0)
    direction /= max(np.linalg.norm(direction), 1e-6)
```

一个物体需至少 30 个阴影样本、质心位移大于 3，才贡献一个单位向量。对各坐标取中位数再归一化，本例得到 **(0.7976, 0.6032)**，接近构造值 (0.8,0.6)。这是图像中的投影方向，不是三维灯光位置。

这里仅有两个水果，没有额外水果保证投票稳定。初分错得太多或多光源方向冲突，中位数也可能不可靠；完全没有有效方向样本时沿用最近归属。

### 6.7 平移距离场：让“顺路走”更便宜

原始距离场 D 在物体内部为 0，外面记录到它的最近距离。对某物体，代码允许沿统一方向平移这个场，再加一点随路程增长的代价。

对应实现：[paint.py · estimate_shadows](paint.py#L350)，第 350～363 行。

```python
best_score = np.full((sh, sw), np.inf, np.float32)
for i, mask in enumerate(masks, 1):
    ys, xs = np.nonzero(mask)
    reach = 1.8 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    field = distance_transform_edt(~mask).astype(np.float32)
    score = field.copy()
    for travel in np.arange(4, reach, 4):
        dx, dy = direction * travel
        translated = cv2.warpAffine(field, np.float32([[1, 0, dx], [0, 1, dy]]),
            (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=10000)
        np.minimum(score, translated + 0.06 * travel, out=score)
    better = score < best_score
    nearest[better] = i
    best_score[better] = score[better]
```

对应的可计算表达式是：

```text
score_i(P) = min [ D_i(P - travel×direction) + 0.06×travel ]
travel ∈ {0,4,8,12,...}，且 travel < reach_i
```

score=field.copy() 提供 travel=0。距离场正向平移，等价于查询 P 减去位移后的原场位置；线性插值处理非整数位移。图外填 10000，防止把图外当成零距离捷径。

如果平移免费，顺着方向很远也可能得到零代价；0.06 让它便宜但不免费，仍然是经验参数。每轮 minimum 保存至今最低分。

![观察 P 处苹果代价怎样降低。紫色低、黄色高；修正后的 score 已不再是纯距离。](docs/assets/workflow/explain/03_distance_fields.png)

**怎么看：** 观察 P 处苹果代价怎样降低。紫色低、黄色高；修正后的 score 已不再是纯距离。

将真实离散循环代入 P：

| 物体 | 原地距离 | 最优 travel | 平移后距离 | 惩罚 | 最小代价 |
|---|---:|---:|---:|---:|---:|
| 苹果 | 30.81 | 32 | 0 | 1.92 | **1.92** |
| 橙子 | 5.00 | 0 | 5 | 0 | **5.00** |

本例 1.92<5，所以代码把 P 从橙子改判为苹果。注意是 **travel=32**，不是 30；步长 4 不会采到 30。32 时苹果的零距离区域已经覆盖 P，不需要恰好移到苹果中心。

![红/黄分别是判给苹果/橙子的阴影。左为初分，中为方向修正，右为 P 在真实离散 travel 下的代价曲线。](docs/assets/workflow/explain/02_assignment_and_scores.png)

**怎么看：** 红/黄分别是判给苹果/橙子的阴影。左为初分，中为方向修正，右为 P 在真实离散 travel 下的代价曲线。

### 6.8 范围过滤与恢复尺寸：reach 到底限制了什么

对应实现：[paint.py · estimate_shadows](paint.py#L364)，第 364～372 行。

```python
shadows = []
for i, mask in enumerate(masks, 1):
    ys, xs = np.nonzero(mask)
    reach = 1.8 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    part = selected & (nearest == i) & (distance < reach)
    part = expand(part, 4) & roi & ~foreground
    shadows.append(cv2.resize(part.astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST).astype(bool))
return np.stack(shadows), direction if directions else None
```

**distance 是最初到所有物体并集的最近距离，不是到当前归属物体 i 的距离。** 所以不能把末尾 distance<reach 说成“严格保证阴影离自己的投影物体不超过 1.8 倍边长”。前面的 travel 按各自 reach 截断，末尾再按最近任意物体距离过滤，两者构成空间启发式，仍可能有误归属。

再膨胀 4 个工作图像素覆盖边缘，排除本体与工作区外，最近邻恢复到原图。真实例这 4 个工作像素约相当于 8 个原图像素，并不是第 7 步的原图 margin=5。

**交给下一步：** N 张原始阴影 mask 和方向。归属改对不等于最终每一段都会保留，后面还要清理保护范围。

### 6.9 把参数放回它的坐标系

| 参数 | 单位与目的 | 不保证什么 |
|---|---|---|
| 排除半径 5 | 工作图像素，减少物体边缘污染 | 样本绝对没有水果色 |
| 24×24、至少 50 有效点 | 网格样本 | 全被阴影盖住的格子仍然正常 |
| 分位数 0.8、拟合 12 轮 | 统计与固定迭代次数 | 完全收敛或无偏 |
| ratio<0.85 | 无量纲暗区候选 | 暗处一定是影子 |
| 闭运算 7×7、面积至少 20 | 工作图结构与面积过滤 | 不会连接到暗木纹 |
| nearby≈16 | 本例工作图半径 | 整块每点都必须贴近水果 |
| travel 步长 4、惩罚 0.06 | 工作图位移与代价 | 采样到任意整数距离 |
| reach=1.8×本体最大边长 | 平移范围、最近并集距离过滤 | 严格的单一投影物体距离上界 |
| 阴影膨胀 4 | 工作图像素 | 精确恢复真实半影 |

这套算法使用的是平滑桌面、阴影相对变暗、单主光源下大致同向三个场景先验。它并没有证明任意桌面都满足这些条件。[可核对的算例数据](docs/assets/workflow/explain/metrics.json)

## 7. 用本体、阴影和任务决定三张不同的 mask

**先想一个问题：影子判给苹果后，为什么不能立即把整张影子都保护起来？**

扩张可能越界，细碎误分也可能连接到橙子。keep 先用方向支持区限制目标影子，再用开运算去窄刺、连通检查去不相连片段，然后扣掉非目标本体。

关键的两句顺序是：先 `keep &= ~expand(unwanted_bodies, margin)`，再 `keep |= expand(kept_bodies, margin)`。前者防止橙子被误保护，后者保证目标本体优先。如果 SAM2 错把两类本体分成重叠，最后仍是目标保护优先，不能同时承诺完全保住目标、又完全擦掉错误重叠的杂物。

![可控例初步 keep 误盖橙子本体 81 像素，清理后 0，尾巴 P 仍保留。此示意图 margin=2；实图 margin=5。](docs/assets/workflow/explain/04_keep_cleanup.png)

**怎么看：** 可控例初步 keep 误盖橙子本体 81 像素，清理后 0，尾巴 P 仍保留。此示意图 margin=2；实图 margin=5。


把四个点代入布尔公式：苹果本体 all=1、keep=1，所以 erase=0；保留下来的苹果阴影同理；橙子本体 all=1、keep=0，所以 erase=1；干净桌面 all=0，自然不替换。

真实原图的 cleanup_radius=10，对应 21×21 开运算核。它可能连真实细尾巴一起去掉，所以“归属判对”不等于“最终全部留下”。


**输入：** `scene`、物体本体、原始阴影和 workspace。

| mask | 白色表示什么 | 用在哪里 |
|---|---|---|
| `all_objects` | 生成空桌时不可信的区域：所有物体、原始阴影、边缘扩张，以及工作区外部 | LaMa、桌面颜色采样 |
| `keep` | 最终需要使用原图保护的区域：目标本体、清理后附属阴影和边缘 | 擦除区域计算与最终合成 |
| `erase` | 工作区中实际要换成背景的区域 | `paint()` |

不要把 `all_objects` 理解为“最终都要擦掉”。它包含保留对象，是为了生成不受对象颜色污染的空桌背景。

实现位置：[paint.py · build_task_masks](paint.py#L375)，第 375～427 行原样摘录。

```python
def build_task_masks(image, scene, object_masks, *, details=None):
    h, w = image.shape[:2]
    if object_masks.shape != (len(scene["objects"]), h, w) or object_masks.dtype != np.bool_:
        raise ValueError("Object masks must be boolean NxHxW in original image coordinates")
    x1, y1, x2, y2 = pixel_box(scene["workspace_bbox"], image.shape)
    workspace = np.zeros((h, w), bool)
    workspace[y1:y2, x1:x2] = True
    shadows, direction = estimate_shadows(image, object_masks, workspace)
    margin = max(2, round(min(h, w) * 0.004))
    all_objects = ~workspace | expand(np.any(object_masks | shadows, axis=0), margin)
    keep = np.zeros((h, w), bool)
    kept_bodies = np.zeros((h, w), bool)
    unwanted_bodies = np.zeros((h, w), bool)
    cleanup_radius = max(3, round(min(h, w) * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cleanup_radius + 1,) * 2)
    for item, obj, shadow in zip(scene["objects"], object_masks, shadows):
        if item["keep"]:
            if direction is not None:
                ys, xs = np.nonzero(obj)
                reach = 1.8 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
                support = obj.copy()
                body = obj.astype(np.uint8)
                for travel in np.arange(margin, reach, max(4, w // 160)):
                    dx, dy = np.asarray(direction) * travel
                    support |= cv2.warpAffine(body, np.float32([[1, 0, dx], [0, 1, dy]]),
                        (w, h), flags=cv2.INTER_NEAREST).astype(bool)
                shadow = shadow & expand(support, margin)
            # Remove narrow attribution spurs and keep only substantial shadow
            # components attached to this body. Otherwise a neighbor's stem or
            # disconnected shadow fragment can accidentally become protected.
            smooth = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
            count, labels = cv2.connectedComponents(smooth.astype(np.uint8))
            attached = expand(obj, margin * 3)
            clean = np.zeros((h, w), bool)
            for i in range(1, count):
                component = labels == i
                if np.any(component & attached):
                    clean |= component
            keep |= expand(obj | clean, margin)
            kept_bodies |= obj
        else:
            unwanted_bodies |= obj
    # Shadow attribution must never preserve the physical body of a distractor.
    keep &= ~expand(unwanted_bodies, margin)
    keep |= expand(kept_bodies, margin)
    # Cover all detected non-table content; protection determines what survives.
    # In particular, unprotected/ambiguous shadow fragments are still erased.
    erase = all_objects & workspace & ~keep
    if details is not None:
        details.update({"shadow_masks": shadows, "workspace": workspace,
                        "cast_direction_xy": direction.tolist() if direction is not None else None,
                        "margin_pixels": margin})
    return {"all_objects": all_objects, "erase": erase, "keep": keep}
```

![all_objects 覆盖全部物体及阴影；keep 只保护红苹果和柠檬相关区域；erase 排除了这些保护区域。](docs/assets/workflow/figures/06_masks.jpg)

**结果解读：** all_objects 覆盖全部物体及阴影；keep 只保护红苹果和柠檬相关区域；erase 排除了这些保护区域。

![本例 workspace 覆盖整张图；任务叠加图中红色将被替换，绿色保留原图。其他案例的工作区由 VLM 决定。](docs/assets/workflow/figures/07_task_overlay.jpg)

**结果解读：** 本例 workspace 覆盖整张图；任务叠加图中红色将被替换，绿色保留原图。其他案例的工作区由 VLM 决定。

**关键关系：** `erase = all_objects & workspace & ~keep`。本例边缘扩张 `margin=5` 个原图像素。

目标阴影先按投影方向限制，再做开运算并去掉不相连碎片。最后防止误归属的阴影把非目标本体保护起来，并补回目标本体。工作区外虽然进入 all_objects 排除采样，却不会进入最终 erase。

**交给下一步：** 使用 all_objects 生成干净桌面；暂存 keep/erase，等背景生成后再决定哪些像素复制回来。

## 8. LaMa：先把遮挡区清零，再补出空桌候选

**先想一个问题：最后要保留苹果，为什么先把苹果也清掉？**

空桌背景需要尽量不受任何水果颜色污染。苹果先从背景输入里拿走，最后再从原图保留；并不是让 LaMa 重新画苹果。

先清零再缩图也有原因：桌面 (180,160,120) 和水果 (230,140,30) 直接平均会变成 (205,150,75)，带入了水果色。先把水果清零，平均变成 (90,80,60)，同时边界 mask 因有覆盖就为 True，告诉模型这个格子仍未知，而非正常黑桌面。

![教学条带从 8 像素缩到 4 格。RGB 清零减少水果颜色混入，mask>0 保守标记边界未知格。](docs/assets/workflow/explain/07_resize_colour_leak.png)

**怎么看：** 教学条带从 8 像素缩到 4 格。RGB 清零减少水果颜色混入，mask>0 保守标记边界未知格。


对称 padding 只在右/下补齐模型尺寸，推理后按 sh、sw 裁掉；不会把真实内容整体平移，也不会创造新的桌面观测。


**为什么做：** 擦掉物体后需要填充桌面内容。这里从同一张输入图自动补全，不需要用户拍摄空桌背景。

**输入：** 原图和 `all_objects`，注意包含最终要保留的目标。

### 8.1 模型真正看到的输入

实现位置：[paint.py · build_background](paint.py#L501)，第 501～513 行原样摘录。

```python
visible = image.copy()
visible[all_objects_mask] = 0
h, w = image.shape[:2]
scale = min(1, max_side / max(h, w))
sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
resized = cv2.resize(visible, (sw, sh), interpolation=cv2.INTER_AREA)
mask = cv2.resize(all_objects_mask.astype(np.float32), (sw, sh),
                  interpolation=cv2.INTER_AREA) > 0
ph, pw = (-sh) % 8, (-sw) % 8
resized = np.pad(resized, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
mask = np.pad(mask, ((0, ph), (0, pw)), mode="symmetric")
tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).float()[None] / 255
mask_tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
```

![左图在缩放前已将遮挡区域清零；中间缩放并 padding 后才送入 LaMa；右图是实际模型 mask。](docs/assets/workflow/figures/08_lama_input.jpg)

**结果解读：** 左图在缩放前已将遮挡区域清零；中间缩放并 padding 后才送入 LaMa；右图是实际模型 mask。

先清零再缩图，减少水果颜色混进桌面样本。RGB 最长边限制为 1024；mask 面积插值后只要覆盖比例大于零就标记为需补全。下/右边对称 padding 到 8 的倍数。

本例从 1272×1591 缩到 819×1024，再补到 **824×1024**。网络输入 RGB 为 `[0,1]` 张量，mask 为 0/1 张量。

### 8.2 推理、裁边、恢复原尺寸

实现位置：[paint.py · build_background](paint.py#L514)，第 514～521 行原样摘录。

```python
with torch.inference_mode():
    prediction = model(tensor.to(device), mask_tensor.to(device))
output = prediction[0, :, :sh, :sw].permute(1, 2, 0).cpu().numpy()
output = np.clip(np.rint(output * 255), 0, 255).astype(np.uint8)
canvas = cv2.resize(output, (w, h), interpolation=cv2.INTER_CUBIC)
raw = paint(image, background=canvas, erase_mask=all_objects_mask,
            keep_mask=np.zeros((h, w), bool))
background, color_field = match_table_appearance(image, raw, all_objects_mask)
```

**这一步的结果：** `raw` 是原尺寸空桌候选。LaMa 输出裁掉 padding 后放大，再只在 all_objects 区域合成回原图，可见桌面保持原像素。

因此 `07_lama_raw.png` 已经保留了原图已知桌面，不是完整网络张量的直接导出；“raw”在这里表示尚未做下一步颜色约束。

**交给下一步：** 补全纹理候选。它可能存在颜色或明暗差异，需要和当前桌面匹配。

## 9. 桌面外观约束：让补全区域接近原图颜色与明暗

**先想一个问题：水果消失了，补出的桌面却像一块颜色不同的贴纸，怎么办？**

用原图可信桌面估计低频颜色/明暗，把 LaMa 主要用作细纹理来源。numerator/weight 只按有效像素加权，避免把零填充未知格当黑桌面。二次趋势表达大范围变化，4 轮鲁棒权重压低异常样本；未知残差按四邻域平滑延拓。

对一个内部未知格，稀疏方程近似 `(4+0.005)×自身残差 - 邻居未知残差之和 = 已知邻居残差之和`。0.005 是先验，不是新测量。

实图原橙子内部 P=(899, 394) 的实际算术如下：

| 量 | RGB |
|---|---|
| LaMa 候选 | (164, 113, 73) |
| sigma=24 低频 | (162.23, 111.66, 71.58) |
| texture=候选-低频 | (1.77, 1.34, 1.42) |
| 桌面外观场 field | (166.72, 117.52, 77.03) |
| field+texture 限幅、取整 | **(168, 119, 78)** |

![三个图标的是同一像素 P。按当前函数重算的完整背景与归档结果逐像素一致。](docs/assets/workflow/explain/08_colour_matching_pixel.png)

**怎么看：** 三个图标的是同一像素 P。按当前函数重算的完整背景与归档结果逐像素一致。


这是让外观接近可见桌面，不是恢复被水果遮住的真实木纹。


**输入：** 原图、LaMa 候选，以及不可信区域 all_objects。

`table_color_field()` 在宽 160 的粗网格上对可信桌面做加权 RGB 采样；先拟合二次趋势，再把未知区域残差用四邻域稀疏方程平滑延拓。这样估计低频颜色/明暗场，而不是让水果颜色进入拟合。

实现位置：[paint.py · table_color_field](paint.py#L433)，第 433～478 行原样摘录。

```python
def table_color_field(image, valid, grid_width=160):
    h,w=image.shape[:2]
    gh,gw=round(h*grid_width/w),grid_width
    weight=cv2.resize(valid.astype(np.float32),(gw,gh),interpolation=cv2.INTER_AREA)
    numerator=cv2.resize(image.astype(np.float32)*valid[:,:,None],(gw,gh),interpolation=cv2.INTER_AREA)
    weight=cv2.GaussianBlur(weight,(0,0),1.5)
    numerator=cv2.GaussianBlur(numerator,(0,0),1.5)
    observed=numerator/np.maximum(weight[:,:,None],1e-8)
    known=weight>=0.6
    if known.sum()<30:
        raise ValueError('Too few trusted table samples to estimate illumination')
    yy,xx=np.mgrid[-1:1:complex(gh),-1:1:complex(gw)]
    design=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],axis=-1)
    a=design[known]; b=observed[known]
    weights=np.ones(len(b))
    for _ in range(4):
        root=np.sqrt(weights)[:,None]
        coef=np.linalg.lstsq(a*root,b*root,rcond=None)[0]
        err=np.linalg.norm(a@coef-b,axis=1)
        scale=max(1,float(np.median(err)))
        weights=np.minimum(1,1.5*scale/np.maximum(err,1e-6))
    base=design@coef
    residual=observed-base
    unknown=~known
    ids=np.full((gh,gw),-1,int)
    ids[unknown]=np.arange(unknown.sum())
    rows=[];cols=[];values=[]
    rhs=np.zeros((int(unknown.sum()),3))
    for y,x in zip(*np.nonzero(unknown)):
        i=ids[y,x];degree=0
        for dy,dx in [(0,-1),(0,1),(-1,0),(1,0)]:
            ny,nx=y+dy,x+dx
            if ny<0 or nx<0 or ny>=gh or nx>=gw:
                continue
            degree+=1
            if known[ny,nx]:
                rhs[i]+=residual[ny,nx]
            else:
                rows.append(i);cols.append(ids[ny,nx]);values.append(-1.)
        # Small smooth-surface prior prevents unstable long extrapolation at edges.
        rows.append(i);cols.append(i);values.append(degree+0.005)
    if unknown.any():
        matrix=coo_matrix((values,(rows,cols)),shape=(int(unknown.sum()),)*2).tocsr()
        residual[unknown]=spsolve(matrix,rhs)
    field=cv2.resize((base+residual).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
    return np.clip(field,0,255)
```

然后将 LaMa 候选分解为低频与高频，保留高频纹理，替换低频外观：

实现位置：[paint.py · match_table_appearance](paint.py#L481)，第 481～489 行原样摘录。

```python
def match_table_appearance(image, empty_background, remove, texture_sigma=24, grid_width=160):
    valid=~remove
    field=table_color_field(image,valid,grid_width=grid_width)
    generated=empty_background.astype(np.float32)
    texture=generated-cv2.GaussianBlur(generated,(0,0),texture_sigma)
    candidate=np.clip(np.rint(field+texture),0,255).astype(np.uint8)
    result=image.copy()
    result[remove]=candidate[remove]
    return result,field
```

![左：LaMa 初始候选；中：由可见桌面估计的 RGB 颜色场；右：颜色场与补全纹理结合后的最终背景。](docs/assets/workflow/figures/09_background.jpg)

**结果解读：** 左：LaMa 初始候选；中：由可见桌面估计的 RGB 颜色场；右：颜色场与补全纹理结合后的最终背景。

**这一步的结果：** `background` 与原图同尺寸，可见桌面保持原像素，只在 all_objects 内使用估计内容。`08_table_color_field.png` 是浮点场四舍五入后的可视化，不是算法原始浮点数据。

这不是恢复了物体下面真实的纹理；隐藏区域始终是推断。可信桌面网格少于 30 个时会报错。

**交给下一步：** 对齐后的空桌背景、之前暂存的 keep 与 erase。

## 10. paint：把需要擦除的位置换成背景，得到首帧结果

**先想一个问题：既然背景做好了，为什么不整张直接作为输出？**

那样红苹果和柠檬也会消失。四种布尔情况中，只有 erase=1 且 keep=0 复制背景，其余都保留当前输入。result=image.copy() 避免改坏输入，copyTo 按 mask 精确复制；它不会再判断上游 mask 是否合理。


**输入：** 原图、原尺寸背景、erase 和 keep。

实现位置：[paint.py · paint](paint.py#L532)，第 532～548 行原样摘录。

```python
def paint(image, *, background, erase_mask, keep_mask):
    """Replace erase_mask pixels with background, with keep_mask taking priority.

    All geometry, expansion and shadows must be resolved by the mask producer.
    No model loading, tracking, resizing, randomness or I/O. Inputs stay unchanged.
    Same function is used for offline augmentation and live cached-background use.
    """
    check_image(image)
    check_image(background, "background")
    if background.shape != image.shape:
        raise ValueError("background must be aligned and have the same shape as image")
    check_mask(erase_mask, image.shape[:2], "erase_mask")
    check_mask(keep_mask, image.shape[:2], "keep_mask")
    remove = erase_mask & ~keep_mask
    result = image.copy()
    cv2.copyTo(background, remove.astype(np.uint8), result)
    return result
```

![左边是六个水果；右边保留红苹果、柠檬和受保护区域，其余已检测物体及未受保护阴影被桌面背景替换。](docs/assets/workflow/figures/10_final.jpg)

**结果解读：** 左边是六个水果；右边保留红苹果、柠檬和受保护区域，其余已检测物体及未受保护阴影被桌面背景替换。

**这一步的结果：** 原尺寸 RGB `result`。只有 `erase & ~keep` 使用背景，其余位置沿用原图；原数组不修改。当前是二值复制，没有 alpha 羽化，预览里的半透明颜色只是可视化。

至此，单图流程已经完成。保存结果由 `main()` 执行；Python `process()` 本身返回数组。

### 10.1 为什么在线模式不需要另写一套首帧算法

`prepare_scene()` 返回包含中间产品的结构；`process()` 只取其中 result。这让单图和在线首帧共享同一计算链。

实现位置：[paint.py · PreparedScene](paint.py#L554)，第 554～564 行原样摘录。

```python
@dataclass
class PreparedScene:
    """First-frame products shared by single-image and streaming inference."""
    scene: dict
    objects: np.ndarray
    masks: dict
    background: np.ndarray
    result: np.ndarray
    mask_details: dict
    timings: dict
    model: str
```

实现位置：[paint.py · process](paint.py#L615)，第 615～618 行原样摘录。

```python
def process(image, prompt, device="cuda:0", *, model=None, base_url=None, stages_dir=None):
    """Return RGB uint8 of the same size; only image and task prompt are needed."""
    return prepare_scene(image, prompt, device, model=model, base_url=base_url,
                         stages_dir=stages_dir).result
```

**交给下一步：** 在线模式保留 `PreparedScene` 中的背景、掩码、实例本体与场景信息，避免下一帧重新计算。

## 11. initialize：把首帧产品变成可复用的会话缓存

**先想一个问题：下一帧苹果动了，为什么还能复用第一帧？**

缓存不是第一张最终结果，而是桌面底图、静态擦除区域和实例身份。只存背景不知道该盖哪里，只存首帧 keep 又保护不了新位置。因此保留参考图、背景和 erase，再建立能更新的实例跟踪状态。后续输入仍是当前 RGB。


**输入：** 第一帧、prompt；可选 stages_dir / cache_dir。在线模式会启用额外机器人保护指令。

实现位置：[paint.py · VisualPreprocessor.initialize](paint.py#L861)，第 861～903 行原样摘录。

```python
def initialize(self, image, prompt, *, timestamp=None, stages_dir=None, cache_dir=None):
    """Return the first cleaned frame; all masks/backgrounds are generated here."""
    check_image(image)
    timestamp = self._timestamp(timestamp)
    if cache_dir is not None:
        _check_new_folder(cache_dir)
    self.invalidate("initialization in progress")
    self._drop_tracker()
    start = perf_counter()
    prepared = prepare_scene(image, prompt, self.device, model=self.model,
                             base_url=self.base_url, stages_dir=stages_dir,
                             preserve_robot=True)
    self.prompt = prompt
    self.scene = prepared.scene
    self.model = prepared.model
    self._cache = {
        "reference": image.copy(), "background": prepared.background.copy(),
        "erase": prepared.masks["erase"].copy(),
        "keep": prepared.masks["keep"].copy(),
        "workspace": prepared.mask_details["workspace"].copy(),
        "all_objects": prepared.masks["all_objects"].copy(),
        "objects": prepared.objects.copy(),
    }
    self.margin = prepared.mask_details["margin_pixels"]
    tracker_start = perf_counter()
    self._start_tracking()
    tracker_seconds = perf_counter() - tracker_start
    self._last_timestamp = timestamp
    self._ready = True
    self._invalid_reason = ""
    self.initialization_report = {
        "mode": "fresh", "api_requests": 1,
        "first_frame_processing": dict(prepared.timings),
        "tracker_startup_seconds": tracker_seconds,
        "initialize_seconds": perf_counter() - start,
        "tracked_object_ids": list(self._safe_ids),
        "tracking_precision": self.tracking_precision,
    }
    if cache_dir is not None:
        save_start = perf_counter()
        self.save_cache(cache_dir)
        self.initialization_report["cache_saving_seconds"] = perf_counter() - save_start
    return prepared.result
```

**这一步的结果：** 返回首帧结果，同时会话进入 initialized 状态。缓存里保留以下数据：

| 缓存键 | 后续用途 |
|---|---|
| `reference` | 原始首帧，用于变化比较和恢复跟踪器 |
| `background` | 每帧擦除时复制的背景 |
| `erase` | 静态干扰物及其阴影的原始擦除范围 |
| `keep` | 首帧保护区归档；后续合成的 keep 会动态计算 |
| `workspace / all_objects` | 确定首帧可信桌面采样区，监测明显场景变化 |
| `objects` | 实例本体，初始化视频跟踪的掩码提示 |
| `scene / prompt / margin`（manifest 元数据） | 实例编号、保留关系、任务与保护边缘宽度 |

`erase` 在当前实现中固定；**目标的位置不是固定的**，它的当前轮廓在下面的视频跟踪阶段更新。缓存里不是只存了一张最终 result。

可选落盘由以下函数完成：

实现位置：[paint.py · VisualPreprocessor.save_cache](paint.py#L1008)，第 1008～1022 行原样摘录。

```python
def save_cache(self, folder):
    if not self._ready:
        raise SceneChangedError("Only an initialized scene can be saved")
    folder = _check_new_folder(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data_path = folder / "scene_cache.npz"
    np.savez_compressed(data_path, **self._cache)
    manifest = {
        "cache_version": CACHE_VERSION, "created_at": datetime.now().astimezone().isoformat(),
        "prompt": self.prompt, "model": self.model, "scene": self.scene,
        "image_shape_hwc": list(self._cache["reference"].shape), "margin_pixels": self.margin,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "assumptions": "Fixed camera, static distractors and stable illumination; dynamic protectors are updated per frame.",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
```

落盘后得到 `manifest.json + scene_cache.npz`。manifest 有版本、任务、场景和数据 SHA-256；npz 装上述数组。目录必须为新的或空的，避免覆盖旧任务。

**交给下一步：** 缓存对象、保留实例的首帧 mask；后台不再为每帧加载 LaMa 或调用云端。

## 12. 用首帧实例建立视频跟踪，再为当前帧更新轮廓

**先想一个问题：苹果走进原来橙子的擦除区，会不会被旧背景盖掉？**

会，除非更新保护。第 32 帧红苹果预测 mask 有 69284 像素，其中 65861 在旧 erase 内。下面故意关闭所有当前保护，只贴旧背景，作为错误对照；不是项目的实际处理路径。

![不更新保护时，当前预测苹果区域仅 4.94% 像素沿用输入；项目实际结果在该通道内保留 100%。这仍是合成帧及模型预测通道，不是真实视频标注。](docs/assets/workflow/explain/09_dynamic_protection.png)

**怎么看：** 不更新保护时，当前预测苹果区域仅 4.94% 像素沿用输入；项目实际结果在该通道内保留 100%。这仍是合成帧及模型预测通道，不是真实视频标注。


视频模型每帧重新编码图像，结合记忆预测当前 mask，不是接收合成器位移去平移旧 mask。首帧 mask 只是建立对象身份；旋转、遮挡、模糊都可能让跟踪变差，有记忆也不保证不会跟丢。


### 12.1 先建立记忆，不把首帧轮廓永远固定住

本节切换到**合成目标移动序列**：同一张参考图中，红苹果移动到原橙子附近；下面的当前帧、跟踪 mask 和输出都来自该序列的第 32 帧，而不是首帧运行结果。

实现位置：[paint.py · VisualPreprocessor._start_tracking](paint.py#L905)，第 905～921 行原样摘录。

```python
def _start_tracking(self):
    self._frame_index = 0
    self._last_timestamp = None
    self._safe_ids = [i + 1 for i, item in enumerate(self.scene["objects"]) if item["keep"]]
    masks = self._cache["objects"][[i - 1 for i in self._safe_ids]]
    self._tracker = (_StreamingTracker(self._cache["reference"], masks, self._safe_ids,
                                        self.device, self._tracking_dtype) if self._safe_ids else None)
    h, w = self._cache["reference"].shape[:2]
    self._guard_size = (min(640, w), max(1, round(h * min(640, w) / w)))
    self._reference_small = self._small(self._cache["reference"])
    self._reference_float = self._reference_small.astype(np.float32)
    self._reference_energy = np.maximum(np.einsum(
        "ijk,ijk->ij", self._reference_float, self._reference_float), 1)
    self._reference_luma = cv2.cvtColor(self._reference_small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    trusted = self._cache["workspace"] & ~self._cache["all_objects"]
    self._trusted_small = cv2.resize(trusted.astype(np.uint8), self._guard_size,
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
```

实现位置：[paint.py · _StreamingTracker.__init__](paint.py#L730)，第 730～759 行原样摘录。

```python
def __init__(self, image, masks, object_ids, device, dtype):
    from transformers import Sam2VideoModel
    from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

    self.device = device
    self.dtype = dtype
    self.height, self.width = image.shape[:2]
    self.object_ids = list(object_ids)
    self.model = Sam2VideoModel.from_pretrained(
        str(ROOT / "models/sam2.1-tiny"), local_files_only=True).to(device, dtype=dtype).eval()
    self.side = self.model.config.image_size
    # HF stores historical frames/outputs in dictionaries. Keep only the
    # bounded history consumed by memory attention, plus the seed frame.
    self.history_size = max(32, self.model.config.num_maskmem * 2,
                            self.model.config.max_object_pointers_in_encoder + 2)
    self.session = Sam2VideoInferenceSession(
        video_height=self.height, video_width=self.width,
        inference_device=device, inference_state_device=device,
        video_storage_device=device, dtype=dtype,
        max_vision_features_cache_size=1)
    for object_id, mask in zip(object_ids, masks):
        tensor = torch.from_numpy(mask.copy()).to(device, dtype=torch.float32)[None, None]
        # Video mask prompts use image_size (1024), not decoder size (256).
        tensor = functional.interpolate(tensor, (self.side, self.side), mode="bilinear",
                                        align_corners=False, antialias=True)
        obj_idx = self.session.obj_id_to_idx(object_id)
        self.session.add_mask_inputs(obj_idx, 0, (tensor >= 0.5).float())
    self.session.obj_with_new_inputs = list(object_ids)
    self._predict(image, 0)
    torch.cuda.synchronize(torch.device(device))
```

只有 keep=True 的实例进入视频跟踪。本例两个实例；若首帧里有机械臂/夹爪并被 VLM 列为保留，它们也进入跟踪。视频 mask 提示使用 **1024×1024** 的 image_size，不是解码器的 256。

初始化会实际处理参考帧，建立视频记忆。默认 auto 精度在支持 BF16 的 GPU 上选择 BF16，否则 FP32；这不改变前面首帧单图算法的精度。

### 12.2 当前相机图像每次都重新经过模型

实现位置：[paint.py · _StreamingTracker._pixels](paint.py#L761)，第 761～768 行原样摘录。

```python
def _pixels(self, image):
    pixels = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].to(
        self.device, dtype=torch.float32) / 255
    pixels = functional.interpolate(pixels, (self.side, self.side), mode="bilinear",
                                     align_corners=False, antialias=True)
    mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((pixels - mean) / std)[0].to(self.dtype)
```

实现位置：[paint.py · _StreamingTracker._predict](paint.py#L770)，第 770～781 行原样摘录。

```python
@torch.inference_mode()
def _predict(self, image, frame_index):
    outputs = self.model(inference_session=self.session, frame_idx=frame_index,
                         frame=self._pixels(image))
    logits = functional.interpolate(outputs.pred_masks.float(),
                                     (self.height, self.width),
                                     mode="bilinear", align_corners=False)
    masks = (logits[:, 0] > 0).cpu().numpy()
    if masks.shape != (len(self.object_ids), self.height, self.width):
        raise RuntimeError("SAM2 video returned incompatible object masks")
    self._prune(frame_index)
    return masks
```

![左：参考首帧；中：目标移动后的当前合成图；右：当前模型输出的红苹果掩码叠加，轮廓已跟随新位置。](docs/assets/workflow/figures/11_tracking.jpg)

**结果解读：** 左：参考首帧；中：目标移动后的当前合成图；右：当前模型输出的红苹果掩码叠加，轮廓已跟随新位置。

**这一步的结果：** 当前时刻的保留实例 mask，形状为 `K×H×W`，K 是保留实例数。本例实际跟踪红苹果与柠檬；右侧图为了看清位置变化，仅可视化红苹果一个通道。

模型接收完整当前 RGB 和已有视频记忆，输出当前轮廓，并不知道合成器给物体安排的位置。用于生成测试画面的掩码没有作为逐帧提示传入。真实视频中的旋转、遮挡和模糊仍须实测效果，合成通过不能替代真实验证。

### 12.3 视频很长时，为什么历史不会一直增长

实现位置：[paint.py · _StreamingTracker._prune](paint.py#L783)，第 783～798 行原样摘录。

```python
def _prune(self, frame_index):
    # Explicit absolute frame indices are essential after pruning; HF's
    # default next index is len(processed_frames), which would be wrong.
    for key in list(self.session.processed_frames):
        if key != frame_index:
            del self.session.processed_frames[key]
    cutoff = frame_index - self.history_size + 1
    for obj_idx in self.session.output_dict_per_obj:
        history = self.session.output_dict_per_obj[obj_idx]["non_cond_frame_outputs"]
        for key in list(history):
            if key < cutoff:
                del history[key]
        tracked = self.session.frames_tracked_per_obj[obj_idx]
        for key in list(tracked):
            if key != 0 and key < cutoff:
                del tracked[key]
```

当前模型配置保留最多 32 帧非条件输出、初始条件输出、1 帧输入和 1 份视觉特征缓存。传给模型的是递增的绝对 frame_index，不能在清理后用缓存字典长度当新帧编号。

**交给下一步：** 当前 tracked masks；膨胀 margin 后成为动态保护区的一部分。

## 13. 变化保护：处理首帧没出现的新前景

**先想一个问题：机械臂首帧不在画面里，后来才伸进旧擦除区怎么办？**

视频模型没有它的初始通道，所以再加不依赖对象身份的颜色变化保护。但不能只恢复所有变暗像素，否则新影子下的旧橙子也被贴回。

scale=(current·reference)/(reference·reference) 是 RGB 向量的最小二乘比例，不是直接拿两个灰度相除。再看 RGB 残差来区分单纯暗化与明显换色。

![三个教学单像素例子，假定已在平滑后的比较空间；不代表所有新前景都能被识别。](docs/assets/workflow/explain/10_motion_guard_rgb.png)

**怎么看：** 三个教学单像素例子，假定已在平滑后的比较空间；不代表所有新前景都能被识别。


逐项算：参考 (200,140,40) → (140,98,28)，scale=0.7、残差=0，排除纯暗化；同一参考 → 新灰色 (100,120,145)，scale≈0.696、残差≈117.16>12，可进入变化保护。

但参考灰色 (180,180,180) → 新灰色物体 (90,90,90)，scale=0.5、残差也为 0。单靠像素无法区分它与阴影，需视频跟踪或外部机器人 mask。guard 最后只与 cached_erase 相交，因为旧擦除区外本来就保留当前画面。


**为什么还需要它：** 视频跟踪只能从已初始化的实例出发。机器人在首帧之后才入镜时，不能假定已有机器人跟踪通道。因此对旧擦除区里的明显新颜色变化增加保守保护。

**输入：** 当前帧与首帧参考图。两者在宽不超过 640 的小图上比较，并平滑；本例小图 640×800。

实现位置：[paint.py · VisualPreprocessor._small](paint.py#L923)，第 923～925 行原样摘录。

```python
def _small(self, image):
    return cv2.GaussianBlur(cv2.resize(image, self._guard_size,
                                       interpolation=cv2.INTER_AREA), (5, 5), 0)
```

实现位置：[paint.py · VisualPreprocessor._motion_guard](paint.py#L927)，第 927～948 行原样摘录。

```python
def _motion_guard(self, image):
    small = self._small(image)
    delta = np.max(np.abs(small.astype(np.int16) - self._reference_small.astype(np.int16)), axis=2)
    luma = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # This is change detection, not semantic recognition of new robot parts.
    changed = (delta > 28) | ((luma < self._reference_luma * 0.88)
                             & (self._reference_luma - luma > 10))
    fraction = float(changed[self._trusted_small].mean()) if self._trusted_small.any() else 0.0
    if fraction > 0.5:
        self.invalidate("More than half of the trusted tabletop changed; camera/scene/lighting may have changed")
        raise SceneChangedError(self._invalid_reason + "; initialize again")
    # A new cast shadow can darken an old distractor without changing its
    # colour identity. Do not restore that distractor as "new foreground".
    current = small.astype(np.float32)
    scale = np.einsum("ijk,ijk->ij", current, self._reference_float) / self._reference_energy
    residual = np.max(np.abs(current - self._reference_float * scale[:, :, None]), axis=2)
    darkening_only = (scale > 0.2) & (scale < 1) & (residual < 12)
    changed = expand((delta > 28) & ~darkening_only, 2)
    h, w = image.shape[:2]
    guard = cv2.resize(changed.astype(np.uint8), (w, h),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    return guard & self._cache["erase"], fraction
```

其中两个判断服务于不同目的：

1. 可信桌面上大面积变化超过 50%，认为缓存可能失效，禁用旧会话；不会悄悄重新调用云端。
2. `delta > 28` 的颜色变化可能是新前景；如果只是亮度缩小且 RGB 比例近似不变，就当作纯暗化排除，避免新阴影把旧干扰物重新贴回来。

**这一步的结果：** 原尺寸 `motion_guard`，仅在旧 erase 内生效。它不理解“这是机械臂还是新增杂物”，低对比度物体也可能漏掉。当前已有机器人模型时，可额外传入当前 `protect_mask`，与内部保护取并集。

![同一第 32 帧：左是当前红苹果掩码，中间是颜色变化保护，右是实际处理结果。目标 mask 与变化 mask 来源不同。](docs/assets/workflow/figures/12_tracking_masks.jpg)

**结果解读：** 同一第 32 帧：左是当前红苹果掩码，中间是颜色变化保护，右是实际处理结果。目标 mask 与变化 mask 来源不同。

下面是**另一段独立用例**：新增一条模拟前景，检查首帧没有它时，变化保护是否能保住它。不要把这张图误认为前一张移动水果帧。

![左：后进入画面的条形前景；中：它触发的变化保护；右：实际输出。它不是实拍机械臂，也不代表通用机器人识别能力。](docs/assets/workflow/figures/13_new_foreground.jpg)

**结果解读：** 左：后进入画面的条形前景；中：它触发的变化保护；右：实际输出。它不是实拍机械臂，也不代表通用机器人识别能力。

**交给下一步：** tracked_keep、motion_guard，以及可选的外部 protect_mask。

## 14. process_frame：把当前画面、保护区和缓存背景合成

**先想一个问题：跟踪、变化保护、外部机器人 mask 意见不同怎么办？**

它们取并集：任何一个要求保护，该点就沿用当前画面。于是错误保护会让杂物露出来，漏掉保护会伤到目标；最终合成没有再做语义裁判。last_report 只是执行时间与状态，不是识别质量评分。


**输入：** 当前 RGB；可选采集时间戳和外部保护掩码。这里不输入 prompt，也不重新做语义盘点。

完整入口代码如下，和前面的组件连起来看，就能确定每帧究竟调用了什么：

实现位置：[paint.py · VisualPreprocessor.process_frame](paint.py#L950)，第 950～1006 行原样摘录。

```python
def process_frame(self, image, *, timestamp=None, protect_mask=None, details=None):
    """Return current cleaned RGB; no I/O, API calls, LaMa or full shadow fitting.

    Optional protect_mask can carry a current robot mask from another sensor
    or segmentation system. It is not required for first-frame initialization.
    Pass monotonically increasing capture timestamps when available.
    """
    start = perf_counter()
    if not self._ready:
        raise SceneChangedError(self._invalid_reason + "; initialize or load a valid cache")
    check_image(image)
    if image.shape != self._cache["reference"].shape:
        raise ValueError("Frame size changed; initialize again with the new camera geometry")
    timestamp = self._timestamp(timestamp)
    if timestamp is not None and self._last_timestamp is not None and timestamp <= self._last_timestamp:
        raise ValueError("Capture timestamps must increase; stale/out-of-order frame rejected")
    if protect_mask is not None:
        check_mask(protect_mask, image.shape[:2], "protect_mask")
    if details is not None and not isinstance(details, dict):
        raise ValueError("details must be a dict or None")
    guard, changed_fraction = self._motion_guard(image)
    guard_end = perf_counter()
    next_index = self._frame_index + 1
    try:
        masks = (self._tracker.update(image, next_index) if self._tracker is not None
                 else np.zeros((0, *image.shape[:2]), dtype=bool))
    except Exception:
        self.invalidate("Video tracking failed; its state cannot be reused")
        raise
    tracked = expand(np.any(masks, axis=0), self.margin) if len(masks) else np.zeros(image.shape[:2], bool)
    keep = tracked | guard
    if protect_mask is not None:
        keep |= protect_mask
    tracking_end = perf_counter()
    result = paint(image, background=self._cache["background"],
                   erase_mask=self._cache["erase"], keep_mask=keep)
    end = perf_counter()
    self._frame_index = next_index
    if timestamp is not None:
        self._last_timestamp = timestamp
    self.last_report = {
        "frame_index": next_index, "capture_timestamp": timestamp,
        "guard_seconds": guard_end - start,
        "tracking_seconds": tracking_end - guard_end,
        "compositing_seconds": end - tracking_end,
        "processing_seconds": end - start,
        "api_requests": 0, "background_generations": 0,
        "tracking_precision": self.tracking_precision,
        "trusted_table_changed_fraction": changed_fraction,
        "absent_object_ids": [i for i, mask in zip(self._safe_ids, masks) if not mask.any()],
    }
    if details is not None:
        details.update({"tracked_masks": masks, "tracked_keep": tracked,
                        "motion_guard": guard, "keep": keep,
                        "erase": self._cache["erase"] & ~keep})
    self.last_report["processing_seconds"] = perf_counter() - start
    return result
```

![左：首帧已生成的缓存背景；中：当前画面；右：本帧输出。红苹果在新位置，保留对象来自当前图像而非首帧贴图。](docs/assets/workflow/figures/14_online_output.jpg)

**结果解读：** 左：首帧已生成的缓存背景；中：当前画面；右：本帧输出。红苹果在新位置，保留对象来自当前图像而非首帧贴图。

核心关系可读成：`current_keep = tracked_keep | motion_guard | optional_protect_mask`，仍由 `paint()` 使用 `cached_erase & ~current_keep` 替换像素。代码会返回新的 RGB 数组，不修改当前输入。

**这一步的结果：** 可以交给 VLA 的当前观测图像，以及 `last_report` 中的帧编号、采集时间、guard/tracking/compositing 耗时、缺失跟踪实例编号。`absent_object_ids` 是诊断信息，不能单靠它保证物体没有跟错。

在线没有再做完整阴影拟合。移动目标的新阴影如果进入旧擦除区，可能被裁掉；当前优先保证对象本体保护和干扰抑制，不保证动态投影的完整重建。

**交给下游：** 当前图像 + 对应采集时刻的机器人状态 + prompt，按所用 VLA 的 observation 格式组装。本仓库到 RGB 数组为止。

## 15. 实际接入：首帧、连续帧、缓存恢复和状态失效

**先想一个问题：为什么初始化后应重新采集最新帧？**

初始化可能已过去数秒，首帧已旧。VLA 要的是当前图像与对应时刻的机器人 state；timestamp 只能拒绝乱序，不能让旧图片自动变新。恢复磁盘缓存也只是重建参考记忆，不知道进程结束后目标移动到了哪里。


### 15.1 Python 调用示例

以下 `camera_frames`、`first_rgb` 和机器人 state 由你的相机/机器人代码提供；不是本项目自带的采集器。RGB 为 uint8 H×W×3，时间戳单位秒且递增。

```python
from paint import VisualPreprocessor

with VisualPreprocessor(device="cuda:0") as visual:
    visual.initialize(
        first_rgb,
        prompt,
        cache_dir="results/episode_001/cache",
        stages_dir="results/episode_001/initialization",
    )
    # 初始化可能持续数秒。之后应采集最新帧，而不是把旧首帧当当前观测。
    for current_rgb, capture_seconds in camera_frames:
        clean_rgb = visual.process_frame(current_rgb, timestamp=capture_seconds)
        # 根据你的 VLA 接口，将 clean_rgb 与同一时刻 state、prompt 组装。
        # 本模块不生成动作，也不在这里实现 50 步 chunk 的排队/融合。
```

同一实例包含视频状态，要由一个视觉线程顺序使用。保持最新观测，不要积压旧相机帧。VLA 推理与控制线程怎样并行由下游负责。

### 15.2 恢复缓存，省掉场景准备

调用示例：

```python
with VisualPreprocessor.load_cache("results/episode_001/cache") as visual:
    clean_rgb = visual.process_frame(current_rgb, timestamp=capture_seconds)
```

下面是实际恢复实现：

实现位置：[paint.py · VisualPreprocessor.load_cache](paint.py#L1024)，第 1024～1069 行原样摘录。

```python
@classmethod
def load_cache(cls, folder, device="cuda:0", *, precision="auto"):
    """Restore first-frame products offline; seed a new resident video tracker."""
    start = perf_counter()
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("cache_version") != CACHE_VERSION:
        raise ValueError("Unsupported visual cache version")
    data_path = folder / "scene_cache.npz"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest.get("data_sha256"):
        raise ValueError("Visual cache checksum mismatch")
    scene = parse_scene(json.dumps(manifest["scene"], ensure_ascii=False))
    with np.load(data_path, allow_pickle=False) as values:
        cache = {key: values[key] for key in (
            "reference", "background", "erase", "keep", "workspace", "all_objects", "objects")}
    check_image(cache["reference"])
    check_image(cache["background"])
    shape = cache["reference"].shape
    if cache["background"].shape != shape or list(shape) != manifest["image_shape_hwc"]:
        raise ValueError("Visual cache image shapes do not match")
    for key in ("erase", "keep", "workspace", "all_objects"):
        check_mask(cache[key], shape[:2], key)
    if cache["objects"].dtype != np.bool_ or cache["objects"].shape != (len(scene["objects"]), *shape[:2]):
        raise ValueError("Visual cache object masks do not match scene")
    margin = manifest.get("margin_pixels")
    if type(margin) is not int or not 1 <= margin <= max(shape[:2]):
        raise ValueError("Visual cache has an invalid mask margin")
    if not isinstance(manifest.get("prompt"), str) or not manifest["prompt"].strip():
        raise ValueError("Visual cache has no valid task prompt")
    instance = cls(device, model=manifest.get("model"), precision=precision)
    instance._cache, instance.scene, instance.margin = cache, scene, margin
    instance.prompt = manifest["prompt"]
    try:
        instance._start_tracking()
    except Exception:
        instance.close()
        raise
    instance._ready = True
    instance._invalid_reason = ""
    instance.initialization_report = {
        "mode": "restored_cache", "api_requests": 0, "background_generations": 0,
        "initialize_seconds": perf_counter() - start,
        "tracked_object_ids": list(instance._safe_ids),
        "tracking_precision": instance.tracking_precision,
    }
    return instance
```

**恢复后的结果：** 场景数组从 npz 载入，并用参考帧重新建立视频跟踪记忆；不需要 API Key，不运行 LaMa。它不是恢复上次进程结束时的动态位置状态。

版本、哈希、数组类型/尺寸和任务元数据需要通过检查。`allow_pickle=False`；本机缓存目录必须和场景一致，不能拿水果桌面缓存处理另一台相机。

### 15.3 何时不能继续使用旧缓存

实现位置：[paint.py · VisualPreprocessor.invalidate](paint.py#L1071)，第 1071～1073 行原样摘录。

```python
def invalidate(self, reason="Camera, task or distractor layout changed"):
    self._ready = False
    self._invalid_reason = str(reason)
```

实现位置：[paint.py · VisualPreprocessor.close](paint.py#L1081)，第 1081～1084 行原样摘录。

```python
def close(self):
    self.invalidate("VisualPreprocessor is closed")
    self._drop_tracker()
    self._cache = None
```

| 状态 / 输入 | 行为 |
|---|---|
| 未初始化、已关闭或已失效 | `process_frame()` 拒绝处理 |
| 尺寸改变 | 报错，要求用新相机几何重新初始化 |
| 已提供但乱序的时间戳 | 拒绝，避免旧帧推进视频记忆 |
| mask 类型/尺寸错误 | 在模型推进前拒绝 |
| 大面积可信桌面变化 | 抛出 SceneChangedError，旧会话禁用 |
| 跟踪运行发生异常 | 会话失效，不能继续复用不确定的视频状态 |
| 目标完全遮挡 | 可能出现空通道并记入 absent_object_ids；需要下游判断是否继续 |
| 调用者知道相机/任务/杂物布局改变 | 显式 invalidate，再对新首帧 initialize |

变化检查不是完整的相机位姿或场景变化检测器，不保证发现每次移动。新任务与新布局应重新初始化。

## 16. 命令行、阶段文件与保存时机

### 16.1 主要参数

| 入口 | 参数 | 作用 |
|---|---|---|
| 单图 | `--image / --prompt` | 必填 |
| 单图 | `--output` | 默认 results/output.png；不能和输入相同 |
| 单图 | `--stages-dir` | 默认输出目录/runs/时间戳；必须新建或为空 |
| 在线 | `--video` 或 `--frames-dir` | 回放真实提供的视频/图片序列，二选一 |
| 在线 | `--prompt` | 新任务初始化必填 |
| 在线 | `--cache` | 恢复已有缓存，跳过云端与背景生成 |
| 在线 | `--output-dir` | 新的或空的输出目录，不能位于输入图片目录内 |
| 在线 | `--precision` | auto / float32 / bfloat16，仅影响视频跟踪 |
| 在线 | `--save-every` | 默认 1 保存每帧；N 每 N 帧保存；0 不保存逐帧快照 |
| 在线 | `--max-frames` | 输入帧数上限，包含第一帧 |
| 公共 | `--device` | 默认 cuda:0，不支持 CPU 模型推理 |
| 公共初始化 | `--model / --base-url` | 覆盖 VLM 设置；恢复缓存时不使用 |

图片序列按文件名排序，建议零填充。真实相机 SDK 通过 Python 数组接口接入；CLI 没有内置机器人驱动。输入目录应只放相机帧，不要把混有 keep/erase 掩码的输出目录当作原始输入。

```bash
# 相同场景的已有缓存回放，不再请求云端。
./run.sh online --video observation.mp4   --cache results/episode_001/cache   --output-dir results/episode_001_replay
```

### 16.2 结果如何对应到上文

| 文件 | 对应步骤 / 含义 |
|---|---|
| `00_input.png` | 2：原尺寸处理输入 |
| `01_api_input.jpg / 01_api_response.json` | 3～4：真实上传 JPEG、模型 o/w/m |
| `02_detections.jpg / scene.json` | 4：框、keep、编号和像素坐标 |
| `03_objects_* / objects/*.png` | 5：本体分割和每个实例 |
| `04_shadows_* / shadows/*.png` | 6：原始阴影估计，不等于清理后的 keep |
| `05_all_objects/keep/erase/workspace_mask.png` | 7：实际计算所用的各张 mask |
| `05_task_overlay.jpg` | 7：红色擦除、绿色保护的检查图 |
| `06_visible_table.png` | 8：遮挡区域清零后的原图 |
| `06_lama_input/mask.png` | 8：缩放 padding 后的网络输入 |
| `07_lama_raw.png` | 8：颜色匹配前，已经保留已知桌面的候选 |
| `08_table_color_field.png` | 9：浮点颜色场的取整可视化 |
| `09_background.png / 10_output.png` | 9～10：最终背景与首帧结果 |
| `preview.jpg / report.json` | 首帧六图总览和运行参数/计时 |
| `cache/manifest.json / scene_cache.npz` | 11：可恢复缓存 |
| `frames/000001.png` 等 | 14：每一帧当前结果 |
| `frames/000001_keep/erase/motion_guard.png` | 14：该帧在线诊断 mask |
| 在线根目录 `report.json` | 初始化/恢复信息、逐帧记录和 p50/p95 |

首帧阶段归档发生在完整首帧计算成功后，不是边算边保存。中途失败时，阶段目录可能为空；旧的 results/output.png 也可能仍在，要以本次成功提示和运行目录判断。

Python 单图 process() 和在线 process_frame() 都返回数组。是否归档由调用参数决定；在线函数本身不编码文件。CLI 单图和新在线初始化默认归档首帧；在线快照按 save-every 控制。

新初始化的第一帧不计入 online_frame_count；恢复缓存后，回放的第一帧本身就是在线处理，因此计入该数量。

## 17. 分辨率与性能：不要把不同口径混为一谈

**先想一个问题：30 fps 的演示视频，为什么不等于每秒 30 次新视觉推理？**

编码帧率和新结果频率不同。演示按实测处理耗时重复显示同一结果，直到下一次返回，没有多算处理帧。

作为调度算例，50 步动作以 50 Hz 执行共有 1 秒；第 25 步才开始新观测只剩 0.5 秒缓冲。假设视觉 150 ms、VLA 250 ms、通信调度 50 ms，总共 450 ms，才有可能赶上；后两项是假设，不是本仓库实测，本项目也没有实现动作块融合。正常帧耗时不能约束丢失跟踪后重初始化的长尾。


### 17.1 每个阶段的尺寸

以下均为宽×高；原尺寸数组的 shape 则是高×宽×通道。

| 阶段 | 规则 | 本例 |
|---|---|---|
| 原始 RGB | EXIF 转正后原尺寸 | 1272×1591 |
| API | 最长边 ≤640，JPEG 85 | 512×640 |
| 图像 SAM2 | 模型 image_size，独立缩放框 | 1024×1024 |
| 阴影工作图 | 宽度 ≤640，按比例计算高度 | 640×800 |
| LaMa | 最长边 ≤1024，再补成 8 的倍数 | 819×1024 → 824×1024 |
| 颜色场粗网格 | 宽 160 | 160×200 |
| 视频 SAM2 | 每个当前帧重新编码为模型尺寸 | 1024×1024 |
| 最终 mask、背景、RGB | 恢复/保持原尺寸 | 1272×1591 |

SAM2、LaMa 使用 CUDA；OpenCV、NumPy、SciPy 和图像编码仍有 CPU 操作。“GPU 版本”不表示每个步骤都在显卡上。

### 17.2 与本文图像对应的计时

以下是整理前已保存的运行测量；合并后算法和输出已做回归验证。这些数值用于理解量级，不是一次新的速度测试。

| 首帧场景步骤 | 本次耗时 |
|---|---:|
| VLM 编码、请求与解码 | 1.466 s |
| 图像 SAM2、阴影与任务 mask | 5.554 s |
| LaMa 与桌面颜色约束 | 2.218 s |
| paint | 0.003 s |
| 场景计算合计 | 9.240 s |
| 首帧阶段归档 | 1.515 s |

相同初始化测试中，initialize() 含视频跟踪准备、阶段保存与缓存写出共 11.916 s；不包含 Python/库启动及创建类实例。

| 最终在线实现，52 帧性能样本 | 耗时 |
|---|---:|
| 平均 | 144.62 ms |
| p50 | 150.60 ms |
| p95 | 153.89 ms |

设备为 NVIDIA GeForce RTX 5060 Laptop GPU，两个保留实例，视频 BF16。在线计时包含变化保护、当前帧视频跟踪与合成，不含解码、文件保存、首帧准备和 VLA。样本为静态 12 帧、目标合成移动 32 帧、新增前景 8 帧。

[首帧报告](docs/assets/workflow/first_frame/report.json) · [最终在线逐帧报告](docs/assets/workflow/evidence/streaming_validation.json)

**真实场景速度仍需真实视频验证。** 当前时间里每帧确实运行视频模型，并不是只测 1～2 ms 的贴图；相同尺寸/实例数的计算量相近，但遮挡、跟踪失效、重新初始化和与 VLA 共用 GPU 都会影响可用输出速度。处理快不等于处理正确。

早先“冷启动约 18 秒、模型复用约 10 秒”测的是单图完整重算和保存，不是这里的缓存逐帧路径。当前架构节省的是重复场景计算，而不只是权重读取。

## 18. 用失败案例说明在线缓存的边界

下面不是首帧或前面的移动红苹果帧，而是另一段每帧重新摆放干扰物的合成测试。任务仍保留红苹果和柠檬，但原 erase 已经不对应新杂物的位置。

![左：干扰物换到新位置；右：程序真实输出。旧位置只被局部替换，新位置的杂物大量残留。](docs/assets/workflow/figures/15_random_failure.jpg)

**结果解读：** 左：干扰物换到新位置；右：程序真实输出。旧位置只被局部替换，新位置的杂物大量残留。

| 场景 | 测试帧数 | 平均在线耗时 | 杂物像素替换比例 |
|---|---:|---:|---:|
| 固定干扰物、移动目标/前景 | 100 | 157.49 ms | 99.17% |
| 干扰物每帧随机换位 | 40 | 160.76 ms | 6.54% |

像素替换比例只表示合成杂物区域有多少像素改变，不等于语义识别或机器人成功率。随机换位后虽然仍然很快，但效果不对。当前实现不应被当作动态干扰物擦除方案。

[观看完整 26 秒对照视频](docs/assets/workflow/evidence/speed_demo.mp4) · [140 帧测试原始记录](docs/assets/workflow/evidence/speed_demo_report.json)

视频按实测处理耗时回放，含说明卡；所有源帧都实际处理，合成器已知的掩码没有传给在线处理器。它仍然不是实拍摄像机或真实机器人实验。

| 场景变化 | 当前能力与处置 |
|---|---|
| 保留目标正常移动 | 使用视频模型更新轮廓；复杂旋转、遮挡和快速运动仍待真实验证 |
| 首帧没出现的前景进入 | 有保守变化保护；不是通用语义识别，低对比度有漏检风险 |
| 干扰物移动或新增 | 不能保证擦除；重新初始化或另做动态干扰物定位/分割 |
| 相机移动 | 旧背景坐标失效，应重新初始化 |
| 照明大幅变化 | 基础变化检查可能禁用缓存；不保证识别全部光照变化 |
| 移动目标新阴影覆盖旧擦除区 | 可能被裁掉，不保证动态阴影连续 |
| 非目标其实是必要障碍 | 保留判定由 VLM 任务语义负责，不能只因视觉不重要就保证物理可忽略 |

## 19. 环境、代码阅读顺序与排错路径

### 19.1 运行环境与模型

```text
paint_study/
├── paint.py              # 全部处理逻辑、在线接口与统一 CLI
├── run.sh                # 环境设置和启动
├── requirements.txt
├── README.md             # 运行与接口速查
├── WORKFLOW.md           # 本文：按步骤看效果和源码
├── input.png
├── models/
│   ├── sam2.1-tiny/       # 本体分割和视频跟踪
│   └── big-lama.pt        # 背景补全
├── .deps/                # 必要 Python 依赖
├── .gpu-runtime/lib/     # 本机 GPU 运行库
├── api_config.local.json # 私有配置
├── docs/assets/workflow/ # 本文配图与证据，不能当作冗余测试结果删除
└── results/
    ├── cache/            # 保留的一份最近验证缓存
    └── output.png        # 与该缓存对应的首帧结果
```

云端 VLM 不加载到本地，旧本地 Qwen 权重已经移除。项目没有训练模型权重。Python 解释器路径固定在 run.sh，迁移机器时需要调整并准备兼容的 CUDA PyTorch，依赖与模型恢复命令见 [README](README.md)。

### 19.2 沿着结果倒查问题

| 看到的问题 | 先看哪一步 | 重点文件/变量 |
|---|---|---|
| 保留对象错了或漏了整个物体 | 4 | API JSON、框和 keep |
| 框对，但轮廓不对 | 5 | objects/实例 mask |
| 水果消失，桌面留着投影 | 6～7 | 原始阴影、keep 与 erase |
| 背景纹理不自然 | 8 | LaMa 输入/mask 与 raw 候选 |
| 补全色块和桌面不匹配 | 9 | 颜色场与匹配后背景 |
| 目标经过旧擦除区时缺一块 | 12～14 | 当前 tracked mask、motion_guard、最终 keep |
| 随机新位置杂物仍在 | 18 | 静态 erase 假设被破坏，不是单纯调快即可解决 |
| 输出文件存在但其实没更新 | 16 | 本次错误、时间戳目录和成功提示；可能看到旧文件 |
| 在线结果一直落后于现实 | 15、17 | 采集时间、帧队列、处理/VLA 延迟及下游时间对齐 |

建议直接在 paint.py 内按编号分区顺序阅读：配置 → 场景理解/分割 → 阴影 → 背景/合成 → 首帧编排 → 在线会话 → CLI。对外只需 process()，或者 VisualPreprocessor.initialize() / process_frame()；无需再跨多个项目模块查找。

代码摘录的行号和哈希、图像来源及诊断图生成方式，记录在 [素材溯源](docs/assets/workflow/provenance.json) 与 [代码摘录索引](docs/assets/workflow/code_excerpts.json)。本次整理只合并代码组织和统一入口，首帧与连续 10 帧在线结果已和整理前逐像素对照通过；没有重新调用付费 API。历史运行报告保留原始字段与源码哈希，仅用于溯源，不代表整理后的文件清单。

