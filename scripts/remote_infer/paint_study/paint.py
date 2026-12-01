"""GPU visual preprocessing: process() for one image; VisualPreprocessor for frames.

Read in order: API grounding -> masks -> background -> first-frame preparation
-> online tracking/compositing -> command-line entry. No local VLM is loaded.
"""
import argparse
import base64
import gc
import io
import json
import os
import sys
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.5-35b-a3b"
API_CONFIG_PATH = ROOT / "api_config.local.json"
CACHE_VERSION = 1



GROUNDING_PROMPT = """完整盘点桌面：逐一输出图中所有物体，包含目标和所有无关物体，不能只输出目标。任务只决定k，不得改变物体列表。
只输出JSON：{"o":[["名称",x1,y1,x2,y2,k]],"w":[0,0,1000,1000],"m":[]}。
o每行固定6项：简短名称、紧贴物体本体且不含阴影的归一化xyxy坐标(0~1000)、保留标记k。k只能为0或1：任务目标/目的地/必要夹爪障碍=1，无关物体=0。w是桌面矩形。m是任务要求但不存在的物体名称。不要解释。
任务：
"""


# 1. 配置与数据校验


def check_image(image, name="image"):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must be RGB uint8 HxWx3")


def check_mask(mask, shape, name="mask"):
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError(f"{name} must be a boolean mask matching image HxW")


def require_cuda(device):
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Only CUDA devices are supported, e.g. cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use ./run.sh to load the local GPU runtime.")
    torch.cuda.set_device(target)
    return str(target)


def _release_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def api_config(model=None, base_url=None):
    settings = {}
    if API_CONFIG_PATH.exists():
        try:
            settings = json.loads(API_CONFIG_PATH.read_text())
        except (OSError, ValueError):
            raise ValueError("无法读取 api_config.local.json，请检查文件权限和 JSON 格式") from None
        if not isinstance(settings, dict) or any(not isinstance(settings.get(k, ""), str)
                                               for k in ("api_key", "model", "base_url")):
            raise ValueError("api_config.local.json 的 api_key、model、base_url 必须为字符串")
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


# 2. 首帧：云端理解、定位与本体分割


def _image_data_url(image):
    picture = Image.fromarray(image)
    picture.thumbnail((640, 640), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _json_object(text):
    """Accept JSON or a fenced JSON object; never guess missing fields."""
    if not isinstance(text, str):
        raise ValueError("VLM returned non-text content")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("VLM did not return a JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("VLM returned invalid/truncated JSON; no pixels were changed") from exc
    if not isinstance(value, dict):
        raise ValueError("VLM must return a JSON object")
    return value


def _check_box(box):
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("Expected a normalized xyxy box")
    if any(type(value) not in (int, float) for value in box):
        raise ValueError("Box coordinates must be numbers, not booleans or strings")
    a = np.asarray(box)
    if a.dtype.kind not in "ifu" or not np.isfinite(a).all() or (a < 0).any() or (a > 1000).any():
        raise ValueError("Box coordinates must be finite numbers in [0,1000]")
    if not (a[0] < a[2] and a[1] < a[3]):
        raise ValueError("Box must have positive width and height")


def parse_scene(text):
    """Validate model output before it is allowed to control pixel replacement."""
    scene = _json_object(text)
    if not isinstance(scene, dict) or not isinstance(scene.get("objects"), list):
        raise ValueError("VLM scene must contain an objects list")
    if not 1 <= len(scene["objects"]) <= 64:
        raise ValueError("Expected 1..64 visible objects on the table")
    for item in scene["objects"]:
        if not isinstance(item, dict) or not isinstance(item.get("label"), str) or not item["label"].strip():
            raise ValueError("Each object needs a nonempty label")
        if type(item.get("keep")) is not bool:
            raise ValueError("Object keep flags must be JSON booleans")
        _check_box(item.get("bbox"))
    _check_box(scene.get("workspace_bbox"))
    missing = scene.get("missing_targets")
    if not isinstance(missing, list) or any(not isinstance(x, str) for x in missing):
        raise ValueError("missing_targets must be a list of names")
    if missing:
        raise ValueError("Requested objects were not found: " + ", ".join(missing))
    return scene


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


def _ask(session, endpoint, key, model, image_url, text, max_tokens):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": text}]}],
        "response_format": {"type": "json_object"},
        "enable_thinking": False, "stream": False,
        "temperature": 0, "max_tokens": max_tokens,
    }
    try:
        response = session.post(endpoint, json=payload,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            timeout=(10, 90), allow_redirects=False)
    except requests.Timeout:
        raise RuntimeError("百炼 API 请求超时，请检查网络或稍后重试") from None
    except requests.RequestException:
        raise RuntimeError("无法连接百炼 API，请检查 DASHSCOPE_BASE_URL 和网络") from None
    try:
        if response.status_code != 200:
            hints = {400: "请核对模型是否支持视觉输入、非思考模式和 JSON 输出",
                     401: "请检查 API Key 及所属地域", 403: "请检查模型权限与账户状态",
                     404: "请检查模型名称与接口地址", 429: "调用限流，请稍后重试"}
            hint = hints.get(response.status_code, "服务暂时不可用，请稍后重试")
            # Do not print the response body: a gateway can echo credentials or image data.
            raise RuntimeError(f"百炼 API HTTP {response.status_code}：{hint}")
        try:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("百炼返回内容被截断，未执行图像修改")
            content = choice["message"]["content"]
        except (ValueError, KeyError, TypeError, IndexError):
            raise RuntimeError("百炼返回格式异常，缺少有效的 choices/message/content") from None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("百炼未返回有效文本，可能拒绝了请求")
        return _json_object(content)
    finally:
        response.close()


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


def pixel_box(box, shape):
    _check_box(box)
    h, w = shape[:2]
    a = np.asarray(box, dtype=float) * [w / 1000, h / 1000, w / 1000, h / 1000]
    return [int(np.floor(a[0])), int(np.floor(a[1])),
            min(w, int(np.ceil(a[2]))), min(h, int(np.ceil(a[3])))]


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


# 3. 首帧：阴影与任务掩码


def expand(mask, radius):
    if radius <= 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def estimate_shadows(image, object_masks, workspace):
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
    # Coarse bright quantiles suppress dark wood grain and cast-shadow samples.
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
    weights = np.ones(len(b))
    for _ in range(12):
        root = np.sqrt(weights)
        coef = np.linalg.lstsq(a * root[:, None], b * root, rcond=None)[0]
        error = b - a @ coef
        # Asymmetric robust fit favors illuminated table over shadow-darkened cells.
        weights = np.where(error >= 0, 0.8, 0.2) / np.maximum(np.abs(error), 0.035)
    predicted = np.exp(design @ coef)
    ratio = luma / np.maximum(predicted, 1)
    candidate = (ratio < 0.85) & roi & ~foreground
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
    count, components, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
    nearby = expand(foreground, max(6, round(sw * 0.025)))
    selected = np.zeros((sh, sw), bool)
    for label in range(1, count):
        part = components == label
        if stats[label, cv2.CC_STAT_AREA] >= 20 and np.any(part & nearby):
            selected |= part
    # Estimate a shared cast direction from the preliminary nearest associations.
    # Pure nearest-object assignment cuts long shadows in half when another
    # object is nearby. Back-projecting along the inferred light direction keeps
    # the shadow attached to its caster, including merged shadow components.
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
            length = np.linalg.norm(vector)
            if length > 3:
                directions.append(vector / length)
    if directions:
        direction = np.median(directions, axis=0)
        direction /= max(np.linalg.norm(direction), 1e-6)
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
    shadows = []
    for i, mask in enumerate(masks, 1):
        ys, xs = np.nonzero(mask)
        reach = 1.8 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        part = selected & (nearest == i) & (distance < reach)
        part = expand(part, 4) & roi & ~foreground
        shadows.append(cv2.resize(part.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool))
    return np.stack(shadows), direction if directions else None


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


# 4. 首帧：背景补全与像素合成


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


def match_table_appearance(image, empty_background, remove, texture_sigma=24, grid_width=160):
    valid=~remove
    field=table_color_field(image,valid,grid_width=grid_width)
    generated=empty_background.astype(np.float32)
    texture=generated-cv2.GaussianBlur(generated,(0,0),texture_sigma)
    candidate=np.clip(np.rint(field+texture),0,255).astype(np.uint8)
    result=image.copy()
    result[remove]=candidate[remove]
    return result,field


def build_background(image, all_objects_mask, model_path, device="cuda:0", max_side=1024, *, details=None):
    """Infer the hidden tabletop; visible pixels stay unchanged."""
    check_image(image)
    check_mask(all_objects_mask, image.shape[:2], "all_objects_mask")
    if all_objects_mask.all():
        raise ValueError("Need visible table pixels to build a background")
    device = require_cuda(device)
    model = torch.jit.load(str(model_path), map_location=device).eval()
    try:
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
        with torch.inference_mode():
            prediction = model(tensor.to(device), mask_tensor.to(device))
        output = prediction[0, :, :sh, :sw].permute(1, 2, 0).cpu().numpy()
        output = np.clip(np.rint(output * 255), 0, 255).astype(np.uint8)
        canvas = cv2.resize(output, (w, h), interpolation=cv2.INTER_CUBIC)
        raw = paint(image, background=canvas, erase_mask=all_objects_mask,
                    keep_mask=np.zeros((h, w), bool))
        background, color_field = match_table_appearance(image, raw, all_objects_mask)
        if details is not None:
            details.update({"visible_table": visible, "network_input": resized,
                            "network_mask": mask, "raw_background": raw,
                            "table_color_field": color_field})
        return background
    finally:
        del model
        _release_cuda()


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


# 5. 首帧编排与阶段保存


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


def prepare_scene(image, prompt, device="cuda:0", *, model=None, base_url=None,
                  stages_dir=None, preserve_robot=False):
    """Compute first-frame masks/background; optionally archive the original stages."""
    check_image(image)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    _, model, _ = api_config(model, base_url)
    device = require_cuda(device)
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    if stages_dir is not None:
        stages_dir = Path(stages_dir)
        if stages_dir.exists() and (not stages_dir.is_dir() or any(stages_dir.iterdir())):
            raise ValueError("stages_dir must be a new or empty directory")
        stages_dir.mkdir(parents=True, exist_ok=True)
    api_details = {} if stages_dir is not None else None
    mask_details = {}
    background_details = {} if stages_dir is not None else None
    start = perf_counter()
    print(f"[1/4] Alibaba VLM API ({model}): locating objects and selecting targets...", flush=True)
    scene = ground_scene(image, prompt, model=model, base_url=base_url, artifacts=api_details,
                         preserve_robot=preserve_robot)
    vlm_end = perf_counter()
    print("Objects: " + ", ".join(f"{x['label']}={'keep' if x['keep'] else 'erase'}"
                                 for x in scene["objects"]), flush=True)
    print("[2/4] SAM2 + automatic shadow masks...", flush=True)
    objects = segment_objects(image, scene, ROOT / "models/sam2.1-tiny", device)
    masks = build_task_masks(image, scene, objects, details=mask_details)
    masks_end = perf_counter()
    print("[3/4] LaMa + tabletop appearance...", flush=True)
    background = build_background(image, masks["all_objects"], ROOT / "models/big-lama.pt", device,
                                  details=background_details)
    background_end = perf_counter()
    print("[4/4] Compositing...", flush=True)
    result = paint(image, background=background, erase_mask=masks["erase"], keep_mask=masks["keep"])
    end = perf_counter()
    timings = {"vlm_seconds": vlm_end - start, "masks_seconds": masks_end - vlm_end,
               "background_seconds": background_end - masks_end, "paint_seconds": end - background_end,
               "processing_total_seconds": end - start}
    print(f"VLM {vlm_end - start:.2f}s | masks {masks_end - vlm_end:.2f}s | "
          f"background {background_end - masks_end:.2f}s | processing total {end - start:.2f}s", flush=True)
    if stages_dir is not None:
        _save_stages(stages_dir, image, scene, objects, masks, mask_details, background_details,
                     api_details, background, result, prompt, model, device, timings)
        print(f"Stage output saving {timings['stage_saving_seconds']:.2f}s | stages: {stages_dir}", flush=True)
    return PreparedScene(scene, objects, masks, background, result, mask_details, timings, model)


def process(image, prompt, device="cuda:0", *, model=None, base_url=None, stages_dir=None):
    """Return RGB uint8 of the same size; only image and task prompt are needed."""
    return prepare_scene(image, prompt, device, model=model, base_url=base_url,
                         stages_dir=stages_dir).result


def _overlay(image, mask, color):
    result = image.copy()
    result[mask] = np.rint(image[mask] * 0.55 + np.asarray(color) * 0.45).astype(np.uint8)
    return result


def _save_stages(folder, image, scene, objects, masks, mask_details, background_details,
                 api_details, background, result, prompt, model, device, timings):
    start = perf_counter()

    def save(name, array):
        if array.dtype == np.bool_:
            array = array.astype(np.uint8) * 255
        elif array.dtype != np.uint8:
            array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path, compress_level=1)

    save("00_input.png", image)
    (folder / "01_api_input.jpg").write_bytes(api_details["api_input_jpeg"])
    (folder / "01_api_response.json").write_text(
        json.dumps(api_details["api_response"], ensure_ascii=False, indent=2))
    with Image.open(io.BytesIO(api_details["api_input_jpeg"])) as api_image:
        api_size = list(api_image.size)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(16, image.shape[1] // 64))
    except OSError:
        font = ImageFont.load_default()
    boxes = Image.fromarray(image)
    draw = ImageDraw.Draw(boxes)
    draw.rectangle(pixel_box(scene["workspace_bbox"], image.shape), outline="deepskyblue", width=2)
    object_overlay = image.copy()
    palette = [(255, 80, 80), (70, 190, 255), (255, 190, 40),
               (160, 100, 255), (30, 220, 150), (240, 100, 210)]
    entries = []
    for i, (item, mask, shadow) in enumerate(zip(scene["objects"], objects, mask_details["shadow_masks"]), 1):
        box = pixel_box(item["bbox"], image.shape)
        color = "lime" if item["keep"] else "red"
        draw.rectangle(box, outline=color, width=max(2, image.shape[1] // 300))
        draw.text((box[0], max(0, box[1] - 25)), f"{i} {'KEEP' if item['keep'] else 'ERASE'}",
                  font=font, fill=color, stroke_width=1, stroke_fill="black")
        save(f"objects/{i:02d}_mask.png", mask)
        save(f"shadows/{i:02d}_mask.png", shadow)
        object_overlay = _overlay(object_overlay, mask, palette[(i - 1) % len(palette)])
        entries.append({"id": i, **item, "pixel_bbox": box,
                        "object_mask": f"objects/{i:02d}_mask.png", "shadow_mask": f"shadows/{i:02d}_mask.png"})
    boxes.save(folder / "02_detections.jpg", quality=92)
    Image.fromarray(object_overlay).save(folder / "03_objects_overlay.jpg", quality=92)
    save("03_objects_mask.png", np.any(objects, axis=0))
    shadow_union = np.any(mask_details["shadow_masks"], axis=0)
    save("04_shadows_mask.png", shadow_union)
    Image.fromarray(_overlay(image, shadow_union, (255, 180, 20))).save(
        folder / "04_shadows_overlay.jpg", quality=92)
    for name in ("all_objects", "keep", "erase"):
        save(f"05_{name}_mask.png", masks[name])
    save("05_workspace_mask.png", mask_details["workspace"])
    task_overlay = _overlay(_overlay(image, masks["erase"], (255, 40, 40)), masks["keep"], (30, 220, 90))
    Image.fromarray(task_overlay).save(folder / "05_task_overlay.jpg", quality=92)
    save("06_visible_table.png", background_details["visible_table"])
    save("06_lama_input.png", background_details["network_input"])
    save("06_lama_mask.png", background_details["network_mask"])
    save("07_lama_raw.png", background_details["raw_background"])
    save("08_table_color_field.png", background_details["table_color_field"])
    save("09_background.png", background)
    save("10_output.png", result)
    (folder / "scene.json").write_text(json.dumps({"workspace_bbox": scene["workspace_bbox"],
        "coordinate_system": "bbox normalized 0..1000; pixel_bbox original image xyxy",
        "objects": entries}, ensure_ascii=False, indent=2))

    width = 360
    height = round(image.shape[0] * width / image.shape[1])
    preview = Image.new("RGB", (width * 3, (height + 30) * 2), "white")
    caption = ImageDraw.Draw(preview)
    panels = [("Input", Image.fromarray(image)), ("VLM: green=keep / red=erase", boxes),
              ("Task masks", Image.fromarray(task_overlay)),
              ("LaMa before color matching", Image.fromarray(background_details["raw_background"])),
              ("Matched empty background", Image.fromarray(background)), ("Output", Image.fromarray(result))]
    for i, (label, panel) in enumerate(panels):
        x, y = (i % 3) * width, (i // 3) * (height + 30)
        caption.text((x + 6, y + 5), label, fill="black")
        preview.paste(panel.resize((width, height), Image.Resampling.LANCZOS), (x, y + 30))
    preview.save(folder / "preview.jpg", quality=92)
    timings["stage_saving_seconds"] = perf_counter() - start
    report = {"created_at": datetime.now().astimezone().isoformat(), "prompt": prompt,
        "model": model, "device": device, "gpu": torch.cuda.get_device_name(torch.device(device)),
        "image_shape_hwc": list(image.shape), "api_image_wh": api_size, "api_requests": 1,
        "cast_direction_xy": mask_details["cast_direction_xy"],
        "mask_margin_pixels": mask_details["margin_pixels"], "object_count": len(entries),
        "keep_count": sum(item["keep"] for item in scene["objects"]), "timings": timings,
        "timing_scope": "processing excludes stage-file saving; final --output encoding is separate",
        "notes": ["All masks/backgrounds are generated from this input; stage files are never read as inputs.",
                  "Shadow masks are raw per-instance estimates before keep-mask cleanup.",
                  "Color-field PNG is a rounded visualization of the float field.",
                  "JPEG overlays/previews are for inspection; numeric masks and final output are lossless PNG."]}
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


# 6. 在线：一次初始化，逐帧跟踪与合成


class SceneChangedError(RuntimeError):
    """The cached scene is no longer usable; initialize again with a fresh frame."""


class _StreamingTracker:
    """SAM2 video memory, seeded by first-frame masks; no per-frame model loading."""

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

    def _pixels(self, image):
        pixels = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].to(
            self.device, dtype=torch.float32) / 255
        pixels = functional.interpolate(pixels, (self.side, self.side), mode="bilinear",
                                         align_corners=False, antialias=True)
        mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return ((pixels - mean) / std)[0].to(self.dtype)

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

    def update(self, image, frame_index):
        return self._predict(image, frame_index)

    def close(self):
        self.session = None
        self.model = None


class VisualPreprocessor:
    """Fixed-camera visual front end: initialize once, process current frames in RAM.

    initialize() calls the VLM, image SAM2, shadow estimator and LaMa once.
    process_frame() runs resident SAM2 video tracking, a conservative image-change
    guard and binary compositing. It does not call cloud APIs or regenerate the
    background. The static distractors/camera/illumination must stay consistent.
    Instances are stateful and must be used sequentially by one inference worker.
    """

    def __init__(self, device="cuda:0", *, model=None, base_url=None, precision="auto"):
        self.device = require_cuda(device)
        if precision not in ("auto", "float32", "bfloat16"):
            raise ValueError("precision must be auto, float32 or bfloat16")
        supported = torch.cuda.is_bf16_supported()
        if precision == "bfloat16" and not supported:
            raise ValueError("This GPU does not support bfloat16 tracking; use float32")
        self.tracking_precision = ("bfloat16" if precision == "bfloat16" or
                                   (precision == "auto" and supported) else "float32")
        self._tracking_dtype = torch.bfloat16 if self.tracking_precision == "bfloat16" else torch.float32
        torch.set_num_threads(8)
        cv2.setNumThreads(1)
        self.model = model
        self.base_url = base_url
        self._ready = False
        self._tracker = None
        self._cache = None
        self._invalid_reason = "initialize() or load_cache() has not completed"
        self._frame_index = 0
        self._last_timestamp = None
        self.last_report = {}
        self.initialization_report = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def initialized(self):
        return self._ready

    @staticmethod
    def _timestamp(timestamp):
        if timestamp is None:
            return None
        if (isinstance(timestamp, (bool, np.bool_))
                or not isinstance(timestamp, (int, float, np.integer, np.floating))
                or not np.isfinite(timestamp)):
            raise ValueError("timestamp must be finite seconds, or None")
        return float(timestamp)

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

    def _small(self, image):
        return cv2.GaussianBlur(cv2.resize(image, self._guard_size,
                                           interpolation=cv2.INTER_AREA), (5, 5), 0)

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

    def invalidate(self, reason="Camera, task or distractor layout changed"):
        self._ready = False
        self._invalid_reason = str(reason)

    def _drop_tracker(self):
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
            _release_cuda()

    def close(self):
        self.invalidate("VisualPreprocessor is closed")
        self._drop_tracker()
        self._cache = None


def _check_new_folder(folder):
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"Output directory must be new or empty: {folder}")
    return folder


def _frames(args):
    if args.frames_dir is not None:
        paths = sorted(p for p in args.frames_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
        if not paths:
            raise ValueError("No image frames found; filenames must sort in capture order")
        for path in paths:
            yield np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), None
        return
    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame_index / fps if fps > 0 else None
            frame_index += 1
    finally:
        capture.release()


def _image_cli(args, parser):
    if args.image.resolve() == args.output.resolve():
        parser.error("--output must differ from --image")
    stages_dir = args.stages_dir or args.output.parent / "runs" / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    if any(path.resolve().is_relative_to(stages_dir.resolve()) for path in (args.image, args.output)):
        parser.error("--image and --output must be outside --stages-dir")
    try:
        api_config(args.model, args.base_url)
    except ValueError as exc:
        parser.error(str(exc))
    for relative in ("sam2.1-tiny/model.safetensors", "big-lama.pt"):
        if not (ROOT / "models" / relative).is_file():
            parser.error(f"Missing model: models/{relative}. See README.md for model installation.")
    image = np.array(ImageOps.exif_transpose(Image.open(args.image)).convert("RGB"))
    try:
        result = process(image, args.prompt, args.device, model=args.model, base_url=args.base_url,
                         stages_dir=stages_dir)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saving = {"compress_level": 1} if args.output.suffix.lower() == ".png" else {}
    Image.fromarray(result).save(args.output, **saving)
    print("Saved:", args.output)


def _online_cli(args, parser):
    if not args.cache and (not args.prompt or not args.prompt.strip()):
        parser.error("--prompt is required unless --cache is supplied")
    if args.save_every < 0 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("--save-every must be >= 0; --max-frames must be > 0")
    if args.cache and (args.model or args.base_url):
        parser.error("--model/--base-url apply to new initialization, not --cache")
    if args.frames_dir is not None and args.output_dir.resolve().is_relative_to(args.frames_dir.resolve()):
        parser.error("--output-dir must be outside --frames-dir")
    try:
        _check_new_folder(args.output_dir)
        frames = _frames(args)
        first, stamp = next(frames)
    except StopIteration:
        parser.error("Video contains no readable frames")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vision = None
    records = []
    error = None
    initial_wall = None
    try:
        start = perf_counter()
        if args.cache:
            vision = VisualPreprocessor.load_cache(args.cache, args.device, precision=args.precision)
            if args.prompt and args.prompt.strip() != vision.prompt.strip():
                raise ValueError("Prompt differs from cached task; initialize a new cache")
            first_result = vision.process_frame(first, timestamp=stamp)
            records.append(dict(vision.last_report))
        else:
            vision = VisualPreprocessor(args.device, model=args.model, base_url=args.base_url,
                                         precision=args.precision)
            first_result = vision.initialize(first, args.prompt, timestamp=stamp,
                                              stages_dir=args.output_dir / "initialization",
                                              cache_dir=args.output_dir / "cache")
        initial_wall = perf_counter() - start
        frame_count = 1

        def save_frame(number, result, details):
            if not args.save_every or number % args.save_every:
                return
            folder = args.output_dir / "frames"
            folder.mkdir(exist_ok=True)
            Image.fromarray(result).save(folder / f"{number:06d}.png", compress_level=1)
            if details:
                for name in ("keep", "erase", "motion_guard"):
                    Image.fromarray(details[name].astype(np.uint8) * 255).save(
                        folder / f"{number:06d}_{name}.png", compress_level=1)

        save_frame(0, first_result, None)
        print(f"Initialization/restore and first result: {initial_wall:.3f}s", flush=True)
        for image, stamp in frames:
            if args.max_frames is not None and frame_count >= args.max_frames:
                break
            details = {} if args.save_every and frame_count % args.save_every == 0 else None
            output = vision.process_frame(image, timestamp=stamp, details=details)
            record = dict(vision.last_report)
            saving_start = perf_counter()
            save_frame(frame_count, output, details)
            record["snapshot_saving_seconds"] = perf_counter() - saving_start
            records.append(record)
            frame_count += 1
        print(f"Processed {frame_count} input frames", flush=True)
    except (ValueError, RuntimeError, OSError) as exc:
        error = str(exc)
    except KeyboardInterrupt:
        error = "Interrupted"
    finally:
        if vision is not None:
            initialization = dict(vision.initialization_report)
            vision.close()
        else:
            initialization = {}
        frames.close()
    values = [record["processing_seconds"] for record in records]
    report = {"created_at": datetime.now().astimezone().isoformat(),
              "initialization": initialization, "initial_result_wall_seconds": initial_wall,
              "frames": records,
              "online_frame_count": len(records),
              "mean_seconds": float(np.mean(values)) if values else None,
              "p50_seconds": float(np.median(values)) if values else None,
              "p95_seconds": float(np.percentile(values, 95)) if values else None,
              "timing_scope": "Online timing includes change guard, resident SAM2 video and compositing; excludes decode, snapshots and VLA.",
              "error": error}
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if error:
        raise SystemExit(error)
    if values:
        print(f"Online mean {report['mean_seconds'] * 1000:.1f}ms | "
              f"p50 {report['p50_seconds'] * 1000:.1f}ms | p95 {report['p95_seconds'] * 1000:.1f}ms", flush=True)
    print("Saved:", args.output_dir)


def main():
    online = sys.argv[1:2] == ["online"]
    parser = argparse.ArgumentParser(
        description="首帧自动擦除与缓存在线视觉" if online else "图片 + prompt -> GPU 擦除结果",
        epilog="在线模式：./run.sh online --help")
    parser.add_argument("--device", default="cuda:0", help="CUDA device, e.g. cuda:0")
    parser.add_argument("--model", help="Override the Alibaba vision model")
    parser.add_argument("--base-url", help="Override the Alibaba compatible API URL")
    parser.add_argument("--prompt", required=not online)
    if online:
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--video", type=Path)
        source.add_argument("--frames-dir", type=Path, help="Image sequence sorted by filename")
        parser.add_argument("--cache", type=Path, help="Existing scene cache; skips API/LaMa")
        parser.add_argument("--output-dir", type=Path,
                            default=Path("results/online_runs") / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f"))
        parser.add_argument("--precision", choices=("auto", "float32", "bfloat16"), default="auto")
        parser.add_argument("--max-frames", type=int)
        parser.add_argument("--save-every", type=int, default=1, help="Save every Nth frame; 0 disables snapshots")
    else:
        parser.add_argument("--image", type=Path, required=True)
        parser.add_argument("--output", type=Path, default=Path("results/output.png"))
        parser.add_argument("--stages-dir", type=Path, help="New/empty stage output directory")
    args = parser.parse_args(sys.argv[2:] if online else None)
    (_online_cli if online else _image_cli)(args, parser)


if __name__ == "__main__":
    main()
