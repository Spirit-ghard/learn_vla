#!/usr/bin/env bash
# 云端统一策略训练入口脚本（屏蔽代理、启用离线 HF 缓存、自动设置相机映射、支持后台 nohup 与自动挂载权重）
#
# 示例：
#   # 1. 训练 SmolVLA（默认后台运行，自动写日志并在结束后软链到 remote_infer_ckpt/）
#   bash scripts/remote_infer/train_policy.sh \
#     --dataset so101_fruits_80ep \
#     --name smolvla_fruits_80ep_20k
#
#   # 2. 训练 ACT（同套数据切换模型只需改 --policy act）
#   bash scripts/remote_infer/train_policy.sh \
#     --policy act \
#     --dataset so101_fruits_80ep \
#     --name act_fruits_80ep_30k \
#     --steps 30000
#
#   # 3. 前台冒烟 / 透传额外 lerobot-train 参数
#   bash scripts/remote_infer/train_policy.sh \
#     --dataset so101_fruits_80ep \
#     --name smolvla_smoke \
#     --steps 100 --fg -- --batch_size=16

set -euo pipefail

POLICY="smolvla"
DATASET=""
DATASET_ROOT=""
DATASET_REPO_ID=""
NAME=""
STEPS=""
BATCH_SIZE="32"
NUM_WORKERS="4"
SAVE_FREQ="1000"
LOG_FREQ="100"
DEVICE="cuda"
VIDEO_BACKEND="pyav"
BASE_MODEL=""
RENAME_MAP=""
EMPTY_CAMERAS=""
FOREGROUND=0
AUTO_LINK=1
DRY_RUN=0
EXTRA_ARGS=()

DATA_BASE_DIR="${LWH_DATA_BASE_DIR:-/root/gpufree-data}"
LEROBOT_TRAIN_BIN="${LEROBOT_TRAIN_BIN:-${DATA_BASE_DIR}/lerobot05/bin/lerobot-train}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${DATA_BASE_DIR}/hf_cache}"
CKPT_DIR="${REMOTE_INFER_CKPT_DIR:-${DATA_BASE_DIR}/remote_infer_ckpt}"
LOG_DIR="${LWH_LOG_DIR:-${DATA_BASE_DIR}/logs}"

usage() {
  cat <<'EOF'
用法：
  bash scripts/remote_infer/train_policy.sh --dataset <数据集名> --name <实验名> [选项] [-- 额外 lerobot-train 参数]

必选参数：
  --dataset <name>        数据集目录名（默认位于 /root/gpufree-data/lwh_lerobot_data/<name>）
                          也可直接传 --dataset_root <完整路径>
  --name <job_name>       输出与模型 ID 名称（输出到 /root/gpufree-data/outputs/<name>）

常用可选参数：
  --policy <type>         策略类型：smolvla（默认）| act | diffusion | pi0 等
  --steps <N>             训练步数（默认 smolvla=20000，其余=30000）
  --batch_size <N>        批大小（默认 32）
  --save_freq <N>         权重保存间隔（默认 1000）
  --num_workers <N>       DataLoader 线程数（默认 4）
  --base_model <path>     预训练底座路径（smolvla 默认 /root/gpufree-data/hf_cache/smolvla_base）
  --rename_map <json>     显式覆盖相机键映射（smolvla 默认 front->camera1, wrist->camera2）
  --empty_cameras <N>     显式覆盖空相机数量（smolvla 默认 1）
  --fg                    前台运行（默认后台 nohup 持久化运行）
  --no_link               训练结束后不自动创建 remote_infer_ckpt/<name> 软链
  --dry_run               仅打印最终命令，不执行
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --policy) POLICY="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --dataset_root) DATASET_ROOT="$2"; shift 2 ;;
    --dataset_repo_id) DATASET_REPO_ID="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --num_workers) NUM_WORKERS="$2"; shift 2 ;;
    --save_freq) SAVE_FREQ="$2"; shift 2 ;;
    --log_freq) LOG_FREQ="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --video_backend) VIDEO_BACKEND="$2"; shift 2 ;;
    --base_model) BASE_MODEL="$2"; shift 2 ;;
    --rename_map) RENAME_MAP="$2"; shift 2 ;;
    --empty_cameras) EMPTY_CAMERAS="$2"; shift 2 ;;
    --fg) FOREGROUND=1; shift ;;
    --no_link) AUTO_LINK=0; shift ;;
    --dry_run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) echo "[错误] 未知参数: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${DATASET}" && -z "${DATASET_ROOT}" ]]; then
  echo "[错误] 必须指定 --dataset <数据集名> 或 --dataset_root <路径>。" >&2
  usage
  exit 1
fi
if [[ -z "${NAME}" ]]; then
  echo "[错误] 必须指定 --name <实验名>。" >&2
  usage
  exit 1
fi

if [[ -z "${DATASET_ROOT}" ]]; then
  DATASET_ROOT="${DATA_BASE_DIR}/lwh_lerobot_data/${DATASET}"
fi
if [[ -z "${DATASET_REPO_ID}" ]]; then
  DATASET_REPO_ID="local/$(basename "${DATASET_ROOT}")"
fi
OUTPUT_DIR="${DATA_BASE_DIR}/outputs/${NAME}"

if [[ "${DRY_RUN}" -eq 0 && ! -d "${DATASET_ROOT}" ]]; then
  echo "[错误] 数据集目录不存在: ${DATASET_ROOT}" >&2
  exit 1
fi

if [[ -z "${STEPS}" ]]; then
  if [[ "${POLICY}" == "smolvla" ]]; then
    STEPS="20000"
  else
    STEPS="30000"
  fi
fi

CMD=(
  env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy
)
if [[ -d "${HF_CACHE_DIR}" || "${DRY_RUN}" -eq 1 ]]; then
  CMD+=(
    "HF_HOME=${HF_CACHE_DIR}"
    "HUGGINGFACE_HUB_CACHE=${HF_CACHE_DIR}/hub"
    "HF_HUB_OFFLINE=1"
  )
fi

CMD+=("${LEROBOT_TRAIN_BIN}")

if [[ "${POLICY}" == "smolvla" ]]; then
  BASE_MODEL="${BASE_MODEL:-${HF_CACHE_DIR}/smolvla_base}"
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-1}"
  RENAME_MAP="${RENAME_MAP:-{\"observation.images.front\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}}"
  CMD+=(
    "--policy.path=${BASE_MODEL}"
    "--policy.empty_cameras=${EMPTY_CAMERAS}"
  )
else
  if [[ -n "${BASE_MODEL}" ]]; then
    CMD+=("--policy.path=${BASE_MODEL}")
  else
    CMD+=("--policy.type=${POLICY}")
  fi
  if [[ -n "${EMPTY_CAMERAS}" ]]; then
    CMD+=("--policy.empty_cameras=${EMPTY_CAMERAS}")
  fi
fi

CMD+=(
  "--policy.push_to_hub=false"
  "--policy.device=${DEVICE}"
  "--dataset.repo_id=${DATASET_REPO_ID}"
  "--dataset.root=${DATASET_ROOT}"
  "--dataset.video_backend=${VIDEO_BACKEND}"
)

if [[ -n "${RENAME_MAP}" ]]; then
  CMD+=("--rename_map=${RENAME_MAP}")
fi

CMD+=(
  "--batch_size=${BATCH_SIZE}"
  "--num_workers=${NUM_WORKERS}"
  "--steps=${STEPS}"
  "--log_freq=${LOG_FREQ}"
  "--save_freq=${SAVE_FREQ}"
  "--eval_freq=0"
  "--wandb.enable=false"
  "--output_dir=${OUTPUT_DIR}"
  "--job_name=${NAME}"
)

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[Dry-Run] 即将执行的训练命令："
  printf '  %q' "${CMD[@]}"
  echo
  if [[ "${AUTO_LINK}" -eq 1 ]]; then
    echo "[Dry-Run] 训完后将自动软链：${OUTPUT_DIR}/checkpoints/last/pretrained_model -> ${CKPT_DIR}/${NAME}"
  fi
  exit 0
fi

run_train_and_link() {
  "${CMD[@]}"
  if [[ "${AUTO_LINK}" -eq 1 && -d "${OUTPUT_DIR}/checkpoints/last/pretrained_model" ]]; then
    mkdir -p "${CKPT_DIR}"
    ln -sfn "${OUTPUT_DIR}/checkpoints/last/pretrained_model" "${CKPT_DIR}/${NAME}"
    echo "[训练完成] 已挂载远端推理权重：${CKPT_DIR}/${NAME}"
  fi
}

if [[ "${FOREGROUND}" -eq 1 ]]; then
  run_train_and_link
else
  mkdir -p "${LOG_DIR}"
  LOG_FILE="${LOG_DIR}/${NAME}.log"
  nohup bash -c '
    set -euo pipefail
    auto_link="$1"
    output_dir="$2"
    ckpt_dir="$3"
    name="$4"
    shift 4
    "$@"
    if [[ "${auto_link}" -eq 1 && -d "${output_dir}/checkpoints/last/pretrained_model" ]]; then
      mkdir -p "${ckpt_dir}"
      ln -sfn "${output_dir}/checkpoints/last/pretrained_model" "${ckpt_dir}/${name}"
      echo "[训练完成] 已挂载远端推理权重：${ckpt_dir}/${name}"
    fi
  ' _ "${AUTO_LINK}" "${OUTPUT_DIR}" "${CKPT_DIR}" "${NAME}" "${CMD[@]}" > "${LOG_FILE}" 2>&1 &
  BG_PID=$!
  echo "[后台训练已启动] PID=${BG_PID} policy=${POLICY} dataset=${DATASET_ROOT} steps=${STEPS}"
  echo "[查看实时日志]   tail -f ${LOG_FILE}"
  if [[ "${AUTO_LINK}" -eq 1 ]]; then
    echo "[完成后自动挂载] ${CKPT_DIR}/${NAME}"
  fi
fi
